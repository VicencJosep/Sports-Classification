"""Rasgos de audio de un vídeo, cacheados junto a él como ``<vídeo>.audio.npz`` (como las cachés de T-DEED).

Calcula, a partir del audio a 16 kHz mono (ffmpeg):
  - ``rms`` (dB, ventana 0,5 s, paso 0,25 s) y ``rms_rel`` (sobre la mediana móvil de 5 min); eje ``t_rms``;
  - ``bands`` / ``bands_rel`` (dB; 0-0,3 / 0,3-1 / 1-2 / 2-4 / 4-8 kHz);
  - tonalidad en 1,8-4,5 kHz (``tonal_max``, ``tonal_frac``, ``tonal_hz``);
  - silbato del árbitro (``whistle_run``, ``whistle_dom``, ``whistle_hz``): racha de tramas de 32 ms con un pico estrecho
    (≥ 18 dB sobre la mediana de 2-4,5 kHz, ≥ 20 % de la energía de 300-8000 Hz en ±47 Hz) y estable (±3 bins);
    ≥ 5 tramas (160 ms) es un silbato;
  - AST ``MIT/ast-finetuned-audioset-10-10-0.4593``: ``ast_logits`` (527 clases de AudioSet) y ``ast_emb`` (768) en
    ventanas de 10,24 s que empiezan en cada segundo entero (``t_ast``), en GPU (≈ 5 min por partido en una 5060 Ti).
Medido contra las verdades amateur en `docs/comparativa_benchmark/7.36_audio_eventos_amateur.md`.
"""
from __future__ import annotations

import logging
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

logger = logging.getLogger(__name__)

SR = 16000
HOP = 0.25
WIN = 0.5
AST_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
AST_LEN = 163840  # 10,24 s
AST_KEYS = ("t_ast", "ast_logits", "ast_emb", "ast_labels")


def audio_cache_path(video: Path | str) -> Path:
    video = Path(video)
    return video.with_name(f"{video.stem}.audio.npz")


def decode(video: Path | str) -> np.ndarray:
    r = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                       capture_output=True, check=True)
    return np.frombuffer(r.stdout, np.float32)


def rms_curve(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hop, win = int(HOP * SR), int(WIN * SR)
    cs = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    n = max(1, (len(x) - win) // hop + 1)
    starts = np.arange(n) * hop
    e = (cs[starts + win] - cs[starts]) / win
    return starts / SR + WIN / 2, 10 * np.log10(e + 1e-10)


def rel(curve: np.ndarray, hops_5min: int = int(300 / HOP)) -> np.ndarray:
    return curve - median_filter(curve, size=hops_5min | 1, mode="nearest")


def spectral(x: np.ndarray, n_hops: int) -> dict[str, np.ndarray]:
    """Bandas, tonalidad y silbato por paso de 0,25 s a partir de una STFT de 1024 puntos (64 ms) con salto de 512 (32 ms)."""
    nfft, hop = 1024, 512
    freqs = np.fft.rfftfreq(nfft, 1 / SR)
    edges = [0, 300, 1000, 2000, 4000, 8000]
    band_idx = [(freqs >= lo) & (freqs < hi) for lo, hi in zip(edges[:-1], edges[1:])]
    tonal_band = (freqs >= 1800) & (freqs < 4500)
    wb = np.where((freqs >= 2000) & (freqs < 4500))[0]
    wide = (freqs >= 300) & (freqs < 8000)
    win = np.hanning(nfft).astype(np.float32)
    bands = np.full((n_hops, 5), -100.0, np.float32)
    tonal_max = np.zeros(n_hops, np.float32)
    tonal_frac = np.zeros(n_hops, np.float32)
    tonal_hz = np.zeros(n_hops, np.float32)
    whistle_run = np.zeros(n_hops, np.float32)
    whistle_dom = np.zeros(n_hops, np.float32)
    whistle_hz = np.zeros(n_hops, np.float32)
    chunk = 120 * SR
    run, prev_k = 0, -99
    for c0 in range(0, len(x), chunk):
        seg = x[c0: c0 + chunk + nfft]
        if len(seg) < nfft:
            break
        n_fr = (len(seg) - nfft) // hop + 1
        idx = np.arange(nfft)[None, :] + hop * np.arange(n_fr)[:, None]
        spec = np.abs(np.fft.rfft(seg[idx] * win, axis=1)) ** 2
        t_fr = (c0 + hop * np.arange(n_fr) + nfft / 2) / SR
        h = np.floor(t_fr / HOP).astype(int)
        ok = (h >= 0) & (h < n_hops)
        spec, h = spec[ok], h[ok]
        be = np.stack([spec[:, bi].mean(1) for bi in band_idx], 1)
        tb = 10 * np.log10(spec[:, tonal_band] + 1e-12)
        ton = tb.max(1) - np.median(tb, 1)
        hz = freqs[tonal_band][tb.argmax(1)]
        sw = spec[:, wb]
        k = sw.argmax(1)
        peak = sw[np.arange(len(sw)), k]
        ratio = 10 * np.log10(peak / (np.median(sw, 1) + 1e-12) + 1e-12)
        kk = wb[k]
        lo_i, hi_i = np.maximum(kk - 3, 0), np.minimum(kk + 4, spec.shape[1])
        cs = np.concatenate([np.zeros((len(spec), 1)), np.cumsum(spec, 1)], 1)
        near = cs[np.arange(len(spec)), hi_i] - cs[np.arange(len(spec)), lo_i]
        dom = near / (spec[:, wide].sum(1) + 1e-12)
        is_w = (ratio >= 18) & (dom >= 0.20)
        runs = np.zeros(len(spec), np.int32)
        for i in range(len(spec)):
            if is_w[i] and abs(int(kk[i]) - prev_k) <= 3:
                run += 1
            elif is_w[i]:
                run = 1
            else:
                run = 0
            prev_k = int(kk[i]) if is_w[i] else -99
            runs[i] = run
        for hh in np.unique(h):
            sel = h == hh
            bands[hh] = 10 * np.log10(be[sel].mean(0) + 1e-12)
            tonal_max[hh] = ton[sel].max()
            tonal_frac[hh] = (ton[sel] >= 12).mean()
            tonal_hz[hh] = hz[sel][ton[sel].argmax()]
            whistle_run[hh] = runs[sel].max()
            whistle_dom[hh] = dom[sel].max()
            whistle_hz[hh] = freqs[kk[sel][runs[sel].argmax()]]
    return dict(bands=bands, tonal_max=tonal_max, tonal_frac=tonal_frac, tonal_hz=tonal_hz, whistle_run=whistle_run,
                whistle_dom=whistle_dom, whistle_hz=whistle_hz)


def ast_curves(x: np.ndarray, device: str, model_name: str = AST_MODEL, batch: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    import torch
    from transformers import ASTFeatureExtractor, ASTForAudioClassification

    fe = ASTFeatureExtractor.from_pretrained(model_name)
    model = ASTForAudioClassification.from_pretrained(model_name).to(device).eval().half()
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    starts = np.arange(0, max(1, (len(x) - AST_LEN) // SR + 1))
    logits = np.zeros((len(starts), model.config.num_labels), np.float16)
    emb = np.zeros((len(starts), model.config.hidden_size), np.float16)

    def fbank(s0: int) -> np.ndarray:
        seg = [x[s * SR: s * SR + AST_LEN] for s in starts[s0: s0 + batch]]
        return fe(seg, sampling_rate=SR, return_tensors="np")["input_values"]

    pool = ThreadPoolExecutor(6)
    futs = {s0: pool.submit(fbank, s0) for s0 in range(0, min(len(starts), 4 * batch), batch)}
    t0 = time.time()
    with torch.no_grad():
        for s0 in range(0, len(starts), batch):
            nxt = s0 + 4 * batch
            if nxt < len(starts) and nxt not in futs:
                futs[nxt] = pool.submit(fbank, nxt)
            iv = torch.from_numpy(futs.pop(s0).result()).to(device).half()
            h = model.audio_spectrogram_transformer(iv).pooler_output
            lg = model.classifier(h)
            logits[s0: s0 + len(iv)] = lg.float().cpu().numpy().astype(np.float16)
            emb[s0: s0 + len(iv)] = h.float().cpu().numpy().astype(np.float16)
            if (s0 // batch) % 40 == 0:
                logger.info("AST %d/%d ventanas, %.0f s", s0, len(starts), time.time() - t0)
    pool.shutdown()
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return starts.astype(np.float32), logits, emb, labels


def compute_audio_features(video: Path | str, device: str = "cuda", with_ast: bool = True, model_name: str = AST_MODEL,
                           previous: dict | None = None) -> dict:
    """Todos los rasgos de ``video``; con ``with_ast=False`` reutiliza el AST de ``previous`` si lo tiene."""
    t0 = time.time()
    x = decode(video)
    logger.info("Audio de %s: %.0f s decodificados en %.0f s", Path(video).name, len(x) / SR, time.time() - t0)
    t_rms, rms = rms_curve(x)
    sp = spectral(x, len(t_rms))
    bands_rel = np.stack([rel(sp["bands"][:, i]) for i in range(5)], 1)
    data = dict(t_rms=t_rms.astype(np.float32), rms=rms.astype(np.float32), rms_rel=rel(rms).astype(np.float32),
                bands=sp["bands"], bands_rel=bands_rel.astype(np.float32), tonal_max=sp["tonal_max"],
                tonal_frac=sp["tonal_frac"], tonal_hz=sp["tonal_hz"], whistle_run=sp["whistle_run"],
                whistle_dom=sp["whistle_dom"], whistle_hz=sp["whistle_hz"], duration_s=np.float32(len(x) / SR))
    logger.info("RMS, bandas y silbato en %.0f s", time.time() - t0)
    if with_ast:
        t_ast, logits, emb, labels = ast_curves(x, device, model_name)
        data.update(t_ast=t_ast, ast_logits=logits, ast_emb=emb, ast_labels=np.array(labels))
        logger.info("AST en %.0f s", time.time() - t0)
    elif previous is not None:
        for k in AST_KEYS:
            if k in previous:
                data[k] = previous[k]
    return data


def load_audio_features(path: Path | str) -> dict:
    z = np.load(path, allow_pickle=True)
    d = {k: z[k] for k in z.files}
    if "ast_labels" in d:
        d["ast_labels"] = [str(x) for x in d["ast_labels"]]
    return d


def ensure_audio_features(video: Path | str, device: str = "cuda", with_ast: bool = True) -> dict:
    """Lee ``<vídeo>.audio.npz`` si existe (y tiene AST cuando hace falta); si no, lo calcula y lo guarda."""
    video = Path(video)
    cache = audio_cache_path(video)
    if cache.exists():
        d = load_audio_features(cache)
        if not with_ast or "ast_logits" in d:
            return d
    d = compute_audio_features(video, device, with_ast)
    tmp = cache.with_name(cache.stem + ".tmp.npz")
    try:
        np.savez_compressed(tmp, **d)
        tmp.rename(cache)
        logger.info("Rasgos de audio guardados en %s", cache)
    except OSError as exc:
        logger.warning("No se pudo guardar la caché de audio %s: %s", cache, exc)
    if "ast_labels" in d:
        d["ast_labels"] = [str(x) for x in d["ast_labels"]]
    return d
