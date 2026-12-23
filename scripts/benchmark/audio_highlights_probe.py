"""¿Cuánto dice el audio sobre qué es highlight? Sondeo sin entrenar (solo modelos preentrenados).

Señales por segundo:
- ``rms``: sonoridad sobre la mediana móvil de 5 min y su media sostenida de 15 s (lo que usa hoy
  ``analytics/highlights/signals.audio_excitement``).
- ``ast:<clase>``: probabilidad AudioSet de AST (``MIT/ast-finetuned-audioset-10-10-0.4593``) en ventanas de 10,24 s
  con paso de 2 s (griterío, aplausos, silbato, gritos del narrador…), también relativa a la mediana de 5 min.

Verdad:
- TV: los resúmenes de SoccerHigh (``Labels-summary.json``) de 4 partidos con desfase HQ→720p conocido
  (``docs/highlights_soccerhigh.md``); el audio se extrae antes en el host (el contenedor no ve ``/mnt``) a
  ``output/audio_highlights/pcm/<partido>_<mitad>.s16`` (16 kHz mono). Métricas por segundo (AUC, AP) y fusión con la
  probabilidad del modelo visual de SoccerHigh (regresión logística, dejando un partido fuera).
- Cámara única: jugadas de ``ground_truth/highlights_goals.json`` (Vandalia: goles y ocasiones de la 2.ª parte; Mallorca:
  3 goles) contra ventanas sin jugada.

    docker exec -w /app Sports-Classification python -m scripts.benchmark.audio_highlights_probe > output/audio_highlights/probe.log
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

SR = 16000
OUT = Path("output/audio_highlights")
SH_ROOT = Path("datasets/soccerhigh")
AST_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
AST_WIN_S, AST_HOP_S = 10.24, 2.0

# t_HQ = t_720p + desfase (por mitad), de docs/highlights_soccerhigh.md
TV = {
    "clasico": ("spain_laliga/2016-2017/2017-04-23 - 21-45 Real Madrid 2 - 3 Barcelona", (968.0, 277.0)),
    "barca_villarreal": ("spain_laliga/2015-2016/2015-11-08 - 18-00 Barcelona 3 - 0 Villarreal", (780.0, 917.0)),
    "torino_roma": ("italy_serie-a/2016-2017/2016-09-25 - 13-30 Torino 3 - 1 AS Roma", (315.0, 273.0)),
    "monaco_psg": ("france_ligue-1/2016-2017/2016-08-28 - 21-45 Monaco 3 - 1 Paris SG", (311.0, 581.0)),
}
SINGLE = {"vandalia": "3905c2d4ba0500a8", "mallorca": "433f62c92b727870"}

AST_CLASSES = ["Cheering", "Crowd", "Applause", "Clapping", "Hubbub, speech noise, speech babble", "Shout", "Yell",
               "Screaming", "Roar", "Whistle", "Speech", "Narration, monologue", "Music", "Chant", "Air horn, truck horn"]


# --------------------------------------------------------------------------- #
#  Señales
# --------------------------------------------------------------------------- #

def pcm_from_video(video: Path) -> np.ndarray:
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                       capture_output=True, check=True)
    return np.frombuffer(p.stdout, np.int16).astype(np.float32) / 32768.0


def rms_per_second(x: np.ndarray) -> np.ndarray:
    n = len(x) // SR
    db = 20 * np.log10(np.sqrt((x[: n * SR].reshape(n, SR) ** 2).mean(1) + 1e-10))
    return db


def relative(v: np.ndarray, baseline_s: int = 300) -> np.ndarray:
    return v - median_filter(v, size=baseline_s, mode="nearest")


def sustained(v: np.ndarray, k: int = 15) -> np.ndarray:
    padded = np.concatenate([v, np.full(k - 1, v[-1])])
    return np.convolve(padded, np.ones(k) / k, mode="valid")


class AST:
    def __init__(self) -> None:
        import torch
        from transformers import ASTFeatureExtractor, ASTForAudioClassification

        self.torch = torch
        self.fe = ASTFeatureExtractor.from_pretrained(AST_ID)
        self.model = ASTForAudioClassification.from_pretrained(AST_ID).eval().half().cuda()
        labels = self.model.config.id2label
        self.idx = [next(i for i, l in labels.items() if l == c) for c in AST_CLASSES]

    def __call__(self, x: np.ndarray, batch: int = 32) -> np.ndarray:
        """Probabilidades ``[n_segundos, n_clases]``: cada ventana se asigna a su segundo central y se interpola."""
        win, hop = int(AST_WIN_S * SR), int(AST_HOP_S * SR)
        starts = list(range(0, max(1, len(x) - win + 1), hop))
        probs = []
        for b in range(0, len(starts), batch):
            chunk = [x[s: s + win] for s in starts[b: b + batch]]
            feats = self.fe(chunk, sampling_rate=SR, return_tensors="pt")["input_values"].half().cuda()
            with self.torch.no_grad():
                logits = self.model(input_values=feats).logits[:, self.idx]
            probs.append(self.torch.sigmoid(logits.float()).cpu().numpy())
        p = np.concatenate(probs)
        centers = np.array(starts) / SR + AST_WIN_S / 2
        n = len(x) // SR
        t = np.arange(n) + 0.5
        return np.stack([np.interp(t, centers, p[:, j]) for j in range(p.shape[1])], 1).astype(np.float32)


def signals(name: str, x: np.ndarray, ast: AST | None) -> dict[str, np.ndarray]:
    cache = OUT / "cache" / f"{name}.npz"
    if cache.exists():
        return dict(np.load(cache))
    db = rms_per_second(x)
    out = {"rms_rel": relative(db), "rms_sus15": sustained(relative(db))}
    p = ast(x)
    for j, c in enumerate(AST_CLASSES):
        out[f"ast:{c}"] = p[: len(db), j]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


def derived(s: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Señales compuestas, en escala relativa a la mediana de 5 min (como el RMS)."""
    d = {k: v for k, v in s.items()}
    excite = np.max([s["ast:Cheering"], s["ast:Shout"], s["ast:Yell"], s["ast:Roar"], s["ast:Screaming"]], 0)
    d["ast:excite"] = excite
    for k in ["ast:Cheering", "ast:Crowd", "ast:Shout", "ast:excite", "ast:Applause", "ast:Whistle"]:
        d[k + "_rel"] = relative(np.log(d[k] + 1e-4))
    return d


def forward_max(v: np.ndarray, lag: int) -> np.ndarray:
    """``max(v[t : t + lag + 1])``: la reacción (grada, narrador) llega después de la jugada."""
    if lag <= 0:
        return v
    padded = np.concatenate([v, np.full(lag, v[-1])])
    return np.lib.stride_tricks.sliding_window_view(padded, lag + 1).max(1)


# --------------------------------------------------------------------------- #
#  Verdad
# --------------------------------------------------------------------------- #

def hq_seconds(stamp: str) -> tuple[int, float]:
    half, hms = stamp.split(" - ")
    h, m, s = hms.split(":")
    return int(half), int(h) * 3600 + int(m) * 60 + float(s)


def summary_mask(game: str, half: int, offset: float, n: int) -> np.ndarray:
    ann = json.loads((SH_ROOT / game / "Labels-summary.json").read_text())["annotations"]
    y = np.zeros(n, bool)
    for a in ann:
        h0, s0 = hq_seconds(a["start"])
        h1, s1 = hq_seconds(a["end"])
        if h0 != half:
            continue
        a0, a1 = int(np.floor(s0 - offset)), int(np.ceil(s1 - offset))
        y[max(0, a0): max(0, min(n, a1))] = True
    return y


def soccerhigh_prob(game: str, half: int, offset: float, n: int) -> np.ndarray:
    """Probabilidad por segundo (en tiempo 720p) del modelo visual de SoccerHigh con los rasgos publicados (HQ)."""
    from analytics.highlights.soccerhigh import DEFAULT_CHECKPOINT, FPS, SoccerHighSummarizer, predict_frames

    feats = np.load(SH_ROOT / game / f"{half}_HQ_224p_VideoMAEv2_Giant_K710_1408.npy")
    prob, _ = predict_frames(SoccerHighSummarizer.from_checkpoint(DEFAULT_CHECKPOINT), feats)
    t_hq = np.arange(n) + 0.5 + offset
    return np.interp(t_hq, (np.arange(len(prob)) + 0.5) / FPS, prob, left=0.0, right=0.0).astype(np.float32)


# --------------------------------------------------------------------------- #
#  Evaluación
# --------------------------------------------------------------------------- #

def metrics(y: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))


def eval_tv(ast: AST | None, lags: list[int]) -> None:
    rows = []      # (partido, mitad, y, señales, prob_visual)
    for name, (game, offs) in TV.items():
        for half in (1, 2):
            x = np.fromfile(OUT / "pcm" / f"{name}_{half}.s16", np.int16).astype(np.float32) / 32768.0
            s = derived(signals(f"{name}_{half}", x, ast))
            n = len(s["rms_rel"])
            y = summary_mask(game, half, offs[half - 1], n)
            rows.append((name, half, y, s, soccerhigh_prob(game, half, offs[half - 1], n)))
    y_all = np.concatenate([r[2] for r in rows])
    print(f"\n## TV: {len(rows)} mitades, {len(y_all)} s, {y_all.mean():.1%} en el resumen\n")
    print("| Señal | desfase (s) | AUC | AP | AP medio por mitad |")
    print("|---|---|---|---|---|")
    keys = list(rows[0][3].keys())
    print(f"| (azar) | – | 0,500 | {y_all.mean():.3f} | – |")
    best: dict[str, tuple[int, float]] = {}
    for k in keys:
        for lag in lags:
            s_all = np.concatenate([forward_max(r[3][k], lag) for r in rows])
            auc, ap = metrics(y_all, s_all)
            ap_half = np.mean([metrics(r[2], forward_max(r[3][k], lag))[1] for r in rows if r[2].any()])
            print(f"| {k} | {lag} | {auc:.3f} | {ap:.3f} | {ap_half:.3f} |")
            if ap > best.get(k, (0, -1))[1]:
                best[k] = (lag, ap)
    vis = np.concatenate([r[4] for r in rows])
    auc, ap = metrics(y_all, vis)
    print(f"| SoccerHigh visual (rasgos HQ) | – | {auc:.3f} | {ap:.3f} | "
          f"{np.mean([metrics(r[2], r[4])[1] for r in rows]):.3f} |")

    # Fusión: visual (en logit, para que la sigmoide no cree empates) + audio, dejando un partido fuera.
    from sklearn.ensemble import HistGradientBoostingClassifier

    rms_k = ["rms_rel", "rms_sus15"]
    ast_k = ["ast:Cheering_rel", "ast:Crowd_rel", "ast:Shout_rel", "ast:Yell", "ast:Screaming",
             "ast:Narration, monologue", "ast:Air horn, truck horn", "ast:Applause_rel", "ast:Whistle_rel", "ast:Speech"]

    def feats(r, ks, visual):
        p = np.clip(r[4], 1e-4, 1 - 1e-4)
        cols = ([np.log(p / (1 - p))] if visual else []) + [forward_max(r[3][k], best[k][0]) for k in ks]
        return np.stack(cols, 1)

    print("\n| Fusión (dejando un partido fuera) | modelo | AUC | AP | AP medio por partido |\n|---|---|---|---|---|")
    for label, ks, visual in [("visual solo", [], True), ("visual + rms", rms_k, True),
                              ("visual + AST", ast_k, True), ("visual + rms + AST", rms_k + ast_k, True),
                              ("solo audio (rms + AST)", rms_k + ast_k, False)]:
        for mname in ("logística", "árboles"):
            preds, ys, aps = [], [], []
            for test in TV:
                tr = [r for r in rows if r[0] != test]
                te = [r for r in rows if r[0] == test]
                xtr = np.concatenate([feats(r, ks, visual) for r in tr])
                ytr = np.concatenate([r[2] for r in tr])
                xte = np.concatenate([feats(r, ks, visual) for r in te])
                if mname == "logística":
                    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
                    clf = LogisticRegression(max_iter=2000).fit((xtr - mu) / sd, ytr)
                    pr = clf.decision_function((xte - mu) / sd)
                else:
                    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                         random_state=0).fit(xtr, ytr)
                    pr = clf.predict_proba(xte)[:, 1]
                yte = np.concatenate([r[2] for r in te])
                preds.append(pr)
                ys.append(yte)
                aps.append(metrics(yte, pr)[1])
            auc, ap = metrics(np.concatenate(ys), np.concatenate(preds))
            print(f"| {label} | {mname} | {auc:.3f} | {ap:.3f} | {np.mean(aps):.3f} |")


def backend_video(match_id: str) -> Path:
    storage = Path("backend/storage")
    if not (storage / "matches" / match_id).exists():     # Mallorca: el backend ya no lo tiene
        return Path("datasets/partidos_tv/mallorca_barcelona_juvenil_j28.mp4")
    match = json.loads((storage / "matches" / match_id / "match.json").read_text())
    part = next(p for p in match["parts"] if p["id"] == "full")
    vdir = storage / "videos" / part["video_id"]
    return vdir / json.loads((vdir / "video.json").read_text())["stored_filename"]


def eval_single(ast: AST | None) -> None:
    gt = json.loads(Path("ground_truth/highlights_goals.json").read_text())["matches"]
    for name, mid in SINGLE.items():
        m = gt[name]
        cache = OUT / "cache" / f"{name}.npz"
        x = None if cache.exists() else pcm_from_video(backend_video(mid))
        s = derived(signals(name, x, ast))
        n = len(s["rms_rel"])
        lo, hi = m.get("annotated_range_s") or (0.0, float(n))
        plays = [(g["t_s"], "gol") for g in m["goals"]] + [(c["t_s"], "ocasión") for c in m.get("chances", [])]
        others = [(o["t_s"], o["label"]) for o in m.get("other_events", [])]
        # Ventana de jugada: [t − 2, t + 15] (la reacción llega después). Negativos: ventanas de 17 s con paso 5 s,
        # dentro del tramo anotado y a más de 20 s de cualquier jugada.
        def wmax(v, t):
            return float(v[int(max(0, t - 2)): int(min(n, t + 15))].max())

        neg_t = [t for t in np.arange(lo + 2, hi - 15, 5.0) if all(abs(t - p) > 20 for p, _ in plays)]
        print(f"\n## {name}: {len(plays)} jugadas, {len(neg_t)} ventanas negativas (17 s, paso 5 s)\n")
        print("| Señal | AUC jugada/resto | ventanas sin jugada por encima de la peor jugada | … de la mediana |")
        print("|---|---|---|---|")
        for k in ["rms_sus15", "rms_rel", "ast:Cheering_rel", "ast:Crowd_rel", "ast:Shout_rel", "ast:excite_rel",
                  "ast:Applause_rel", "ast:Whistle_rel", "ast:Cheering", "ast:excite"]:
            pos = np.array([wmax(s[k], t) for t, _ in plays])
            neg = np.array([wmax(s[k], t) for t in neg_t])
            auc = roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])
            print(f"| {k} | {auc:.3f} | {(neg > pos.min()).sum()} | {(neg > np.median(pos)).sum()} |")
        if others:
            print("\nOtros eventos (falta, banda…): percentil de su ventana entre las negativas, `ast:excite_rel` / "
                  "`rms_sus15`:")
            for k in ["ast:excite_rel", "rms_sus15"]:
                neg = np.array([wmax(s[k], t) for t in neg_t])
                print(f"- {k}: " + ", ".join(f"{lab} {np.mean(neg < wmax(s[k], t)):.0%}" for t, lab in others))
        print("\nPor jugada (`rms_sus15` dB, `ast:Cheering` máx, `ast:excite_rel` máx):")
        for t, lab in plays:
            print(f"- {int(t // 3600)}:{int(t % 3600 // 60):02d}:{int(t % 60):02d} {lab}: "
                  f"{wmax(s['rms_sus15'], t):.1f} / {wmax(s['ast:Cheering'], t):.2f} / {wmax(s['ast:excite_rel'], t):.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lags", type=int, nargs="+", default=[0, 5, 10])
    ap.add_argument("--only", choices=["tv", "single"])
    args = ap.parse_args()
    ast = AST()
    if args.only != "single":
        eval_tv(ast, args.lags)
    if args.only != "tv":
        eval_single(ast)


if __name__ == "__main__":
    main()
