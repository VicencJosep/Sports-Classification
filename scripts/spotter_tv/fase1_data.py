"""Datos de la fase 1, compartidos por los entrenadores de T-DEED (`train_fase1.py`) y AdaSpot (`train_adaspot.py`).

Lee los clips del vídeo al vuelo (PyAV + cv2.resize a 796x448, 100 fotogramas a paso 2; tamaño, longitud y aumento de
encuadre configurables por clip), indexa las etiquetas unificadas
de `build_labels.py` y muestrea clips por fuente. Sin importaciones de los repos de los modelos: los dos tienen paquetes
`model`/`util` con el mismo nombre y no pueden convivir en `sys.path`. Las clases se leen de los `class.txt` de T-DEED
como texto (misma numeración que su `util.dataset.load_classes`: orden del fichero, desde 1).
"""
from __future__ import annotations

import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import av
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path("/app")
# SPOTTER_TV_LABELS apunta a otra carpeta de etiquetas (p. ej. las anclas medidas de §7.30, `build_labels.py --anchors 7.30 --out`)
LABELS = Path(os.environ.get("SPOTTER_TV_LABELS", str(ROOT / "datasets/spotter_tv/labels")))
TDEED = ROOT / "models/tdeed/T-DEED"
INFO_CACHE = ROOT / "output/spotter_tv/video_info.json"
CLIP_LEN, STRIDE, RADI, W, H = 100, 2, 4, 796, 448
SPAN = CLIP_LEN * STRIDE
SOURCES = ("snbas", "snv2", "footpass", "soccertrack", "amateur")
# SPOTTER_TV_FG_WEIGHT: peso de los fotogramas con evento frente al fondo (1). PAVE entrena TAAD con el fondo a 0,05, es decir
# fg 20 (arXiv 2606.28389); el valor por defecto 5 es el de la CE ponderada del repo de T-DEED.
FG_WEIGHT = float(os.environ.get("SPOTTER_TV_FG_WEIGHT", "5.0"))


def load_classes(path: Path) -> dict[str, int]:
    """nombre -> 1..N en el orden del fichero (igual que `util.dataset.load_classes` de T-DEED)."""
    return {x: i + 1 for i, x in enumerate(l.strip() for l in path.read_text().splitlines() if l.strip())}


BAS = load_classes(TDEED / "data/soccernetball/class.txt")  # nombre -> 1..12
SN = load_classes(TDEED / "data/soccernet/class.txt")  # nombre -> 1..17
N_BAS, N_SN = len(BAS) + 1, len(SN) + 1


# --------------------------------------------------------------------------------------------- vídeo
def video_path(p: str) -> Path:
    q = Path(p)
    if q.is_absolute():
        return q
    return ROOT / q if (ROOT / q).exists() else ROOT / "datasets/SoccerNet" / q


def video_info(path: Path) -> tuple[float, int]:
    """(fps, nº de frames) leyendo la cabecera; se cachea en INFO_CACHE porque son >1000 ficheros."""
    with av.open(str(path)) as c:
        st = c.streams.video[0]
        fps = float(st.average_rate)
        n = st.frames or int(round(float(c.duration / 1e6) * fps))
    return fps, n


def zoom_frame(img: np.ndarray, w: int, h: int, zoom: tuple) -> np.ndarray:
    """Aumento de encuadre (--zoom-aug del entrenador). `zoom` = (s, ox, oy): s ≤ 1 recorta del fotograma ORIGINAL la caja
    de escala s (esquina en la fracción ox, oy del margen libre) y la reescala a w x h, como un plano más cerrado (misma
    geometría que recortar el fotograma ya reescalado, con el detalle de la fuente); s > 1 reduce el fotograma a 1/s y lo
    pega en un lienzo w x h de su color medio (césped), como un plano más abierto."""
    s, ox, oy = zoom
    ih, iw = img.shape[:2]
    if s <= 1:
        cw, ch = max(int(round(iw * s)), 1), max(int(round(ih * s)), 1)
        x0, y0 = int(round((iw - cw) * ox)), int(round((ih - ch) * oy))
        return cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (w, h))
    sw, sh = max(int(round(w / s)), 1), max(int(round(h / s)), 1)
    small = cv2.resize(img, (sw, sh))
    out = np.empty((h, w, 3), np.uint8)
    out[:] = small.reshape(-1, 3).mean(0).astype(np.uint8)
    x0, y0 = int(round((w - sw) * ox)), int(round((h - sh) * oy))
    out[y0:y0 + sh, x0:x0 + sw] = small
    return out


def cam_params(rng, w: int, h: int) -> dict:
    """Sortea los parámetros de `cam_degrade` para un clip (--cam-aug del entrenador). Imita las cámaras amateur medidas
    (1080p a 2,4-9 Mb/s, ópticas y exposición peores que TV): pérdida de detalle (reducir a una fracción `escala` del
    tamaño de entrada y volver a ampliar), compresión (JPEG de calidad `jpeg`; 0 = sin ella), gamma y saturación."""
    return {"escala": float(rng.uniform(0.4, 0.8)), "jpeg": int(rng.integers(25, 61)) if rng.random() < 0.5 else 0,
            "gamma": float(rng.uniform(0.7, 1.4)), "sat": float(rng.uniform(0.6, 1.2))}


def cam_degrade(frames: np.ndarray, p: dict) -> np.ndarray:
    """Aplica `cam_params` a un clip (T, H, W, 3) uint8 ya reescalado al tamaño del modelo; mismos parámetros en todo el
    clip, como una cámara. No cambia la geometría (las etiquetas no se tocan)."""
    T, h, w = frames.shape[:3]
    sw, sh = max(int(round(w * p["escala"])), 8), max(int(round(h * p["escala"])), 8)
    lut = np.clip(((np.arange(256) / 255.0) ** p["gamma"]) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out = np.empty_like(frames)
    enc = [cv2.IMWRITE_JPEG_QUALITY, p["jpeg"]] if p["jpeg"] else None
    sat = p["sat"]
    for t in range(T):
        f = cv2.resize(cv2.resize(frames[t], (sw, sh), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
        if enc:  # el JPEG trabaja en BGR; el clip va en RGB
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(f, cv2.COLOR_RGB2BGR), enc)
            if ok:
                f = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        f = cv2.LUT(f, lut)
        if abs(sat - 1.0) > 1e-3:  # mezcla con el gris: f·sat + gris·(1 − sat)
            g = cv2.cvtColor(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
            f = cv2.addWeighted(f, sat, g, 1.0 - sat, 0.0)
        out[t] = f
    return out


def read_clip(path: Path, start: int, fps: float, size: tuple | None = None, zoom: tuple | None = None,
              clip_len: int = CLIP_LEN) -> np.ndarray:
    """`clip_len` (100) frames a paso 2 desde `start` (índice de frame), reescalados a `size` (796x448) con cv2; rellena al
    final con el último. `zoom`: mismo encuadre para todo el clip (`zoom_frame`); None = fotograma entero."""
    w, h = size or (W, H)
    out = []
    with av.open(str(path)) as c:
        st = c.streams.video[0]
        st.thread_type = "AUTO"
        tb = st.time_base
        c.seek(int(start / fps / tb), stream=st, backward=True, any_frame=False)
        for f in c.decode(st):
            i = int(round(float(f.pts * tb) * fps))
            if i < start:
                continue
            if (i - start) % STRIDE == 0:
                # Reescalado con cv2.resize (INTER_LINEAR), como la inferencia (dataset/frame.py) y la extracción de frames
                # del entrenamiento original; el de PyAV (swscale) suaviza: −34 % de nitidez en 720p, −59 % en 1080p.
                if zoom is None:
                    out.append(cv2.resize(f.to_ndarray(format="rgb24"), (w, h)))
                else:
                    out.append(zoom_frame(f.to_ndarray(format="rgb24"), w, h, zoom))
            if len(out) >= clip_len:
                break
    if not out:
        out.append(np.zeros((h, w, 3), np.uint8))
    while len(out) < clip_len:
        out.append(out[-1])
    return np.stack(out)


# --------------------------------------------------------------------------------------------- etiquetas
class Corpus:
    """Etiquetas unificadas de las fuentes y particiones pedidas, indexadas por vídeo (partido, parte)."""

    def __init__(self, sources, splits, max_games=None):
        self.videos = []  # dict: source, match, half, path, fps, n, events[(frame, [bas idx], w, sn idx)], ignore[(lo, hi)], neg_allowed (13)
        info = json.loads(INFO_CACHE.read_text()) if INFO_CACHE.exists() else {}
        per_source_games = Counter()
        for src in sources:
            for p in sorted((LABELS / src).glob("*.json")):
                lab = json.loads(p.read_text())
                if lab["split"] not in splits:
                    continue
                if max_games and per_source_games[src] >= max_games.get(src, 10 ** 9):
                    continue
                per_source_games[src] += 1
                complete = set(lab["complete"])
                neg = np.zeros(N_BAS, np.float32)
                neg[0] = 1
                for name, idx in BAS.items():
                    if name not in complete:
                        neg[idx] = 1
                halves = ("1",) if lab.get("single_video") else ("1", "2")
                for h in halves:
                    path = video_path(lab["video"][h])
                    if not path.exists():
                        continue
                    key = str(path)
                    if key not in info:
                        info[key] = video_info(path)
                    fps, n = info[key]
                    fps = lab.get("fps") or fps
                    evs, ign = [], []
                    for e in lab["events"]:
                        if not lab.get("single_video") and str(e["half"]) != h:
                            continue
                        bas = [BAS[t] for t in e["targets"] if t in BAS]
                        if e["targets"] and e["targets"][0] == "ANY":
                            bas = list(range(1, N_BAS))
                        sn = SN.get(e.get("sn_label"), -1) if src == "snv2" else -1
                        if not bas and sn < 0:
                            continue
                        evs.append((int(round(e["t"] * fps)), bas, float(e.get("weight", 1.0)), sn))
                    for g in lab.get("ignore", []):
                        if not lab.get("single_video") and str(g["half"]) != h:
                            continue
                        r = g.get("radius_s", 1.0)
                        ign.append((int(round((g["t"] - r) * fps)), int(round((g["t"] + r) * fps))))
                    self.videos.append(dict(source=src, match=lab["match"], half=h, path=path, fps=fps, n=n,
                                            events=evs, ignore=ign, neg_allowed=neg))
        INFO_CACHE.parent.mkdir(parents=True, exist_ok=True)
        INFO_CACHE.write_text(json.dumps(info))
        # muestreo de eventos por fuente: peso ∝ w / sqrt(frecuencia de la primera clase objetivo en la fuente)
        self.by_source = defaultdict(list)
        for vi, v in enumerate(self.videos):
            for ei, (f, bas, w, sn) in enumerate(v["events"]):
                self.by_source[v["source"]].append((vi, ei))
        self.event_p = {}
        for src, lst in self.by_source.items():
            cls = [self._cls_name(self.videos[vi]["events"][ei]) for vi, ei in lst]
            freq = Counter(cls)
            p = np.array([max(self.videos[vi]["events"][ei][2], 0.1) / math.sqrt(freq[c]) for (vi, ei), c in zip(lst, cls)])
            self.event_p[src] = p / p.sum()
        self.video_p = {}
        for src in sources:
            idx = [i for i, v in enumerate(self.videos) if v["source"] == src]
            n = np.array([self.videos[i]["n"] for i in idx], float)
            self.video_p[src] = (idx, n / n.sum()) if len(idx) else ([], None)

    @staticmethod
    def _cls_name(e):
        f, bas, w, sn = e
        return f"bas{bas[0]}" if bas else f"sn{sn}"

    def summary(self) -> str:
        c = Counter(v["source"] for v in self.videos)
        e = Counter(v["source"] for v in self.videos for _ in v["events"])
        return ", ".join(f"{s}: {c[s]} vídeos / {e[s]} eventos" for s in c)


def clip_targets(v: dict, start: int, radi: int = RADI, clip_len: int = CLIP_LEN):
    """Objetivos de un clip: allowed (T, 13) máscara de la cabeza BAS, w (T), displ (T), sn (T) con -100 = sin gradiente.

    `radi` = fotogramas (a paso 2) que se etiquetan como positivos a cada lado del evento: 4 en T-DEED (con desplazamiento),
    0 en AdaSpot (un solo fotograma positivo por evento). `clip_len` = T (100; menor con las config `_cNN` de T-DEED).
    """
    CLIP_LEN = clip_len
    allowed = np.tile(v["neg_allowed"], (CLIP_LEN, 1))
    w = np.ones(CLIP_LEN, np.float32)
    displ = np.zeros(CLIP_LEN, np.float32)
    sn = np.full(CLIP_LEN, -100 if v["source"] != "snv2" else 0, np.int64)
    best = np.full(CLIP_LEN, 10 ** 9, np.int64)  # distancia al evento más cercano ya asignado
    for lo, hi in v["ignore"]:
        a, b = (lo - start) / STRIDE, (hi - start) / STRIDE
        a, b = max(int(math.floor(a)), 0), min(int(math.ceil(b)), CLIP_LEN - 1)
        if a <= b:
            w[a:b + 1] = 0
            if v["source"] == "snv2":
                sn[a:b + 1] = -100
    for f, bas, ew, sni in v["events"]:
        j = (f - start) / STRIDE
        if j < -radi or j > CLIP_LEN - 1 + radi:
            continue
        jc = int(round(j))
        for k in range(max(jc - radi, 0), min(jc + radi, CLIP_LEN - 1) + 1):
            d = abs(k - jc)
            if d >= best[k]:
                continue
            best[k] = d
            # Convención de T-DEED (dataset/frame.py: displ = i - label_idx; process_prediction mueve t -> t - displ):
            # fotograma menos evento. Con el signo contrario (hasta el 04-12) la inferencia alejaba la masa del evento
            # en vez de concentrarla (hasta ±8 fotogramas = 0,64 s): F1 a ±0,5 s −4 en Middlesbrough.
            displ[k] = k - jc
            if bas:
                allowed[k] = 0
                allowed[k, bas] = 1
                w[k] = FG_WEIGHT * ew
            if sni > 0 and v["source"] == "snv2":
                sn[k] = sni
    return allowed, w, displ, sn


class ClipSampler(Dataset):
    """Clips de entrenamiento. Opcionales (desactivados por defecto; con ellos el muestreo de clips no cambia, solo se
    añaden sorteos al final): `size` (W, H) de salida, `zoom` = (P, MIN, MAX) aumento de encuadre con probabilidad P y escala
    uniforme en [MIN, MAX] (`zoom_frame`), `clip_len` fotogramas por clip, `cam` = probabilidad de degradar el clip como
    una cámara amateur (`cam_params` + `cam_degrade`; 0 = nunca)."""

    def __init__(self, corpus: Corpus, n_clips: int, mix: dict, p_event: float, seed: int, rank: int = 0, world: int = 1,
                 radi: int = RADI, size: tuple | None = None, zoom: tuple | None = None, clip_len: int = CLIP_LEN,
                 cam: float = 0.0):
        self.c, self.n, self.p_event, self.seed, self.radi = corpus, max(n_clips // world, 1), p_event, seed, radi
        self.size, self.zoom, self.clip_len, self.cam = size, zoom, clip_len, cam
        self.offset = rank * self.n  # cada proceso DDP muestrea clips distintos
        srcs = [s for s in mix if corpus.by_source.get(s) or corpus.video_p[s][1] is not None]
        p = np.array([mix[s] for s in srcs], float)
        self.srcs, self.src_p = srcs, p / p.sum()
        self.epoch = 0

    def __len__(self):
        return self.n

    def _pick(self, rng):
        """(fuente, vídeo, fotograma inicial) de un clip."""
        CLIP_LEN = self.clip_len
        SPAN = CLIP_LEN * STRIDE
        src = self.srcs[rng.choice(len(self.srcs), p=self.src_p)]
        if rng.random() < self.p_event and self.c.by_source.get(src):
            lst = self.c.by_source[src]
            vi, ei = lst[rng.choice(len(lst), p=self.c.event_p[src])]
            v = self.c.videos[vi]
            start = v["events"][ei][0] - STRIDE * int(rng.integers(10, CLIP_LEN - 10))
        else:
            idx_v, p = self.c.video_p[src]
            v = self.c.videos[idx_v[rng.choice(len(idx_v), p=p)]]
            start = int(rng.integers(0, max(v["n"] - SPAN, 1)))
        start = int(min(max(start, 0), max(v["n"] - SPAN, 0)))
        return src, v, start

    def positive_freq(self, n: int = 4000) -> np.ndarray:
        """Fotogramas positivos por clase BAS (N_BAS; el 0 queda a 0) en `n` clips de la época 0 tal como los sortea el
        muestreador, sin leer vídeo; un objetivo con varias clases reparte su fotograma. Igual en todos los procesos DDP."""
        cnt = np.zeros(N_BAS)
        for i in range(n):
            _, v, start = self._pick(np.random.default_rng((self.seed, 0, i)))
            allowed, w, _, _ = clip_targets(v, start, self.radi, self.clip_len)
            a = allowed[(allowed[:, 0] == 0) & (w > 0), 1:]
            cnt[1:] += (a / np.maximum(a.sum(1, keepdims=True), 1)).sum(0)
        return cnt

    def __getitem__(self, idx):
        rng = np.random.default_rng((self.seed, self.epoch, idx + self.offset))
        src, v, start = self._pick(rng)
        z = None
        if self.zoom and rng.random() < self.zoom[0]:
            z = (float(rng.uniform(self.zoom[1], self.zoom[2])), float(rng.random()), float(rng.random()))
        if self.size is None and z is None and self.clip_len == CLIP_LEN:
            frames = read_clip(v["path"], start, v["fps"])  # llamada de siempre (scripts/arquitectura sustituye read_clip)
        else:
            frames = read_clip(v["path"], start, v["fps"], self.size, z, self.clip_len)
        if self.cam and rng.random() < self.cam:
            frames = cam_degrade(frames, cam_params(rng, frames.shape[2], frames.shape[1]))
        allowed, w, displ, sn = clip_targets(v, start, self.radi, self.clip_len)
        return {"frame": torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous(), "allowed": torch.from_numpy(allowed),
                "w": torch.from_numpy(w), "displ": torch.from_numpy(displ), "sn": torch.from_numpy(sn),
                "src": SOURCES.index(src)}


class FixedClips(Dataset):
    """Clips de validación fijos: la mitad centrados en eventos (tope por clase), la otra mitad al azar."""

    def __init__(self, corpus: Corpus, n_clips: int, seed: int = 0, rank: int = 0, world: int = 1, radi: int = RADI,
                 size: tuple | None = None, clip_len: int = CLIP_LEN):
        CLIP_LEN = clip_len
        SPAN = CLIP_LEN * STRIDE
        rng = np.random.default_rng(seed)
        self.c, self.radi, self.size, self.clip_len = corpus, radi, size, clip_len
        evs = [(vi, ei) for vi, v in enumerate(corpus.videos) for ei in range(len(v["events"])) if v["events"][ei][1]]
        rng.shuffle(evs)
        by_cls, cap = defaultdict(list), max(n_clips // 2 // max(N_BAS - 1, 1), 5)
        for vi, ei in evs:
            name = corpus.videos[vi]["events"][ei][1][0]
            if len(by_cls[name]) < cap:
                by_cls[name].append((vi, ei))
        self.items = []
        for lst in by_cls.values():
            for vi, ei in lst:
                v = corpus.videos[vi]
                start = int(min(max(v["events"][ei][0] - STRIDE * (CLIP_LEN // 2), 0), max(v["n"] - SPAN, 0)))
                self.items.append((vi, start, v["events"][ei][1]))
        for _ in range(max(n_clips - len(self.items), 0)):
            vi = int(rng.integers(0, len(corpus.videos)))
            v = corpus.videos[vi]
            self.items.append((vi, int(rng.integers(0, max(v["n"] - SPAN, 1))), []))
        self.items = self.items[rank::world]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        vi, start, targets = self.items[i]
        v = self.c.videos[vi]
        if self.size is None and self.clip_len == CLIP_LEN:
            frames = read_clip(v["path"], start, v["fps"])
        else:
            frames = read_clip(v["path"], start, v["fps"], self.size, None, self.clip_len)
        allowed, w, displ, sn = clip_targets(v, start, self.radi, self.clip_len)
        tgt = np.zeros(N_BAS, np.float32)
        tgt[targets] = 1
        return {"frame": torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous(), "allowed": torch.from_numpy(allowed),
                "w": torch.from_numpy(w), "displ": torch.from_numpy(displ), "sn": torch.from_numpy(sn),
                "src": SOURCES.index(v["source"]), "center_targets": torch.from_numpy(tgt)}


def parse_mix(s: str) -> dict:
    return {k: float(v) for k, v in (kv.split("=") for kv in s.split(","))}
