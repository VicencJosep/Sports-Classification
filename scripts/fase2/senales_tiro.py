"""Tabla de candidatos a tiro con señales del pipeline y etiqueta de la verdad, para un decisor aprendido (sin GPU).

El usuario no va a anotar paradas ni fueras y no quiere reglas con umbral fijo elegido a mano. Lo que sí hay es la
verdad de tiros de cuatro partidos amateur y un pipeline que produce muchas señales (cuatro spotters, cabeza SoccerNet-v2,
tracking con posesión, paradas junto a la portería, audio). Este script junta todo eso en una tabla por candidato para que
un clasificador aprenda a decir «tiro» sin fijar umbrales a mano. Los umbrales que aparecen aquí (0,1 para proponer
candidatos, 0,2 para contar picos de «ritmo») no deciden nada: solo acotan qué instantes se evalúan y qué se cuenta.

Candidatos: unión, deduplicada a ±0,5 s (se conserva el instante del pico más fuerte), de (1) picos ≥ 0,1 de cualquier
clase de acción de SNB_tv3 y de producción (``peaks`` + ``soft_nms`` del evaluador), (2) picos ≥ 0,1 de SHOT de
SNB_pano1 y (3) los instantes de parada de ``scripts/fase2/paradas.py`` (inicio de la parada y también t − 1 s, porque
la parada arranca en el propio tiro cuando la cámara pierde el balón). Las paradas entran con puntuación 0 para que,
si coinciden con un pico, se quede el instante del pico.

Etiqueta: 1 si hay un tiro o gol de la verdad a ±1 s (``etiqueta_1s``), también a ±0,5 s (``etiqueta_05s``), la distancia
con signo al tiro más cercano y la clase de la verdad más cercana a ±1 s (para analizar los falsos). El gol de la verdad
suele estar anotado ~2 s después del remate: cuenta como tiro en su propio instante, así que un candidato en el remate
real de un gol anotado sin tiro queda a 2 s y no se etiqueta positivo (salvedad conocida).

Señales (sin usar nada de la verdad): máximo en ±0,5 s de cada clase de los cuatro spotters, rango de SHOT entre las
clases y máximo de SHOT en ±2 s; cabeza SN de producción (fuera, banda, córner, gol, saque de centro, falta) en (0,4 s]
y (4,40 s]; tracking en la imagen sin homografía (distancia balón–portero, balón presente antes y después, poseedor
pasa a portero, hueco sin poseedor, jugadores y tamaño de cajas y su cambio, velocidad del balón, cambio de poseedor);
paradas de paradas.py en −3…+8 s; audio RMS relativo a la mediana del partido; ritmo de picos del spotter.

Uso (contenedor)::

    python scripts/fase2/senales_tiro.py                      # los cuatro partidos
    python scripts/fase2/senales_tiro.py --match vandalia --check   # uno, con la comprobación de tiempos

Salida en ``output/eventos_amateur/decisor_tiros/``: ``senales_<partido>.csv``, ``tracking_<partido>.npz`` (resumen por
frame del JSONL de posesión, para no releerlo) y ``senales_resumen.md``.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.benchmark.eval_gt_prf import BAS, load_cache, load_gt, peaks

logger = logging.getLogger("senales_tiro")

OUT = Path("output/eventos_amateur/decisor_tiros")
VIDEOS = Path("backend/storage/videos")
MATCHES = {
    "vandalia": dict(id="44ce7cc16ec49134", papel="ajuste",
                     gt="backend/storage/outputs/3905c2d4ba0500a8/full/review/ground_truth_00m00-91m23.csv",
                     span=(2762.0, 5484.0), fps=29.97002997, paradas="output/eventos_amateur/paradas/vandalia/candidatos.csv"),
    "la_roca": dict(id="95cc859503cca46f", papel="evaluación (verdad a ciegas)",
                    gt="backend/storage/outputs/1282a31e4856133b/full/review/ground_truth_00m00-107m26.csv",
                    span=(194.0, 3193.0), fps=30.0, paradas="output/eventos_amateur/paradas/la_roca/candidatos.csv"),
    "mallorca": dict(id="8e759934bde2156e", papel="verdad sesgada (anotada sobre el pipeline)",
                     gt="backend/storage/outputs/433f62c92b727870/full/review/ground_truth_00m00-99m35.csv",
                     span=(2865.0, 5975.0), fps=None, paradas=str(OUT / "paradas_mallorca/candidatos.csv")),
    "espanyol": dict(id="f0926c19277b28db", papel="verdad sesgada (anotada sobre el pipeline)",
                     gt="backend/storage/outputs/f2c9315d3394c6ee/full/review/ground_truth_00m00-136m15.csv",
                     span=(1118.0, 4052.0), fps=30.0, paradas=str(OUT / "paradas_espanyol/candidatos.csv")),
}
MODELS = {"SNB_tv3": "tv3", "SoccerNetBall_challenge2": "prod", "SNB_pano1": "pano1", "AdaSpot_small_adabn": "adas"}
PROPOSE = {"SNB_tv3": None, "SoccerNetBall_challenge2": None, "SNB_pano1": ("SHOT",)}   # None = todas las clases
SN_CLASSES = ("Ball out of play", "Throw-in", "Corner", "Goal", "Kick-off", "Foul")
CAND_THR, RHYTHM_THR, DEDUP_S = 0.1, 0.2, 0.5
TOL, TOL_FINE = 1.0, 0.5
MARGIN_S = 12.0
ROLE = {None: 0, "player": 1, "goalkeeper": 2}   # otros roles -> 3
GK = 2
FRAME_RE = re.compile(r'\{"frame_idx": (\d+)')
SENTINEL_D, SENTINEL_T = 1.0, 99.0
KEY_SIGNALS = ("tv3_SHOT", "prod_SHOT", "pano1_SHOT", "adas_SHOT", "d_balon_portero_05", "parada_m3_p8", "balon_frac_2_4",
               "pasa_a_portero_0_3", "audio_rel_0_3", "ritmo_dif", "sn_Ball_out_of_play_0_4")


# ----------------------------------------------------------------------------- tracking por frame
def stream_frames(path: Path, span: tuple[float, float], fps: float, width: int, height: int) -> dict:
    """Una pasada por el JSONL de posesión; por frame del tramo (con margen): balón (x, y), nº de porteros en plano,
    distancia mínima portero–referencia (balón o, si falta, anchor del poseedor) sobre la anchura, id y rol del
    poseedor, jugadores en plano y altura media de sus cajas sobre la altura de la imagen."""
    lo, hi = max(0, int((span[0] - MARGIN_S) * fps)), int((span[1] + MARGIN_S) * fps)
    n = hi - lo + 1
    bx = np.full(n, np.nan, np.float32)
    by = np.full(n, np.nan, np.float32)
    d = np.full(n, np.nan, np.float32)
    n_gk = np.zeros(n, np.int8)
    poss_id = np.full(n, -1, np.int32)
    role = np.zeros(n, np.int8)
    n_players = np.zeros(n, np.int16)
    box_h = np.full(n, np.nan, np.float32)
    seen = np.zeros(n, bool)
    ts_json = np.full(n, np.nan, np.float32)
    with open(path) as fh:
        for line in fh:
            m = FRAME_RE.match(line)
            if not m:
                continue
            f = int(m.group(1))
            if f < lo:
                continue
            if f > hi:
                break
            rec = json.loads(line)
            i = f - lo
            seen[i] = True
            ts_json[i] = rec.get("timestamp_s", np.nan)
            b = rec.get("ball")
            ref = b["center_xy"] if b else None
            if ref:
                bx[i], by[i] = ref
            pid = rec.get("possessor_tracker_id")
            gks, poss, heights = [], None, []
            for t in rec.get("tracks", []):
                ro = t.get("role")
                if ro in ("player", "goalkeeper"):
                    heights.append(t["xyxy"][3] - t["xyxy"][1])
                if ro == "goalkeeper":
                    gks.append(t["anchor_xy"])
                if pid is not None and t["tracker_id"] == pid:
                    poss, role[i], poss_id[i] = t["anchor_xy"], ROLE.get(ro, 3), int(pid)
            ref = ref or poss
            if ref and gks:
                d[i] = min(math.hypot(ref[0] - g[0], ref[1] - g[1]) for g in gks) / width
            n_gk[i], n_players[i] = len(gks), len(heights)
            if heights:
                box_h[i] = float(np.mean(heights)) / height
    return dict(lo=lo, fps=fps, bx=bx, by=by, d=d, n_gk=n_gk, poss_id=poss_id, role=role, n_players=n_players,
                box_h=box_h, seen=seen, ts_json=ts_json)


def load_frames(m: dict, cache: Path) -> dict:
    if cache.exists():
        z = np.load(cache)
        return {k: (float(z[k]) if k == "fps" else int(z[k]) if k == "lo" else z[k]) for k in z.files}
    logger.info("leyendo %s", m["possession"])
    fr = stream_frames(Path(m["possession"]), m["span"], m["fps"], m["width"], m["height"])
    np.savez(cache, **fr)
    return fr


class Frames:
    """Ventanas en segundos sobre los arrays por frame."""

    def __init__(self, fr: dict):
        self.fr, self.lo, self.fps = fr, fr["lo"], fr["fps"]
        self.n = len(fr["d"])

    def idx(self, t: float, a: float, b: float) -> slice:
        """Frames con t + a < tiempo <= t + b (a excluido, b incluido); con a < 0 y b >= 0 es la ventana cerrada."""
        f0 = int(math.floor((t + a) * self.fps)) + 1 - self.lo
        f1 = int(math.floor((t + b) * self.fps)) + 1 - self.lo
        return slice(max(0, min(f0, self.n)), max(0, min(f1, self.n)))

    def win(self, key: str, t: float, a: float, b: float) -> np.ndarray:
        return self.fr[key][self.idx(t, a, b)]


def nanmean0(x: np.ndarray) -> float:
    return float(np.nanmean(x)) if len(x) and np.isfinite(x).any() else 0.0


def ball_speed(fw: Frames, t: float, a: float, b: float) -> float:
    """Mediana del desplazamiento del balón (px/frame) entre frames consecutivos con balón; −1 si no se puede."""
    bx, by = fw.win("bx", t, a, b), fw.win("by", t, a, b)
    ok = np.isfinite(bx[1:]) & np.isfinite(bx[:-1])
    if ok.sum() < 2:
        return -1.0
    return float(np.median(np.hypot(np.diff(bx), np.diff(by))[ok]))


def gap_from(fw: Frames, t: float, a: float, b: float, cap_s: float = 20.0) -> float:
    """Longitud (s) del hueco sin poseedor más largo que empieza en (t + a, t + b]; 0 si ninguno."""
    s = fw.idx(t, a, b)
    role = fw.fr["role"]
    best = 0
    for i in range(s.start, s.stop):
        if role[i] == 0 and (i == 0 or role[i - 1] != 0):
            j = i
            lim = min(fw.n, i + int(cap_s * fw.fps))
            while j < lim and role[j] == 0:
                j += 1
            best = max(best, j - i)
    return best / fw.fps


def tracking_features(fw: Frames, t: float) -> dict:
    d05 = fw.win("d", t, -0.5, 0.5)
    gk05 = fw.win("n_gk", t, -0.5, 0.5)
    ball = np.isfinite(fw.fr["bx"])
    f = {}
    f["portero_en_plano"] = int(len(gk05) > 0 and (gk05 > 0).any())
    f["d_balon_portero_05"] = float(np.nanmin(d05)) if len(d05) and np.isfinite(d05).any() else SENTINEL_D
    f["balon_frac_05"] = float(ball[fw.idx(t, -0.5, 0.5)].mean()) if len(ball[fw.idx(t, -0.5, 0.5)]) else 0.0
    f["balon_frac_05_2"] = float(ball[fw.idx(t, 0.5, 2.0)].mean()) if len(ball[fw.idx(t, 0.5, 2.0)]) else 0.0
    f["balon_frac_2_4"] = float(ball[fw.idx(t, 2.0, 4.0)].mean()) if len(ball[fw.idx(t, 2.0, 4.0)]) else 0.0
    role_pre = fw.win("role", t, -0.5, 0.0)
    role_post3 = fw.win("role", t, 0.0, 3.0)
    gk_pre = len(role_pre) > 0 and (role_pre == GK).any()
    f["portero_poseedor_frac_0_3"] = float((role_post3 == GK).mean()) if len(role_post3) else 0.0
    f["pasa_a_portero_0_3"] = int((not gk_pre) and len(role_post3) > 0 and (role_post3 == GK).any())
    f["hueco_sin_poseedor_s"] = gap_from(fw, t, 0.0, 4.0)
    np05, np25 = fw.win("n_players", t, -0.5, 0.5), fw.win("n_players", t, 2.0, 5.0)
    bh05, bh25 = fw.win("box_h", t, -0.5, 0.5), fw.win("box_h", t, 2.0, 5.0)
    f["n_jugadores_05"] = float(np05.mean()) if len(np05) else 0.0
    f["n_jugadores_cambio_2_5"] = (float(np25.mean()) if len(np25) else 0.0) - f["n_jugadores_05"]
    f["altura_cajas_05"] = nanmean0(bh05)
    f["altura_cajas_cambio_2_5"] = nanmean0(bh25) - f["altura_cajas_05"]
    f["vel_balon_antes"] = ball_speed(fw, t, -0.5, 0.0)
    f["vel_balon_despues"] = ball_speed(fw, t, 0.0, 0.5)
    pid_pre = fw.win("poss_id", t, -0.5, 0.0)
    pid_post = fw.win("poss_id", t, 0.0, 2.0)
    role_post = fw.win("role", t, 0.0, 2.0)
    last_pre = int(pid_pre[pid_pre >= 0][-1]) if (pid_pre >= 0).any() else -1
    new = np.flatnonzero((pid_post >= 0) & (pid_post != last_pre))
    f["cambio_poseedor_0_2"] = int(len(new) > 0)
    f["rol_nuevo_poseedor"] = int(role_post[new[0]]) if len(new) else 0
    f["frames_sin_tracking_05"] = int((~fw.win("seen", t, -0.5, 0.5)).sum())
    return f


# ----------------------------------------------------------------------------- spotters
def rows_between(c, t: float, a: float, b: float) -> slice:
    """Filas de la caché con t + a < tiempo <= t + b."""
    r0 = int(math.floor((t + a) * c.fps / c.stride)) + 1
    r1 = int(math.floor((t + b) * c.fps / c.stride)) + 1
    return slice(max(0, min(r0, len(c.probs))), max(0, min(r1, len(c.probs))))


def spotter_features(caches: dict, t: float) -> dict:
    f = {}
    for model, short in MODELS.items():
        c = caches.get(model)
        if c is None:
            continue
        s05, s2 = rows_between(c, t, -0.5, 0.5), rows_between(c, t, -2.0, 2.0)
        m05 = c.probs[s05].max(0) if s05.stop > s05.start else np.zeros(len(c.classes))
        ishot = c.classes.index("SHOT")
        nb = [i for i, k in enumerate(c.classes) if k != "background"]
        for i in nb:
            f[f"{short}_{c.classes[i].replace(' ', '_')}"] = float(m05[i])
        f[f"{short}_SHOT_rango"] = int(sum(m05[i] > m05[ishot] for i in nb)) + 1
        f[f"{short}_SHOT_max2s"] = float(c.probs[s2, ishot].max()) if s2.stop > s2.start else 0.0
    prod = caches.get("SoccerNetBall_challenge2")
    if prod is not None and prod.probs_sn is not None:
        for name in SN_CLASSES:
            j = prod.classes_sn.index(name)
            key = name.replace(" ", "_").replace("-", "_")
            for a, b, tag in ((0.0, 4.0, "0_4"), (4.0, 40.0, "4_40")):
                s = rows_between(prod, t, a, b)
                sn = prod.probs_sn[s, j]
                f[f"sn_{key}_{tag}"] = float(sn.max()) if len(sn) else 0.0
    return f


def rhythm_features(pk_t: np.ndarray, t: float) -> dict:
    before = pk_t[(pk_t >= t - 10.0) & (pk_t < t - 0.5)]
    after = pk_t[(pk_t > t + 0.5) & (pk_t <= t + 10.0)]
    prev = pk_t[pk_t < t - 0.05]
    nxt = pk_t[pk_t > t + 0.05]
    return {"ritmo_antes_10": int(len(before)), "ritmo_despues_10": int(len(after)),
            "ritmo_dif": int(len(after) - len(before)),
            "t_desde_pico_anterior": min(float(t - prev[-1]), SENTINEL_T) if len(prev) else SENTINEL_T,
            "t_hasta_pico_siguiente": min(float(nxt[0] - t), SENTINEL_T) if len(nxt) else SENTINEL_T}


# ----------------------------------------------------------------------------- paradas y audio
def load_paradas(path: Path) -> list[dict]:
    if not path.exists():
        logger.warning("sin paradas: %s", path)
        return []
    with open(path) as fh:
        return [dict(t=float(r["tiempo_s"]), score=int(r["puntuación"]), signals=r["señales"]) for r in csv.DictReader(fh)]


def parada_features(paradas: list[dict], t: float) -> dict:
    near = [p for p in paradas if -3.0 <= p["t"] - t <= 8.0]
    f = {"parada_m3_p8": int(bool(near)), "parada_puntuacion": max((p["score"] for p in near), default=0),
         "parada_retardo_s": SENTINEL_T}
    sig = ""
    if near:
        best = min(near, key=lambda p: abs(p["t"] - t))
        f["parada_retardo_s"], sig = float(best["t"] - t), best["signals"]
    for s in "abcd":
        f[f"parada_senal_{s}"] = int(s in sig)
    return f


def audio_features(rms: np.ndarray, med: float, t: float) -> dict:
    def wmax(a: float, b: float) -> float:
        i0, i1 = int(math.floor(t + a)) + 1, int(math.floor(t + b)) + 1
        w = rms[max(0, i0):max(0, min(i1, len(rms)))]
        return float(w.max() - med) if len(w) else 0.0
    return {"audio_rel_0_3": wmax(0.0, 3.0), "audio_rel_3_8": wmax(3.0, 8.0), "audio_rel_m3_0": wmax(-3.0, 0.0)}


# ----------------------------------------------------------------------------- candidatos y etiqueta
def propose(caches: dict, paradas: list[dict], span: tuple[float, float]) -> tuple[list[dict], dict]:
    """Candidatos deduplicados a ±DEDUP_S: se conserva el instante del pico más fuerte; el origen junta las fuentes."""
    raw = []
    rhythm = None
    for model, classes in PROPOSE.items():
        c = caches.get(model)
        if c is None:
            continue
        pk = peaks(c.probs, c.classes, c.stride, c.fps, span)
        if model == "SNB_tv3":
            rhythm = np.array(sorted(t for k in BAS for t, s in pk.get(k, []) if s >= RHYTHM_THR))
        for k, lst in pk.items():
            if k == "background" or (classes is not None and k not in classes):
                continue
            raw += [dict(t=t, score=s, src=f"{MODELS[model]}:{k}") for t, s in lst if s >= CAND_THR]
    for p in paradas:
        if span[0] <= p["t"] <= span[1]:
            raw.append(dict(t=p["t"], score=0.0, src="parada"))
            raw.append(dict(t=p["t"] - 1.0, score=0.0, src="parada-1s"))
    raw.sort(key=lambda r: (-r["score"], r["t"]))
    kept: list[dict] = []
    kept_t = np.zeros(0)
    for r in raw:
        if len(kept_t):
            d = np.abs(kept_t - r["t"])
            i = int(d.argmin())
            if d[i] <= DEDUP_S:
                kept[i]["srcs"].add(r["src"].split(":")[0])
                continue
        kept.append(dict(t=r["t"], score=r["score"], src=r["src"], srcs={r["src"].split(":")[0]}))
        kept_t = np.append(kept_t, r["t"])
    kept.sort(key=lambda r: r["t"])
    return kept, {"rhythm": rhythm if rhythm is not None else np.zeros(0), "n_raw": len(raw)}


def label(cands: list[dict], gt: list[dict]) -> np.ndarray:
    shots = np.array(sorted({r["t"] for r in gt if r["cls"] in ("SHOT", "GOAL")}))
    gt_t = np.array([r["t"] for r in gt])
    for c in cands:
        if len(shots):
            d = shots - c["t"]
            i = int(np.abs(d).argmin())
            c["dist_tiro_s"], c["etiqueta_1s"], c["etiqueta_05s"] = float(-d[i]), int(abs(d[i]) <= TOL), int(abs(d[i]) <= TOL_FINE)
        else:
            c["dist_tiro_s"], c["etiqueta_1s"], c["etiqueta_05s"] = SENTINEL_T, 0, 0
        near = np.abs(gt_t - c["t"])
        j = int(near.argmin()) if len(near) else -1
        c["verdad_cercana_1s"] = gt[j]["cls"] if j >= 0 and near[j] <= TOL else ""
    return shots


def rms_db(video: Path) -> np.ndarray:
    """Nivel RMS por segundo (dB), cacheado como <vídeo>.rms.npy (mismo cálculo y caché que ``ficha.rms_db``). Se
    reimplementa porque ``ficha.rms_db`` lanza ffmpeg con ``-loglevel error`` sin ``file=-`` y ``ametadata=print``
    escribe a nivel info: devuelve un array vacío y lo cachea. Aquí se pide la salida por ``file=-`` (stdout)."""
    cache = video.with_name(video.stem + ".rms.npy")
    if cache.exists():
        arr = np.load(cache)
        if len(arr):
            return arr
    af = ("aresample=8000,asetnsamples=8000,astats=metadata=1:reset=1,"
          "ametadata=print:key=lavfi.astats.Overall.RMS_level:file=-")
    r = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(video), "-vn", "-af", af, "-f", "null", "-"],
                       capture_output=True, text=True)
    vals = [(-90.0 if m == "-inf" else float(m)) for m in re.findall(r"RMS_level=(-?[\d.]+|-inf)", r.stdout)]
    arr = np.array(vals, np.float32)
    if len(arr):
        try:
            np.save(cache, arr)
        except OSError:
            logger.warning("no se pudo cachear %s", cache)
    else:
        logger.warning("audio vacío para %s", video)
    return arr


# ----------------------------------------------------------------------------- partido
def prepare(key: str) -> dict:
    m = dict(MATCHES[key], key=key)
    vdir = VIDEOS / m["id"]
    vj = json.loads((vdir / "video.json").read_text())
    m.update(video=vdir / "source.mp4", possession=vdir / "source.possession.jsonl",
             width=int(vj["width"]), height=int(vj["height"]), fps=m["fps"] or float(vj["fps"]))
    return m


def build(key: str, check: bool = False) -> dict:
    m = prepare(key)
    span = m["span"]
    gt, _ = load_gt(Path(m["gt"]), span)
    caches = {}
    for model in MODELS:
        p = m["video"].with_name(f"source.tdeed.{model}.npz")
        if p.exists():
            caches[model] = load_cache(p, fps_override=m["fps"])
        else:
            logger.warning("%s: falta %s", key, p.name)
    paradas = load_paradas(Path(m["paradas"]))
    fw = Frames(load_frames(m, OUT / f"tracking_{key}.npz"))
    if check:
        ok = fw.fr["seen"]
        calc = (np.arange(fw.n) + fw.lo) / fw.fps
        err = np.abs(calc[ok] - fw.fr["ts_json"][ok])
        print(f"[{key}] tiempos: frame/fps frente a timestamp_s del JSONL, error máx {err.max():.3f} s "
              f"(fps {fw.fps:.5f}, frames {ok.sum()})")
    rms = rms_db(m["video"])
    sec = rms[int(span[0]):int(span[1]) + 1]
    med = float(np.median(sec)) if len(sec) else 0.0
    cands, extra = propose(caches, paradas, span)
    shots = label(cands, gt)
    rows = []
    for c in cands:
        r = {"partido": key, "tiempo_s": round(c["t"], 3), "mmss": f"{int(c['t'] // 60):02d}:{c['t'] % 60:05.2f}",
             "origen": "+".join(sorted(c["srcs"])), "origen_pico": c["src"], "pico_score": round(c["score"], 4),
             "n_origenes": len(c["srcs"]),
             "etiqueta_1s": c["etiqueta_1s"], "etiqueta_05s": c["etiqueta_05s"], "dist_tiro_s": round(c["dist_tiro_s"], 3),
             "verdad_cercana_1s": c["verdad_cercana_1s"]}
        r.update(spotter_features(caches, c["t"]))
        r.update(tracking_features(fw, c["t"]))
        r.update(parada_features(paradas, c["t"]))
        r.update(audio_features(rms, med, c["t"]))
        r.update(rhythm_features(extra["rhythm"], c["t"]))
        rows.append(r)
    cols = list(rows[0].keys()) if rows else []
    out = OUT / f"senales_{key}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    ct = np.array([c["t"] for c in cands])
    covered = [bool(len(ct)) and np.abs(ct - s).min() <= TOL for s in shots]
    cover_src = Counter()
    for s, cov in zip(shots, covered):
        if cov:
            for c in cands:
                if abs(c["t"] - s) <= TOL:
                    cover_src.update(c["srcs"])
    hours = (span[1] - span[0]) / 3600
    summary = dict(key=key, papel=m["papel"], fps=m["fps"], hours=hours, n=len(cands), n_raw=extra["n_raw"],
                   pos=int(sum(r["etiqueta_1s"] for r in rows)), pos05=int(sum(r["etiqueta_05s"] for r in rows)),
                   shots=len(shots), covered=int(sum(covered)), missed=[float(s) for s, c in zip(shots, covered) if not c],
                   cover_src=dict(cover_src), by_src=dict(Counter(r["origen"] for r in rows)),
                   n_paradas=len(paradas), audio_ok=bool(len(rms)), cols=cols, out=str(out),
                   means={k: [float(np.mean([r[k] for r in rows if r["etiqueta_1s"] == y])) if any(r["etiqueta_1s"] == y for r in rows) else 0.0
                              for y in (1, 0)] for k in KEY_SIGNALS if rows and k in rows[0]})
    if check:
        for s in shots[:4]:
            near = [r for r in rows if abs(r["tiempo_s"] - s) <= 1.5]
            print(f"[{key}] tiro {s:.1f}: candidatos a ±1,5 s -> " + "; ".join(
                f"{r['tiempo_s']:.2f} {r['origen']} tv3_SHOT={r.get('tv3_SHOT', 0):.2f} prod_SHOT={r.get('prod_SHOT', 0):.2f} "
                f"d_gk={r['d_balon_portero_05']:.2f} balon={r['balon_frac_05']:.1f}/{r['balon_frac_05_2']:.1f}/{r['balon_frac_2_4']:.1f} "
                f"parada={r['parada_m3_p8']} audio={r['audio_rel_0_3']:+.1f}" for r in near))
    print(f"{key}: {len(cands)} candidatos ({len(cands) / hours:.0f}/h), {summary['pos']} positivos a ±1 s "
          f"({summary['pos05']} a ±0,5 s), tiros cubiertos {summary['covered']}/{len(shots)}, columnas {len(cols)}")
    return summary


def write_summary(sums: list[dict]) -> Path:
    md = ["# Señales de tiro por candidato (decisor aprendido)", "",
          "Generado por `scripts/fase2/senales_tiro.py`. Candidatos = picos ≥ 0,1 de cualquier acción de SNB_tv3 y "
          "producción, picos ≥ 0,1 de SHOT de SNB_pano1 y paradas de `paradas.py` (inicio y t − 1 s), deduplicados a "
          "±0,5 s. Etiqueta = tiro o gol de la verdad a ±1 s. Cobertura = tiros de la verdad con algún candidato a ±1 s.", "",
          "| Partido | papel | h | candidatos | /h | positivos ±1 s | ±0,5 s | tiros | cobertura | paradas | tiros sin candidato (s) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in sums:
        md.append(f"| {s['key']} | {s['papel']} | {s['hours']:.2f} | {s['n']} | {s['n'] / s['hours']:.0f} | {s['pos']} | "
                  f"{s['pos05']} | {s['shots']} | {s['covered']}/{s['shots']} | {s['n_paradas']} | "
                  f"{', '.join(f'{t:.1f}' for t in s['missed']) or '—'} |")
    md += ["", "## Qué fuente cubre los tiros (un tiro puede estar cubierto por varias)", "",
           "| Partido | " + " | ".join(("tv3", "prod", "pano1", "parada", "parada-1s")) + " |", "|---|---|---|---|---|---|"]
    for s in sums:
        md.append(f"| {s['key']} | " + " | ".join(str(s['cover_src'].get(k, 0)) for k in ("tv3", "prod", "pano1", "parada", "parada-1s")) + " |")
    md += ["", "## Candidatos por combinación de fuentes", ""]
    for s in sums:
        top = sorted(s["by_src"].items(), key=lambda kv: -kv[1])[:8]
        md.append(f"- {s['key']}: " + ", ".join(f"{k} {v}" for k, v in top))
    md += ["", "## Media de algunas señales en positivos (±1 s) frente a negativos", "",
           "Solo descriptivo: la decisión la tiene que aprender el clasificador, no un umbral a mano.", "",
           "| Señal | " + " | ".join(f"{s['key']} pos / neg" for s in sums) + " |", "|---|" + "---|" * len(sums)]
    for k in KEY_SIGNALS:
        md.append(f"| `{k}` | " + " | ".join(f"{s['means'][k][0]:.2f} / {s['means'][k][1]:.2f}" if k in s["means"] else "—" for s in sums) + " |")
    md += ["", "## Columnas", "", f"{len(sums[0]['cols'])} columnas: `" + "`, `".join(sums[0]["cols"]) + "`", "",
           "## Salvedades", "",
           "- La verdad anota el gol cuando entra el balón (~2 s tras el remate): si no hay tiro anotado, el candidato del "
           "remate queda a ~2 s del gol y no cuenta como positivo a ±1 s; los positivos del gol caen en la celebración.",
           "- Mallorca y Espanyol: verdad sesgada (anotada sobre la salida del pipeline); La Roca es evaluación a ciegas y no "
           "se usa para elegir nada.",
           "- Distancias en píxeles sobre la anchura, sin homografía; el rol «portero» del tracking es ruidoso; si no hay "
           "portero en plano la distancia vale 1,0 (centinela) y `portero_en_plano` = 0.",
           "- AdaSpot-s+AdaBN declara 25 fps en la caché: se lee con el fps real del partido (`fps_override`).",
           "- Las paradas de Mallorca y Espanyol se calcularon con `paradas.py --no-thumbs` y los parámetros por defecto "
           "(ajustados en Vandalia y La Roca)."]
    out = OUT / "senales_resumen.md"
    out.write_text("\n".join(md) + "\n")
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--match", choices=list(MATCHES), nargs="*", default=list(MATCHES))
    p.add_argument("--check", action="store_true", help="comprobar tiempos y mostrar los primeros tiros")
    p.add_argument("--no-summary", action="store_true")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sums = [build(k, a.check) for k in a.match]
    if not a.no_summary:
        (OUT / "senales_resumen.json").write_text(json.dumps(sums, indent=1, ensure_ascii=False))
        print(f"-> {write_summary(sums)}")


if __name__ == "__main__":
    main()
