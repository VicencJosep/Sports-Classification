"""Fase 2, v0: ficha de evidencias por candidato (sin GPU, sobre las cachés de los detectores).

Un candidato es un pico de «hay acción» del detector de referencia (máximo de las clases BAS de producción, con el
post-proceso del mAP). Para cada uno se reúne lo que pasa ANTES, EN y DESPUÉS del instante, que es lo que necesita el
decisor para corregir la etiqueta (§7.23 §3: los tiros se detectan como acción pero se etiquetan como conducción, pase o
fuera):
- en el instante (±0,5 s): probabilidades de las 12 clases BAS de cada modelo y su «hay acción»;
- cabeza de 17 eventos de SoccerNet-v2 (solo T-DEED): antes (−8, −1 s), en (±1 s) y después (1-8 s y 8-40 s): córner,
  gol, saque de centro, banda, fuera, falta, libre... es la «reanudación» que delata un tiro;
- clases BAS después del instante: fuera / banda / centro / libre / pase alto en (0,5-4 s] y (4-40 s];
- ritmo: picos de acción ≥ 0,2 antes y después (un parón tras el golpeo), distancia al pico anterior y al siguiente;
- audio: nivel relativo a la mediana del partido antes, en y después (picos de público o comentarista);
- posición en el partido.
El estado del juego con posiciones (jugadores cerca de la portería, posesión) entra en la v1.

Etiqueta del candidato: el evento de la verdad a ±0,5 s (emparejamiento 1 a 1 por confianza), o fondo.

Uso (contenedor): python -m scripts.fase2.ficha --source footpass --split valid [--models SoccerNetBall_challenge2 AdaSpot_big]
Salida: output/fase2/fichas/<fuente>_<split>.npz (X, y, nombres de rasgos, partido, tiempo) y los GT no cubiertos.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from scripts.benchmark.eval_gt_prf import BAS, any_action_probs, load_cache, peaks

LABELS = Path("datasets/spotter_tv/labels")
OUT = Path("output/fase2/fichas")
SN_KEEP = ["Corner", "Goal", "Kick-off", "Throw-in", "Ball out of play", "Foul", "Direct free-kick", "Indirect free-kick",
           "Shots on target", "Shots off target", "Clearance", "Substitution", "Offside", "Penalty", "Yellow card"]
AFTER_BAS = ["OUT", "THROW IN", "CROSS", "FREE KICK", "HIGH PASS", "PASS", "SHOT", "GOAL"]
REF_MODEL = "SoccerNetBall_challenge2"


def rms_db(video: Path) -> np.ndarray:
    """Nivel RMS por segundo (dB), cacheado junto al vídeo como <vídeo>.rms.npy (mismo cálculo que audio_goal_candidates)."""
    cache = video.with_name(video.stem + ".rms.npy")
    if cache.exists():
        arr = np.load(cache)
        if len(arr):  # una caché vacía es el fallo antiguo (ver abajo): se recalcula
            return arr
    # ``file=-`` es obligatorio: con ``-loglevel error`` ametadata=print no escribe nada al log y la función devolvía un
    # array vacío que además quedaba cacheado (corregido el 2026-12-06).
    af = ("aresample=8000,asetnsamples=8000,astats=metadata=1:reset=1,"
          "ametadata=print:key=lavfi.astats.Overall.RMS_level:file=-")
    r = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(video), "-vn", "-af", af, "-f", "null", "-"],
                       capture_output=True, text=True)
    vals = [(-90.0 if m == "-inf" else float(m)) for m in re.findall(r"RMS_level=(-?[\d.]+|-inf)", r.stdout)]
    arr = np.array(vals, np.float32) if vals else np.zeros(0, np.float32)
    if len(arr):
        try:
            np.save(cache, arr)
        except OSError:
            pass
    return arr


def window_max(t_rows: np.ndarray, curve: np.ndarray, lo: float, hi: float) -> float:
    i0, i1 = np.searchsorted(t_rows, lo), np.searchsorted(t_rows, hi, side="right")
    return float(curve[i0:i1].max()) if i1 > i0 else 0.0


def match_features(caches: dict, audio: np.ndarray, cand_t: np.ndarray, duration: float) -> tuple[np.ndarray, list[str]]:
    names, cols = [], []
    ref = caches[REF_MODEL]
    t_ref = np.arange(ref.probs.shape[0]) * ref.stride / ref.fps
    ev_ref = any_action_probs(ref)[:, 1]
    pk = peaks(any_action_probs(ref), ["background", "ANY"], ref.stride, ref.fps, (0.0, 1e9))["ANY"]
    pk_t = np.array(sorted(p[0] for p in pk if p[1] >= 0.2))
    med = float(np.median(audio)) if len(audio) else 0.0

    def add(name, values):
        names.append(name)
        cols.append(np.asarray(values, np.float32))

    for m, c in caches.items():
        tm = np.arange(c.probs.shape[0]) * c.stride / c.fps
        ev = any_action_probs(c)[:, 1]
        add(f"{m}:hay_accion", [window_max(tm, ev, t - 0.5, t + 0.5) for t in cand_t])
        for k in BAS:
            if k in c.classes:
                col = c.probs[:, c.classes.index(k)].astype(np.float32)
                add(f"{m}:{k}", [window_max(tm, col, t - 0.5, t + 0.5) for t in cand_t])
    # después del instante, clases BAS del modelo de referencia
    for k in AFTER_BAS:
        col = ref.probs[:, ref.classes.index(k)].astype(np.float32)
        add(f"despues_0-4s:{k}", [window_max(t_ref, col, t + 0.5, t + 4) for t in cand_t])
        add(f"despues_4-40s:{k}", [window_max(t_ref, col, t + 4, t + 40) for t in cand_t])
    # cabeza de eventos de SoccerNet-v2
    if ref.probs_sn is not None:
        for k in SN_KEEP:
            if k not in ref.classes_sn:
                continue
            col = ref.probs_sn[:, ref.classes_sn.index(k)].astype(np.float32)
            for tag, lo, hi in (("antes", -8, -1), ("en", -1, 1), ("despues_1-8s", 1, 8), ("despues_8-40s", 8, 40)):
                add(f"sn_{tag}:{k}", [window_max(t_ref, col, t + lo, t + hi) for t in cand_t])
    # ritmo
    for tag, lo, hi in (("antes_10s", -10, -0.5), ("despues_10s", 0.5, 10), ("despues_10-30s", 10, 30)):
        add(f"ritmo:{tag}", [((pk_t > t + lo) & (pk_t < t + hi)).sum() for t in cand_t])
    prev = [t - pk_t[pk_t < t - 0.5].max() if (pk_t < t - 0.5).any() else 60.0 for t in cand_t]
    nxt = [pk_t[pk_t > t + 0.5].min() - t if (pk_t > t + 0.5).any() else 60.0 for t in cand_t]
    add("ritmo:s_desde_anterior", np.minimum(prev, 60))
    add("ritmo:s_hasta_siguiente", np.minimum(nxt, 60))
    # audio (dB relativos a la mediana del partido; segundos enteros)
    for tag, lo, hi in (("antes", -10, -2), ("en", -2, 2), ("despues", 2, 10)):
        vals = []
        for t in cand_t:
            a, b = max(int(t + lo), 0), min(int(t + hi) + 1, len(audio))
            vals.append(float(audio[a:b].max()) - med if b > a else 0.0)
        add(f"audio:{tag}", vals)
    add("partido:fraccion", cand_t / max(duration, 1.0))
    return np.stack(cols, 1), names


def label_candidates(cand_t: np.ndarray, cand_s: np.ndarray, events: list[dict], tol: float = 0.5):
    """Etiqueta por candidato (índice de evento o −1) con emparejamiento 1 a 1 por confianza, y GT sin cubrir."""
    ev_t = np.array([e["t_video"] for e in events]) if events else np.zeros(0)
    used = np.zeros(len(ev_t), bool)
    lab = -np.ones(len(cand_t), int)
    for i in np.argsort(-cand_s):
        if not len(ev_t):
            break
        d = np.abs(ev_t - cand_t[i])
        d[used] = np.inf
        j = int(np.argmin(d))
        if d[j] <= tol:
            used[j] = True
            lab[i] = j
    return lab, [events[j] for j in np.nonzero(~used)[0]]


def build(source: str, split: str, models: list[str], min_score: float, tag: str = "", require: tuple = ()) -> None:
    X_all, y_all, meta, missed = [], [], [], []
    names = None
    files = sorted((LABELS / source).glob("*.json"), key=lambda p: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", p.name)])
    for p in files:
        lab = json.loads(p.read_text())
        if lab["split"] != split or not lab.get("single_video"):
            continue
        video = Path(lab["video"]["1"])
        paths = {m: video.with_name(f"{video.stem}.tdeed.{m}.npz") for m in models}
        if not all(q.exists() for q in paths.values()) or not all(
                video.with_name(f"{video.stem}.tdeed.{m}.npz").exists() for m in require):
            continue
        fps = lab.get("fps")
        caches = {m: load_cache(q, fps if m.startswith("AdaSpot") else None) for m, q in paths.items()}
        ref = caches[REF_MODEL]
        pk = peaks(any_action_probs(ref), ["background", "ANY"], ref.stride, ref.fps, (0.0, 1e9))["ANY"]
        pk = [p for p in pk if p[1] >= min_score]
        cand_t = np.array([p[0] for p in pk])
        cand_s = np.array([p[1] for p in pk])
        duration = ref.probs.shape[0] * ref.stride / ref.fps
        X, names = match_features(caches, rms_db(video), cand_t, duration)
        events = []
        for e in lab["events"]:
            t_video = e["t"]          # FOOTPASS: segundos del vídeo entero
            if e["targets"]:
                events.append({**e, "t_video": t_video})
        idx, miss = label_candidates(cand_t, cand_s, events)
        y = np.array([events[j]["source_label"] if j >= 0 else "background" for j in idx])
        X_all.append(X)
        y_all.append(y)
        meta += [(lab["match"], float(t), float(s)) for t, s in zip(cand_t, cand_s)]
        missed += [(lab["match"], e["t_video"], e["source_label"]) for e in miss]
        print(f"{lab['match']}: {len(cand_t)} candidatos, {int((idx >= 0).sum())} de {len(events)} eventos cubiertos")
    if not X_all:
        print("sin partidos con todas las cachés")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{source}_{split}{'_' + tag if tag else ''}.npz"
    np.savez_compressed(out, X=np.concatenate(X_all), y=np.concatenate(y_all), names=np.array(names),
                        match=np.array([m[0] for m in meta]), t=np.array([m[1] for m in meta]),
                        score=np.array([m[2] for m in meta]),
                        missed=np.array(missed, dtype=object), models=np.array(models))
    print(f"{out}: {sum(len(x) for x in X_all)} candidatos, {len(names)} rasgos, {len(missed)} eventos sin candidato")


def main() -> None:
    global REF_MODEL
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="footpass")
    ap.add_argument("--split", default="valid")
    ap.add_argument("--models", nargs="+", default=[REF_MODEL, "AdaSpot_big"])
    ap.add_argument("--min-score", type=float, default=0.05, help="umbral de «hay acción» para ser candidato")
    ap.add_argument("--ref-model", default=REF_MODEL, help="modelo que genera los candidatos (debe estar en --models)")
    ap.add_argument("--tag", default="", help="sufijo del fichero de salida: <fuente>_<split>_<tag>.npz")
    ap.add_argument("--require", nargs="*", default=[], help="solo partidos con cachés de estos modelos")
    args = ap.parse_args()
    REF_MODEL = args.ref_model
    build(args.source, args.split, args.models, args.min_score, args.tag, tuple(args.require))


if __name__ == "__main__":
    main()
