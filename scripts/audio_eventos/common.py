"""Registro de los partidos amateur con verdad y lectores compartidos del estudio audio ↔ eventos (rama exp/audio-eventos).

Los cuatro partidos tienen la hoja del visor como verdad (`backend/storage/outputs/<partido>/full/review/ground_truth_*.csv`),
el vídeo con audio en `backend/storage/videos/<vídeo>/source.mp4` y las cachés de los spotters junto al vídeo
(`source.tdeed.<modelo>.npz`). Vandalia y La Roca son verdades a ciegas; Mallorca y Espanyol nacen de las detecciones del
pipeline (sesgadas): ver `docs/particion_datasets.md` §6.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.benchmark.eval_gt_prf import ES, load_cache, load_gt  # noqa: F401  (reexportado)

OUT = Path("output/audio_eventos")

MATCHES: dict[str, dict] = {
    "vandalia": dict(name="Vandalia–Colomera (ajuste, 2.ª parte a ciegas)", video="backend/storage/videos/44ce7cc16ec49134/source.mp4",
                     gt="backend/storage/outputs/3905c2d4ba0500a8/full/review/ground_truth_00m00-91m23.csv",
                     span=(2762.0, 5484.0), fps=29.97002997, blind=True),
    "la_roca": dict(name="La Roca–Montmeló (evaluación, 1.ª parte a ciegas)", video="backend/storage/videos/95cc859503cca46f/source.mp4",
                    gt="backend/storage/outputs/1282a31e4856133b/full/review/ground_truth_00m00-107m26.csv",
                    span=(194.0, 3193.0), fps=30.0, blind=True),
    "mallorca": dict(name="Mallorca–Barcelona juvenil (2.ª parte, sesgada)", video="backend/storage/videos/8e759934bde2156e/source.mp4",
                     gt="backend/storage/outputs/433f62c92b727870/full/review/ground_truth_00m00-99m35.csv",
                     span=(2865.0, 5975.0), fps=25.0, blind=False),
    "espanyol": dict(name="Espanyol–Damm juvenil (1.ª parte, sesgada)", video="backend/storage/videos/f0926c19277b28db/source.mp4",
                     gt="backend/storage/outputs/f2c9315d3394c6ee/full/review/ground_truth_00m00-136m15.csv",
                     span=(1118.0, 4052.0), fps=30.0, blind=False),
}

# Clases de la verdad agrupadas como en el informe de audio: ocasión (gol, tiro) / parada (falta, córner, libre) / resto.
GROUPS = {"GOAL": "gol", "SHOT": "tiro", "Foul": "falta", "Corner": "córner+libre", "FREE KICK": "córner+libre",
          "Kick-off": "saque de centro", "THROW IN": "banda", "PASS": "pase/conducción", "DRIVE": "pase/conducción",
          "HIGH PASS": "pase alto/cabezazo/centro", "HEADER": "pase alto/cabezazo/centro", "CROSS": "pase alto/cabezazo/centro"}


def gt_rows(key: str) -> list[dict]:
    """Filas de la verdad dentro del tramo: ``{"t", "cls", "raw"}``; un gol sin tiro a ≤ 1,5 s añade un tiro (como eval_gt_prf)."""
    m = MATCHES[key]
    rows, _ = load_gt(Path(m["gt"]), m["span"])
    return rows


def gt_events(key: str) -> list[dict]:
    """Como ``gt_rows`` pero sin el tiro duplicado del gol: cada gol cuenta una vez como GOAL y no como SHOT."""
    rows = gt_rows(key)
    goals = np.array([r["t"] for r in rows if r["cls"] == "GOAL"])
    out = []
    for r in rows:
        if r["cls"] == "SHOT" and len(goals) and np.abs(goals - r["t"]).min() <= 1.5:
            continue
        out.append(r)
    return out


def cache(key: str, model: str) -> SimpleNamespace | None:
    m = MATCHES[key]
    p = Path(m["video"]).with_name(f"source.tdeed.{model}.npz")
    return load_cache(p, fps_override=m["fps"]) if p.exists() else None


def audio(key: str) -> SimpleNamespace:
    """Rasgos de audio de ``features.py`` (``output/audio_eventos/<partido>/audio.npz``)."""
    z = np.load(OUT / key / "audio.npz", allow_pickle=True)
    d = {k: z[k] for k in z.files}
    d["ast_labels"] = [str(x) for x in d["ast_labels"]]
    return SimpleNamespace(**d)


def win_max(t_axis: np.ndarray, curve: np.ndarray, lo: float, hi: float) -> float:
    """Máximo de la curva en [lo, hi]; si la ventana cae fuera del eje, la muestra más cercana."""
    i0, i1 = np.searchsorted(t_axis, lo), np.searchsorted(t_axis, hi, side="right")
    if i1 <= i0:
        return float(curve[min(i0, len(curve) - 1)])
    return float(curve[i0:i1].max())


def win_argmax(t_axis: np.ndarray, curve: np.ndarray, lo: float, hi: float) -> tuple[float, float]:
    i0, i1 = np.searchsorted(t_axis, lo), np.searchsorted(t_axis, hi, side="right")
    if i1 <= i0:
        j = min(i0, len(curve) - 1)
        return float(t_axis[j]), float(curve[j])
    j = i0 + int(np.argmax(curve[i0:i1]))
    return float(t_axis[j]), float(curve[j])


def cache_window(c: SimpleNamespace, lo: float, hi: float, sn: bool = False) -> np.ndarray:
    """Máximo por clase de la caché en [lo, hi] s (vector de len(classes))."""
    probs = c.probs_sn if sn else c.probs
    r = c.fps / c.stride
    i0, i1 = max(0, int(np.floor(lo * r))), min(len(probs), int(np.ceil(hi * r)) + 1)
    return probs[i0:i1].max(0) if i1 > i0 else np.zeros(probs.shape[1], np.float32)


def mmss(t: float) -> str:
    t = int(round(t))
    return f"{t // 60}:{t % 60:02d}"
