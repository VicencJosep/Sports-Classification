"""Cinemática en el plano del campo: velocidad y distancia por jugador y balón (``tracks_2d.jsonl`` → ``player_stats.json``).

El ``field_xy`` crudo no sirve para derivar: el punto de apoyo del tracker tiembla 3,7 px por fotograma y la perspectiva
lo convierte en metros (velocidad instantánea mediana 5,1 m/s, 21 % > 12 m/s; `docs/uso/homografia.md`). Aquí cada
tracklet se trata como una serie: tramos contiguos (hueco máximo ``max_gap_s``), mediana móvil y media móvil de
``smooth_s`` sobre la posición, velocidad por diferencias centradas a ±``vel_half_s`` y descarte de lo físicamente
imposible (``max_speed_mps``). La distancia es la suma de los desplazamientos suavizados. El balón igual, con ventanas
más cortas, y solo cuando está en el suelo según el proyector (``field_xy_assumes_ground``: es una aproximación).

Salidas: ``player_stats.json`` ({tracker_id: {distance_m, avg_speed_mps, max_speed_mps, seconds_with_position}} y
``ball``) y, si se pide, el mismo ``tracks_2d.jsonl`` reescrito con ``speed_mps`` por track y por balón (None cuando no
se puede calcular). Solo CPU, numpy.

Uso:  python -m core.kinematics TRACKS_2D.jsonl --fps 30 [--stats player_stats.json] [--rewrite]
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

MAX_SPEED_MPS: float = 12.0      # nadie corre más (Bolt: 12,4 de pico); por encima es error de tracking o de H
BALL_MAX_SPEED_MPS: float = 40.0
SMOOTH_S: float = 0.5            # ventana de mediana + media sobre la posición
VEL_HALF_S: float = 0.5          # velocidad = desplazamiento entre t - 0,5 s y t + 0,5 s
MAX_GAP_S: float = 1.0           # un hueco mayor parte el tracklet en dos tramos
MIN_RUN_S: float = 1.5           # tramos más cortos no dan velocidad fiable


def _smooth(xy: np.ndarray, k: int) -> np.ndarray:
    """Mediana móvil (quita saltos) y media móvil (quita el temblor), ambas centradas, con bordes replicados."""
    if k <= 1 or len(xy) < 3:
        return xy.copy()
    k = min(k if k % 2 else k + 1, len(xy) if len(xy) % 2 else len(xy) - 1)
    pad = k // 2
    padded = np.pad(xy, ((pad, pad), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, k, axis=0)   # [n, 2, k]
    med = np.median(windows, axis=2)
    padded = np.pad(med, ((pad, pad), (0, 0)), mode="edge")
    return np.lib.stride_tricks.sliding_window_view(padded, k, axis=0).mean(axis=2)


def _runs(frames: np.ndarray, max_gap: int) -> list[tuple[int, int]]:
    """Índices [i, j) de tramos sin huecos mayores que ``max_gap`` fotogramas."""
    if not len(frames):
        return []
    cuts = np.flatnonzero(np.diff(frames) > max_gap) + 1
    bounds = [0, *cuts.tolist(), len(frames)]
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def series_kinematics(frames: np.ndarray, xy: np.ndarray, fps: float, smooth_s: float = SMOOTH_S,
                      vel_half_s: float = VEL_HALF_S, max_gap_s: float = MAX_GAP_S, min_run_s: float = MIN_RUN_S,
                      max_speed: float = MAX_SPEED_MPS) -> tuple[np.ndarray, float, float]:
    """``(velocidad por muestra en m/s con nan donde no se puede, distancia total en m, segundos con posición)``.
    ``frames`` crecientes (no necesariamente consecutivos), ``xy`` en metros."""
    speed = np.full(len(frames), np.nan); distance = 0.0; seconds = 0.0
    for i, j in _runs(frames, int(round(max_gap_s * fps))):
        f, p = frames[i:j], xy[i:j]
        if len(f) < 3 or (f[-1] - f[0]) / fps < min_run_s:
            continue
        # re-muestreo a todos los fotogramas del tramo (los huecos pequeños se interpolan linealmente)
        grid = np.arange(f[0], f[-1] + 1)
        dense = np.column_stack([np.interp(grid, f, p[:, 0]), np.interp(grid, f, p[:, 1])])
        dense = _smooth(dense, int(round(smooth_s * fps)))
        h = max(1, int(round(vel_half_s * fps)))
        lo, hi = np.clip(np.arange(len(grid)) - h, 0, len(grid) - 1), np.clip(np.arange(len(grid)) + h, 0, len(grid) - 1)
        dt = (hi - lo) / fps
        v = np.linalg.norm(dense[hi] - dense[lo], axis=1) / np.where(dt > 0, dt, np.nan)
        v[v > max_speed] = np.nan
        steps = np.linalg.norm(np.diff(dense, axis=0), axis=1)
        steps[steps * fps > max_speed] = 0.0        # un salto imposible no suma distancia
        distance += float(steps.sum()); seconds += (len(grid) - 1) / fps
        speed[i:j] = v[f - f[0]]
    return speed, distance, seconds


def compute_kinematics(tracks_2d: Path, fps: float, stats_out: Optional[Path] = None, rewrite: bool = False) -> dict:
    """Lee ``tracks_2d.jsonl``, calcula velocidad y distancia por tracklet y balón, escribe ``player_stats.json`` y,
    con ``rewrite``, reescribe el jsonl con ``speed_mps`` (atómico). Devuelve el diccionario de estadísticas."""
    per_track: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    ball_pts: list[tuple[int, float, float]] = []
    with open(tracks_2d) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line); fi = int(rec["frame_idx"])
            for t in rec.get("tracks", []):
                if "field_xy" in t:
                    per_track[int(t["tracker_id"])].append((fi, float(t["field_xy"][0]), float(t["field_xy"][1])))
            b = rec.get("ball")
            if b and "field_xy" in b:
                ball_pts.append((fi, float(b["field_xy"][0]), float(b["field_xy"][1])))

    speed_of: dict[tuple[int, int], float] = {}     # (tracker_id, frame) -> m/s
    stats: dict = {"players": {}, "ball": None, "params": {
        "fps": fps, "smooth_s": SMOOTH_S, "vel_half_s": VEL_HALF_S, "max_gap_s": MAX_GAP_S, "max_speed_mps": MAX_SPEED_MPS}}
    for tid, pts in per_track.items():
        arr = np.array(sorted(pts)); frames, xy = arr[:, 0].astype(int), arr[:, 1:]
        speed, distance, seconds = series_kinematics(frames, xy, fps)
        ok = np.isfinite(speed)
        for fi, v in zip(frames[ok], speed[ok]):
            speed_of[(tid, int(fi))] = float(v)
        smooth_v = _smooth(speed[ok][:, None], int(round(fps)))[:, 0] if ok.sum() >= 3 else speed[ok]
        stats["players"][str(tid)] = {
            "distance_m": round(distance, 1),
            "avg_speed_mps": round(distance / seconds, 2) if seconds > 0 else None,
            "max_speed_mps": round(float(smooth_v.max()), 2) if len(smooth_v) else None,
            "seconds_with_position": round(seconds, 1),
        }
    ball_speed_of: dict[int, float] = {}
    if ball_pts:
        arr = np.array(sorted(ball_pts)); frames, xy = arr[:, 0].astype(int), arr[:, 1:]
        speed, distance, seconds = series_kinematics(frames, xy, fps, smooth_s=0.2, vel_half_s=0.2, max_gap_s=0.34,
                                                     min_run_s=0.5, max_speed=BALL_MAX_SPEED_MPS)
        ok = np.isfinite(speed)
        ball_speed_of = {int(fi): float(v) for fi, v in zip(frames[ok], speed[ok])}
        stats["ball"] = {"max_speed_mps": round(float(np.nanmax(speed)), 2) if ok.any() else None,
                         "seconds_with_position": round(seconds, 1)}
    logger.info("Cinemática: %d tracklets con posición, %d muestras de velocidad, balón %d",
                len(stats["players"]), len(speed_of), len(ball_speed_of))

    if stats_out:
        tmp = stats_out.with_suffix(stats_out.suffix + ".tmp")
        tmp.write_text(json.dumps(stats, indent=1)); tmp.replace(stats_out)
    if rewrite:
        tmp = tracks_2d.with_suffix(tracks_2d.suffix + ".tmp")
        with open(tracks_2d) as f_in, open(tmp, "w") as f_out:
            for line in f_in:
                if not line.strip():
                    continue
                rec = json.loads(line); fi = int(rec["frame_idx"])
                for t in rec.get("tracks", []):
                    v = speed_of.get((int(t["tracker_id"]), fi))
                    t["speed_mps"] = None if v is None else round(v, 2)
                if rec.get("ball"):
                    v = ball_speed_of.get(fi)
                    rec["ball"]["speed_mps"] = None if v is None else round(v, 2)
                f_out.write(json.dumps(rec) + "\n")
        tmp.replace(tracks_2d)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tracks_2d", type=Path)
    ap.add_argument("--fps", type=float, required=True)
    ap.add_argument("--stats", type=Path, default=None, help="player_stats.json (por defecto junto al jsonl)")
    ap.add_argument("--rewrite", action="store_true", help="añade speed_mps al propio tracks_2d.jsonl")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    stats = compute_kinematics(a.tracks_2d, a.fps, a.stats or a.tracks_2d.with_name("player_stats.json"), a.rewrite)
    players = stats["players"]
    if players:
        vmax = sorted((p["max_speed_mps"] or 0 for p in players.values()), reverse=True)
        dist = [p["distance_m"] for p in players.values()]
        print(f"{len(players)} tracklets; velocidad máxima mediana {np.median(vmax):.1f} m/s (p90 {np.percentile(vmax, 90):.1f}); "
              f"distancia mediana {np.median(dist):.0f} m; balón {stats['ball']}")


if __name__ == "__main__":
    main()
