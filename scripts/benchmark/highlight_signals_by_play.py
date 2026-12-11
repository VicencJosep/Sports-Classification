"""Diagnóstico por jugada de las señales que crean candidatos de highlights, contra una referencia puntual.

La referencia es la de ``ground_truth/highlights_goals.json`` (``goals`` y ``chances`` de un partido, con
``annotated_range_s`` y ``other_events``). Para cada jugada mira, a ±``--window-s``, lo mismo que
``analytics/highlights/candidates.find_anchors``:

* picos de la curva de tiro y de gol de T-DEED (máximo de las dos cabezas; ``shot_min_score``/``goal_min_score`` de
  ``config.HighlightsConfig``, NMS de 8 s);
* audio sostenido (``audio_min_sustained_db``, NMS de 30 s; sin el filtro de acciones cercanas, que necesita el
  análisis completo);
* tramos de SoccerHigh (``soccerhigh_anchor_min_score``), con los rasgos cacheados junto al vídeo del backend.

Cuenta además las anclas de cada tipo que caen sin jugada cerca (compiten por los huecos del VLM y de los clips) y,
para cada jugada, qué clase puntúa más T-DEED a ±1 s (¿la confunde con otra o no ve nada?).

``--video`` puede ser un recorte del partido (p.ej. una parte) que empieza en ``--offset-s`` segundos del vídeo del
backend: las cachés de T-DEED (``<vídeo>.tdeed.<modelo>.npz``) y el audio se leen del recorte; SoccerHigh, del partido.
Sin GPU.

    docker exec -w /app Sports-Classification python -m scripts.benchmark.highlight_signals_by_play --match vandalia \\
        --video output/vandalia/vandalia_2t.mp4 --offset-s 2722.72
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from analytics.highlights.candidates import _peaks
from analytics.highlights.signals import GRID_S, TDEED_CURVES, audio_excitement
from analytics.highlights.soccerhigh import (
    DEFAULT_CHECKPOINT, FPS, SoccerHighSummarizer, features_cache_path, predict_frames, segments_from_frames,
)
from analytics.highlights.vlm import hms
from config import HighlightsConfig
from core.ball_spotting import SpotScores, read_scores
from scripts.evaluate_soccerhigh_points import GT_PATH, backend_video


def spotter_curves(npz: Path, n_bins: int, fps: float) -> tuple[SpotScores, dict[str, np.ndarray]]:
    """Como ``signals.tdeed_curves`` pero con el fps REAL del vídeo: las cachés de AdaSpot guardan ``fps=25`` fijo
    y ``read_scores`` da prioridad al guardado, lo que estiraría sus instantes un 20 % en un vídeo de 30 fps."""
    scores = replace(read_scores(npz), fps=fps)
    t_rows = scores.frame_indices() / fps
    idx = np.minimum((t_rows // GRID_S).astype(int), n_bins - 1)
    out = {}
    for name, sources in TDEED_CURVES.items():
        try:
            curve = scores.curve(sources).astype(np.float32)
        except KeyError:                      # sin cabeza SoccerNet o sin esa clase (AdaSpot no tiene GOAL)
            curve = np.zeros(len(t_rows), np.float32)
        binned = np.zeros(n_bins, np.float32)
        np.maximum.at(binned, idx, curve)
        out[name] = binned
    return scores, out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--match", required=True, help="clave del partido en el GT")
    ap.add_argument("--gt", type=Path, default=GT_PATH)
    ap.add_argument("--storage-dir", type=Path, default=Path("backend/storage"))
    ap.add_argument("--video", type=Path, help="vídeo de las cachés de T-DEED (por defecto, el del backend)")
    ap.add_argument("--offset-s", type=float, default=0.0, help="inicio de --video en segundos del partido")
    ap.add_argument("--fps", type=float, default=None, help="fps real de --video (por defecto, el que lea OpenCV)")
    ap.add_argument("--model", default="SoccerNetBall_challenge2", help="caché de T-DEED (o AdaSpot) a usar")
    ap.add_argument("--window-s", type=float, default=10.0)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    cfg = HighlightsConfig()
    spec = json.loads(args.gt.read_text())["matches"][args.match]
    source = backend_video(spec["backend_match"], spec.get("part", "full"), args.storage_dir)
    video, off, w = args.video or source, args.offset_s, args.window_s
    cap = cv2.VideoCapture(str(video))
    fps = args.fps or cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    n_bins = int(np.ceil(n_frames / fps / GRID_S))
    t = np.arange(n_bins) * GRID_S                       # segundos de --video
    lo, hi = (x - off for x in (spec.get("annotated_range_s") or (off, off + n_bins * GRID_S)))
    plays = sorted([(g["t_s"] - off, "gol") for g in spec.get("goals", [])]
                   + [(c["t_s"] - off, "ocasión") for c in spec.get("chances", [])])
    plays = [(tc, k) for tc, k in plays if lo <= tc <= hi]

    npz = video.with_name(f"{video.stem}.tdeed.{args.model}.npz")
    sc, curves = spotter_curves(npz, n_bins, fps)
    shot = np.maximum(curves["shot"], curves["sn_shot"])
    goal = np.maximum(curves["goal"], curves["sn_goal"])
    has_audio, _rel, sustained = audio_excitement(video, n_bins)
    prob, offsets = predict_frames(SoccerHighSummarizer.from_checkpoint(DEFAULT_CHECKPOINT),
                                   np.load(features_cache_path(source), mmap_mode="r"))
    sh_segs = [s.to_dict() for s in segments_from_frames(prob, offsets, cfg.soccerhigh_anchor_min_score)]
    sh = np.interp(t + off, np.arange(len(prob)) / FPS, prob)

    anchors = {
        "tiro T-DEED": [t[i] for i in _peaks(shot, cfg.shot_min_score, 8.0)],
        "gol T-DEED": [t[i] for i in _peaks(goal, cfg.goal_min_score, 8.0)],
        "audio": [t[i] for i in _peaks(sustained, cfg.audio_min_sustained_db, 30.0)] if has_audio else [],
        "SoccerHigh": [(s["start_s"] + s["end_s"]) / 2 - off for s in sh_segs],
    }
    others = [(e["t_s"] - off, e["label"]) for e in spec.get("other_events", [])]
    a, b = int(lo / GRID_S), int(hi / GRID_S) + 1
    print(f"=== {args.match}: {video.name} ({fps:.2f} fps), T-DEED/AdaSpot {args.model}; tramo anotado "
          f"{hms(lo + off)}-{hms(hi + off)} del partido; ventana ±{w:.0f} s")
    print(f"    audio {'sí' if has_audio else 'NO'}; sostenido en el tramo p50 {np.median(sustained[a:b]):.1f} dB, p99 "
          f"{np.percentile(sustained[a:b], 99):.1f} dB (umbral {cfg.audio_min_sustained_db})")

    res: dict = {"match": args.match, "model": args.model, "anchors": {}, "plays": []}
    print("\n  Anclas en el tramo anotado: tipo | total | sobre jugada | sin jugada (evento anotado más cercano a ±15 s)")
    for kind, ts in anchors.items():
        ts = [x for x in ts if lo <= x <= hi]
        on = [x for x in ts if any(abs(x - p) <= w for p, _ in plays)]
        off_play = [x for x in ts if x not in on]
        why = [min(((abs(e - x), lab) for e, lab in others if abs(e - x) <= 15.0), default=(0, "nada"))[1]
               for x in off_play]
        res["anchors"][kind] = {"total": len(ts), "on_play": len(on), "off_play": why}
        print(f"    {kind:<12} {len(ts):4d} {len(on):4d} {len(off_play):4d}  {dict((k, why.count(k)) for k in set(why))}")

    def wmax(curve: np.ndarray, tc: float, r: float) -> float:
        i, j = max(0, int((tc - r) / GRID_S)), min(len(curve), int((tc + r) / GRID_S) + 1)
        return float(curve[i:j].max()) if j > i else 0.0

    # Ranking de los picos de tiro (los que ordenan los candidatos por reglas): puesto de cada jugada y HIT@K
    shot_peaks = sorted(((float(shot[i]), float(t[i])) for i in _peaks(shot, cfg.shot_min_score, 8.0)
                         if lo <= t[i] <= hi), reverse=True)
    res["shot_hit_at_k"] = {}
    for k in (10, 20, 40):
        top = shot_peaks[:k]
        hit = sum(1 for p, _ in plays if any(abs(x - p) <= w for _, x in top))
        on = sum(1 for _, x in top if any(abs(x - p) <= w for p, _ in plays))
        res["shot_hit_at_k"][k] = {"plays_hit": hit, "peaks_on_play": on, "n_peaks": len(top)}
    print("\n  Picos de tiro por confianza: " + "; ".join(
        f"{k} primeros -> {v['plays_hit']}/{len(plays)} jugadas ({v['peaks_on_play']} picos sobre jugada)"
        for k, v in res["shot_hit_at_k"].items()))

    t_rows = sc.frame_indices() / fps
    names = list(sc.classes[1:])
    print(f"\n  Por jugada: máximos a ±{w:.0f} s (puesto del tiro entre los {len(shot_peaks)} picos) | clase de T-DEED más "
          f"alta a ±1 s | anclas")
    for tc, kind in plays:
        s_max = wmax(shot, tc, w)
        row = {"t_match_s": round(tc + off, 1), "kind": kind, "shot": s_max, "goal": wmax(goal, tc, w),
               "shot_rank": (1 + sum(1 for v, _ in shot_peaks if v > s_max)) if s_max >= cfg.shot_min_score else None,
               "audio_db": wmax(sustained, tc, w), "soccerhigh": wmax(sh, tc, w),
               "anchors": [k for k, v in anchors.items() if any(abs(x - tc) <= w for x in v)]}
        near = (t_rows >= tc - 1.0) & (t_rows <= tc + 1.0)
        best = sc.probs[near][:, 1:].max(axis=0) if near.any() else np.zeros(len(names))
        row["top_class"], row["top_prob"] = names[int(np.argmax(best))], float(best.max())
        res["plays"].append(row)
        rank = f"#{row['shot_rank']}" if row["shot_rank"] else "-"
        print(f"    {hms(tc + off)} {kind:<8} tiro {row['shot']:.3f} ({rank:>4}) gol {row['goal']:.3f} audio {row['audio_db']:5.1f} dB "
              f"SoccerHigh {row['soccerhigh']:.3f} | {row['top_class']} {row['top_prob']:.2f} | "
              f"{', '.join(row['anchors']) or 'NINGUNA'}")
    n_any = sum(1 for r in res["plays"] if r["anchors"])
    print(f"\n  Jugadas con alguna ancla: {n_any}/{len(plays)} (goles "
          f"{sum(1 for r in res['plays'] if r['anchors'] and r['kind'] == 'gol')}/{sum(k == 'gol' for _, k in plays)})")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
