"""Telemetría «ligera» para ``analytics/highlights`` en partidos sin análisis completo (sin tracking).

Acciones de balón y eventos sacados de la caché de T-DEED con los mismos umbrales automáticos que
``python -m main --mode full-match`` (``analytics.engine.calibrate_spot_thresholds``), pero sin jugadores ni equipos
(``tracker_id`` −1): la jugada hacia atrás se reconstruye solo por huecos y balones parados, y no hay metros de
conducción, distancia a portería ni geometría de saque de centro. Sirve para medir la selección de jugadas (p.ej.
§7.17, con y sin audio) sin esperar las ~5 h de tracking por partido.

    docker exec -w /app Sports-Classification python -m scripts.benchmark.telemetry_lite \\
        --video output/la_roca_inferencia/la_roca_56m.mp4 \\
        --tdeed output/la_roca_inferencia/la_roca_56m.tdeed.SoccerNetBall_challenge2.npz \\
        --out output/highlights_eval/la_roca/pipeline

    # Caché de un recorte del partido (p.ej. la 2.ª parte) rellenada con fondo hasta su fotograma de inicio,
    # para evaluar sobre el vídeo entero sin volver a pasar T-DEED:
    ... --from-cut output/vandalia/vandalia_2t.tdeed.SoccerNetBall_challenge2.npz --cut-start-frame 81600
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from analytics.engine import calibrate_spot_thresholds, spotted_ball_actions, spotted_event_spans
from analytics.highlights.signals import video_duration_and_fps
from config import PipelineConfig
from core.ball_spotting import read_scores


def pad_cut_cache(cut_npz: Path, start_frame: int, out_npz: Path) -> None:
    """Caché de T-DEED de un recorte -> caché del vídeo entero: fondo (probabilidad 1 en la clase 0) antes del
    recorte y las probabilidades del recorte después, con el mismo paso y fps."""
    z = np.load(cut_npz)
    stride = int(z["stride"])
    n_pad = start_frame // stride
    out = {k: z[k] for k in z.files}
    for key in ("probs", "probs_sn"):
        if key not in z.files:
            continue
        pad = np.zeros((n_pad, z[key].shape[1]), z[key].dtype)
        pad[:, 0] = 1.0
        out[key] = np.concatenate([pad, z[key]])
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, **out)


def build(video: Path, tdeed: Path, out_dir: Path) -> dict:
    duration_s, fps = video_duration_and_fps(video)
    scores = read_scores(tdeed, fps)
    spot_cfg = PipelineConfig().ball_spotting
    labels = spot_cfg.tdeed_event_labels
    thresholds = calibrate_spot_thresholds(scores, spot_cfg, labels)
    nms_of = {label: nms for label, _, nms in spot_cfg.event_params}
    params = {label: (thresholds.event_min_scores[label], nms_of[label]) for label in labels}
    actions = [
        {"frame_idx": int(a.frame_idx), "tracker_id": -1, "label": a.label, "confidence": float(a.score),
         "probabilities": {k: float(v) for k, v in a.probabilities.items()}, "is_background": False,
         "spot_score": float(a.score)}
        for a in spotted_ball_actions(scores, thresholds.action_min_score, spot_cfg.action_nms_s)
    ]
    events = [asdict(e) for e in spotted_event_spans(scores, params, spot_cfg.event_smooth_frames,
                                                     spot_cfg.tdeed_estimated_event_labels)]
    telemetry = {
        "source_video": str(video), "lite": True,
        "_comment": "Telemetría ligera (scripts/benchmark/telemetry_lite.py): acciones y eventos de T-DEED sin tracking.",
        "n_frames": int(round(duration_s * fps)), "fps": fps,
        "events": events, "ball_actions": actions, "n_possession_changes": 0,
        "spot_thresholds": asdict(thresholds), "goals": {},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "telemetry.json").write_text(json.dumps(telemetry, indent=1, ensure_ascii=False))
    return telemetry


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--tdeed", type=Path, required=True, help="caché de T-DEED del vídeo (se crea con --from-cut)")
    ap.add_argument("--out", type=Path, required=True, help="carpeta de telemetry.json (pipeline_output)")
    ap.add_argument("--from-cut", type=Path, help="caché de T-DEED de un recorte del vídeo")
    ap.add_argument("--cut-start-frame", type=int, default=0, help="fotograma del vídeo en que empieza el recorte")
    args = ap.parse_args()
    if args.from_cut:
        pad_cut_cache(args.from_cut, args.cut_start_frame, args.tdeed)
    t = build(args.video, args.tdeed, args.out)
    th = t["spot_thresholds"]
    by_label: dict[str, int] = {}
    for e in t["events"]:
        by_label[e["label"]] = by_label.get(e["label"], 0) + 1
    print(f"{args.out / 'telemetry.json'}: {len(t['ball_actions'])} acciones (umbral {th['action_min_score']}, "
          f"{th['active_minutes']} min de juego), eventos {by_label}")


if __name__ == "__main__":
    main()
