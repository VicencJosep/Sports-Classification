"""Posiciones de nuestro pipeline en los partidos de val de FOOTPASS (§7.44): tracking (BoT-SORT + detector híbrido)
a ``stride`` fotogramas, equipos, homografía (PnLCalib + propagación con el movimiento de cámara) y cinemática →
``tracks_2d.jsonl``. Es la cadena de ``main.py --mode full-match`` sin eventos ni render, con el tracking a 12,5 Hz (el
ritmo de la caché del spotter y del modelo de ``entrenar.py``).

Salidas en ``output/estado_juego/tracking/<partido>/`` (``tracks.jsonl``, ``teams.json``, ``tracks_2d.jsonl``,
``player_stats.json``, ``tiempos.json``). Las cachés caras de la homografía quedan junto al vídeo como en el pipeline
(``<vídeo>.homography.jsonl``, ``.homography_prop.jsonl``). Cada etapa se salta si su salida ya existe.

Uso (contenedor): CUDA_VISIBLE_DEVICES=0 python scripts/estado_juego/tracking_val.py game_18 [--stride 2]
                  [--etapas tracking,equipos,homografia]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from argparse import Namespace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from scripts.estado_juego.preparar import LABELS  # noqa: E402

SALIDA = ROOT / "output/estado_juego/tracking"
logger = logging.getLogger("tracking_val")


def video_de(game: str) -> Path:
    for p in sorted(LABELS.glob("*.json")):
        lab = json.loads(p.read_text())
        if lab["match"] == game:
            return ROOT / lab["video"]["1"]
    raise SystemExit(f"partido {game} no está en {LABELS}")


def etapa_tracking(video: Path, out: Path, stride: int, device: str) -> Path:
    from core.tracking import PlayerTracker, build_detector

    tracks = out / "tracks.jsonl"
    if tracks.exists():
        logger.info("tracks.jsonl ya existe: %s", tracks)
        return tracks
    detector = build_detector("hybrid", device=device)
    tracker = PlayerTracker.from_config(detector, config.TrackingConfig(), device=device)
    tmp = tracks.with_suffix(".jsonl.tmp")
    t0, n = time.time(), 0
    with open(tmp, "w") as f:
        for r in tracker.process_video(video, stride=stride):
            f.write(json.dumps(r.to_telemetry()) + "\n")
            n += 1
            if n % 5000 == 0:
                logger.info("tracking: %d registros, %.1f reg/s", n, n / (time.time() - t0))
    tmp.rename(tracks)
    logger.info("tracking terminado: %d registros en %.0f s", n, time.time() - t0)
    return tracks


def etapa_equipos(video: Path, tracks: Path, out: Path, cfg: config.PipelineConfig, device: str) -> None:
    from main import _build_team_by_tracker_id

    _build_team_by_tracker_id(video, tracks, out / "teams.json", cfg, device, False)


def etapa_homografia(video: Path, tracks: Path, out: Path, cfg: config.PipelineConfig, device: str) -> None:
    from main import _run_homography

    if (out / "tracks_2d.jsonl").exists() and (out / "player_stats.json").exists():
        logger.info("tracks_2d.jsonl ya existe: %s", out / "tracks_2d.jsonl")
        return
    _run_homography(video, tracks, out, cfg, Namespace(skip_homography=False, homography_stride=None, device=device,
                                                          radar=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("game")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--etapas", default="tracking,equipos,homografia")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    video = video_de(args.game)
    out = SALIDA / args.game
    out.mkdir(parents=True, exist_ok=True)
    cfg = config.PipelineConfig()
    etapas = [e.strip() for e in args.etapas.split(",") if e.strip()]
    tiempos_path = out / "tiempos.json"
    tiempos = json.loads(tiempos_path.read_text()) if tiempos_path.exists() else {}
    tiempos["stride"] = args.stride
    tracks = out / "tracks.jsonl"
    for etapa in etapas:
        t0 = time.time()
        if etapa == "tracking":
            tracks = etapa_tracking(video, out, args.stride, args.device)
        elif etapa == "equipos":
            etapa_equipos(video, tracks, out, cfg, args.device)
        elif etapa == "homografia":
            etapa_homografia(video, tracks, out, cfg, args.device)
        else:
            raise SystemExit(f"etapa desconocida: {etapa}")
        tiempos[etapa] = round(time.time() - t0)
        tiempos_path.write_text(json.dumps(tiempos, indent=1))
        logger.info("etapa %s: %d s", etapa, tiempos[etapa])


if __name__ == "__main__":
    main()
