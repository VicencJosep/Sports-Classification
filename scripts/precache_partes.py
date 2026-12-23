"""Precalcula en otra GPU las cachés que el pipeline deja junto a cada vídeo (tracking, homografía, T-DEED de producción,
compañero de audio y rasgos de audio), para las partes que el backend tiene en cola. Cuando el backend llega a ellas,
`main.py` reutiliza las cachés y solo ensambla. Antes de cada vídeo comprueba que su parte siga «pending» en el backend
(si ya está «processing» lo salta para no escribir la misma caché a la vez).

    CUDA_VISIBLE_DEVICES=1 python -m scripts.precache_partes <match_id>:<part_id>:<video_id> ...
"""
from __future__ import annotations

import json
import logging
import sys
import time
import urllib.request
from pathlib import Path

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("precache")
API = "http://localhost:8100/api"
VIDEOS = Path("backend/storage/videos")


def part_status(match_id: str, part_id: str) -> str:
    with urllib.request.urlopen(f"{API}/matches/{match_id}/analysis/status", timeout=10) as r:
        st = json.load(r)
    return next((p["status"] for p in st["parts"] if p["part_id"] == part_id), "?")


def main() -> None:
    cfg = config.PipelineConfig()
    for item in sys.argv[1:]:
        match_id, part_id, video_id = item.split(":")
        video = VIDEOS / video_id / "source.mp4"
        steps = [("tracking", lambda: __import__("core.tracking", fromlist=["ensure_tracking"]).ensure_tracking(video, detector_name="hybrid", device="cuda")),
                 ("homografía", lambda: __import__("core.homography", fromlist=["ensure_homography"]).ensure_homography(video, cfg.homography, device="cuda")),
                 ("T-DEED producción", lambda: __import__("core.ball_spotting", fromlist=["ensure_pipeline_scores"]).ensure_pipeline_scores(video, cfg.ball_spotting)),
                 ("T-DEED compañero", lambda: _companion(video, cfg)),
                 ("audio", lambda: __import__("analytics.audio_features", fromlist=["ensure_audio_features"]).ensure_audio_features(video, "cuda"))]
        for name, fn in steps:
            st = part_status(match_id, part_id)
            if st != "pending":
                log.info("%s/%s está %s: se deja al backend", match_id, part_id, st)
                break
            t0 = time.time()
            log.info("%s %s ...", video_id, name)
            fn()
            log.info("%s %s hecho en %.0f s", video_id, name, time.time() - t0)
    log.info("FIN")


def _companion(video: Path, cfg) -> None:
    from core.ball_spotting import TDEEDSpotter, scores_cache_path
    name = cfg.audio_events.companion_model
    path = scores_cache_path(video, name)
    if name and not path.exists():
        sp = TDEEDSpotter(name, cfg.ball_spotting.repo_dir, cfg.ball_spotting.checkpoints_dir)
        sp.ensure_scores(video, path)
        sp.release()


if __name__ == "__main__":
    main()
