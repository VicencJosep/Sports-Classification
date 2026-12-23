"""Rasgos de audio por partido para el estudio audio ↔ eventos (rama exp/audio-eventos).

Es la misma función que usa el pipeline (``analytics.audio_features``), con salida en
``output/audio_eventos/<partido>/audio.npz`` para los partidos de ``common.MATCHES``. Uso (contenedor):
    python -m scripts.audio_eventos.features --match vandalia la_roca --device cuda:0
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np

from analytics.audio_features import compute_audio_features, load_audio_features
from scripts.audio_eventos.common import MATCHES, OUT

logging.basicConfig(level=logging.INFO, format="%(message)s")


def run(key: str, device: str, skip_ast: bool) -> None:
    m = MATCHES[key]
    out = OUT / key
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    previous = load_audio_features(out / "audio.npz") if skip_ast and (out / "audio.npz").exists() else None
    data = compute_audio_features(Path(m["video"]), device, with_ast=not skip_ast, previous=previous)
    np.savez_compressed(out / "audio.npz", **data)
    print(f"[{key}] listo en {time.time() - t0:.0f} s -> {out / 'audio.npz'}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", nargs="+", default=list(MATCHES))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--skip-ast", action="store_true")
    a = ap.parse_args()
    for k in a.match:
        run(k, a.device, a.skip_ast)
