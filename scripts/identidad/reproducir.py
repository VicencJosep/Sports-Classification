"""Tracker repetible en CPU (docs/identidad/volcado.md §3, punto 12): rehace ``tracks.jsonl`` desde un volcado.

Sin vídeo ni GPU: BoT-SORT recibe las cajas, el ReID y la afín guardados. Sirve para probar otro buffer u otros
umbrales del tracker, para simular paso 2 desde un volcado a paso 1 y para regenerar los ``tracker_id`` de una pasada
reanudada. Con ``--comparar`` empareja los ids uno a uno con otra pasada y da la fracción de emitidas que coinciden.

    python scripts/identidad/reproducir.py output/identidad/volcado/humo_p1 --salida output/identidad/volcado/humo_p1/replay.jsonl \
        --comparar output/identidad/volcado/humo_p1/tracks.jsonl
    python scripts/identidad/reproducir.py output/identidad/volcado/humo_p1 --stride 2 --lost-track-buffer 144 --salida ...
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core import det_dump  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("volcado", type=Path)
    ap.add_argument("--stride", type=int, default=1, help="1 = el del volcado; 2 = pares de un volcado a paso 1")
    ap.add_argument("--lost-track-buffer", type=int, default=None, help="actualizaciones a 30 fps (config: 72)")
    ap.add_argument("--set", action="append", default=[], metavar="CAMPO=VALOR",
                    help="otro parámetro de TrackingConfig (p. ej. appearance_thresh=0.9); se puede repetir")
    ap.add_argument("--salida", type=Path, default=None)
    ap.add_argument("--comparar", type=Path, default=None, help="tracks.jsonl de otra pasada")
    args = ap.parse_args()

    overrides = {}
    for kv in args.set:
        k, v = kv.split("=", 1)
        overrides[k] = json.loads(v) if v not in ("None", "none") else None
    t0 = time.time()
    recs = det_dump.replay(args.volcado, args.salida, every=args.stride, lost_track_buffer=args.lost_track_buffer,
                           overrides=overrides)
    dt = time.time() - t0
    print(f"{len(recs)} registros en {dt:.1f} s ({1000 * dt / max(len(recs), 1):.1f} ms por fotograma)"
          + (f" -> {args.salida}" if args.salida else ""))
    if args.comparar:
        frames = {r["frame_idx"] for r in recs}
        cmp = det_dump.comparar_particiones(det_dump.iter_jsonl(args.comparar), recs, frames=frames)
        print(json.dumps(cmp, indent=1))


if __name__ == "__main__":
    main()
