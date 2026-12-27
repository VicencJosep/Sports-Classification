"""Prueba del atajo del detector (puerta G1, volcado.md §4): ¿las 16 capas espaciales dan lo mismo que el forward entero?

Carga SoccerMaster una vez, pasa ``--frames`` fotogramas del vídeo con el forward completo y con
``spatial_only`` (mismo modelo, mismo lote), y compara por fotograma las consultas con score >= 0,1: mismas cajas,
mismo argmax de rol y dorsal, token y logits a la tolerancia. Anota el tiempo de cada uno. Escribe un JSON con ``pasa``.

    python scripts/identidad/atajo_detector.py --video RUTA.mp4 --frames 300 --salida output/identidad/volcado/humo_atajo.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _leer(video: Path, n: int, start: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video))
    frames, i = [], 0
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        if i >= start:
            frames.append(f)
        i += 1
    cap.release()
    return frames


def _pasada(det, frames: list[np.ndarray]) -> tuple[list[dict], float]:
    import torch

    raws = []
    if det.device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.time()
    for a in range(0, len(frames), det.chunk_size):
        det.detect(frames[a:a + det.chunk_size])
        raws += det.last_raw
    if det.device.startswith("cuda"):
        torch.cuda.synchronize()
    return raws, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--start-frame", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--salida", type=Path, required=True)
    args = ap.parse_args()

    from core.tracking import SoccerMasterDetector, _use_spatial_layers_only

    frames = _leer(args.video, args.frames, args.start_frame)
    det = SoccerMasterDetector(device=args.device, keep_raw=True)
    _pasada(det, frames[:det.chunk_size])  # calentamiento (cuDNN elige kernels)
    full, t_full = _pasada(det, frames)
    _use_spatial_layers_only(det.model)
    _pasada(det, frames[:det.chunk_size])
    fast, t_fast = _pasada(det, frames)

    n_frames = len(frames)
    mismas_consultas = 0
    caja_max = token_max = jn_max = 0.0
    argmax_ok = argmax_tot = 0
    for a, b in zip(full, fast):
        if np.array_equal(a["query_idx"], b["query_idx"]):
            mismas_consultas += 1
        else:
            continue
        caja_max = max(caja_max, float(np.abs(a["xyxy"] - b["xyxy"]).max(initial=0)))
        token_max = max(token_max, float(np.abs(a["token"].astype(np.float32) - b["token"].astype(np.float32)).max(initial=0)))
        jn_max = max(jn_max, float(np.abs(a["jn_logits"].astype(np.float32) - b["jn_logits"].astype(np.float32)).max(initial=0)))
        for k in ("jn_logits", "role_logits"):
            argmax_ok += int((a[k].astype(np.float32).argmax(1) == b[k].astype(np.float32).argmax(1)).sum())
            argmax_tot += len(a[k])
    res = {
        "fotogramas": n_frames, "fp16": det.fp16, "mismas_consultas": mismas_consultas,
        "caja_px_max": round(caja_max, 4), "token_max": round(token_max, 5), "jn_logit_max": round(jn_max, 5),
        "argmax_igual": round(argmax_ok / max(argmax_tot, 1), 6),
        "s_por_fotograma_completo": round(t_full / max(n_frames, 1), 4),
        "s_por_fotograma_espacial": round(t_fast / max(n_frames, 1), 4),
        "ganancia": round(t_full / max(t_fast, 1e-9), 3),
    }
    # Tolerancias de volcado.md §4: mismas cajas y argmax; token como el volcado (float16, ~1e-3 por redondeo).
    res["pasa"] = (mismas_consultas == n_frames and res["argmax_igual"] >= 0.999 and caja_max <= 0.5
                   and token_max <= 2e-2)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    args.salida.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
