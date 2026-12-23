"""Balón para la pizarra: detector YOLO de balón del pipeline (``models/ball/yolo11s_snt_ball.pt``, 1280 px) sobre el vídeo
de cada partido de FOOTPASS, un fotograma de cada ``stride`` (12,5 Hz), mejor detección por fotograma.

Sale ``datasets/SoccerNet/pcbas-2026/estado_juego/<partido>.balon.npz`` con ``balon`` (T, 3) float32: cx, cy normalizados
por el ancho y alto de la imagen y confianza (0 si no hay detección), alineado paso a paso con ``<partido>.npz``.

Uso (contenedor): python scripts/estado_juego/balon.py --games game_18 [--minutos 10] [--gpu 0] [--batch 16]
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
from scripts.estado_juego.preparar import LABELS, OUT  # noqa: E402

MODELO = ROOT / "models/ball/yolo11s_snt_ball.pt"


def detectar(video: Path, T: int, stride: int, modelo, batch: int, imgsz: int, conf: float, minutos: float | None,
             dev: str) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    limite = int(minutos * 60 * fps) if minutos else None
    out = np.zeros((T, 3), np.float32)
    lote, pasos, f, t0 = [], [], 0, time.time()

    def vaciar() -> None:
        res = modelo.predict(lote, imgsz=imgsz, conf=conf, verbose=False, device=dev, half=True)
        for s, r in zip(pasos, res):
            if len(r.boxes):
                k = int(r.boxes.conf.argmax())
                x1, y1, x2, y2 = r.boxes.xyxy[k].tolist()
                out[s] = ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, float(r.boxes.conf[k]))
        lote.clear(); pasos.clear()

    while True:
        ok = cap.grab()
        if not ok or (limite and f >= limite):
            break
        if f % stride == 0 and f // stride < T:
            ok, img = cap.retrieve()
            if ok:
                lote.append(img); pasos.append(f // stride)
                if len(lote) == batch:
                    vaciar()
        f += 1
        if f % (stride * 7500) == 0:
            print(f"  {video.stem}: {f / fps / 60:.0f} min de vídeo en {(time.time() - t0) / 60:.1f} min", flush=True)
    if lote:
        vaciar()
    cap.release()
    return out, f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="*", help="por defecto, todos los de FOOTPASS")
    ap.add_argument("--minutos", type=float, help="solo los primeros N minutos (prueba de ritmo)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--rehacer", action="store_true")
    args = ap.parse_args()
    from ultralytics import YOLO
    modelo = YOLO(str(MODELO))
    dev = f"cuda:{args.gpu}"
    for p in sorted(LABELS.glob("*.json")):
        lab = json.loads(p.read_text())
        g = lab["match"]
        if args.games and g not in args.games:
            continue
        destino = OUT / f"{g}.balon.npz"
        if destino.exists() and not args.rehacer and not args.minutos:
            print(f"{destino.name}: ya existe"); continue
        z = np.load(OUT / f"{g}.npz", allow_pickle=True)
        t0 = time.time()
        balon, f = detectar(Path(lab["video"]["1"]), int(z["T"]), int(z["stride"]), modelo, args.batch, args.imgsz,
                            args.conf, args.minutos, dev)
        dt = time.time() - t0
        vis = (balon[:, 2] > 0)[: f // int(z["stride"])]
        print(f"{g}: {f} fotogramas ({f / 25 / 60:.1f} min) en {dt / 60:.1f} min → {f / dt:.0f} fps de vídeo; "
              f"balón visible en {vis.mean() * 100:.0f} % de los pasos", flush=True)
        if not args.minutos:
            np.savez_compressed(destino, balon=balon, stride=z["stride"], fps=z["fps"])


if __name__ == "__main__":
    main()
