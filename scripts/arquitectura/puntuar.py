"""Puntúa un vídeo entero con un spotter de `models/arquitectura/<NOMBRE>/` y escribe la caché `<vídeo>.tdeed.<NOMBRE>.npz`
con el mismo formato que `core/ball_spotting.py` (probs, classes, probs_sn, classes_sn, stride, fps), para que los
evaluadores (`eval_bas`, `eval_prf`, `eval_gt_prf`, `radiografia`) la lean con `--model <NOMBRE>`.

Ventanas de 100 fotogramas a paso 2 con solape del 75 % (`ActionSpotInferenceDataset` de T-DEED), media de las pasadas, y
recolocación por el desplazamiento predicho como `BallSpotter._predict_heads`.

Uso (contenedor):
    CUDA_VISIBLE_DEVICES=0 python -m scripts.arquitectura.puntuar --model ARQ_x3dm --source "<vídeo>.mp4" [--batch 2]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from scripts.arquitectura.backbones import FRAMES_PER_TOKEN, TDEED
from scripts.arquitectura.entrenar import OUT_ROOT
from scripts.arquitectura.modelo import build_from_args
from scripts.spotter_tv.fase1_data import BAS, CLIP_LEN, H, SN, STRIDE, W

if str(TDEED) not in sys.path:
    sys.path.insert(0, str(TDEED))
from dataset.frame import ActionSpotInferenceDataset  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("puntuar")
CLASSES = ["background"] + [k for k, _ in sorted(BAS.items(), key=lambda kv: kv[1])]
CLASSES_SN = ["background"] + [k for k, _ in sorted(SN.items(), key=lambda kv: kv[1])]


@torch.no_grad()
def predict_heads(net, frames: torch.Tensor) -> list[np.ndarray]:
    with torch.autocast("cuda", dtype=torch.float16):
        o = net(frames.cuda(non_blocking=True))
    logits, displ = o["im_feat"].float(), o["displ_feat"].float()
    b, length = logits.shape[:2]
    d = displ.round().long()
    target = (torch.arange(length, device=d.device)[None] - d).clamp(0, length - 1)
    out = []
    k1 = len(CLASSES)
    for sl in (slice(0, k1), slice(k1, k1 + len(CLASSES_SN))):
        p = torch.softmax(logits[:, :, sl], dim=2)
        agg = torch.zeros_like(p).scatter_reduce(1, target[:, :, None].expand_as(p), p, reduce="amax", include_self=True)
        out.append(agg.cpu().numpy())
    return out


def score_video(net, source: Path, cache: Path, batch: int = 2) -> None:
    cap = cv2.VideoCapture(str(source)); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0; cap.release()
    k = FRAMES_PER_TOKEN.get(net.arch, 1)  # variantes «_25»: 200 fotogramas a paso 1 por ventana → 100 tokens a paso 2
    ds = ActionSpotInferenceDataset(str(source), clip_len=CLIP_LEN * k, overlap_len=CLIP_LEN * k // 4 * 3, stride=STRIDE // k,
                                    dataset="soccernetball", size=(W, H), pad_len=5 * k)
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=1, pin_memory=True)
    n = ds._video_len // STRIDE
    acc = [np.zeros((n, len(CLASSES)), np.float32), np.zeros((n, len(CLASSES_SN)), np.float32)]
    support = np.zeros(n, np.int32)
    t0 = time.perf_counter(); done = 0
    for frames, starts in dl:
        heads = predict_heads(net, frames)
        for i, start in enumerate(starts.tolist()):
            start = start // k  # «start» viene en unidades de la ventana (fotogramas a paso 1 en las «_25»); las filas van a paso 2
            lo = -start if start < 0 else 0
            s0 = max(start, 0)
            end = min(s0 + heads[0].shape[1] - lo, n)
            for h in range(2):
                acc[h][s0:end] += heads[h][i][lo: lo + end - s0]
            support[s0:end] += 1
        done += len(starts)
        if done % 200 < batch:
            log.info("%s: %d clips, %.0f s", source.name, done, time.perf_counter() - t0)
    div = np.maximum(support, 1)[:, None]
    tmp = cache.with_name(cache.stem + ".tmp.npz")
    np.savez(tmp, probs=(acc[0] / div).astype(np.float16), classes=np.array(CLASSES),
             probs_sn=(acc[1] / div).astype(np.float16), classes_sn=np.array(CLASSES_SN), stride=STRIDE, fps=fps)
    tmp.rename(cache)
    log.info("%s: caché %s en %.0f s", source.name, cache.name, time.perf_counter() - t0)


def load_model(name: str, ckpt: str = "checkpoint_best.pt"):
    d = OUT_ROOT / name
    args = json.loads((d / "args.json").read_text())
    net = build_from_args(args, pretrained=False)
    net.load_state_dict(torch.load(d / ckpt, map_location="cpu"))
    return net.cuda().eval()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--source", required=True, nargs="+", type=Path)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--ckpt", default="checkpoint_best.pt")
    ap.add_argument("--tag", default=None, help="nombre de la caché (por defecto el del modelo)")
    a = ap.parse_args()
    net = load_model(a.model, a.ckpt)
    for src in a.source:
        cache = src.with_name(f"{src.stem}.tdeed.{a.tag or a.model}.npz")
        if cache.exists():
            log.info("ya existe %s", cache.name); continue
        score_video(net, src, cache, a.batch)


if __name__ == "__main__":
    main()
