"""Paso 1 del experimento «estado del juego»: un fichero por partido de FOOTPASS con, al ritmo de la caché del spotter
(un paso cada ``stride`` fotogramas, 12,5 Hz):

- ``jug`` (T, 22, 9) float16: por jugador x, y, vx, vy, equipo (left_to_right), en plano, centro de la caja en la imagen
  (cx, cy, normalizados por 1920x1080) y alto de la caja (/1080). Posiciones y velocidades tal cual vienen (campo 0-1).
- ``rol`` (T, 22) int8: rol táctico (1-13; 0 = hueco vacío) y ``mask`` (T, 22) bool: hueco ocupado.
- ``spot`` (T, 31) float16: probabilidades de ``SNB_tv3`` (13 clases de BAS + 18 de SoccerNet-v2).
- ``ev_step``, ``ev_cls``: eventos de las etiquetas (paso de caché y clase 0-7 en el orden de ``CLASES``).

Sale en ``datasets/SoccerNet/pcbas-2026/estado_juego/<partido>.npz`` (carpeta ignorada por git). Comprobado en
``comprobar.py``: el fotograma del h5 es el del vídeo (paso = fotograma // stride) y cada evento tiene su fila.

Uso (contenedor): python scripts/estado_juego/preparar.py [--split valid|train|all] [--modelo SNB_tv3]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

H5 = {"train": Path("datasets/SoccerNet/pcbas-2026/labels/train_tactical_data.h5"),
      "valid": Path("datasets/SoccerNet/pcbas-2026/labels/val_tactical_data.h5")}
LABELS = Path("datasets/spotter_tv/labels/footpass")
OUT = Path("datasets/SoccerNet/pcbas-2026/estado_juego")
CLASES = ["pass", "drive", "header", "cross", "throw-in", "shot", "block", "tackle"]   # las 8 del reto PCBAS
BAS_DE = {"pass": "PASS", "drive": "DRIVE", "header": "HEADER", "cross": "CROSS", "throw-in": "THROW IN",
          "shot": "SHOT", "block": "BALL PLAYER BLOCK", "tackle": "PLAYER SUCCESSFUL TACKLE"}
IMG_W, IMG_H = 1920.0, 1080.0
N_JUG = 22


def preparar(lab: dict, split: str, modelo: str) -> dict:
    g = lab["match"]
    video = Path(lab["video"]["1"])
    z = np.load(video.with_name(f"{video.stem}.tdeed.{modelo}.npz"), allow_pickle=True)
    stride, fps = int(z["stride"]), float(z["fps"])
    T = int(z["probs"].shape[0])
    spot = np.concatenate([z["probs"], z["probs_sn"]], 1).astype(np.float16)
    with h5py.File(H5[split], "r") as h:
        a = np.concatenate([h[f"{g}_H{k}"][:] for k in (1, 2) if f"{g}_H{k}" in h])
    fr = a[:, 0].astype(np.int64)
    keep = (fr % stride == 0) & (fr // stride < T)
    a, fr = a[keep], fr[keep]
    step = fr // stride
    order = np.argsort(step, kind="stable"); a, step = a[order], step[order]
    us, first = np.unique(step, return_index=True)
    rank = np.arange(len(step)) - np.repeat(first, np.diff(np.append(first, len(step))))
    ok = rank < N_JUG
    a, step, rank = a[ok], step[ok], rank[ok]
    jug = np.zeros((T, N_JUG, 9), np.float16)
    rol = np.zeros((T, N_JUG), np.int8)
    mask = np.zeros((T, N_JUG), bool)
    vis = np.nan_to_num(a[:, 11]) > 0
    cx = np.where(vis, np.nan_to_num(a[:, 9] + a[:, 11] / 2) / IMG_W, 0.0)
    cy = np.where(vis, np.nan_to_num(a[:, 10] + a[:, 12] / 2) / IMG_H, 0.0)
    hh = np.where(vis, np.nan_to_num(a[:, 12]) / IMG_H, 0.0)
    feats = np.stack([a[:, 5], a[:, 6], a[:, 7], a[:, 8], a[:, 2], vis.astype(np.float32), cx, cy, hh], 1)
    jug[step, rank] = feats.astype(np.float16)
    rol[step, rank] = a[:, 4].astype(np.int8)
    mask[step, rank] = True
    ev_step = np.array([e["frame"] // stride for e in lab["events"]], np.int32)
    ev_cls = np.array([CLASES.index(e["source_label"]) for e in lab["events"]], np.int8)
    dentro = (ev_step >= 0) & (ev_step < T)
    return {"jug": jug, "rol": rol, "mask": mask, "spot": spot, "ev_step": ev_step[dentro], "ev_cls": ev_cls[dentro],
            "T": T, "stride": stride, "fps": fps, "classes": np.array(CLASES), "spot_classes": np.array(
                [str(c) for c in z["classes"]] + [str(c) for c in z["classes_sn"]]), "game": g, "split": split,
            "video": str(video), "n_fuera": int((~dentro).sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="valid", choices=["valid", "train", "all"])
    ap.add_argument("--modelo", default="SNB_tv3")
    ap.add_argument("--rehacer", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    vx_all, vy_all = [], []
    for p in sorted(LABELS.glob("*.json")):
        lab = json.loads(p.read_text())
        if args.split != "all" and lab["split"] != args.split:
            continue
        out = OUT / f"{lab['match']}.npz"
        if out.exists() and not args.rehacer:
            print(f"{out.name}: ya existe"); continue
        d = preparar(lab, lab["split"], args.modelo)
        np.savez_compressed(out, **d)
        m = d["mask"]; j = d["jug"].astype(np.float32)
        vx_all.append(j[..., 2][m]); vy_all.append(j[..., 3][m])
        print(f"{out.name}: T={d['T']} pasos ({d['T'] * d['stride'] / d['fps'] / 60:.1f} min), jugadores/paso "
              f"{m.sum(1).mean():.1f}, en plano {j[..., 5][m].mean() * 22:.1f}, eventos {len(d['ev_step'])} "
              f"(fuera {d['n_fuera']}), {out.stat().st_size / 1e6:.0f} MB")
    if vx_all:
        vx, vy = np.concatenate(vx_all), np.concatenate(vy_all)
        print(f"velocidades: vx media {vx.mean():.3f} std {vx.std():.3f} | vy media {vy.mean():.3f} std {vy.std():.3f} "
              f"| |v| p99 {np.percentile(np.hypot(vx, vy), 99):.3f}")


if __name__ == "__main__":
    main()
