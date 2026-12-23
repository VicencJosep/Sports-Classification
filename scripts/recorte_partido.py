"""Tramos de juego de un vídeo de partido largo (directos con previa, anuncios, descanso y entrevistas).

Muestrea un fotograma cada ``--step`` s a 160x90 (ffmpeg) y calcula la fracción de césped (HSV: tono 35-90°,
saturación y valor suficientes) y su reparto (franja central de la imagen). Un instante es «juego» si el césped
ocupa ≥ ``--green`` de la imagen; se suaviza (mediana) y se funden los tramos separados por menos de ``--gap`` s;
se tiran los tramos de menos de ``--min-len`` s. Deja ``<out>/muestras.npz``, ``tramos.json`` y hojas de contactos
con un fotograma por minuto marcado con el veredicto, para revisar a ojo los cortes.

    python -m scripts.recorte_partido --video input/x.mp4 --out output/recortes/x
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

W, H = 160, 90


def sample(video: Path, step: float) -> tuple[np.ndarray, np.ndarray]:
    r = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(video), "-an", "-vf", f"fps=1/{step},scale={W}:{H}",
                        "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], capture_output=True, check=True)
    fr = np.frombuffer(r.stdout, np.uint8).reshape(-1, H, W, 3)
    return np.arange(len(fr)) * step, fr


def green_fraction(fr: np.ndarray) -> np.ndarray:
    x = fr.astype(np.float32) / 255
    mx, mn = x.max(-1), x.min(-1)
    d = mx - mn + 1e-6
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    h = np.where(mx == g, 60 * ((b - r) / d) + 120, np.where(mx == r, (60 * ((g - b) / d)) % 360, 60 * ((r - g) / d) + 240))
    s = d / (mx + 1e-6)
    grass = (h >= 35) & (h <= 160) & (s >= 0.18) & (mx >= 0.15)
    return grass.reshape(len(fr), -1).mean(1)


def segments(t: np.ndarray, play: np.ndarray, step: float, gap: float, min_len: float) -> list[list[float]]:
    segs, start = [], None
    for ti, p in zip(t, play):
        if p and start is None:
            start = ti
        if not p and start is not None:
            segs.append([start, ti]); start = None
    if start is not None:
        segs.append([start, t[-1] + step])
    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] < gap:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return [s for s in merged if s[1] - s[0] >= min_len]


def sheets(t, fr, green, play, out: Path, every: int, cols: int = 10) -> None:
    from PIL import Image, ImageDraw
    idx = list(range(0, len(t), every))
    rows_per = 8
    for k in range(0, len(idx), cols * rows_per):
        chunk = idx[k:k + cols * rows_per]
        sheet = Image.new("RGB", (cols * W * 2, ((len(chunk) + cols - 1) // cols) * H * 2), "black")
        dr = ImageDraw.Draw(sheet)
        for j, i in enumerate(chunk):
            im = Image.fromarray(fr[i]).resize((W * 2, H * 2))
            x, y = (j % cols) * W * 2, (j // cols) * H * 2
            sheet.paste(im, (x, y))
            mm = int(t[i])
            dr.rectangle([x, y, x + 150, y + 14], fill="black")
            dr.text((x + 2, y + 1), f"{mm // 3600}:{mm % 3600 // 60:02d}:{mm % 60:02d} g{green[i]:.2f}", fill="lime" if play[i] else "red")
        sheet.save(out / f"hoja_{k // (cols * rows_per) + 1:02d}.jpg", quality=70)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--step", type=float, default=2.0)
    ap.add_argument("--green", type=float, default=0.25)
    ap.add_argument("--smooth", type=int, default=15, help="ventana de la mediana en muestras")
    ap.add_argument("--gap", type=float, default=90.0)
    ap.add_argument("--min-len", type=float, default=300.0)
    ap.add_argument("--sheet-every", type=float, default=30.0, help="un fotograma de la hoja cada N s")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cache = a.out / "muestras.npz"
    if cache.exists():
        z = np.load(cache); t, fr = z["t"], z["fr"]
    else:
        t, fr = sample(a.video, a.step)
        np.savez_compressed(cache, t=t, fr=fr)
    green = green_fraction(fr)
    play = median_filter((green >= a.green).astype(np.uint8), size=a.smooth, mode="nearest").astype(bool)
    segs = segments(t, play, a.step, a.gap, a.min_len)
    (a.out / "tramos.json").write_text(json.dumps({"video": str(a.video), "step": a.step, "segments": segs}, indent=1))
    sheets(t, fr, green, play, a.out, max(1, int(a.sheet_every / a.step)))
    hm = lambda s: f"{int(s) // 3600}:{int(s) % 3600 // 60:02d}:{int(s) % 60:02d}"
    tot = sum(e - s for s, e in segs)
    print(f"{len(t)} muestras; juego {tot / 60:.1f} min de {t[-1] / 60:.1f}")
    for s, e in segs:
        print(f"  {hm(s)} → {hm(e)}  ({(e - s) / 60:.1f} min)")
    h, _ = np.histogram(green, bins=10, range=(0, 1)); print("histograma de césped:", h.tolist())


if __name__ == "__main__":
    main()
