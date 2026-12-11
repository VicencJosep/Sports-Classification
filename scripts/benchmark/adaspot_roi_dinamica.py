"""Dinámica de la RoI que elige el selector de saliencia de AdaSpot (`roi_used` en las cachés de `adaspot_scores.py`), por
conjunto: ¿sigue algo (el balón) o se queda clavada / salta? Sin GPU; complementa a §7.14 (RoI anotada frente a saliencia) y a
la radiografía (§7.30) para explicar la «ceguera» de AdaSpot fuera de la TV.

Por caché (filas a 12,5 fps; centro (y, x) normalizado): paso mediano entre filas consecutivas (en fracción del fotograma),
% de filas sin moverse, % de saltos > 0,25, % del tiempo pegada a un borde (< 0,1 o > 0,9 en algún eje), nº de celdas de una
rejilla 4×7 que acumulan el 80 % del tiempo (dispersión), y, con la verdad disponible (Labels-ball o CSV del visor), el paso
mediano en ±1 s de los eventos frente al resto.

Uso (contenedor): python -m scripts.benchmark.adaspot_roi_dinamica [--models AdaSpot_big AdaSpot_small]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts.benchmark.radiografia import AMATEUR, LABELS_ROOT, OUT_ROOT_PCBAS, labels_ball, load_gt
from scripts.benchmark.eval_bas import tdeed_eval_classes

ROOT = Path("/app")
SETS = {
    "Middlesbrough (EFL, TV)": (LABELS_ROOT / "england_efl/2019-2020/2019-10-01 - Middlesbrough - Preston North End/720p", "efl"),
    "Stoke (EFL test, TV)": (LABELS_ROOT / "england_efl/2019-2020/2019-10-01 - Stoke City - Huddersfield Town/720p", "efl"),
    "FOOTPASS game_18 (TV 1080p)": (ROOT / "datasets/SoccerNet/pcbas-2026/videos/game_18", "pcbas"),
    "FOOTPASS game_47 (TV 1080p)": (ROOT / "datasets/SoccerNet/pcbas-2026/videos/game_47", "pcbas"),
    "SoccerTrack 117093 1.ª (cámara virtual)": (ROOT / "datasets/soccertrack-v2/views/117093/1st_vcam796vl1", "none"),
    "Vandalia 2.ª (amateur)": (ROOT / "backend/storage/videos/44ce7cc16ec49134/source", "vandalia"),
    "La Roca 1.ª (amateur)": (ROOT / "backend/storage/videos/95cc859503cca46f/source", "la_roca"),
    "Mallorca 2.ª (juvenil)": (ROOT / "backend/storage/videos/8e759934bde2156e/source", "mallorca"),
    "Espanyol 1.ª (juvenil)": (ROOT / "backend/storage/videos/f0926c19277b28db/source", "espanyol"),
}


def gt_times(kind: str, stem: Path) -> np.ndarray | None:
    if kind == "efl":
        return np.array([t for t, _ in labels_ball(stem.parent / "Labels-ball.json")])
    if kind == "pcbas":
        return np.array([t for t, _ in labels_ball(OUT_ROOT_PCBAS / "labels" / stem.name / "Labels-ball.json")])
    if kind in AMATEUR:
        _, gt_path, span, _ = AMATEUR[kind]
        rows, _ = load_gt(ROOT / gt_path, span)
        return np.array([r["t"] for r in rows if r["cls"] in tdeed_eval_classes()])
    return None


def stats(roi: np.ndarray, fps: float, stride: int, gt: np.ndarray | None, span=None) -> dict:
    if span is not None:
        lo, hi = int(span[0] * fps / stride), int(span[1] * fps / stride)
        roi = roi[lo:hi]; off = lo
    else:
        off = 0
    d = np.linalg.norm(np.diff(roi, axis=0), axis=1)
    border = ((roi < 0.1) | (roi > 0.9)).any(1).mean()
    h, _, _ = np.histogram2d(roi[:, 0], roi[:, 1], bins=[4, 7], range=[[0, 1], [0, 1]])
    p = np.sort(h.ravel())[::-1] / h.sum()
    cells80 = int(np.searchsorted(np.cumsum(p), 0.8) + 1)
    out = {"n": len(roi), "paso_med": float(np.median(d)), "quieta": float((d < 1e-6).mean()), "saltos": float((d > 0.25).mean()),
           "borde": float(border), "celdas80": cells80}
    if gt is not None and len(gt):
        rows = np.round(gt * fps / stride).astype(int) - off
        rows = rows[(rows > 12) & (rows < len(roi) - 12)]
        near = np.zeros(len(d), bool)
        for r in rows:
            near[max(r - 12, 0): r + 12] = True
        out["paso_evento"] = float(np.median(d[near])) if near.any() else None
        out["paso_fondo"] = float(np.median(d[~near])) if (~near).any() else None
        out["quieta_evento"] = float((d[near] < 1e-6).mean()) if near.any() else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["AdaSpot_big", "AdaSpot_small"])
    ap.add_argument("--out", type=Path, default=ROOT / "output/radiografia/adaspot_roi_dinamica.md")
    a = ap.parse_args()
    L = ["# Dinámica de la RoI de AdaSpot por conjunto (`scripts/benchmark/adaspot_roi_dinamica.py`)", "",
         "Centro de la RoI del selector de saliencia, fila a fila (12,5 fps), en fracción del fotograma. «Paso» = distancia entre filas consecutivas "
         "(mediana); «quieta» = % de filas sin moverse; «saltos» = % de pasos > 0,25; «borde» = % del tiempo con el centro a < 0,1 de un borde; "
         "«celdas 80 %» = celdas de una rejilla 4×7 que acumulan el 80 % del tiempo (28 = uniforme, 1 = clavada). «Evento / fondo» = paso mediano "
         "a ±1 s de un evento anotado frente al resto.", ""]
    for m in a.models:
        rows = []
        for name, (stem, kind) in SETS.items():
            p = stem.with_name(f"{stem.name}.tdeed.{m}.npz")
            if not p.exists():
                continue
            z = np.load(p, allow_pickle=True)
            if "roi_used" not in z.files:
                continue
            fps = float(z["fps"]) if "fps" in z.files else 25.0
            if kind in AMATEUR and AMATEUR[kind][3]:
                fps = AMATEUR[kind][3]
            span = AMATEUR[kind][2] if kind in AMATEUR else None
            s = stats(z["roi_used"], fps, int(z["stride"]), gt_times(kind, stem), span)
            f = lambda k: ("—" if s.get(k) is None else f"{100 * s[k]:.0f}")
            pe = "—" if s.get("paso_evento") is None else f"{s['paso_evento']:.3f}"
            pf = "—" if s.get("paso_fondo") is None else f"{s['paso_fondo']:.3f}"
            rows.append(f"| {name} | {s['n']} | {s['paso_med']:.3f} | {f('quieta')} | {f('saltos')} | {f('borde')} | {s['celdas80']} | "
                        f"{pe} / {pf} | {f('quieta_evento')} |")
        L += [f"## `{m}`", "", "| Conjunto | Filas | Paso mediano | Quieta % | Saltos % | Borde % | Celdas 80 % | Paso evento / fondo | Quieta en evento % |",
              "|---|---|---|---|---|---|---|---|---|"] + rows + [""]
    a.out.write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
