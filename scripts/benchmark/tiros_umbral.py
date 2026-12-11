"""Barrido de umbral para la clase SHOT en Vandalia y La Roca: TP / FP / FN a ±0,5 s por modelo (usa eval_gt_prf)."""
import sys
from pathlib import Path
import numpy as np
from scripts.benchmark.eval_gt_prf import load_gt, load_cache, peaks, counts_at
MATCHES = {
    "Vandalia": ("backend/storage/videos/44ce7cc16ec49134/source.mp4", "backend/storage/outputs/3905c2d4ba0500a8/full/review/ground_truth_00m00-91m23.csv", (2762.0, 5484.0), 29.97002997),
    "La Roca": ("backend/storage/videos/95cc859503cca46f/source.mp4", "backend/storage/outputs/1282a31e4856133b/full/review/ground_truth_00m00-107m26.csv", (194.0, 3193.0), 30.0),
}
models = sys.argv[1:]
thrs = [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6]
for name, (video, gt_csv, span, fps) in MATCHES.items():
    rows, span = load_gt(Path(gt_csv), span)
    gt = {"SHOT": np.array([r["t"] for r in rows if r["cls"] == "SHOT"])}
    print(f"== {name}: {len(gt['SHOT'])} tiros | TP/FP por umbral " + " ".join(f"{t:>6}" for t in thrs))
    for m in models:
        c = load_cache(Path(video).with_name(f"source.tdeed.{m}.npz"), fps)
        pk = peaks(c.probs, list(c.classes), c.stride, c.fps, span)
        cells = []
        for t in thrs:
            tp, fp, fn = counts_at(gt, pk, ["SHOT"], t, 0.5)["SHOT"]
            cells.append(f"{tp:>2}/{fp:<3}")
        print(f"  {m:24s} " + " ".join(cells))
