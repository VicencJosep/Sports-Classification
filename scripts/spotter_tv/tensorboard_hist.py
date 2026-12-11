"""Curvas de los entrenamientos de la fase 1 en TensorBoard, sin tocar el entrenador: lee `models/tdeed/<run>/hist.json`
(una fila por época: pérdidas de entrenamiento y validación, recall@0,5 por clase, lr) y las líneas «[época] clip N/M:
bas … sn … displ …» de `output/spotter_tv/<run>.log` (pérdida de entrenamiento cada 100 clips) y escribe los escalares en
`output/spotter_tv/tb/<run>/`. Con --watch repite cada 5 min añadiendo solo lo nuevo.

Uso (contenedor, cwd /app):
    python -m scripts.spotter_tv.tensorboard_hist --runs SNB_tv1 --watch &
    tensorboard --logdir output/spotter_tv/tb --port 6006 --bind_all
y en el navegador http://<servidor>:6006 (el contenedor va con red de host; desde fuera, túnel ssh -L 6006:localhost:6006).

Escalares: train/bas, train/sn, train/displ (por clip, paso = clips vistos), epoch/train_*, epoch/val_* y epoch/val_loss
(paso = época), recall05/<clase> y lr.
"""
import argparse
import json
import re
import time
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

ROOT = Path("/app")
LINE = re.compile(r"^\s*\[(\d+)\] clip (\d+)/(\d+): bas ([\d.]+) sn ([\d.]+) displ ([\d.]+)")


def update(run: str, writers: dict, done: dict) -> None:
    out = ROOT / "output/spotter_tv/tb" / run
    out.mkdir(parents=True, exist_ok=True)
    w = writers.setdefault(run, SummaryWriter(str(out)))
    st = done.setdefault(run, {"epochs": 0, "lines": 0})
    log = ROOT / "output/spotter_tv" / f"{run}.log"
    if log.exists():
        lines = log.read_text(errors="ignore").splitlines()
        for ln in lines[st["lines"]:]:
            m = LINE.match(ln)
            if m:
                ep, n, per_epoch, bas, sn, displ = int(m[1]), int(m[2]), int(m[3]), float(m[4]), float(m[5]), float(m[6])
                step = ep * per_epoch + n
                w.add_scalar("train/bas", bas, step); w.add_scalar("train/sn", sn, step); w.add_scalar("train/displ", displ, step)
        st["lines"] = len(lines)
    hist = ROOT / "models/tdeed" / run / "hist.json"
    if hist.exists():
        rows = json.loads(hist.read_text())
        for h in rows[st["epochs"]:]:
            e = h["epoch"]
            for k, v in h["train"].items():
                w.add_scalar(f"epoch/train_{k}", v, e)
            for k, v in h["val"].items():
                w.add_scalar(f"epoch/val_{k}", v, e)
            w.add_scalar("epoch/val_loss", h["val_loss"], e)
            w.add_scalar("lr", h["lr"], e)
            for k, v in h.get("recall05", {}).items():
                w.add_scalar(f"recall05/{k.replace(' ', '_')}", v, e)
        st["epochs"] = len(rows)
    w.flush()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=["SNB_tv1"])
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--every", type=int, default=300, help="segundos entre lecturas con --watch")
    a = ap.parse_args()
    writers, done = {}, {}
    while True:
        for r in a.runs:
            update(r, writers, done)
        if not a.watch:
            break
        time.sleep(a.every)


if __name__ == "__main__":
    main()
