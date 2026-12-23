"""Afinado de AdaSpot (fase 1) con las etiquetas unificadas de `build_labels.py`, igual que `train_fase1.py` para T-DEED.

Parte de `SoccerNetBall_big` (o `_small`), lee los clips del vídeo al vuelo (`fase1_data.read_clip`: 100 fotogramas a paso 2,
796x448) y entrena las tres cabezas de AdaSpot (final, alta y baja resolución, media de las tres pérdidas como en su
`epoch()`) con la pérdida de conjunto de la fase 1 (`−log Σ_{c∈targets} p_c`), un solo fotograma positivo por evento
(`--radi 0`, como en su entrenamiento) y las 10 clases de AdaSpot (SN-BAS sin libre directo ni gol: los eventos que solo
sean de esas dos clases no dan gradiente). El selector de RoI no tiene gradiente (como en el original).

Salida: `models/adaspot/weights/<NOMBRE>-1/{checkpoint_best.pt,last.pt,hist.json,args.json}` y una copia de la config base
en `models/adaspot/repo/config/SoccerNetBall/<NOMBRE>.json`, para que `scripts/benchmark/adaspot_scores.py --model <NOMBRE>`
lo cargue sin más. Una GPU (`--gpus 0`) o DDP (`torchrun --nproc_per_node=2 -m scripts.spotter_tv.train_adaspot ...`).
Prueba de humo (VRAM y s/clip): `--smoke`.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections import Counter

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.optim.lr_scheduler import ChainedScheduler, CosineAnnealingLR, LinearLR
from torch.utils.data import DataLoader

from scripts.spotter_tv.fase1_data import BAS, CLIP_LEN, N_BAS, ROOT, ClipSampler, Corpus, FixedClips, parse_mix

REPO = ROOT / "models/adaspot/repo"
WEIGHTS = ROOT / "models/adaspot/weights"
sys.path.insert(0, str(REPO))
os.chdir(REPO)  # el repo carga config/ y data/*/class.txt con rutas relativas
import inference as ada_inf  # noqa: E402
from model.model import AdaSpot  # noqa: E402
from util.dataset import load_classes  # noqa: E402
from util.io import load_json  # noqa: E402

ADA = load_classes("data/soccernetball/class.txt")  # nombre -> 1..10
ADA_NAMES = ["background"] + sorted(ADA, key=ADA.get)
N_ADA = len(ADA) + 1
# columna de AdaSpot -> índice de la máscara BAS (13) de fase1_data
MAP = torch.tensor([0] + [BAS[n] for n in ADA_NAMES[1:]])
REC_RADI = 4  # ventana (±fotogramas a paso 2) del recall@0,5 de validación, igual que en train_fase1


def log(*a):
    print(*a, flush=True)


def build_model(base: str, device: int):
    config = load_json(f"config/SoccerNetBall/{base}.json")
    args = ada_inf.update_args(argparse.Namespace(model_name=base, seed=1), config)
    model = AdaSpot(device=torch.device(f"cuda:{device}"), args_model=args.model, args_training=args.training,
                    classes=load_classes("data/soccernetball/class.txt"), elements=None)
    return model, args


def to_ada(batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Máscara (B, T, 11) y pesos (B, T) para AdaSpot a partir de la máscara BAS (B, T, 13); sin clase posible -> peso 0."""
    allowed = batch["allowed"][..., MAP].cuda(non_blocking=True)
    w = batch["w"].cuda(non_blocking=True) * (allowed.sum(-1) > 0)
    return allowed, w


def set_loss(logits: torch.Tensor, allowed: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    logp = F.log_softmax(logits.float(), -1)
    ll = torch.logsumexp(logp + torch.log(allowed.clamp_min(1e-12)), -1)  # log Σ_{c permitidas} p_c
    return -(ll * w).sum() / w.sum().clamp_min(1.0)


def losses(out: dict, allowed: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Media de las cabezas presentes (final, alta y baja resolución), como `AdaSpot.epoch`."""
    parts = {"final": set_loss(out["im_feat"], allowed, w)}
    for key, name in (("im_feat_highres", "hr"), ("im_feat_lowres", "lr")):
        if key in out:
            parts[name] = set_loss(out[key], allowed, w)
    return sum(parts.values()) / len(parts), parts


def validate(par, net, val_dl, ddp: bool):
    """Pérdida media de validación por cabeza y recall@0,5 a ±4 fotogramas por clase de AdaSpot."""
    net.eval()
    sums = torch.zeros(4, dtype=torch.float64, device="cuda")  # final, hr, lr, nº de lotes
    hit = torch.zeros(N_ADA, dtype=torch.float64, device="cuda"); tot = torch.zeros_like(hit)
    with torch.no_grad():
        for batch in val_dl:
            allowed, w = to_ada(batch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = par(batch["frame"].cuda(non_blocking=True).float(), inference=True)  # sin aumentos; las cabezas auxiliares salen igual
            _, parts = losses(o, allowed, w)
            sums += torch.tensor([parts["final"].item(), parts.get("hr", torch.zeros(())).item(),
                                  parts.get("lr", torch.zeros(())).item(), 1.0], dtype=torch.float64, device="cuda")
            p = F.softmax(o["im_feat"].float(), -1)[:, CLIP_LEN // 2 - REC_RADI: CLIP_LEN // 2 + REC_RADI + 1]
            tgt = batch["center_targets"][..., MAP].cuda()
            for b in range(tgt.shape[0]):
                if tgt[b, 1:].sum() == 0:
                    continue
                c = int(tgt[b].argmax())
                tot[c] += 1
                hit[c] += float((p[b] * tgt[b]).sum(-1).max() >= 0.5)
    if ddp:
        dist.all_reduce(sums); dist.all_reduce(hit); dist.all_reduce(tot)
    vf, vh, vl, vn = sums.tolist()
    vn = max(vn, 1)
    rec = {ADA_NAMES[i]: round(hit[i].item() / tot[i].item(), 2) for i in range(1, N_ADA) if tot[i] > 0}
    k = 1 + (vh > 0) + (vl > 0)
    return {"final": vf / vn, "hr": vh / vn, "lr": vl / vn}, (vf + vh + vl) / vn / k, rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--base", default="SoccerNetBall_big", help="config y pesos de partida (SoccerNetBall_big | _small)")
    ap.add_argument("--init", default=None, help="checkpoint inicial (por defecto el de --base)")
    ap.add_argument("--sources", nargs="+", default=["snbas", "footpass", "soccertrack"])
    ap.add_argument("--mix", default="footpass=0.5,snbas=0.33,soccertrack=0.17")
    ap.add_argument("--val-sources", nargs="+", default=None,
                    help="fuentes de validación (por defecto las de --sources); p. ej. sin snv2 para elegir el checkpoint igual que sin él")
    ap.add_argument("--p-event", type=float, default=0.6)
    ap.add_argument("--radi", type=int, default=0, help="fotogramas positivos a cada lado del evento (AdaSpot: 0)")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--clips-per-epoch", type=int, default=4000)
    ap.add_argument("--val-clips", type=int, default=400)
    ap.add_argument("--batch", type=int, default=4, help="clips por paso del optimizador")
    ap.add_argument("--per-step", type=int, default=0, help="clips por pasada (se reparten entre las GPU); 0 = nº de GPU")
    ap.add_argument("--grad-ckpt", action="store_true", help="checkpointing de gradiente en los backbones si lo admiten")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--eval-first", action="store_true", help="mide la validación del checkpoint inicial (época -1)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="40 clips, 1 época, 16 de validación: mide VRAM y s/clip")
    a = ap.parse_args()
    if a.smoke:
        a.epochs, a.clips_per_epoch, a.val_clips, a.warmup = 1, 40, 16, 0

    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank, world, device = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    else:
        rank, world, device = 0, 1, int(a.gpus.split(",")[0])
    torch.cuda.set_device(device)
    main_proc = rank == 0
    per_step = a.per_step or world
    bs = max(per_step // world, 1)
    acc_grad = max(a.batch // (bs * world), 1)

    t0 = time.time()
    train_c = Corpus(a.sources, {"train"})
    val_c = Corpus(a.val_sources or a.sources, {"valid"})
    if main_proc:
        log(f"train: {train_c.summary()}\nvalid: {val_c.summary()}  ({time.time() - t0:.0f} s); {world} GPU, "
            f"{bs} clip/pasada/GPU, acumulación {acc_grad} -> {bs * world * acc_grad} clips por paso; clases AdaSpot {N_ADA - 1}")
    train_ds = ClipSampler(train_c, a.clips_per_epoch, parse_mix(a.mix), a.p_event, a.seed, rank, world, radi=a.radi)
    val_ds = FixedClips(val_c, a.val_clips, a.seed, rank, world, radi=a.radi)
    # sin workers persistentes, para que vean el `train_ds.epoch` de cada época (§7.45 §5)
    train_dl = DataLoader(train_ds, batch_size=bs, shuffle=False, num_workers=a.workers, pin_memory=True,
                          persistent_workers=False, prefetch_factor=4 if a.workers else None, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=min(a.workers, 6), pin_memory=True)

    model, args = build_model(a.base, device)
    out = WEIGHTS / f"{a.name}-1"
    out.mkdir(parents=True, exist_ok=True)
    cfg_dst = REPO / "config/SoccerNetBall" / f"{a.name}.json"
    if main_proc and not cfg_dst.exists():
        shutil.copy(REPO / "config/SoccerNetBall" / f"{a.base}.json", cfg_dst)
    hist, best, start_epoch = [], float("inf"), 0
    init = a.init or str(WEIGHTS / f"{a.base}-1" / "checkpoint_best.pt")
    if a.resume and (out / "hist.json").exists() and (out / "last.pt").exists():
        hist = json.load(open(out / "hist.json"))
        start_epoch = max(h["epoch"] for h in hist) + 1
        best = min(h["val_loss"] for h in hist)
        init = str(out / "last.pt")
    state = torch.load(init, map_location="cpu", weights_only=False)
    try:
        model.load(state)
    except RuntimeError as e:  # p. ej. checkpoint guardado sin la cabeza auxiliar de alta resolución
        log(f"carga no estricta: {str(e)[:200]}")
        model.load(state, strict=False)
    if main_proc:
        log(f"pesos iniciales: {init}; época inicial {start_epoch}; cabezas auxiliares hr={getattr(model._model, 'highres_loss', None)} "
            f"lr={getattr(model._model, 'lowres_loss', None)}")
    net = model._model.cuda()
    if a.grad_ckpt:
        for name in ("lowres_backbone", "highres_backbone"):
            m = getattr(net, name, None)
            if hasattr(m, "set_grad_checkpointing"):
                m.set_grad_checkpointing(True)
            elif main_proc:
                log(f"{name}: sin set_grad_checkpointing; se entrena sin checkpointing")
    par = torch.nn.parallel.DistributedDataParallel(net, device_ids=[device], find_unused_parameters=True) if ddp else net
    optimizer, _ = model.get_optimizer({"lr": a.lr})
    steps = max(len(train_dl) // acc_grad, 1)
    sched = ChainedScheduler([LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=max(a.warmup * steps, 1)),
                              CosineAnnealingLR(optimizer, max(steps * (a.epochs - a.warmup), 1))])
    for _ in range(start_epoch * steps):
        sched.step()
    if main_proc:
        json.dump(vars(a), open(out / "args.json", "w"), indent=1)
    if a.eval_first and start_epoch == 0:
        t1 = time.time()
        val, val_loss, rec = validate(par, net, val_dl, ddp)
        hist.append({"epoch": -1, "train": {}, "val": val, "val_loss": val_loss, "recall05": rec, "lr": a.lr, "min_train": 0.0})
        if main_proc:
            json.dump(hist, open(out / "hist.json", "w"), indent=1)
            log(f"[base] val {val_loss:.3f} (final {val['final']:.3f} hr {val['hr']:.3f} lr {val['lr']:.3f}) | recall@0,5 ±4: {rec} | "
                f"{(time.time() - t1) / 60:.1f} min")

    for epoch in range(start_epoch, a.epochs):
        train_ds.epoch = epoch
        net.train(); t0 = time.time(); acc = Counter(); n = 0
        optimizer.zero_grad(set_to_none=True)
        for i, batch in enumerate(train_dl):
            allowed, w = to_ada(batch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = par(batch["frame"].cuda(non_blocking=True).float(), inference=False)
            loss, parts = losses(o, allowed, w)
            (loss / acc_grad).backward()
            if (i + 1) % acc_grad == 0:
                optimizer.step(); sched.step(); optimizer.zero_grad(set_to_none=True)
            for k, v in parts.items():
                acc[k] += v.item()
            n += 1
            if main_proc and (i + 1) % 100 == 0:
                log(f"  [{epoch}] clip {(i + 1) * bs * world}/{a.clips_per_epoch}: " + " ".join(f"{k} {acc[k] / n:.3f}" for k in acc)
                    + f" | {(time.time() - t0) / ((i + 1) * bs):.2f} s/clip | VRAM {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")
        t_train = (time.time() - t0) / 60
        t1 = time.time()
        val, val_loss, rec = validate(par, net, val_dl, ddp)
        is_best = val_loss < best
        best = min(best, val_loss)
        hist.append({"epoch": epoch, "train": {k: acc[k] / max(n, 1) for k in acc}, "val": val, "val_loss": val_loss,
                     "recall05": rec, "lr": optimizer.param_groups[0]["lr"], "min_train": t_train})
        if main_proc:
            torch.save(model.state_dict(), out / "last.pt")
            if is_best:
                torch.save(model.state_dict(), out / "checkpoint_best.pt")
            json.dump(hist, open(out / "hist.json", "w"), indent=1)
            log(f"[época {epoch}] train " + " ".join(f"{k} {acc[k] / max(n, 1):.3f}" for k in acc)
                + f" | val {val_loss:.3f}{' (mejor)' if is_best else ''} | recall@0,5 ±4: {rec} | {t_train:.1f} min entreno, "
                f"{(time.time() - t1) / 60:.1f} min val | VRAM pico {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")
    if main_proc:
        log(f"FIN: mejor pérdida val {best:.3f} -> {out / 'checkpoint_best.pt'}")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
