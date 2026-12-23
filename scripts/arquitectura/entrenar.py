"""Entrena un spotter de arquitectura nueva (`modelo.SpotterArq`) con la receta de datos de la fase 1 (`fase1_data.py`:
clips al vuelo, mezcla por fuente, pérdida de conjunto, desplazamiento con la convención de T-DEED).

Diferencias con `scripts/spotter_tv/train_fase1.py`: el backbone se elige (`--arch x3d_m | rny008_gsf | rny016_gsf |
rny032_gsf`) y parte de ImageNet / Kinetics; la parte temporal y las cabezas parten de `challenge2` (`--init-tdeed`), y el
checkpoint se guarda en `models/arquitectura/<NOMBRE>/` con `args.json` para que `puntuar.py` lo reconstruya.

Uso (contenedor, cwd /app):
  python -m scripts.arquitectura.entrenar ARQ_x3dm --arch x3d_m --gpus 0 --epochs 5 --clips-per-epoch 4000 --batch 4 --workers 6
  torchrun --nproc_per_node=2 -m scripts.arquitectura.entrenar ARQ_x3dm --arch x3d_m --epochs 5     # DDP
  python -m scripts.arquitectura.entrenar humo --arch x3d_m --smoke --gpus 0                         # 40 clips
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.optim.lr_scheduler import ChainedScheduler, CosineAnnealingLR, LinearLR
from torch.utils.data import DataLoader

from scripts.arquitectura.backbones import FRAMES_PER_TOKEN
from scripts.arquitectura.modelo import CHALLENGE2, SpotterArq
from scripts.spotter_tv import fase1_data
from scripts.spotter_tv.fase1_data import (BAS, CLIP_LEN, FG_WEIGHT, N_BAS, N_SN, RADI, ROOT, ClipSampler, Corpus,
                                           FixedClips, parse_mix)

OUT_ROOT = ROOT / "models/arquitectura"


def read_clip_dense(path, start: int, fps: float, k: int = 2):
    """Como `fase1_data.read_clip` pero devuelve CLIP_LEN·k fotogramas consecutivos (paso 1) desde `start`: el tallo del backbone
    los reduce a CLIP_LEN tokens a paso k, así que los objetivos (`clip_targets`, a paso STRIDE) no cambian."""
    import av
    import cv2
    out = []
    n = CLIP_LEN * k
    with av.open(str(path)) as c:
        st = c.streams.video[0]
        st.thread_type = "AUTO"
        tb = st.time_base
        c.seek(int(start / fps / tb), stream=st, backward=True, any_frame=False)
        for f in c.decode(st):
            i = int(round(float(f.pts * tb) * fps))
            if i < start:
                continue
            out.append(cv2.resize(f.to_ndarray(format="rgb24"), (fase1_data.W, fase1_data.H)))
            if len(out) >= n:
                break
    if not out:
        out.append(np.zeros((fase1_data.H, fase1_data.W, 3), np.uint8))
    while len(out) < n:
        out.append(out[-1])
    return np.stack(out)


def losses(out: dict, batch: dict, sn_weight: torch.Tensor):
    """Igual que train_fase1.losses: pérdida de conjunto en BAS, CE en SN solo con clips de SN-v2, MSE del desplazamiento."""
    logits, displ = out["im_feat"].float(), out["displ_feat"].float()
    bas, sn = logits[..., :N_BAS], logits[..., N_BAS:]
    allowed, w = batch["allowed"].cuda(non_blocking=True), batch["w"].cuda(non_blocking=True)
    logp = F.log_softmax(bas, -1)
    ll = torch.logsumexp(logp + torch.log(allowed.clamp_min(1e-12)), -1)
    l_bas = -(ll * w).sum() / w.sum().clamp_min(1.0)
    sn_t = batch["sn"].cuda(non_blocking=True)
    if (sn_t >= 0).any():
        l_sn = F.cross_entropy(sn.reshape(-1, N_SN), sn_t.reshape(-1), weight=sn_weight, ignore_index=-100)
    else:
        l_sn = sn.sum() * 0.0
    l_d = F.mse_loss(displ, batch["displ"].cuda(non_blocking=True))
    return l_bas, l_sn, l_d


def validate(par, net, val_dl, sn_weight, ddp):
    net.eval()
    sums = torch.zeros(4, dtype=torch.float64, device="cuda")
    hit_t = torch.zeros(N_BAS, dtype=torch.float64, device="cuda"); tot_t = torch.zeros_like(hit_t)
    with torch.no_grad():
        for batch in val_dl:
            with torch.autocast("cuda", dtype=torch.float16):
                o = par(batch["frame"].cuda(non_blocking=True))
            l_bas, l_sn, l_d = losses(o, batch, sn_weight)
            sums += torch.tensor([l_bas.item(), l_sn.item(), l_d.item(), 1.0], dtype=torch.float64, device="cuda")
            p = F.softmax(o["im_feat"].float()[..., :N_BAS], -1)[:, CLIP_LEN // 2 - RADI: CLIP_LEN // 2 + RADI + 1]
            tgt = batch["center_targets"].cuda()
            for b in range(tgt.shape[0]):
                if tgt[b].sum() == 0:
                    continue
                c = int(tgt[b].argmax())
                tot_t[c] += 1
                hit_t[c] += float((p[b] * tgt[b]).sum(-1).max() >= 0.5)
    if ddp:
        dist.all_reduce(sums); dist.all_reduce(hit_t); dist.all_reduce(tot_t)
    vb, vs, vd, vn = sums.tolist()
    vn = max(vn, 1)
    rec = {name: round(hit_t[i].item() / tot_t[i].item(), 2) for name, i in BAS.items() if tot_t[i] > 0}
    return {"bas": vb / vn, "sn": vs / vn, "displ": vd / vn}, (vb + vs + vd) / vn, rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--arch", default="x3d_m")
    ap.add_argument("--sources", nargs="+", default=["snbas", "footpass", "soccertrack"])
    ap.add_argument("--mix", default="footpass=0.5,snbas=0.33,soccertrack=0.17")
    ap.add_argument("--p-event", type=float, default=0.6)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--clips-per-epoch", type=int, default=4000)
    ap.add_argument("--val-clips", type=int, default=400)
    ap.add_argument("--batch", type=int, default=4, help="clips por paso del optimizador")
    ap.add_argument("--per-step", type=int, default=1, help="clips por pasada y GPU")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-temporal", type=float, default=None, help="lr de la parte preentrenada de T-DEED (por defecto lr/2)")
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--init-tdeed", default=str(CHALLENGE2), help="'none' = parte temporal y cabezas al azar")
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--eval-first", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="40 clips, 1 época, 16 de validación: VRAM y s/clip")
    a = ap.parse_args()
    if a.smoke:
        a.epochs, a.clips_per_epoch, a.val_clips, a.warmup = 1, 40, 16, 0
    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        dist.init_process_group("nccl")
        rank, world, device = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    else:
        rank, world, device = 0, 1, int(a.gpus.split(",")[0])
    main_proc = rank == 0
    log = lambda *s: print(*s, flush=True) if main_proc else None
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = True
    a.acc_grad = max(a.batch // (a.per_step * world), 1)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

    k = FRAMES_PER_TOKEN.get(a.arch, 1)
    if k > 1:  # las variantes «_25» leen 200 fotogramas a paso 1; los muestreadores llaman a fase1_data.read_clip por su nombre global
        fase1_data.read_clip = lambda path, start, fps: read_clip_dense(path, start, fps, k)
    t0 = time.time()
    train_c = Corpus(a.sources, {"train"})
    val_c = Corpus(a.sources, {"valid"})
    log(f"train: {train_c.summary()}\nvalid: {val_c.summary()}  ({time.time() - t0:.0f} s); {world} GPU, "
        f"{a.per_step} clip/pasada/GPU, acumulación {a.acc_grad} -> {a.per_step * world * a.acc_grad} clips por paso")
    train_ds = ClipSampler(train_c, a.clips_per_epoch, parse_mix(a.mix), a.p_event, a.seed, rank, world)
    val_ds = FixedClips(val_c, a.val_clips, a.seed, rank, world)
    # sin workers persistentes, para que vean el `train_ds.epoch` de cada época (§7.45 §5)
    train_dl = DataLoader(train_ds, batch_size=a.per_step, shuffle=False, num_workers=a.workers, pin_memory=True,
                          persistent_workers=False, prefetch_factor=4 if a.workers else None, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=a.per_step, shuffle=False, num_workers=min(a.workers, 6), pin_memory=True)

    out = OUT_ROOT / a.name
    out.mkdir(parents=True, exist_ok=True)
    net = SpotterArq(a.arch, clip_len=CLIP_LEN, grad_ckpt=not a.no_grad_ckpt, pretrained=True)
    if a.init_tdeed != "none":
        net.init_from_tdeed(Path(a.init_tdeed))
    log(net.stats())
    hist, best, start_epoch = [], float("inf"), 0
    if a.resume and (out / "hist.json").exists() and (out / "last.pt").exists():
        hist = json.load(open(out / "hist.json"))
        start_epoch = max(h["epoch"] for h in hist) + 1
        best = min(h["val_loss"] for h in hist)
        net.load_state_dict(torch.load(out / "last.pt", map_location="cpu"))
        log(f"reanudado desde {out / 'last.pt'}, época inicial {start_epoch}")
    net = net.cuda()
    par = torch.nn.parallel.DistributedDataParallel(net, device_ids=[device], find_unused_parameters=False) if ddp else net
    lr_t = a.lr_temporal if a.lr_temporal is not None else a.lr / 2
    new = [p for n, p in net.named_parameters() if n.startswith(("backbone.", "proj."))]
    old = [p for n, p in net.named_parameters() if not n.startswith(("backbone.", "proj."))]
    optimizer = torch.optim.AdamW([{"params": new, "lr": a.lr}, {"params": old, "lr": lr_t}], weight_decay=a.wd)
    scaler = torch.amp.GradScaler("cuda")
    steps = max(len(train_dl) // a.acc_grad, 1)
    sched = ChainedScheduler([LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=max(a.warmup * steps, 1)),
                              CosineAnnealingLR(optimizer, max(steps * (a.epochs - a.warmup), 1))])
    for _ in range(start_epoch * steps):
        sched.step()
    sn_weight = torch.tensor([1.0] + [FG_WEIGHT] * (N_SN - 1)).cuda()
    if main_proc:
        json.dump({**vars(a), "clip_len": CLIP_LEN, "n_layers": 2, "sgp_ks": 9, "sgp_r": 4},
                  open(out / "args.json", "w"), indent=1)
    if a.eval_first and start_epoch == 0:
        t1 = time.time()
        val, val_loss, rec = validate(par, net, val_dl, sn_weight, ddp)
        hist.append({"epoch": -1, "train": {}, "val": val, "val_loss": val_loss, "recall05": rec, "lr": a.lr, "min_train": 0.0})
        if main_proc:
            json.dump(hist, open(out / "hist.json", "w"), indent=1)
        log(f"[base] val {val_loss:.3f} (bas {val['bas']:.3f} sn {val['sn']:.3f} displ {val['displ']:.3f}) | recall@0,5 ±4: {rec} | "
            f"{(time.time() - t1) / 60:.1f} min")

    for epoch in range(start_epoch, a.epochs):
        train_ds.epoch = epoch
        net.train(); t0 = time.time(); acc = Counter(); n = 0
        optimizer.zero_grad(set_to_none=True)
        for i, batch in enumerate(train_dl):
            with torch.autocast("cuda", dtype=torch.float16):
                o = par(batch["frame"].cuda(non_blocking=True), augment=not a.no_augment)
            l_bas, l_sn, l_d = losses(o, batch, sn_weight)
            loss = (l_bas + l_sn + l_d) / a.acc_grad
            scaler.scale(loss).backward()
            if (i + 1) % a.acc_grad == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True); sched.step()
            acc["bas"] += l_bas.item(); acc["sn"] += l_sn.item(); acc["displ"] += l_d.item(); n += 1
            if a.smoke or (i + 1) % 100 == 0:
                log(f"  [{epoch}] clip {(i + 1) * a.per_step * world}/{a.clips_per_epoch}: bas {acc['bas'] / n:.3f} sn {acc['sn'] / n:.3f} "
                    f"displ {acc['displ'] / n:.3f} | {(time.time() - t0) / ((i + 1) * a.per_step * world):.2f} s/clip | VRAM "
                    f"{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")
        t_train = time.time() - t0
        t1 = time.time()
        val, val_loss, rec = validate(par, net, val_dl, sn_weight, ddp)
        better = val_loss < best; best = min(best, val_loss)
        hist.append({"epoch": epoch, "train": {k: v / max(n, 1) for k, v in acc.items()}, "val": val,
                     "val_loss": val_loss, "recall05": rec, "lr": optimizer.param_groups[0]["lr"], "min_train": t_train / 60})
        if main_proc:
            json.dump(hist, open(out / "hist.json", "w"), indent=1)
            torch.save(net.state_dict(), out / "last.pt")
            if better:
                torch.save(net.state_dict(), out / "checkpoint_best.pt")
        log(f"[época {epoch}] train bas {acc['bas'] / max(n, 1):.3f} sn {acc['sn'] / max(n, 1):.3f} displ {acc['displ'] / max(n, 1):.3f} | "
            f"val {val_loss:.3f}{' (mejor)' if better else ''} | recall@0,5 ±4: {rec} | {t_train / 60:.1f} min entreno, "
            f"{(time.time() - t1) / 60:.1f} min val | VRAM pico {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")
    log(f"FIN: mejor pérdida val {best:.3f} -> {out / 'checkpoint_best.pt'}")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
