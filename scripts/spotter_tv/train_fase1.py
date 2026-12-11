"""Entrenador de la fase 1: afina T-DEED (checkpoint SoccerNetBall_challenge2, doble cabeza BAS 12 + SoccerNet 17) con las
etiquetas unificadas de build_labels.py (SN-BAS, SoccerNet-v2, FOOTPASS, SoccerTrack v2) leyendo los clips del vídeo al
vuelo con PyAV (0,3-0,8 s por clip de 100 frames; sin frames en disco: SoccerNet-v2 serían 67 M de JPG).

Receta («cada dataset solo enseña lo que anota»):
- Clip = 100 frames a paso 2 (8 s) a 796x448, como el modelo base. Cada clip sale de una fuente elegida con --mix (p. ej.
  snv2=0.4,footpass=0.3,snbas=0.2,soccertrack=0.1); con probabilidad --p-event está centrado (con azar) en un evento,
  elegido con peso ∝ peso del evento / √(frecuencia de su clase en la fuente); si no, en un instante al azar.
- Etiquetas densas con desplazamiento como T-DEED: los frames a ≤ 4 del evento llevan su conjunto de objetivos y la
  distancia al evento.
- Pérdida de conjunto en la cabeza BAS: frame con evento → −w·log Σ_{c∈objetivos} p_c; frame sin evento → −log(p_fondo +
  Σ_{c no completas en la fuente} p_c), así las clases que la fuente no anota no se castigan; «ignorar» (no visible en
  SN-v2) → peso 0; los frames con evento pesan fg_weight (5), como la CE ponderada del repo. MSE del desplazamiento.
- Cabeza SoccerNet (17): solo con clips de SoccerNet-v2 (sn_label, CE con «ignorar»); las demás fuentes no la tocan. El
  checkpoint resultante lo lee core/ball_spotting.py tal cual (añadir el nombre a _CONFIG_OF).
- Validación por época sobre clips fijos de las particiones «valid» (FOOTPASS val, Middlesbrough, SoccerTrack valid y
  --val-games partidos de SN-v2 valid): pérdida (criterio del mejor checkpoint) y, en los clips centrados en evento, recall
  al umbral 0,5 a ±4 frames por clase. La mAP sobre vídeo entero se mide aparte (core.ball_spotting + eval_gt_prf).
- Varias GPU con DDP (`torchrun --nproc_per_node=2`): cada proceso muestrea sus clips y evalúa su parte de la validación;
  --batch son los clips por paso del optimizador sumando GPU (DataParallel da un acceso ilegal a memoria en el GSF).
  Checkpointing de gradiente en el backbone: 12 GB de VRAM por clip (18,7 sin él). Reanudable (--resume).

Uso (contenedor, cwd /app):
  torchrun --nproc_per_node=2 -m scripts.spotter_tv.train_fase1 SNB_tv1 --epochs 12 --clips-per-epoch 4000 --batch 4 --workers 6
  python -m scripts.spotter_tv.train_fase1 humo --smoke --gpus 0   # una GPU, 40 clips, 1 época: VRAM y s/clip
Salida: models/tdeed/<NOMBRE>/{checkpoint_best.pt,last.pt,hist.json,args.json}.
"""
import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.optim.lr_scheduler import ChainedScheduler, CosineAnnealingLR, LinearLR
from torch.utils.data import DataLoader

from scripts.spotter_tv.fase1_data import (BAS, CLIP_LEN, FG_WEIGHT, LABELS, N_BAS, N_SN, RADI, ROOT, SN, SOURCES, STRIDE, TDEED,
                                           ClipSampler, Corpus, FixedClips, parse_mix)

BASE_CKPT = ROOT / "models/tdeed/SoccerNetBall_challenge2/checkpoint_best.pt"

sys.path.insert(0, str(TDEED))
os.chdir(TDEED)  # el repo carga config/ y data/*/class.txt con rutas relativas
from model.model import TDEEDModel  # noqa: E402
from util.io import load_json  # noqa: E402


# --------------------------------------------------------------------------------------------- pérdida
def losses(out: dict, batch: dict, sn_weight: torch.Tensor):
    logits, displ = out["im_feat"].float(), out["displ_feat"].float()
    bas, sn = logits[..., :N_BAS], logits[..., N_BAS:]
    allowed, w = batch["allowed"].cuda(non_blocking=True), batch["w"].cuda(non_blocking=True)
    logp = F.log_softmax(bas, -1)
    ll = torch.logsumexp(logp + torch.log(allowed.clamp_min(1e-12)), -1)  # log Σ_{c permitidas} p_c
    l_bas = -(ll * w).sum() / w.sum().clamp_min(1.0)
    sn_t = batch["sn"].cuda(non_blocking=True)
    if (sn_t >= 0).any():
        l_sn = F.cross_entropy(sn.reshape(-1, N_SN), sn_t.reshape(-1), weight=sn_weight, ignore_index=-100)
    else:
        l_sn = sn.sum() * 0.0  # toca la cabeza SN para que DDP no la vea como parámetro sin usar
    l_d = F.mse_loss(displ, batch["displ"].cuda(non_blocking=True))
    return l_bas, l_sn, l_d


def validate(par, net, val_dl, sn_weight, ddp):
    """Pérdidas medias de validación (bas, sn, displ) y recall@0,5 a ±4 frames por clase; cada proceso DDP evalúa su parte."""
    net.eval()
    sums = torch.zeros(4, dtype=torch.float64, device="cuda")  # bas, sn, displ, nº de lotes
    hit_t = torch.zeros(N_BAS, dtype=torch.float64, device="cuda"); tot_t = torch.zeros_like(hit_t)
    with torch.no_grad():
        for batch in val_dl:
            with torch.autocast("cuda", dtype=torch.float16):
                o, _ = par(batch["frame"].cuda(non_blocking=True), y=None, inference=True)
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


# --------------------------------------------------------------------------------------------- entrenamiento
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--sources", nargs="+", default=["snbas", "footpass", "soccertrack"],
                    help="sin snv2 por defecto: challenge2 ya vio sus splits train y val (decisión del usuario, 04-12)")
    ap.add_argument("--mix", default="footpass=0.5,snbas=0.33,soccertrack=0.17")
    ap.add_argument("--p-event", type=float, default=0.6)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--clips-per-epoch", type=int, default=4000)
    ap.add_argument("--val-clips", type=int, default=400)
    ap.add_argument("--val-games", type=int, default=8, help="partidos de SN-v2 valid que entran en la validación")
    ap.add_argument("--batch", type=int, default=4, help="clips por paso del optimizador")
    ap.add_argument("--per-step", type=int, default=0, help="clips por pasada (se reparten entre las GPU); 0 = nº de GPU")
    ap.add_argument("--no-grad-ckpt", action="store_true", help="sin checkpointing de gradiente en el backbone (1 clip "
                    "entrenando a 100 frames ocupa 18,7 GB sin él: no cabe en 16 GB)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--init", default=str(BASE_CKPT))
    ap.add_argument("--config", default="SoccerNetBall_challenge2",
                    help="config de T-DEED (arquitectura) del checkpoint de partida: SoccerNetBall_challenge2 = RegNetY-800MF "
                         "(challenge2, vio Stoke y Reading); SoccerNetBall_challenge1 = RegNetY-200MF (SoccerNetBall_test, limpio "
                         "en val y test). core/ball_spotting.py lo lee de args.json para la inferencia")
    ap.add_argument("--freeze-backbone", action="store_true", help="solo rama temporal y cabezas; el backbone queda en "
                    "modo eval (BatchNorm quieta) y sin checkpointing")
    ap.add_argument("--eval-first", action="store_true", help="mide la validación del checkpoint inicial (época -1)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="40 clips, 1 época, 16 de validación: mide VRAM y s/clip")
    a = ap.parse_args()
    a.labels = str(LABELS)  # carpeta de etiquetas (SPOTTER_TV_LABELS): queda en args.json
    if a.smoke:
        a.epochs, a.clips_per_epoch, a.val_clips, a.val_games, a.warmup = 1, 40, 16, 1, 0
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
    per_step = a.per_step or 1  # clips por pasada en cada GPU
    a.acc_grad = max(a.batch // (per_step * world), 1)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

    t0 = time.time()
    train_c = Corpus(a.sources, {"train"})
    val_c = Corpus(a.sources, {"valid"}, max_games={"snv2": a.val_games})
    log(f"etiquetas: {LABELS}\ntrain: {train_c.summary()}\nvalid: {val_c.summary()}  ({time.time() - t0:.0f} s); {world} GPU, "
        f"{per_step} clip/pasada/GPU, acumulación {a.acc_grad} -> {per_step * world * a.acc_grad} clips por paso")
    train_ds = ClipSampler(train_c, a.clips_per_epoch, parse_mix(a.mix), a.p_event, a.seed, rank, world)
    val_ds = FixedClips(val_c, a.val_clips, a.seed, rank, world)
    train_dl = DataLoader(train_ds, batch_size=per_step, shuffle=False, num_workers=a.workers, pin_memory=True,
                          persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=per_step, shuffle=False, num_workers=min(a.workers, 6), pin_memory=True)

    cfg = load_json(f"config/SoccerNetBall/{a.config}.json")
    args = argparse.Namespace(**cfg)
    args.crop_dim = None; args.batch_size = per_step; args.learning_rate = a.lr; args.num_epochs = a.epochs
    args.warm_up_epochs = a.warmup; args.epoch_num_frames = a.clips_per_epoch * CLIP_LEN; args.mixup = False
    args.frame_dir = args.store_dir = ""; args.store_mode = "load"; args.num_workers = a.workers
    model = TDEEDModel(args=args)
    model._model.update_pred_head([N_BAS, N_SN])
    model._num_classes = N_BAS + N_SN
    out = ROOT / "models/tdeed" / a.name
    out.mkdir(parents=True, exist_ok=True)
    hist, best, start_epoch, init = [], float("inf"), 0, a.init
    if a.resume and (out / "hist.json").exists() and (out / "last.pt").exists():
        hist = json.load(open(out / "hist.json"))
        start_epoch = max(h["epoch"] for h in hist) + 1
        best = min(h["val_loss"] for h in hist)
        init = str(out / "last.pt")
    model.load(torch.load(init, map_location=f"cuda:{device}"))
    log(f"pesos iniciales: {init}; época inicial {start_epoch}; peso de los fotogramas con evento {FG_WEIGHT:g} (fondo 1)")
    net = model._model.cuda()
    if a.freeze_backbone:
        for p in net._features.parameters():
            p.requires_grad = False
    elif not a.no_grad_ckpt:
        net._features.set_grad_checkpointing(True)  # timm RegNet: recalcula las activaciones del backbone en el backward
    par = torch.nn.parallel.DistributedDataParallel(net, device_ids=[device]) if ddp else net
    optimizer, scaler = model.get_optimizer({"lr": a.lr})
    steps = max(len(train_dl) // a.acc_grad, 1)
    sched = ChainedScheduler([LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=max(a.warmup * steps, 1)),
                              CosineAnnealingLR(optimizer, max(steps * (a.epochs - a.warmup), 1))])
    for _ in range(start_epoch * steps):
        sched.step()
    sn_weight = torch.tensor([1.0] + [FG_WEIGHT] * (N_SN - 1)).cuda()
    if main_proc:
        json.dump(vars(a), open(out / "args.json", "w"), indent=1)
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
        if a.freeze_backbone:
            net._features.eval()  # BatchNorm del backbone quieta
        optimizer.zero_grad(set_to_none=True)
        for i, batch in enumerate(train_dl):
            with torch.autocast("cuda", dtype=torch.float16):
                o, _ = par(batch["frame"].cuda(non_blocking=True), y=None, inference=False)
            l_bas, l_sn, l_d = losses(o, batch, sn_weight)
            loss = (l_bas + l_sn + l_d) / a.acc_grad
            scaler.scale(loss).backward()
            if (i + 1) % a.acc_grad == 0:
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True); sched.step()
            acc["bas"] += l_bas.item(); acc["sn"] += l_sn.item(); acc["displ"] += l_d.item(); n += 1
            if a.smoke or (i + 1) % 100 == 0:
                log(f"  [{epoch}] clip {(i + 1) * per_step * world}/{a.clips_per_epoch}: bas {acc['bas'] / n:.3f} sn {acc['sn'] / n:.3f} "
                    f"displ {acc['displ'] / n:.3f} | {(time.time() - t0) / ((i + 1) * per_step * world):.2f} s/clip | VRAM "
                    f"{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")
        t_train = time.time() - t0
        t1 = time.time()
        val, val_loss, rec = validate(par, net, val_dl, sn_weight, ddp)
        better = val_loss < best; best = min(best, val_loss)
        hist.append({"epoch": epoch, "train": {k: v / max(n, 1) for k, v in acc.items()}, "val": val,
                     "val_loss": val_loss, "recall05": rec, "lr": optimizer.param_groups[0]["lr"], "min_train": t_train / 60})
        if main_proc:
            json.dump(hist, open(out / "hist.json", "w"), indent=1)
            torch.save(model.state_dict(), out / "last.pt")
            if better:
                torch.save(model.state_dict(), out / "checkpoint_best.pt")
        log(f"[época {epoch}] train bas {acc['bas'] / max(n, 1):.3f} sn {acc['sn'] / max(n, 1):.3f} displ {acc['displ'] / max(n, 1):.3f} | "
            f"val {val_loss:.3f}{' (mejor)' if better else ''} | recall@0,5 ±4: {rec} | {t_train / 60:.1f} min entreno, "
            f"{(time.time() - t1) / 60:.1f} min val | VRAM pico {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")
    log(f"FIN: mejor pérdida val {best:.3f} -> {out / 'checkpoint_best.pt'}")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
