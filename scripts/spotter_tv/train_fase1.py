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
Salida: models/tdeed/<NOMBRE>/{checkpoint_best.pt,last.pt,hist.json,args.json} y TensorBoard en output/spotter_tv/tb/<NOMBRE>
(eje x = clips vistos: pérdida y lr por paso del optimizador, validación por época).

lr: AdamW (decaimiento 0,01) con calentamiento lineal del 1 % al 100 % durante --warmup épocas y DESPUÉS coseno hasta 0
en el resto (SequentialLR, como el AdaSpot original). Hasta el 14-12 era ChainedScheduler, copiado del T-DEED original:
aplicaba los dos a la vez y con 2 épocas el lr acababa en el máximo (todos los SNB_tv1*-tv5*).

Opciones del 15-12 (§7.38: en TV falla el TIPO de las clases raras y su confianza), todas apagadas por defecto:
- --class-weights sqrt|inv: peso por clase en los fotogramas con evento de la cabeza BAS ∝ (1/frecuencia)^½ o ^1, con la
  frecuencia de los positivos tal como los sortea la mezcla (ClipSampler.positive_freq), media 1 sobre ellos y tope 10. La
  validación sigue sin pesos (pérdida comparable con las demás corridas).
- --zoom-aug P,MIN,MAX: con probabilidad P, encuadre de escala uniforme en [MIN, MAX] igual para todo el clip (< 1 plano
  más cerrado, > 1 más abierto con borde del color medio; fase1_data.zoom_frame). Solo entrenamiento.
- --cam-aug P (21-12): con probabilidad P, el clip se degrada como una cámara amateur (pérdida de detalle 0,4-0,8 del
  tamaño, JPEG 25-60 en la mitad de los casos, gamma 0,7-1,4 y saturación 0,6-1,2; fase1_data.cam_degrade). Solo
  entrenamiento; combinable con --zoom-aug.
- --hier-aux W: cabeza auxiliar lineal por familias (FAMILIES) sobre los mismos rasgos que la cabeza BAS, pérdida de
  conjunto ×W. No entra en checkpoint_best.pt/last.pt (que core/ball_spotting.py carga igual): va a hier_aux_{best,last}.pt.
- --ema D: media móvil exponencial de los pesos (decaimiento min(D, (1+t)/(10+t)) en el paso t, como timm); se valida
  también cada época y se guarda como otro modelo, models/tdeed/<NOMBRE>_ema/{checkpoint_best.pt,last.pt,args.json}.
- --size WxH: resolución de entrada (los pesos de RegNetY + GSF no dependen de ella: pooling global). Queda en args.json y
  core/ball_spotting.py infiere a ese tamaño. La longitud del clip la fija la config (--config SoccerNetBall_challenge2_c50:
  50 frames = 4 s); al partir de un checkpoint de otra longitud se interpola la codificación posicional temporal.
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
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from scripts.spotter_tv.fase1_data import (BAS, CLIP_LEN, FG_WEIGHT, LABELS, N_BAS, N_SN, RADI, ROOT, SN, SOURCES, STRIDE, TDEED,
                                           ClipSampler, Corpus, FixedClips, parse_mix)

BASE_CKPT = ROOT / "models/tdeed/SoccerNetBall_challenge2/checkpoint_best.pt"
CW_MAX = 10.0  # tope de --class-weights (el gol, con inv, pasaría de 15)
# --hier-aux: familias de la cabeza auxiliar (índice 0 = fondo); cubren las 12 clases BAS una vez cada una
FAMILIES = {
    "pase": ("PASS", "HIGH PASS", "CROSS"),
    "tiro": ("SHOT", "BALL PLAYER BLOCK"),
    "conducción": ("DRIVE", "PLAYER SUCCESSFUL TACKLE"),
    "cabezazo": ("HEADER",),
    "balón parado": ("THROW IN", "FREE KICK", "OUT"),
    "gol": ("GOAL",),
}

sys.path.insert(0, str(TDEED))
os.chdir(TDEED)  # el repo carga config/ y data/*/class.txt con rutas relativas
from model.model import TDEEDModel  # noqa: E402
from util.io import load_json  # noqa: E402


# --------------------------------------------------------------------------------------------- pérdida
def frame_weights(allowed: torch.Tensor, w: torch.Tensor, cw: torch.Tensor | None) -> torch.Tensor:
    """Peso de cada fotograma: w, y en los que tienen evento (fondo no permitido) × media de `cw` sobre sus clases objetivo."""
    if cw is None:
        return w
    pos = allowed[..., 0] == 0
    m = (allowed[..., 1:] * cw[1:]).sum(-1) / allowed[..., 1:].sum(-1).clamp_min(1.0)
    return w * torch.where(pos, m, torch.ones_like(m))


def class_weights(freq: np.ndarray, mode: str) -> torch.Tensor:
    """(N_BAS,) con el fondo a 1: (1/f_c)^α (sqrt: α ½, inv: α 1), media 1 ponderada por f sobre las clases con positivos,
    tope CW_MAX; las clases sin positivos en la mezcla quedan a 1 (no dan gradiente)."""
    f = freq[1:] / max(freq[1:].sum(), 1e-12)
    cw = np.where(f > 0, np.power(np.maximum(f, 1e-12), -{"sqrt": 0.5, "inv": 1.0}[mode]), 0.0)
    cw = cw / (f * cw).sum()
    cw = np.where(f > 0, np.minimum(cw, CW_MAX), 1.0)
    return torch.tensor([1.0] + cw.tolist(), dtype=torch.float32)


def hier_loss(aux: torch.Tensor, batch: dict, fam_m: torch.Tensor, cw: torch.Tensor | None) -> torch.Tensor:
    """Pérdida de conjunto de la cabeza por familias: una familia está permitida si lo está alguna de sus clases."""
    allowed, w = batch["allowed"].cuda(non_blocking=True), batch["w"].cuda(non_blocking=True)
    fam = (allowed.unsqueeze(-1) * fam_m).amax(-2)  # (B, T, 1 + familias)
    ll = torch.logsumexp(F.log_softmax(aux.float(), -1) + torch.log(fam.clamp_min(1e-12)), -1)
    ww = frame_weights(allowed, w, cw)
    return -(ll * ww).sum() / ww.sum().clamp_min(1.0)


def losses(out: dict, batch: dict, sn_weight: torch.Tensor, cw: torch.Tensor | None = None):
    logits, displ = out["im_feat"].float(), out["displ_feat"].float()
    bas, sn = logits[..., :N_BAS], logits[..., N_BAS:]
    allowed, w = batch["allowed"].cuda(non_blocking=True), batch["w"].cuda(non_blocking=True)
    logp = F.log_softmax(bas, -1)
    ll = torch.logsumexp(logp + torch.log(allowed.clamp_min(1e-12)), -1)  # log Σ_{c permitidas} p_c
    if cw is not None:  # --class-weights
        w = frame_weights(allowed, w, cw)
    l_bas = -(ll * w).sum() / w.sum().clamp_min(1.0)
    sn_t = batch["sn"].cuda(non_blocking=True)
    if (sn_t >= 0).any():
        l_sn = F.cross_entropy(sn.reshape(-1, N_SN), sn_t.reshape(-1), weight=sn_weight, ignore_index=-100)
    else:
        l_sn = sn.sum() * 0.0  # toca la cabeza SN para que DDP no la vea como parámetro sin usar
    l_d = F.mse_loss(displ, batch["displ"].cuda(non_blocking=True))
    return l_bas, l_sn, l_d


def validate(par, net, val_dl, sn_weight, ddp, clip_len=CLIP_LEN):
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
            p = F.softmax(o["im_feat"].float()[..., :N_BAS], -1)[:, clip_len // 2 - RADI: clip_len // 2 + RADI + 1]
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
    ap.add_argument("--smoke", action="store_true", help="40 clips, 1 época, 16 de validación: mide VRAM y s/clip (el pico "
                    "se reinicia tras los dos primeros clips: sin la búsqueda de algoritmos de cudnn.benchmark)")
    ap.add_argument("--class-weights", choices=["none", "sqrt", "inv"], default="none",
                    help="peso por clase en los fotogramas con evento de la cabeza BAS ∝ (1/frecuencia)^½ (sqrt) o ^1 (inv)")
    ap.add_argument("--zoom-aug", default="", metavar="P,MIN,MAX",
                    help="con probabilidad P, encuadre de escala uniforme en [MIN, MAX] para todo el clip (p. ej. 0.5,0.6,1.2)")
    ap.add_argument("--cam-aug", type=float, default=0.0, metavar="P",
                    help="probabilidad de degradar el clip como una cámara amateur (detalle, JPEG, gamma, saturación)")
    ap.add_argument("--hier-aux", type=float, default=0.0, metavar="W", help="peso de la cabeza auxiliar por familias (0 = sin ella)")
    ap.add_argument("--ema", type=float, default=0.0, metavar="D", help="decaimiento de la EMA de pesos (p. ej. 0.999; 0 = sin EMA)")
    ap.add_argument("--size", default="", metavar="WxH", help="resolución de entrada (por defecto 796x448, la del modelo base)")
    a = ap.parse_args()
    size = tuple(int(x) for x in a.size.lower().split("x")) if a.size else None
    zoom = tuple(float(x) for x in a.zoom_aug.split(",")) if a.zoom_aug else None
    assert size is None or len(size) == 2, "--size WxH"
    assert zoom is None or (len(zoom) == 3 and 0 < zoom[1] <= zoom[2]), "--zoom-aug P,MIN,MAX"
    assert 0.0 <= a.cam_aug <= 1.0, "--cam-aug P en [0, 1]"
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

    cfg = load_json(f"config/SoccerNetBall/{a.config}.json")
    clip_len = cfg["clip_len"]  # 100; menor con las config _cNN
    t0 = time.time()
    train_c = Corpus(a.sources, {"train"})
    val_c = Corpus(a.sources, {"valid"}, max_games={"snv2": a.val_games})
    log(f"etiquetas: {LABELS}\ntrain: {train_c.summary()}\nvalid: {val_c.summary()}  ({time.time() - t0:.0f} s); {world} GPU, "
        f"{per_step} clip/pasada/GPU, acumulación {a.acc_grad} -> {per_step * world * a.acc_grad} clips por paso")
    if size is None and zoom is None and clip_len == CLIP_LEN and not a.cam_aug:
        train_ds = ClipSampler(train_c, a.clips_per_epoch, parse_mix(a.mix), a.p_event, a.seed, rank, world)
        val_ds = FixedClips(val_c, a.val_clips, a.seed, rank, world)
    else:
        train_ds = ClipSampler(train_c, a.clips_per_epoch, parse_mix(a.mix), a.p_event, a.seed, rank, world, size=size,
                               zoom=zoom, clip_len=clip_len, cam=a.cam_aug)
        val_ds = FixedClips(val_c, a.val_clips, a.seed, rank, world, size=size, clip_len=clip_len)
        log(f"tamaño {size or 'por defecto'}, clip de {clip_len} frames, aumento de encuadre {zoom}, cámara amateur p={a.cam_aug}")
    cw = None
    if a.class_weights != "none":
        t1 = time.time()
        cw = class_weights(train_ds.positive_freq(), a.class_weights)
        log(f"pesos por clase ({a.class_weights}, {time.time() - t1:.0f} s): "
            + ", ".join(f"{n} {cw[i]:.2f}" for n, i in sorted(BAS.items(), key=lambda kv: kv[1])))
        a.class_weights_values = {n: round(float(cw[i]), 4) for n, i in BAS.items()}
        cw = cw.cuda()
    # sin workers persistentes: se crean en cada época y ven el `train_ds.epoch` nuevo. Con persistentes se quedaban con
    # epoch = 0 y todas las épocas repetían los mismos clips (fallo hallado el 22-12, §7.45 §5)
    train_dl = DataLoader(train_ds, batch_size=per_step, shuffle=False, num_workers=a.workers, pin_memory=True,
                          persistent_workers=False, prefetch_factor=4 if a.workers else None, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=per_step, shuffle=False, num_workers=min(a.workers, 6), pin_memory=True)

    args = argparse.Namespace(**cfg)
    args.crop_dim = None; args.batch_size = per_step; args.learning_rate = a.lr; args.num_epochs = a.epochs
    args.warm_up_epochs = a.warmup; args.epoch_num_frames = a.clips_per_epoch * clip_len; args.mixup = False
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
    sd = torch.load(init, map_location=f"cuda:{device}")
    if sd["temp_enc"].shape[0] != clip_len:  # checkpoint de otra longitud de clip: interpola la codificación posicional
        te = sd["temp_enc"]
        sd["temp_enc"] = F.interpolate(te.float().T[None], size=clip_len, mode="linear", align_corners=True)[0].T.to(te.dtype)
        log(f"codificación posicional temporal interpolada {te.shape[0]} -> {clip_len} frames")
    model.load(sd)
    log(f"pesos iniciales: {init}; época inicial {start_epoch}; peso de los fotogramas con evento {FG_WEIGHT:g} (fondo 1)")
    net = model._model.cuda()
    aux, fam_m = {}, None
    if a.hier_aux:  # antes de DDP y del optimizador: entra en ambos; fuera del state_dict que se guarda como modelo
        fam_m = torch.zeros(N_BAS, 1 + len(FAMILIES))
        fam_m[0, 0] = 1
        for j, cls in enumerate(FAMILIES.values(), 1):
            for c in cls:
                fam_m[BAS[c], j] = 1
        assert (fam_m.sum(1) == 1).all(), "FAMILIES debe cubrir cada clase BAS una vez"
        fam_m = fam_m.cuda()
        net._hier_aux = torch.nn.Linear(net._feat_dim, fam_m.shape[1]).cuda()
        if init != a.init and (out / "hier_aux_last.pt").exists():
            net._hier_aux.load_state_dict(torch.load(out / "hier_aux_last.pt", map_location=f"cuda:{device}"))
        # rasgos de la rama temporal = entrada de la cabeza de clasificación (_pred_fine)
        net._pred_fine.register_forward_hook(lambda m, inp, o: aux.__setitem__("logits", net._hier_aux(inp[0])))

    def model_sd():  # lo que carga core/ball_spotting.py: sin la cabeza auxiliar
        sd = model.state_dict()
        return {k: v for k, v in sd.items() if not k.startswith("_hier_aux.")} if a.hier_aux else sd

    def save(name: str):  # name: last | best
        torch.save(model_sd(), out / ("last.pt" if name == "last" else "checkpoint_best.pt"))
        if a.hier_aux:
            torch.save(net._hier_aux.state_dict(), out / f"hier_aux_{name}.pt")
    if a.freeze_backbone:
        for p in net._features.parameters():
            p.requires_grad = False
    elif not a.no_grad_ckpt:
        net._features.set_grad_checkpointing(True)  # timm RegNet: recalcula las activaciones del backbone en el backward
    par = torch.nn.parallel.DistributedDataParallel(net, device_ids=[device]) if ddp else net
    optimizer, scaler = model.get_optimizer({"lr": a.lr})
    steps = max(len(train_dl) // a.acc_grad, 1)
    warm = a.warmup * steps
    cosine = CosineAnnealingLR(optimizer, max(steps * a.epochs - warm, 1))
    sched = SequentialLR(optimizer, [LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warm), cosine],
                         milestones=[warm]) if warm else cosine
    for _ in range(start_epoch * steps):
        sched.step()
    sn_weight = torch.tensor([1.0] + [FG_WEIGHT] * (N_SN - 1)).cuda()
    clips_step = per_step * world * a.acc_grad  # eje x de TensorBoard: clips vistos
    tb = SummaryWriter(str(ROOT / "output/spotter_tv/tb" / a.name)) if main_proc else None
    if main_proc:
        json.dump(vars(a), open(out / "args.json", "w"), indent=1)
    ema, ema_dir, ema_best = None, ROOT / "models/tdeed" / f"{a.name}_ema", float("inf")
    ema_t = [start_epoch * steps]  # pasos del optimizador (calentamiento del decaimiento)
    if a.ema:  # en todos los procesos (cada uno valida su parte); los pesos son iguales tras cada paso de DDP
        resume_ema = init != a.init and (ema_dir / "last.pt").exists()
        src = torch.load(ema_dir / "last.pt", map_location=f"cuda:{device}") if resume_ema else model_sd()
        ema = {k: v.detach().clone() for k, v in src.items()}
        ema_best = min((h["val_loss_ema"] for h in hist if "val_loss_ema" in h), default=float("inf"))
        if main_proc:
            ema_dir.mkdir(parents=True, exist_ok=True)
            json.dump({**vars(a), "ema_of": a.name}, open(ema_dir / "args.json", "w"), indent=1)

    @torch.no_grad()
    def ema_update():
        d = min(a.ema, (1 + ema_t[0]) / (10 + ema_t[0]))
        for k, v in model_sd().items():
            if v.dtype.is_floating_point:
                ema[k].mul_(d).add_(v.detach(), alpha=1 - d)
            else:
                ema[k].copy_(v)
        ema_t[0] += 1

    def tb_val(x, val, val_loss, rec):
        if tb:
            tb.add_scalar("val/loss", val_loss, x); tb.add_scalar("val/mejor_loss", best if best < float("inf") else val_loss, x)
            for k, v in val.items():
                tb.add_scalar(f"val/{k}", v, x)
            for k, v in rec.items():
                tb.add_scalar(f"recall05/{k.replace(' ', '_')}", v, x)
            tb.flush()

    if a.eval_first and start_epoch == 0:
        t1 = time.time()
        val, val_loss, rec = validate(par, net, val_dl, sn_weight, ddp, clip_len)
        hist.append({"epoch": -1, "train": {}, "val": val, "val_loss": val_loss, "recall05": rec, "lr": a.lr, "min_train": 0.0})
        tb_val(0, val, val_loss, rec)
        if main_proc:
            json.dump(hist, open(out / "hist.json", "w"), indent=1)
        log(f"[base] val {val_loss:.3f} (bas {val['bas']:.3f} sn {val['sn']:.3f} displ {val['displ']:.3f}) | recall@0,5 ±4: {rec} | "
            f"{(time.time() - t1) / 60:.1f} min")

    for epoch in range(start_epoch, a.epochs):
        train_ds.epoch = epoch
        net.train(); t0 = time.time(); acc = Counter(); n = 0
        if a.freeze_backbone:
            net._features.eval()  # BatchNorm del backbone quieta
        optimizer.zero_grad(set_to_none=True); sacc = Counter()
        for i, batch in enumerate(train_dl):
            with torch.autocast("cuda", dtype=torch.float16):
                o, _ = par(batch["frame"].cuda(non_blocking=True), y=None, inference=False)
            l_bas, l_sn, l_d = losses(o, batch, sn_weight, cw)
            if a.hier_aux:
                l_h = hier_loss(aux.pop("logits"), batch, fam_m, cw)
                loss = (l_bas + l_sn + l_d + a.hier_aux * l_h) / a.acc_grad
                acc["hier"] += l_h.item()
            else:
                loss = (l_bas + l_sn + l_d) / a.acc_grad
            scaler.scale(loss).backward()
            acc["bas"] += l_bas.item(); acc["sn"] += l_sn.item(); acc["displ"] += l_d.item(); n += 1
            sacc["bas"] += l_bas.item(); sacc["displ"] += l_d.item()
            if (i + 1) % a.acc_grad == 0:
                if tb:  # pérdida del paso (media de sus micro-lotes en la GPU 0) y lr con el que se ha dado
                    x = (epoch * steps + (i + 1) // a.acc_grad) * clips_step
                    tb.add_scalar("train/bas", sacc["bas"] / a.acc_grad, x); tb.add_scalar("train/displ", sacc["displ"] / a.acc_grad, x)
                    tb.add_scalar("train/total", (sacc["bas"] + sacc["displ"]) / a.acc_grad, x)
                    tb.add_scalar("lr", optimizer.param_groups[0]["lr"], x)
                    if a.hier_aux:
                        tb.add_scalar("train/hier", l_h.item(), x)
                sacc = Counter()
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True); sched.step()
                if ema is not None:
                    ema_update()
            if a.smoke and i == 1:
                log(f"  VRAM de los dos primeros clips (con la búsqueda de cudnn.benchmark): "
                    f"{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB; se reinicia el pico")
                torch.cuda.reset_peak_memory_stats()
            if a.smoke or (i + 1) % 100 == 0:
                log(f"  [{epoch}] clip {(i + 1) * per_step * world}/{a.clips_per_epoch}: bas {acc['bas'] / n:.3f} sn {acc['sn'] / n:.3f} "
                    f"displ {acc['displ'] / n:.3f} | {(time.time() - t0) / ((i + 1) * per_step * world):.2f} s/clip | VRAM "
                    f"{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")
        t_train = time.time() - t0
        t1 = time.time()
        val, val_loss, rec = validate(par, net, val_dl, sn_weight, ddp, clip_len)
        better = val_loss < best; best = min(best, val_loss)
        hist.append({"epoch": epoch, "train": {k: v / max(n, 1) for k, v in acc.items()}, "val": val,
                     "val_loss": val_loss, "recall05": rec, "lr": optimizer.param_groups[0]["lr"], "min_train": t_train / 60})
        if ema is not None:  # valida la EMA con sus pesos cargados en la red y restaura los vivos
            live = {k: v.detach().clone() for k, v in net.state_dict().items()}
            net.load_state_dict({**live, **ema})
            val_e, val_loss_e, rec_e = validate(par, net, val_dl, sn_weight, ddp, clip_len)
            net.load_state_dict(live)
            del live
            better_e = val_loss_e < ema_best; ema_best = min(ema_best, val_loss_e)
            hist[-1].update(val_ema=val_e, val_loss_ema=val_loss_e, recall05_ema=rec_e)
            if main_proc:
                torch.save(ema, ema_dir / "last.pt")
                if better_e:
                    torch.save(ema, ema_dir / "checkpoint_best.pt")
                tb.add_scalar("val_ema/loss", val_loss_e, (epoch + 1) * steps * clips_step)
            log(f"[época {epoch}] EMA val {val_loss_e:.3f}{' (mejor)' if better_e else ''} | recall@0,5 ±4: {rec_e}")
        if main_proc:
            json.dump(hist, open(out / "hist.json", "w"), indent=1)
            save("last")
            if better:
                save("best")
                tb.add_text("checkpoint_best", f"época {epoch}, {(epoch + 1) * steps * clips_step} clips, val {val_loss:.3f}",
                            (epoch + 1) * steps * clips_step)
        tb_val((epoch + 1) * steps * clips_step, val, val_loss, rec)
        log(f"[época {epoch}] train bas {acc['bas'] / max(n, 1):.3f} sn {acc['sn'] / max(n, 1):.3f} displ {acc['displ'] / max(n, 1):.3f} | "
            f"val {val_loss:.3f}{' (mejor)' if better else ''} | recall@0,5 ±4: {rec} | {t_train / 60:.1f} min entreno, "
            f"{(time.time() - t1) / 60:.1f} min val | VRAM pico {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")
    log(f"FIN: mejor pérdida val {best:.3f} -> {out / 'checkpoint_best.pt'}")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
