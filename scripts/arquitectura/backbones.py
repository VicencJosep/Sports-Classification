"""Backbones intercambiables para el spotter (experimentos de arquitectura, `docs/comparativa_benchmark.md` §7.30+).

Todos reciben un clip (B, T, 3, H, W) ya normalizado con las medias de ImageNet/Kinetics y devuelven una secuencia de
rasgos por fotograma (B, T, d) con la MISMA T de entrada (T-DEED necesita un token por fotograma muestreado: el artículo
muestra que bajar la resolución temporal cuesta precisión, §4.5 «feature pyramids»).

- `rny008_gsf` / `rny016_gsf` / `rny032_gsf`: RegNetY 2D de timm con Gated Shift Fusion en las dos últimas etapas, como
  T-DEED (`model/shift.py`). `rny008_gsf` es el backbone de producción (RegNetY-800MF, d = 768); 1,6 GF (d = 888) y
  3,2 GF (d = 1512) son la variante «2D más grande».
- `x3d_m` / `x3d_l`: X3D de pytorchvideo (Kinetics-400) como red 3D (la que usan TAAD y PAVE por jugador en FOOTPASS).
  X3D no submuestrea el tiempo en ninguna etapa, así que T se conserva; se hace media espacial de la última etapa
  (192 canales) y, opcionalmente, se pasa por la proyección 1×1×1 preentrenada de la cabeza (192 → 2048) antes de la
  media. Checkpointing de gradiente por etapa (`grad_ckpt`) para que un clip de 100×448×796 quepa en 16 GB.

Uso de la sonda (VRAM y s/clip del forward + backward con un clip de 100 fotogramas a 448×796):
    python -m scripts.arquitectura.backbones --probe x3d_m rny032_gsf --frames 100 --size 448 796
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path("/app")
TDEED = ROOT / "models/tdeed/T-DEED"
X3D_WEIGHTS = {"x3d_m": ROOT / "models/x3d/X3D_M.pyth", "x3d_l": ROOT / "models/x3d/X3D_L.pyth"}
# Fotogramas de entrada por token de salida: 1 salvo en las variantes «_25» (tallo a 25 fps: el clip trae 200 fotogramas a paso 1 y
# la conv temporal del tallo lleva paso 2, así que el resto de la red y los 100 tokens quedan a 12,5 fps como siempre).
FRAMES_PER_TOKEN = {"x3d_m_25": 2, "x3d_l_25": 2}
X3D_URL = "https://dl.fbaipublicfiles.com/pytorchvideo/model_zoo/kinetics/{}.pyth"
TIMM_NAME = {"rny008": "regnety_008", "rny016": "regnety_016", "rny032": "regnety_032", "rny064": "regnety_064"}

# Medias de normalización: ImageNet para timm (como T-DEED); Kinetics (0,45 / 0,225) para X3D de pytorchvideo.
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
KINETICS = ((0.45, 0.45, 0.45), (0.225, 0.225, 0.225))


class Backbone2D(nn.Module):
    """RegNetY de timm aplicada fotograma a fotograma, con GSF (T-DEED) en las etapas s3 y s4."""

    def __init__(self, arch: str, clip_len: int, grad_ckpt: bool = True, pretrained: bool = True):
        super().__init__()
        import timm
        if str(TDEED) not in sys.path:
            sys.path.insert(0, str(TDEED))
        from model.shift import make_temporal_shift  # GSF de T-DEED

        base, shift = arch.rsplit("_", 1)
        net = timm.create_model(TIMM_NAME[base], pretrained=pretrained)
        self.dim = net.head.fc.in_features
        net.head.fc = nn.Identity()
        if shift in ("gsf", "gsm"):
            make_temporal_shift(net, clip_len, mode=shift)
        if grad_ckpt:
            net.set_grad_checkpointing(True)
        self.net, self.clip_len, self.mean_std = net, clip_len, IMAGENET

    def forward(self, x):  # (B, T, 3, H, W) -> (B, T, d)
        b, t = x.shape[:2]
        return self.net(x.flatten(0, 1)).reshape(b, t, self.dim)


class BackboneX3D(nn.Module):
    """X3D (pytorchvideo) sobre el clip entero; conserva T. Salida (B, T, d) con d = 192 (etapa 5) o 2048 (proyección)."""

    def __init__(self, arch: str = "x3d_m", grad_ckpt: bool = True, pretrained: bool = True, use_head_proj: bool = True):
        super().__init__()
        from pytorchvideo.models.hub import x3d_l, x3d_m
        dense = arch.endswith("_25")
        arch = arch.replace("_25", "")
        net = {"x3d_m": x3d_m, "x3d_l": x3d_l}[arch](pretrained=False)
        if pretrained:
            w = X3D_WEIGHTS[arch]
            if not w.exists():
                import urllib.request
                w.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(X3D_URL.format(arch.upper()), w)
            sd = torch.load(w, map_location="cpu")
            sd = sd.get("model_state", sd)
            missing, unexpected = net.load_state_dict(sd, strict=False)
            assert not [k for k in missing if not k.startswith("blocks.5")], missing
        if dense:  # tallo a 25 fps: la conv temporal (5×1×1, depthwise) pasa a paso 2 en el tiempo; mismos pesos
            net.blocks[0].conv.conv_xy.stride = (2, 1, 1)
        self.stages = nn.ModuleList(net.blocks[:5])  # stem + 4 etapas; sin la cabeza (pool + proyección + fc)
        head = net.blocks[5]
        # ResNetBasicHead de X3D: pool = ProjectedPool(pre_conv 192->432, pre_norm, pre_act, pool, post_conv 432->2048, post_act)
        self.proj = None
        if use_head_proj:
            pp = head.pool
            self.proj = nn.Sequential(pp.pre_conv, pp.pre_norm, pp.pre_act, pp.post_conv, pp.post_act)
            self.dim = pp.post_conv.out_channels
        else:
            self.dim = self.stages[4].res_blocks[-1].branch2.conv_c.out_channels
        self.grad_ckpt, self.mean_std = grad_ckpt, KINETICS

    def forward(self, x):  # (B, T, 3, H, W) -> (B, T, d)
        x = x.permute(0, 2, 1, 3, 4).contiguous()  # (B, 3, T, H, W)
        for st in self.stages:
            if self.grad_ckpt and self.training and torch.is_grad_enabled():
                x = checkpoint(st, x, use_reentrant=False)
            else:
                x = st(x)
        if self.proj is not None:
            x = x.mean((3, 4), keepdim=True)  # (B, 192, T, 1, 1): la proyección es 1x1x1, da igual antes o después
            x = self.proj(x)
        x = x.mean((3, 4))  # (B, d, T)
        return x.transpose(1, 2).contiguous()


def build_backbone(arch: str, clip_len: int, grad_ckpt: bool = True, pretrained: bool = True) -> nn.Module:
    if arch.startswith("x3d"):
        return BackboneX3D(arch, grad_ckpt, pretrained)
    return Backbone2D(arch, clip_len, grad_ckpt, pretrained)


def probe(arch: str, frames: int, size: tuple[int, int], device: int = 0, steps: int = 3) -> None:
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats()
    net = build_backbone(arch, frames).cuda().train()
    n_par = sum(p.numel() for p in net.parameters()) / 1e6
    x = torch.rand(1, frames * FRAMES_PER_TOKEN.get(arch, 1), 3, *size, device="cuda")
    opt = torch.optim.SGD(net.parameters(), lr=0.0)
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(steps):
        with torch.autocast("cuda", dtype=torch.float16):
            y = net(x)
            loss = y.float().pow(2).mean()
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    print(f"{arch}: salida {tuple(y.shape)}  {n_par:.1f} M parámetros  "
          f"{(time.time() - t0) / steps:.2f} s/clip (fwd+bwd)  VRAM pico {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB", flush=True)
    del net, x, y, loss, opt
    torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", nargs="+", default=["x3d_m"])
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--size", type=int, nargs=2, default=[448, 796])
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()
    for arch in a.probe:
        try:
            probe(arch, a.frames, tuple(a.size), a.gpu)
        except Exception as e:  # noqa: BLE001
            print(f"{arch}: FALLO {type(e).__name__}: {str(e)[:300]}", flush=True)
            torch.cuda.empty_cache()
