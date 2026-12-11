"""Spotter con backbone intercambiable y el resto de T-DEED (codificación temporal + encoder-decoder SGP-Mixer + cabezas).

    clip (B, T, 3, H, W) uint8 → backbone (B, T, d_bb) → proyección lineal a d (768) → + codificación temporal →
    EDSGPMIXERLayers → cabeza BAS (13) + cabeza SoccerNet (18) + desplazamiento (1)

La parte temporal y las cabezas se inicializan desde `SoccerNetBall_challenge2` (mismas dimensiones); el backbone viene de
ImageNet (RegNetY) o Kinetics-400 (X3D) y la proyección se aprende. Checkpoints en `models/arquitectura/<NOMBRE>/`
(no en `models/tdeed/`: `core/ball_spotting.py` no sabe construir estas arquitecturas; se puntúan con `puntuar.py`).
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.transforms.functional as TF

from scripts.arquitectura.backbones import TDEED, build_backbone

if str(TDEED) not in sys.path:
    sys.path.insert(0, str(TDEED))
from model.modules import EDSGPMIXERLayers, FC2Layers, FCLayers  # noqa: E402

AUG_CHUNK = 25  # fotogramas por trozo en los aumentos de GPU (ver SpotterArq._augment_clip)

CHALLENGE2 = Path("/app/models/tdeed/SoccerNetBall_challenge2/checkpoint_best.pt")


class SpotterArq(nn.Module):
    def __init__(self, arch: str, clip_len: int = 100, d: int = 768, n_layers: int = 2, sgp_ks: int = 9, sgp_r: int = 4,
                 n_bas: int = 13, n_sn: int = 18, grad_ckpt: bool = True, pretrained: bool = True):
        super().__init__()
        self.arch, self.clip_len, self.d = arch, clip_len, d
        self.backbone = build_backbone(arch, clip_len, grad_ckpt, pretrained)
        self.proj = nn.Linear(self.backbone.dim, d) if self.backbone.dim != d else nn.Identity()
        self.temp_enc = nn.Parameter(torch.normal(mean=0, std=1 / clip_len, size=(clip_len, d)))
        self._temp_fine = EDSGPMIXERLayers(d, clip_len, num_layers=n_layers, ks=sgp_ks, k=sgp_r, concat=True)
        self._pred_fine = FC2Layers(d, [n_bas, n_sn])
        self._pred_displ = FCLayers(d, 1)
        mean, std = self.backbone.mean_std
        self.register_buffer("mean", torch.tensor(mean).view(1, 1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 1, 3, 1, 1))
        # Aumentos de T-DEED (model/model.py), por clip: mismos parámetros para todos sus fotogramas (ver `_augment_clip`).

    @staticmethod
    def _augment_clip(c: torch.Tensor) -> torch.Tensor:
        """Mismos aumentos que T-DEED (`ColorJitter` de tono / saturación / brillo / contraste con p = 0,25 cada uno, desenfoque
        gaussiano 5 con p = 0,25 y volteo horizontal con p = 0,5), con un único sorteo por clip. Se aplican por trozos de
        `AUG_CHUNK` fotogramas porque `adjust_hue` en GPU crea varias copias del tensor: con 200 fotogramas a 796x448 pedía
        4,8 GB extra y tiraba el tallo a 25 fps (`humo_x3dm25.log`, 10-12). `c`: (T, 3, H, W) float en [0, 1]."""
        u = lambda lo, hi: float(torch.empty(1).uniform_(lo, hi))
        ops = []
        if torch.rand(1).item() < 0.25: ops.append((TF.adjust_hue, u(-0.2, 0.2)))
        if torch.rand(1).item() < 0.25: ops.append((TF.adjust_saturation, u(0.7, 1.2)))
        if torch.rand(1).item() < 0.25: ops.append((TF.adjust_brightness, u(0.7, 1.2)))
        if torch.rand(1).item() < 0.25: ops.append((TF.adjust_contrast, u(0.7, 1.2)))
        if torch.rand(1).item() < 0.25:
            sigma = u(0.1, 2.0)
            ops.append((lambda t, _: TF.gaussian_blur(t, [5, 5], [sigma, sigma]), None))
        flip = torch.rand(1).item() < 0.5
        if not ops and not flip:
            return c
        out = []
        for ch in c.split(AUG_CHUNK):
            for fn, v in ops:
                ch = fn(ch, v)
            out.append(TF.hflip(ch) if flip else ch)
        return torch.cat(out)

    def init_from_tdeed(self, ckpt: Path = CHALLENGE2) -> None:
        """Codificación temporal, encoder-decoder y cabezas desde un checkpoint de T-DEED (doble cabeza 13 + 18)."""
        sd = torch.load(ckpt, map_location="cpu")
        sub = {k: v for k, v in sd.items() if not k.startswith("_features.")}
        missing, unexpected = self.load_state_dict(sub, strict=False)
        assert not unexpected, unexpected
        rest = [k for k in missing if not (k.startswith("backbone.") or k.startswith("proj.") or k in ("mean", "std"))]
        assert not rest, rest

    def forward(self, x: torch.Tensor, augment: bool = False) -> dict:
        x = x.float() / 255.0
        if augment:
            x = torch.stack([self._augment_clip(c) for c in x])
        x = (x - self.mean) / self.std
        f = self.proj(self.backbone(x))  # (B, T, d)
        f = f + self.temp_enc.unsqueeze(0)
        f = self._temp_fine(f)
        return {"im_feat": self._pred_fine(f), "displ_feat": self._pred_displ(f).squeeze(-1)}

    def stats(self) -> str:
        n = lambda m: sum(p.numel() for p in m.parameters()) / 1e6
        return (f"{self.arch}: backbone {n(self.backbone):.1f} M (d {self.backbone.dim}) + proyección {n(self.proj):.2f} M + "
                f"temporal {n(self._temp_fine):.1f} M + cabezas {n(self._pred_fine) + n(self._pred_displ):.2f} M")


def build_from_args(args: dict, pretrained: bool = False) -> SpotterArq:
    """Reconstruye el modelo desde el `args.json` guardado por `entrenar.py` (pesos aparte)."""
    return SpotterArq(args["arch"], clip_len=args.get("clip_len", 100), n_layers=args.get("n_layers", 2),
                      sgp_ks=args.get("sgp_ks", 9), sgp_r=args.get("sgp_r", 4), grad_ckpt=False, pretrained=pretrained)
