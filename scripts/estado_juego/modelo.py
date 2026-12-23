"""Segunda etapa sobre el spotter congelado, al estilo del DST de PAVE pero sin predicción por jugador:

- Rama de posiciones: por instante, un token por jugador (posición, velocidad, equipo, en plano, caja en la imagen y
  rol) más un token «campo» siempre presente; atención entre ellos (``capas_p`` capas, ``d_p``); el token «campo» y la
  media de los jugadores resumen el instante.
- Rama del spotter: las 31 probabilidades de ``SNB_tv3`` (y su logaritmo) por instante.
- Las ramas se suman, se añade posición temporal aprendida y un transformer temporal sobre la ventana de ``W`` pasos
  (12,5 Hz; 384 pasos = 30,7 s) da una probabilidad por clase e instante (fondo + 8 clases de PCBAS).

Las tres variantes del experimento son el mismo módulo con una rama apagada: ``usar_pos`` / ``usar_spot``.
"""
from __future__ import annotations

import torch
import torch.nn as nn

N_ROL = 15          # 0 = hueco vacío, 1-13 roles tácticos de FOOTPASS, 14 = balón (token opcional, `entrenar.py --balon`)
ROL_BALON = 14
F_JUG = 9           # x, y, vx, vy, equipo, en plano, cx, cy, alto de la caja
VEL_STD = (0.15, 0.11)   # desviación de vx, vy medida en val (preparar.py)


def normalizar(jug: torch.Tensor) -> torch.Tensor:
    """Centra y escala los rasgos crudos (B, W, 22, 9) de ``preparar.py``; las cajas no visibles quedan a cero."""
    x = jug.float().clone()
    vis = x[..., 5:6]
    x[..., 0:2] = (x[..., 0:2] - 0.5) * 2
    x[..., 2] = x[..., 2] / VEL_STD[0]
    x[..., 3] = x[..., 3] / VEL_STD[1]
    x[..., 4] = x[..., 4] * 2 - 1
    x[..., 6:8] = (x[..., 6:8] - 0.5) * 2 * vis
    x[..., 8] = x[..., 8] * 2
    return x


def espejo(jug: torch.Tensor) -> torch.Tensor:
    """Aumento: espejo izquierda-derecha del campo y de la imagen (rasgos crudos, antes de ``normalizar``)."""
    x = jug.clone()
    x[..., 0] = 1 - x[..., 0]
    x[..., 2] = -x[..., 2]
    x[..., 4] = 1 - x[..., 4]
    vis = x[..., 5] > 0
    x[..., 6] = torch.where(vis, 1 - x[..., 6], x[..., 6])
    return x


class Modelo(nn.Module):
    def __init__(self, usar_pos: bool = True, usar_spot: bool = True, d: int = 192, d_p: int = 64, n_cls: int = 9,
                 n_spot: int = 31, capas_t: int = 4, capas_p: int = 2, W: int = 384, dropout: float = 0.1):
        super().__init__()
        if not (usar_pos or usar_spot):
            raise ValueError("al menos una rama")
        self.usar_pos, self.usar_spot, self.W = usar_pos, usar_spot, W
        if usar_pos:
            self.rol = nn.Embedding(N_ROL, 16)
            self.jug_in = nn.Linear(F_JUG + 16, d_p)
            self.campo = nn.Parameter(torch.zeros(1, 1, d_p))
            capa = nn.TransformerEncoderLayer(d_p, 4, 2 * d_p, dropout, batch_first=True, norm_first=True)
            self.jug_tf = nn.TransformerEncoder(capa, capas_p)
            self.pos_out = nn.Linear(2 * d_p, d)
        if usar_spot:
            self.spot_in = nn.Linear(2 * n_spot, d)
        self.norma = nn.LayerNorm(d)
        self.pos_t = nn.Parameter(torch.zeros(1, W, d))
        nn.init.normal_(self.pos_t, std=0.02)
        capa = nn.TransformerEncoderLayer(d, 8, 4 * d, dropout, batch_first=True, norm_first=True)
        self.temporal = nn.TransformerEncoder(capa, capas_t)
        self.cabeza = nn.Sequential(nn.LayerNorm(d), nn.Dropout(dropout), nn.Linear(d, n_cls))

    def rama_pos(self, jug: torch.Tensor, rol: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, W, J, _ = jug.shape
        x = torch.cat([normalizar(jug), self.rol(rol.long())], -1).view(B * W, J, -1)
        x = self.jug_in(x) * mask.view(B * W, J, 1)
        x = torch.cat([self.campo.expand(B * W, 1, -1), x], 1)
        pad = torch.cat([torch.zeros(B * W, 1, dtype=torch.bool, device=jug.device), ~mask.view(B * W, J)], 1)
        h = self.jug_tf(x, src_key_padding_mask=pad)
        m = mask.view(B * W, J, 1).float()
        media = (h[:, 1:] * m).sum(1) / m.sum(1).clamp(min=1)
        return self.pos_out(torch.cat([h[:, 0], media], -1)).view(B, W, -1)

    def forward(self, jug: torch.Tensor, rol: torch.Tensor, mask: torch.Tensor, spot: torch.Tensor) -> torch.Tensor:
        """jug (B, W, 22, 9), rol (B, W, 22), mask (B, W, 22) bool, spot (B, W, 31) → logits (B, W, n_cls)."""
        h = 0
        if self.usar_pos:
            h = h + self.rama_pos(jug, rol, mask)
        if self.usar_spot:
            s = spot.float()
            h = h + self.spot_in(torch.cat([s, torch.log(s + 1e-3)], -1))
        h = self.norma(h) + self.pos_t[:, : h.shape[1]]
        return self.cabeza(self.temporal(h))
