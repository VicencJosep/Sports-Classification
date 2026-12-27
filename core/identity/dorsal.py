"""Lectura y voto del dorsal con rechazo (docs/identidad/diseno.md §2.1, paso 4).

Las cabezas de SoccerMaster se entrenaron con focal sigmoide: la probabilidad de cada número es su sigmoide, no un
softmax, y la clase 100 de la holística significa «no legible en este fotograma», no «sin dorsal». Las cabezas de
dígitos: decena 0-8 = 1-9 y 9 = ninguna (número de una cifra o ilegible); unidad 0-9 y 10 = ninguna
(``Soccer_Master/SoccerMaster/data/soccernet_gsr_detection.py:23-28``).

- Acuerdo entre la holística y los dígitos = evidencia completa; desacuerdo o una sola cabeza = evidencia parcial.
- Calidad ``q`` = 0 si la caja mide menos de ``min_alto`` px o se solapa con otra a IoU ≥ ``max_iou``.
- Una lectura solo cuenta si la repite una vecina del mismo tracklet en una ventana de 3.
- ``S(n) = Σ q·c``; una lectura de una cifra da crédito parcial a los dorsales de dos cifras de la plantilla que la
  contienen (la cuota se mide sobre la masa real, sin el crédito). Rechazo: «sin_dorsal» si ``Σ S < min_masa``; «ambiguo» si la cuota del primero < ``min_cuota``.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np

ILEGIBLE = 100


@dataclass
class DorsalConfig:
    temp_jn: float = 1.0        # temperatura de la holística (se calibra en desarrollo)
    temp_dig: float = 1.0       # temperatura de las cabezas de dígitos
    parcial: float = 0.5        # peso de una lectura con desacuerdo o de una sola cabeza
    credito_cifra: float = 0.5  # crédito de «7» a «17» (y a cualquier dorsal de dos cifras de la plantilla con un 7)
    min_alto: float = 40.0      # px; corte probablemente optimista: lo fija la curva de acierto por alto
    max_iou: float = 0.3        # solape con otra caja que anula la lectura
    ventana: int = 1            # vecinas a cada lado que pueden confirmar una lectura
    min_masa: float = 3.0
    min_cuota: float = 0.8


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def lecturas_por_deteccion(jn: np.ndarray, dh: Optional[np.ndarray], dt: Optional[np.ndarray],
                           cfg: DorsalConfig = DorsalConfig()) -> list[list[tuple[int, float]]]:
    """Para cada detección, lista de (número, confianza) con el peso de acuerdo/desacuerdo ya aplicado."""
    p = _sig(np.asarray(jn, dtype=np.float32) / cfg.temp_jn)
    nh = p.argmax(1)
    ch = p[np.arange(len(p)), nh]
    nd = np.full(len(p), -1)
    cd = np.zeros(len(p), dtype=np.float32)
    if dh is not None and dt is not None and len(p):
        ph = _sig(np.asarray(dh, np.float32) / cfg.temp_dig); pt = _sig(np.asarray(dt, np.float32) / cfg.temp_dig)
        h, t = ph.argmax(1), pt.argmax(1)
        ok = t != 10
        nd = np.where(ok, np.where(h == 9, t, (h + 1) * 10 + t), -1)
        cd = np.where(ok, np.minimum(ph[np.arange(len(p)), h], pt[np.arange(len(p)), t]), 0.0)
    out: list[list[tuple[int, float]]] = []
    for a, ca, b, cb in zip(nh, ch, nd, cd):
        la = int(a) != ILEGIBLE
        lb = int(b) >= 0
        if la and lb and int(a) == int(b):
            out.append([(int(a), float(max(ca, cb)))])
        else:
            r = []
            if la:
                r.append((int(a), float(ca) * cfg.parcial))
            if lb:
                r.append((int(b), float(cb) * cfg.parcial))
            out.append(r)
    return out


def calidad(frames: np.ndarray, xyxy: np.ndarray, cfg: DorsalConfig = DorsalConfig()) -> np.ndarray:
    """q por detección: 0 si es baja o se solapa con otra caja del mismo fotograma (todas las cajas, no solo las
    del tracklet)."""
    xyxy = np.asarray(xyxy, dtype=np.float64)
    q = ((xyxy[:, 3] - xyxy[:, 1]) >= cfg.min_alto).astype(np.float32)
    order = np.argsort(frames, kind="stable")
    cut = np.flatnonzero(np.diff(frames[order])) + 1
    for rows in np.split(order, cut):
        if len(rows) < 2:
            continue
        b = xyxy[rows]
        x1 = np.maximum(b[:, None, 0], b[None, :, 0]); y1 = np.maximum(b[:, None, 1], b[None, :, 1])
        x2 = np.minimum(b[:, None, 2], b[None, :, 2]); y2 = np.minimum(b[:, None, 3], b[None, :, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        iou = inter / (area[:, None] + area[None, :] - inter + 1e-9)
        np.fill_diagonal(iou, 0)
        q[rows[iou.max(1) >= cfg.max_iou]] = 0.0
    return q


def confirmadas(lect: list[list[tuple[int, float]]], ventana: int = 1) -> list[list[tuple[int, float]]]:
    """Lecturas de un tracklet (en orden temporal) que repite al menos una vecina a ``ventana`` posiciones."""
    nums = [{n for n, _ in r} for r in lect]
    out = []
    for k, r in enumerate(lect):
        vec = set().union(*nums[max(0, k - ventana):k], *nums[k + 1:k + 1 + ventana]) if nums else set()
        out.append([(n, c) for n, c in r if n in vec])
    return out


@dataclass
class Voto:
    masas: dict[int, float]
    mejor: Optional[int]
    cuota: float
    total: float
    estado: str  # "ok" | "ambiguo" | "sin_dorsal"
    minutos: frozenset = frozenset()


def votar(lect: Iterable[list[tuple[int, float]]], q: Iterable[float], plantilla: Optional[Iterable[int]] = None,
          minutos: Optional[Iterable[int]] = None, cfg: DorsalConfig = DorsalConfig()) -> Voto:
    """Voto de un segmento: ``S(n) = Σ q·c`` sobre las lecturas confirmadas, con crédito parcial de una cifra a los
    dorsales de dos cifras de la plantilla que la contienen."""
    S: dict[int, float] = defaultdict(float)
    real = 0.0  # masa de las lecturas tal cual, sin el crédito parcial
    dos = [n for n in (plantilla or ()) if n >= 10]
    mins: set[int] = set()
    mins_arr = None if minutos is None else np.asarray(list(minutos))
    for k, (r, qq) in enumerate(zip(lect, q)):
        for n, c in r:
            if qq <= 0:
                continue
            S[n] += qq * c
            real += qq * c
            if mins_arr is not None:
                mins.add(int(mins_arr[k]))
            if n < 10:
                for m in dos:
                    if str(n) in str(m):
                        S[m] += cfg.credito_cifra * qq * c
    # La cuota se mide sobre la masa real: el crédito ayuda a que un 17 leído a veces como 7 no se reparta, pero no
    # impide que un segmento que solo lee 7 sea el 7 (si no, con el 7 y el 17 en la plantilla el 7 no tendría semillas).
    total = real
    if not S:
        return Voto({}, None, 0.0, 0.0, "sin_dorsal", frozenset(mins))
    mejor = max(S, key=S.get)
    cuota = S[mejor] / max(total, 1e-9)
    estado = "sin_dorsal" if total < cfg.min_masa else "ambiguo" if cuota < cfg.min_cuota else "ok"
    return Voto(dict(S), mejor, float(cuota), float(total), estado, frozenset(mins))
