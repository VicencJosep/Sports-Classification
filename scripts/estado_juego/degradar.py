"""Paso 2: estropear las posiciones perfectas de FOOTPASS hasta que se parezcan a lo que daría nuestro tracking.

Se aplica al cargar cada partido (entrenamiento, reserva y val por igual: el modelo se entrena y se mide con la misma
pizarra imperfecta), de forma determinista por partido y receta. Receta = lista separada por comas:

- ``en_plano``        solo quedan los jugadores con caja en la imagen (6-11 de 22); el resto se vacía.
- ``sin_rol``         rol táctico a 0 para todos.
- ``equipo=P``        el equipo se invierte en una fracción P de los tramos (10-60 s) de cada jugador.
- ``ruido=M``         error gaussiano de M metros en la posición, correlado en el tiempo (~1 s), con la velocidad
                      recalculada a partir de las posiciones ruidosas (escala ajustada a la velocidad original).
- ``huecos=P``        se borran tramos de 1-5 s por jugador hasta una fracción P del tiempo.
- ``sin_campo``       sin coordenadas de campo ni velocidades (solo caja en la imagen y equipo); implica ``en_plano``.
- ``sin_jugadores``   se vacían los 22 (queda el token «campo» y, con ``--balon``, el balón): spotter + balón solos.
- ``todo``            = en_plano, sin_rol, equipo=0.15, ruido=1, huecos=0.10.
- ``reimputar``       los jugadores sin caja se rellenan con nuestra interpolación lineal entre sus apariciones con caja
                      (velocidad = derivada suavizada 1 s); quita las anclas de la imputación de Footovision, que pasa por
                      la posición anotada del ejecutor en cada evento (fuga de la etiqueta; §7.42).
- ``sin_repeticiones`` en los pasos en que nadie tiene caja (repetición o primer plano) se vacían los 22.
"""
from __future__ import annotations

import hashlib

import numpy as np

CAMPO_M = (105.0, 68.0)
HZ = 12.5
ALIAS = {"todo": "en_plano,sin_rol,equipo=0.15,ruido=1,huecos=0.10"}


def parsear(receta: str) -> dict[str, float]:
    partes: list[str] = []
    for p in receta.split(","):
        p = p.strip()
        if p:
            partes += ALIAS.get(p, p).split(",")
    out: dict[str, float] = {}
    for p in partes:
        k, _, v = p.partition("=")
        out[k.strip()] = float(v) if v else 1.0
    if "sin_campo" in out:
        out["en_plano"] = 1.0
    return out


def _tramos(rng: np.random.Generator, T: int, lo_s: float, hi_s: float) -> list[tuple[int, int]]:
    out, t = [], 0
    while t < T:
        n = int(rng.uniform(lo_s, hi_s) * HZ); out.append((t, min(T, t + n))); t += n
    return out


def _ruido_suave(rng: np.random.Generator, T: int, J: int, sigma: float, ventana: int = 12) -> np.ndarray:
    w = rng.normal(0.0, 1.0, (T + ventana, J)).astype(np.float32)
    c = np.cumsum(w, 0); s = (c[ventana:] - c[:-ventana]) / ventana
    return s / max(s.std(), 1e-6) * sigma


def _suavizar(p: np.ndarray, ventana: int) -> np.ndarray:
    """Media móvil centrada de una serie (T,) con bordes replicados."""
    pad = ventana // 2
    c = np.cumsum(np.concatenate([[0.0], np.pad(p, (pad, pad), mode="edge")]))
    return ((c[ventana:] - c[:-ventana]) / ventana)[: len(p)]


def _escala_velocidad(pos: np.ndarray, vel: np.ndarray, mask: np.ndarray) -> float:
    """k tal que vel ≈ k · (pos[t+1] − pos[t−1]) / 2 en los puntos válidos."""
    d = np.zeros_like(pos); d[1:-1] = (pos[2:] - pos[:-2]) / 2
    ok = mask.copy(); ok[1:-1] &= mask[2:] & mask[:-2]
    num, den = float((vel[ok] * d[ok]).sum()), float((d[ok] ** 2).sum())
    return num / den if den > 0 else 0.0


def aplicar(jug: np.ndarray, rol: np.ndarray, mask: np.ndarray, receta: str, game: str) -> tuple:
    """jug (T, 22, 9) float16, rol (T, 22) int8, mask (T, 22) bool → los mismos, estropeados según la receta."""
    spec = parsear(receta)
    if not spec:
        return jug, rol, mask
    seed = int(hashlib.sha1(f"{game}|{receta}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    x = jug.astype(np.float32).copy(); rol = rol.copy(); mask = mask.copy()
    T, J, _ = x.shape
    if "huecos" in spec:
        for j in range(J):
            tramos = _tramos(rng, T, 1.0, 5.0); rng.shuffle(tramos)
            quitar = int(spec["huecos"] * T); q = 0
            for a, b in tramos:
                if q >= quitar:
                    break
                mask[a:b, j] = False; q += b - a
    if "equipo" in spec:
        for j in range(J):
            for a, b in _tramos(rng, T, 10.0, 60.0):
                if rng.random() < spec["equipo"]:
                    x[a:b, j, 4] = 1 - x[a:b, j, 4]
    if "ruido" in spec:
        m = spec["ruido"]
        kx = _escala_velocidad(x[..., 0], x[..., 2], mask); ky = _escala_velocidad(x[..., 1], x[..., 3], mask)
        x[..., 0] += _ruido_suave(rng, T, J, m / CAMPO_M[0]); x[..., 1] += _ruido_suave(rng, T, J, m / CAMPO_M[1])
        for c, k in ((0, kx), (1, ky)):
            d = np.zeros((T, J), np.float32); d[1:-1] = (x[2:, :, c] - x[:-2, :, c]) / 2
            x[..., 2 + c] = k * d
    if "reimputar" in spec:
        vis = (x[..., 5] > 0) & mask
        k = (_escala_velocidad(x[..., 0], x[..., 2], mask), _escala_velocidad(x[..., 1], x[..., 3], mask))
        t = np.arange(T)
        for j in range(J):
            v = np.where(vis[:, j])[0]
            if len(v) == 0 or len(v) == T:
                continue
            fuera = ~vis[:, j]
            for c in range(2):
                p = np.interp(t, v, x[v, j, c])
                ps = _suavizar(p, 13); d = np.zeros_like(ps); d[1:-1] = (ps[2:] - ps[:-2]) / 2
                x[fuera, j, c] = p[fuera]; x[fuera, j, 2 + c] = k[c] * d[fuera]
    if "sin_repeticiones" in spec:
        nadie = ((x[..., 5] > 0) & mask).sum(1) == 0
        mask[nadie] = False
    if "en_plano" in spec:
        mask &= x[..., 5] > 0
    if "sin_campo" in spec:
        x[..., 0:4] = 0.0
    if "sin_rol" in spec:
        rol[:] = 0
    if "sin_jugadores" in spec:
        mask[:] = False
    x[~mask] = 0.0; rol[~mask] = 0
    return x.astype(np.float16), rol, mask
