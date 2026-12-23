"""Aplica la segunda etapa «solo curvas» (``entrenar.py --sin-posiciones``, §7.41 `EJ_solo_spot`) a cualquier caché de
``SNB_tv3`` y escribe una caché con el formato del pipeline (``<vídeo>.tdeed.<nombre>.npz``: 13 clases de BAS + cabeza SN),
para medirla con la vara (`evaluar_iteracion.py`) y, si viaja, ponerla en producción.

- Entrada: las 31 curvas de la caché de `SNB_tv3` (13 BAS + 18 SN), remuestreadas a 12,5 Hz si el vídeo no va a 25 fps
  (los amateur a 30 fps dan 15 Hz con paso 2); el modelo se entrenó a 12,5 Hz.
- Salida: fondo y las 8 clases de PCBAS sustituidas por las de la segunda etapa; el «pase» de la segunda etapa (que
  incluye el pase alto) se reparte entre PASS y HIGH PASS en la proporción de las curvas originales; OUT, FREE KICK, GOAL
  y la cabeza SN se copian tal cual. Con varios modelos (semillas) se promedian las probabilidades.

Uso (contenedor, CPU o GPU):
  python scripts/estado_juego/aplicar.py --nombre SNB_tv3_e2 --modelos solo_spot --vara
  python scripts/estado_juego/aplicar.py --nombre SNB_tv3_e2m --modelos solo_spot solo_spot_s1 --videos <ruta.mp4> ...
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.estado_juego.entrenar import inferir  # noqa: E402
from scripts.estado_juego.preparar import BAS_DE, CLASES  # noqa: E402
from scripts.estado_juego.sensibilidad import cargar  # noqa: E402

HZ_MODELO = 12.5
FUENTE = "SNB_tv3"


class Curvas:
    """Lo mínimo que `inferir` necesita de un `Partido`: solo la rama del spotter."""

    def __init__(self, spot: np.ndarray):
        self.T = spot.shape[0]
        self.spot = torch.from_numpy(spot.astype(np.float16))
        self.jug = torch.zeros((self.T, 22, 9), dtype=torch.float16)
        self.rol = torch.zeros((self.T, 22), dtype=torch.int8)
        self.mask = torch.zeros((self.T, 22), dtype=torch.bool)
        self.y = torch.zeros(self.T, dtype=torch.int64)

    def ventana(self, s: int, W: int) -> tuple:
        e = s + W
        return self.jug[s:e], self.rol[s:e], self.mask[s:e], self.spot[s:e], self.y[s:e]


def remuestrear(x: np.ndarray, t_de: np.ndarray, t_a: np.ndarray) -> np.ndarray:
    """Interpola linealmente cada columna de x (len(t_de), C) a los instantes t_a."""
    return np.stack([np.interp(t_a, t_de, x[:, c]) for c in range(x.shape[1])], 1).astype(np.float32)


def aplicar(cache: Path, modelos: list, nombre: str, dev, W: int = 384) -> Path:
    z = np.load(cache)
    probs = z["probs"].astype(np.float32); classes = [str(c) for c in z["classes"]]
    probs_sn = z["probs_sn"]; stride, fps = int(z["stride"]), float(z["fps"])
    T = probs.shape[0]; hz = fps / stride
    curvas = np.concatenate([probs, probs_sn.astype(np.float32)], 1)
    t_orig = np.arange(T) / hz
    if abs(hz - HZ_MODELO) > 0.01:
        t_mod = np.arange(0.0, t_orig[-1] + 1e-9, 1.0 / HZ_MODELO)
        entrada = remuestrear(curvas, t_orig, t_mod)
    else:
        t_mod, entrada = t_orig, curvas
    p = Curvas(entrada)
    salida = np.mean([inferir(m, p, W, dev) for m in modelos], 0)          # (T', 9): fondo + CLASES
    if entrada is not curvas:
        salida = remuestrear(salida, t_mod, t_orig)
    out = probs.copy()
    out[:, 0] = salida[:, 0]
    i_pass, i_hp = classes.index("PASS"), classes.index("HIGH PASS")
    for k, c in enumerate(CLASES):
        s = salida[:, k + 1]
        if c == "pass":
            w = probs[:, i_pass] / (probs[:, i_pass] + probs[:, i_hp] + 1e-6)
            out[:, i_pass] = s * w; out[:, i_hp] = s * (1 - w)
        else:
            out[:, classes.index(BAS_DE[c])] = s
    destino = cache.with_name(cache.name.replace(f".tdeed.{FUENTE}.npz", f".tdeed.{nombre}.npz"))
    tmp = destino.with_name(destino.stem + ".tmp.npz")
    np.savez(tmp, probs=out.astype(np.float16), classes=np.array(classes), stride=stride, fps=fps,
             probs_sn=probs_sn, classes_sn=z["classes_sn"])
    tmp.rename(destino)
    return destino


def videos_vara() -> list[Path]:
    from scripts.spotter_tv.evaluar_iteracion import cache_paths
    return [p for p in cache_paths(FUENTE)]


def main() -> None:
    global HZ_MODELO
    ap = argparse.ArgumentParser()
    ap.add_argument("--nombre", required=True, help="sufijo de la caché de salida, p. ej. SNB_tv3_e2")
    ap.add_argument("--modelos", nargs="+", default=["solo_spot"], help="carpetas de output/estado_juego/ (se promedian)")
    ap.add_argument("--videos", nargs="*", default=[], help="vídeos (o sus cachés .tdeed.SNB_tv3.npz)")
    ap.add_argument("--vara", action="store_true", help="los seis vídeos de evaluar_iteracion.py")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--hz-modelo", type=float, default=HZ_MODELO, help="prueba: tratar la caché como si fuera a esta frecuencia (sin remuestrear)")
    args = ap.parse_args()
    HZ_MODELO = args.hz_modelo
    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    modelos = [cargar(n, dev) for n in args.modelos]
    caches = videos_vara() if args.vara else []
    for v in args.videos:
        v = Path(v)
        caches.append(v if v.name.endswith(f".tdeed.{FUENTE}.npz") else v.with_name(f"{v.stem}.tdeed.{FUENTE}.npz"))
    for c in caches:
        if not c.exists():
            print(f"falta {c}"); continue
        t0 = time.time(); d = aplicar(c, modelos, args.nombre, dev)
        print(f"{d.name} <- {c.parent.name}/{c.name} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
