"""Remuestrea una caché del spotter (core.ball_spotting) a otra rejilla de tiempo.

Para qué: medir el efecto del ritmo de muestreo en amateur (§7.45). El pipeline toma uno de cada dos fotogramas, así que un
partido a 30 fps se ve a 15 Hz aunque el modelo se entrenó a 12,5. Si el vídeo se pasa a 25 fps con ffmpeg y se puntúa,
la caché resultante lleva fps = 25 y sus filas no coinciden con las del vídeo original; el evaluador de amateur
(`scripts/benchmark/radiografia.AMATEUR`) fuerza los fps reales del partido, así que hay que devolver esa caché a la
rejilla original: misma cadencia de filas (fps y nº de filas de una caché de referencia del vídeo original) con
interpolación lineal en el tiempo de todas las columnas (las dos cabezas). Los instantes no cambian; solo la rejilla.
La interpolación sola rebajaba los picos estrechos (el 10 % más castigado al 80-91 %), y eso movía el umbral cruzado y los
tiros (§7.45 §6). Por eso, además, cada fila de entrada se lleva a su fila de salida más cercana quedándose con el máximo.

Uso (contenedor, CPU):
    python -m scripts.spotter_tv.remuestrear_cache ENTRADA.npz SALIDA.npz --como REFERENCIA.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from core.ball_spotting import SpotScores, read_scores, write_scores


def remuestrear(s: SpotScores, fps_out: float, n_out: int | None = None, stride_out: int | None = None) -> SpotScores:
    """Interpola `s` a la rejilla (fps_out, stride_out) con `n_out` filas (por defecto, las que cubren la misma duración)."""
    stride_out = stride_out or s.stride
    t_in = np.arange(len(s.probs)) * s.stride / s.fps
    if n_out is None:
        n_out = int(np.floor(t_in[-1] * fps_out / stride_out)) + 1
    t_out = np.arange(n_out) * stride_out / fps_out
    j = np.clip(np.rint(t_in * fps_out / stride_out).astype(int), 0, n_out - 1)  # fila de salida más cercana

    def interp(m: np.ndarray) -> np.ndarray:
        m32 = m.astype(np.float32)
        out = np.stack([np.interp(t_out, t_in, m32[:, c]) for c in range(m32.shape[1])], 1)
        np.maximum.at(out, j, m32)  # conserva la altura de los picos
        return out.astype(np.float16)

    return SpotScores(probs=interp(s.probs), classes=s.classes, stride=stride_out, fps=float(fps_out),
                      sn_probs=None if s.sn_probs is None else interp(s.sn_probs), sn_classes=s.sn_classes)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("entrada", type=Path)
    ap.add_argument("salida", type=Path)
    ap.add_argument("--como", type=Path, required=True, help="caché del vídeo original: da fps, paso y número de filas")
    a = ap.parse_args()
    ref, s = read_scores(a.como), read_scores(a.entrada)
    out = remuestrear(s, ref.fps, len(ref.probs), ref.stride)
    write_scores(a.salida, out)
    print(f"{a.entrada.name}: {len(s.probs)} filas a {s.fps:.3f} fps -> {a.salida.name}: {len(out.probs)} filas a {out.fps:.3f} fps "
          f"(duración {s.duration_s():.1f} s -> {out.duration_s():.1f} s)")


if __name__ == "__main__":
    main()
