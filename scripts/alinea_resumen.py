"""Localiza cada trozo de un vídeo resumen dentro del partido completo por huella de audio.

Sirve para sacar etiquetas de highlights de un par partido–resumen: qué segundos del partido eligió el resumen. Solo usa
el sonido ambiente (picos del espectrograma emparejados, con votos por desfase), así que aguanta otra codificación,
otro volumen o una locución encima, pero no un resumen con el sonido sustituido por música: en ese caso la cobertura
sale cerca de 0 y hay que alinear por imagen.

    docker exec -w /app Sports-Classification python -m scripts.alinea_resumen \
        --partido output/partidos/x/video.mp4 --resumen output/partidos/res_x/video.mp4 --salida x.json

Salida: ``cobertura`` (parte del resumen localizada), ``control`` (la misma medida con el resumen invertido en el tiempo,
que no puede casar: es el nivel de falsos) y ``tramos`` con ``resumen_s``, ``partido_s`` y ``votos``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.signal import stft

SR = 8000
N_FFT = 1024
HOP = 256                      # 32 ms por trama
S_TRAMA = HOP / SR
PICOS_POR_S = 30               # densidad de picos del espectrograma
ABANICO = 6                    # parejas por pico
DT_MAX = 63                    # tramas máximas entre los dos picos de una pareja (2 s)
VENTANA_S, PASO_S = 5.0, 1.0   # ventana del resumen que se localiza
VOTOS_MIN = 8                  # votos coincidentes para aceptar una ventana
RAZON_MIN = 2.0                # frente al segundo mejor desfase
HUECO_S = 3.0                  # hueco máximo al unir ventanas del mismo desfase


def lee_audio(ruta: str) -> np.ndarray:
    crudo = subprocess.run(["ffmpeg", "-v", "error", "-i", ruta, "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                           check=True, capture_output=True).stdout
    return np.frombuffer(crudo, dtype=np.int16).astype(np.float32) / 32768.0


def picos(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Máximos locales del espectrograma, como mucho PICOS_POR_S por segundo. Por bloques, para acotar la memoria."""
    ts, fs = [], []
    bloque = 60 * SR
    for ini in range(0, len(x), bloque):
        trozo = x[ini:ini + bloque]
        if len(trozo) < N_FFT:
            break
        _, _, z = stft(trozo, SR, nperseg=N_FFT, noverlap=N_FFT - HOP, boundary=None, padded=False)
        m = np.log(np.abs(z[8:]) + 1e-6)          # sin los graves por debajo de ~60 Hz
        m -= np.median(m, axis=1, keepdims=True)  # quita el zumbido constante de cada banda
        maximo = (maximum_filter(m, size=(21, 9)) == m) & (m > 0.5)
        f, t = np.nonzero(maximo)
        v = m[f, t]
        seg = (t * S_TRAMA).astype(int)
        orden = np.lexsort((-v, seg))
        seg_o = seg[orden]
        rango = np.arange(len(seg_o)) - np.searchsorted(seg_o, seg_o)
        elegidos = orden[rango < PICOS_POR_S]
        ts.append(t[elegidos] + ini // HOP)
        fs.append(f[elegidos])
    if not ts:
        return np.zeros(0, int), np.zeros(0, int)
    t, f = np.concatenate(ts), np.concatenate(fs)
    orden = np.lexsort((f, t))
    return t[orden], f[orden]


def huellas(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Parejas de picos cercanos: clave (f1, f2, dt) e instante del primero."""
    t, f = picos(x)
    claves, instantes = [], []
    usados = np.zeros(len(t), int)
    for salto in range(1, 60):
        if salto >= len(t):
            break
        dt = t[salto:] - t[:-salto]
        df = np.abs(f[salto:] - f[:-salto])
        ok = (dt >= 2) & (dt <= DT_MAX) & (df <= 100) & (usados[:-salto] < ABANICO)
        i = np.nonzero(ok)[0]
        usados[i] += 1
        claves.append((f[i].astype(np.int64) << 16) | (f[i + salto].astype(np.int64) << 6) | dt[i])
        instantes.append(t[i])
    if not claves:
        return np.zeros(0, np.int64), np.zeros(0, int)
    return np.concatenate(claves), np.concatenate(instantes)


def coincidencias(claves_p, t_p, claves_r, t_r) -> tuple[np.ndarray, np.ndarray]:
    """Todas las parejas iguales: instante en el resumen y desfase (partido - resumen), en tramas."""
    orden = np.argsort(claves_p, kind="stable")
    cp, tp = claves_p[orden], t_p[orden]
    a, b = np.searchsorted(cp, claves_r, "left"), np.searchsorted(cp, claves_r, "right")
    n = b - a
    n[n > 200] = 0                                # claves tan comunes que no informan
    idx_r = np.repeat(np.arange(len(claves_r)), n)
    base = np.repeat(a, n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
    return t_r[idx_r], tp[base] - t_r[idx_r]


def localiza(t_r: np.ndarray, desfase: np.ndarray, dur_r: float) -> list[dict]:
    """Mejor desfase de cada ventana del resumen; las ventanas dudosas no se devuelven."""
    orden = np.argsort(t_r, kind="stable")
    t_r, desfase = t_r[orden], desfase[orden]
    ventanas = []
    for ini in np.arange(0.0, max(dur_r - VENTANA_S, 0) + 1e-6, PASO_S):
        i, j = np.searchsorted(t_r, [ini / S_TRAMA, (ini + VENTANA_S) / S_TRAMA])
        if j - i < VOTOS_MIN:
            continue
        val, n = np.unique(desfase[i:j], return_counts=True)
        # los desfases caen entre dos tramas: suma cada valor con el siguiente contiguo
        junto = n + np.where(np.append(np.diff(val) == 1, False), np.append(n[1:], 0), 0)
        k = int(junto.argmax())
        lejos = np.abs(val - val[k]) > 3
        segundo = int(junto[lejos].max()) if lejos.any() else 0
        if junto[k] >= VOTOS_MIN and junto[k] >= RAZON_MIN * max(segundo, 1):
            ventanas.append({"ini": float(ini), "desfase": float(val[k] * S_TRAMA), "votos": int(junto[k])})
    return ventanas


def une(ventanas: list[dict]) -> list[dict]:
    """Ventanas seguidas con el mismo desfase forman un tramo. Cada ventana aporta su segundo central."""
    tramos: list[dict] = []
    for v in ventanas:
        c0 = v["ini"] + (VENTANA_S - PASO_S) / 2
        c1 = c0 + PASO_S
        u = tramos[-1] if tramos else None
        if u and abs(u["desfase"] - v["desfase"]) < 0.2 and c0 - u["fin"] <= HUECO_S:
            u["fin"], u["votos"] = c1, u["votos"] + v["votos"]
        else:
            tramos.append({"ini": c0, "fin": c1, "desfase": v["desfase"], "votos": v["votos"]})
    return tramos


def cobertura(tramos: list[dict], dur_r: float) -> float:
    return sum(t["fin"] - t["ini"] for t in tramos) / max(dur_r - VENTANA_S + PASO_S, 1.0)


def alinea(partido: str, resumen: str) -> dict:
    xp, xr = lee_audio(partido), lee_audio(resumen)
    dur_p, dur_r = len(xp) / SR, len(xr) / SR
    cp, tp = huellas(xp)
    salida = {}
    for nombre, x in (("tramos", xr), ("control", xr[::-1])):
        cr, tr = huellas(x)
        salida[nombre] = une(localiza(*coincidencias(cp, tp, cr, tr), dur_r))
    return {
        "partido": partido, "resumen": resumen, "dur_partido_s": round(dur_p, 1), "dur_resumen_s": round(dur_r, 1),
        "cobertura": round(cobertura(salida["tramos"], dur_r), 3),
        "control": round(cobertura(salida["control"], dur_r), 3),
        "tramos": [{"resumen_s": [round(t["ini"], 1), round(t["fin"], 1)],
                    "partido_s": [round(t["ini"] + t["desfase"], 1), round(t["fin"] + t["desfase"], 1)],
                    "votos": t["votos"]} for t in salida["tramos"]],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--partido", required=True, help="vídeo o audio del partido completo")
    ap.add_argument("--resumen", required=True, help="vídeo o audio del resumen")
    ap.add_argument("--salida", help="JSON de salida (por defecto solo se imprime el resumen)")
    a = ap.parse_args()
    r = alinea(a.partido, a.resumen)
    if a.salida:
        Path(a.salida).write_text(json.dumps(r, indent=1, ensure_ascii=False))
    print(f"{Path(a.resumen).parent.name or a.resumen}: cobertura {r['cobertura']:.0%} (control {r['control']:.0%}), "
          f"{len(r['tramos'])} tramos")
    for t in r["tramos"]:
        p = t["partido_s"]
        print(f"  resumen {t['resumen_s'][0]:6.1f}-{t['resumen_s'][1]:6.1f}  partido "
              f"{int(p[0]) // 60:3d}:{int(p[0]) % 60:02d}-{int(p[1]) // 60:3d}:{int(p[1]) % 60:02d}  votos {t['votos']}")


if __name__ == "__main__":
    main()
