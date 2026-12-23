"""Paso 0 del experimento «estado del juego»: ¿comparten reloj el h5 táctico de FOOTPASS, nuestras etiquetas y la caché
del spotter?

Por partido comprueba: 22 filas por fotograma, fotogramas continuos entre partes, último fotograma frente a la longitud
de la caché, que cada evento de las etiquetas encuentra su fila (fotograma, jugador) en el h5 con la misma posición, si
el par (equipo, rol) es único por fotograma (para usar huecos de rol como PAVE), la resolución de las cajas en imagen y
el desfase que mejor alinea los eventos con la curva «cualquier acción» del spotter (debe ser 0).

Uso (en el contenedor):  python scripts/estado_juego/comprobar.py [--split valid|train] [--games game_18 ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

H5 = {"train": Path("datasets/SoccerNet/pcbas-2026/labels/train_tactical_data.h5"),
      "valid": Path("datasets/SoccerNet/pcbas-2026/labels/val_tactical_data.h5")}
LABELS = Path("datasets/spotter_tv/labels/footpass")
MODEL = "SNB_tv3"


def load_game(split: str, game: str) -> np.ndarray:
    with h5py.File(H5[split], "r") as h:
        parts = [h[f"{game}_H{k}"][:] for k in (1, 2) if f"{game}_H{k}" in h]
    return parts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="valid")
    ap.add_argument("--games", nargs="*")
    args = ap.parse_args()
    files = sorted(LABELS.glob("*.json"))
    rows = []
    for p in files:
        lab = json.loads(p.read_text())
        if lab["split"] != args.split or (args.games and lab["match"] not in args.games):
            continue
        g = lab["match"]
        parts = load_game(args.split, g)
        a = np.concatenate(parts)
        fr = a[:, 0].astype(np.int64)
        uf, cnt = np.unique(fr, return_counts=True)
        filas = f"{cnt.min()}-{cnt.max()}"
        continuo = parts[1][:, 0].min() > parts[0][:, 0].max() if len(parts) == 2 else True
        video = Path(lab["video"]["1"])
        z = np.load(video.with_name(f"{video.stem}.tdeed.{MODEL}.npz"), allow_pickle=True)
        T, stride = int(z["probs"].shape[0]), int(z["stride"])
        n_frames_cache = T * stride
        # eventos de las etiquetas frente a filas del h5 (misma posición del mismo jugador en el mismo fotograma)
        key = fr * 1000 + a[:, 1].astype(np.int64)
        order = np.argsort(key); key_s = key[order]
        hits = 0; dpos = []
        evs = lab["events"]
        for e in evs:
            k = e["frame"] * 1000 + e["player_id"]
            i = np.searchsorted(key_s, k)
            if i < len(key_s) and key_s[i] == k:
                hits += 1; r = a[order[i]]
                dpos.append(abs(r[5] - e["x"]) + abs(r[6] - e["y"]))
        # (equipo, rol) único por fotograma
        pair = fr * 100 + a[:, 2].astype(np.int64) * 50 + a[:, 4].astype(np.int64)
        unico = len(np.unique(pair)) == len(pair)
        roles = np.unique(a[:, 4]).astype(int)
        ids = np.unique(a[:, 1]).astype(int)
        vis = a[:, 11] > 0
        res_x = np.nanmax(a[vis, 9] + a[vis, 11]); res_y = np.nanmax(a[vis, 10] + a[vis, 12])
        en_plano = vis.sum() / len(uf)
        # desfase óptimo: correlación entre tren de eventos y curva «cualquier acción» del spotter, en pasos de caché
        any_p = 1.0 - z["probs"][:, 0]
        tren = np.zeros(T, np.float32)
        for e in evs:
            s = e["frame"] // stride
            if 0 <= s < T:
                tren[s] = 1.0
        lags = range(-25, 26)
        cc = [float(np.dot(np.roll(tren, L), any_p)) for L in lags]
        best = list(lags)[int(np.argmax(cc))]
        rows.append((g, len(uf), filas, continuo, int(uf.max()), n_frames_cache, len(evs), hits,
                     float(np.max(dpos)) if dpos else -1, unico, len(roles), len(ids), f"{res_x:.0f}x{res_y:.0f}",
                     en_plano, best))
    print(f"| partido | fotogramas h5 | filas/fotograma | partes continuas | último fotograma h5 | fotogramas caché "
          f"| eventos | con fila en h5 | máx |Δpos| | (equipo,rol) único | roles | ids | resolución cajas | en plano | mejor desfase (pasos) |")
    print("|---" * 15 + "|")
    for r in rows:
        print("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")


if __name__ == "__main__":
    main()
