"""Fase 2 v1: estado del juego por candidato a partir de las posiciones tácticas anotadas de FOOTPASS (sin GPU).

FOOTPASS trae, por frame (25 fps, numeración absoluta del vídeo) y jugador, la posición en el campo (x, y en [0, 1]: x a lo
largo, porterías en x = 0 y x = 1), la velocidad, la dirección de ataque de su equipo (left_to_right), el rol y la caja en
la imagen (roi_*, solo cuando aparece en plano). **No trae balón.** Es el techo de lo que daría un tracking perfecto a la
fase 2: si con posiciones anotadas el decisor no sube, no hace falta producirlas con nuestro tracking.

Rasgos por candidato en tres ventanas (antes −2..−0,2 s, en ±0,2 s, después 0,2..2 s), una tardía (2..5 s) y cambios:
- dónde está el juego (sin balón, el centroide de los jugadores lo sigue): distancia del centroide a la portería más
  cercana, jugadores en el área de ese lado, dispersión (std x, std y), jugador más cerca de una línea de meta;
- intensidad: velocidad media y máxima, jugadores por encima del percentil 90 de velocidad del partido (sprint);
- porteros: distancia a su propia línea de meta (el portero sale en un tiro, un centro, un córner), el del lado del juego
  y el máximo de los dos;
- cámara (caja en la imagen): jugadores en plano y altura media de la caja (zoom); su cambio tardío delata la repetición o
  la celebración;
- cambios después − antes: avance del centroide hacia la portería cercana, distancia a portería, velocidad, jugadores en
  el área; y tardío − en: jugadores en plano y zoom.
Nunca usa la columna «class» del h5 (es la etiqueta).

Uso (contenedor): python -m scripts.fase2.estado --split valid
Lee output/fase2/fichas/footpass_<split>.npz y escribe footpass_<split>_estado.npz con los rasgos «estado:*» añadidos a X.
"""
import argparse
from pathlib import Path

import h5py
import numpy as np

FICHAS = Path("output/fase2/fichas")
H5 = {"train": Path("datasets/SoccerNet/pcbas-2026/labels/train_tactical_data.h5"),
      "valid": Path("datasets/SoccerNet/pcbas-2026/labels/val_tactical_data.h5")}
FPS = 25.0
BOX_X, BOX_Y = 16.5 / 105, 20.16 / 68                      # área de penalti en coordenadas normalizadas
WIN = {"antes": (-50, -5), "en": (-5, 5), "despues": (5, 50), "tarde": (50, 125)}
COLS = ["d_porteria", "n_area", "std_x", "std_y", "x_extremo", "v_media", "v_max", "n_sprint", "portero_lado", "portero_max",
        "n_en_plano", "alto_caja"]
MAX_COLS = ["v_max", "portero_lado"]                        # también el máximo de la ventana, no solo la media
TARDE_COLS = ["v_media", "portero_lado", "n_en_plano", "alto_caja"]


def per_frame(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Agregados por frame de las filas (N, 14) de un partido: matriz densa [frame, COLS], centroide x y lado del juego."""
    fr = a[:, 0].astype(np.int64)
    order = np.argsort(fr, kind="stable"); a, fr = a[order], fr[order]
    uf, idx = np.unique(fr, return_index=True)
    n = np.diff(np.append(idx, len(a))).astype(np.float32)
    x, y, l2r, role, rw, rh = a[:, 5], a[:, 6], a[:, 2], a[:, 4], a[:, 11], a[:, 12]
    v = np.hypot(a[:, 7], a[:, 8])
    mean = lambda c: np.add.reduceat(c.astype(np.float32), idx) / n
    mx = lambda c: np.maximum.reduceat(c.astype(np.float32), idx)
    cx, cy = mean(x), mean(y)
    sx = np.sqrt(np.maximum(mean(x * x) - cx ** 2, 0)); sy = np.sqrt(np.maximum(mean(y * y) - cy ** 2, 0))
    side = (cx >= 0.5).astype(np.float32)                   # 1 = la portería derecha es la cercana
    in_y = np.abs(y - 0.5) < BOX_Y
    nb_l, nb_r = mean(((x < BOX_X) & in_y) * 1.0) * n, mean(((x > 1 - BOX_X) & in_y) * 1.0) * n
    gk = role == 1
    # left_to_right = 1 es el equipo cuyo portero está en x ≈ 1 (medido en game_18: mediana 0,885; el otro, 0,117)
    own = np.where(l2r == 1, 1 - x, x)                        # distancia de cada jugador a la línea de meta de su equipo
    gk_l, gk_r = mx(np.where(gk & (l2r == 0), own, 0)), mx(np.where(gk & (l2r == 1), own, 0))
    vis = rw > 0
    n_vis = mean(vis * 1.0) * n
    cols = {"d_porteria": np.minimum(cx, 1 - cx), "n_area": np.where(side == 1, nb_r, nb_l), "std_x": sx, "std_y": sy,
            "x_extremo": np.minimum(np.minimum.reduceat(x, idx), 1 - mx(x)), "v_media": mean(v), "v_max": mx(v),
            "n_sprint": mean((v > np.percentile(v, 90)) * 1.0) * n,   # ~2 jugadores por frame de media; lo que informa es la variación
            "portero_lado": np.where(side == 1, gk_r, gk_l), "portero_max": np.maximum(gk_l, gk_r),
            "n_en_plano": n_vis, "alto_caja": mean(np.where(vis, rh, 0)) * n / np.maximum(n_vis, 1)}
    F = np.full((int(uf.max()) + 1, len(COLS)), np.nan, np.float32)
    F[uf] = np.stack([cols[c] for c in COLS], 1)
    CX = np.full(len(F), np.nan, np.float32); CX[uf] = cx
    SIDE = np.full(len(F), np.nan, np.float32); SIDE[uf] = side
    return F, CX, SIDE


def candidate_features(F: np.ndarray, CX: np.ndarray, SIDE: np.ndarray, t: np.ndarray) -> np.ndarray:
    names = feature_names()
    out = np.zeros((len(t), len(names)), np.float32)
    frames = np.round(t * FPS).astype(np.int64)
    ci = {c: i for i, c in enumerate(COLS)}
    for r, f in enumerate(frames):
        feats, means, cxs = [], {}, {}
        for w, (a, b) in WIN.items():
            seg = F[max(f + a, 0): max(f + b + 1, 0)]
            ok = len(seg) and not np.all(np.isnan(seg[:, 0]))
            m = np.nanmean(seg, 0) if ok else np.zeros(len(COLS), np.float32)
            means[w] = m
            cxs[w] = float(np.nanmean(CX[max(f + a, 0): max(f + b + 1, 0)])) if ok else 0.5
            if w == "tarde":
                feats += [m[ci[c]] for c in TARDE_COLS]
            else:
                feats += list(m)
                feats += [float(np.nanmax(seg[:, ci[c]])) if ok else 0.0 for c in MAX_COLS]
        seg_en = SIDE[max(f - 5, 0): f + 6]
        side = float(np.nanmean(seg_en)) if len(seg_en) and not np.all(np.isnan(seg_en)) else 0.5
        hacia = (cxs["despues"] - cxs["antes"]) * (1.0 if side >= 0.5 else -1.0)
        d = means["despues"] - means["antes"]; dt = means["tarde"] - means["en"]
        feats += [hacia, d[ci["d_porteria"]], d[ci["v_media"]], d[ci["n_area"]], dt[ci["n_en_plano"]], dt[ci["alto_caja"]]]
        seg = F[max(f - 5, 0): f + 6]
        feats.append(0.0 if len(seg) and not np.all(np.isnan(seg[:, 0])) else 1.0)
        out[r] = feats
    return out


def feature_names() -> list[str]:
    names = []
    for w in WIN:
        if w == "tarde":
            names += [f"estado:{w}:{c}" for c in TARDE_COLS]
        else:
            names += [f"estado:{w}:{c}" for c in COLS] + [f"estado:{w}:max_{c}" for c in MAX_COLS]
    names += ["estado:cambio:hacia_porteria", "estado:cambio:d_porteria", "estado:cambio:v_media", "estado:cambio:n_area",
              "estado:cambio_tarde:n_en_plano", "estado:cambio_tarde:alto_caja", "estado:sin_datos"]
    return names


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="valid")
    args = ap.parse_args()
    src = FICHAS / f"footpass_{args.split}.npz"
    z = np.load(src, allow_pickle=True); d = {k: z[k] for k in z.files}
    names = [str(n) for n in d["names"]]
    assert not any(n.startswith("estado:") for n in names), f"{src} ya lleva el estado del juego"
    h5 = h5py.File(H5[args.split], "r")
    extra = np.zeros((len(d["X"]), len(feature_names())), np.float32)
    for game in np.unique(d["match"]):
        rows = np.where(d["match"] == game)[0]
        a = np.concatenate([h5[f"{game}_H{h}"][:] for h in (1, 2) if f"{game}_H{h}" in h5])
        F, CX, SIDE = per_frame(a)
        extra[rows] = candidate_features(F, CX, SIDE, d["t"][rows].astype(np.float64))
        print(f"{game}: {len(rows)} candidatos, {len(a)} filas tácticas, {int((extra[rows][:, -1] == 1).sum())} sin datos", flush=True)
    d["X"] = np.concatenate([d["X"], extra], 1).astype(np.float32)
    d["names"] = np.array(names + feature_names())
    out = FICHAS / f"footpass_{args.split}_estado.npz"
    np.savez(out, **d)
    print(f"{out}: {d['X'].shape[1]} rasgos ({len(feature_names())} de estado)")


if __name__ == "__main__":
    main()
