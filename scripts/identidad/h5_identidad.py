"""Estadística de la verdad de identidad de FOOTPASS (paso 0.2 del plan; evaluacion.md §2 y §8). Sin GPU ni vídeo.

Primero la comprobación de semántica de la nota 15 §8.1 (paso de fotograma, rango de ids, dorsal y lado únicos por
id, huecos cortos, tramos lineales). Después, por partido y mitad: dorsales y roles de cada ``PLAYER_ID``, unicidad
de (club, dorsal) por fotograma, entradas y salidas (sustituciones), rachas con caja por jugador (R, el suelo de
fragmentación de la puerta P0), distribución de huecos, fracción de cajas en tramo lineal (interpoladas) y alto de
caja de los visibles. Escribe ``output/identidad/verdad/<partido>.json``.

Solo partidos de desarrollo (train): val es solo evaluación y no se abre para diagnosticar.

    python scripts/identidad/h5_identidad.py game_10 game_21
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

H5 = {"train": ROOT / "datasets/SoccerNet/pcbas-2026/labels/train_tactical_data.h5",
      "valid": ROOT / "datasets/SoccerNet/pcbas-2026/labels/val_tactical_data.h5"}
VAL = {"game_18", "game_24", "game_47"}
SALIDA = ROOT / "output/identidad/verdad"
FPS = 25.0
# Columnas del h5 táctico (raw/tactical_data_format.txt)
FR, PID, L2R, SHIRT, ROLE, X, Y, VX, VY, BX, BY, BW, BH, CLS = range(14)
HUECOS_S = (0, 0.5, 2, 5, 10, 30, 120, 1e9)


def leer(h5: Path, game: str) -> dict[str, np.ndarray]:
    with h5py.File(h5, "r") as h:
        return {k.rsplit("_", 1)[1]: h[k][:] for k in sorted(h) if k.rsplit("_", 1)[0] == game}


def semantica(a: np.ndarray) -> dict:
    """La comprobación de la nota 15 §8.1 sobre una mitad, devuelta como diccionario."""
    fr, pid, vis = a[:, FR].astype(np.int64), a[:, PID].astype(int), ~np.isnan(a[:, BX])
    uf, n = np.unique(fr, return_counts=True)
    club = [np.unique(fr[pid // 100 == c], return_counts=True)[1] for c in (1, 2)]
    ids = np.unique(pid)

    def varios(col: int) -> int:
        return sum(len(np.unique(v[~np.isnan(v)])) > 1 for v in (a[pid == p, col] for p in ids))

    cortos = huecos = lineales = 0
    for p in ids:
        s = a[(pid == p) & vis]
        s = s[np.argsort(s[:, FR])]
        falta = np.diff(s[:, FR]) - 1
        huecos += int((falta > 0).sum()); cortos += int(((falta > 0) & (falta < 50)).sum())
        if len(s) > 2:
            recto = np.abs(np.diff(s[:, BX:BH + 1], 2, axis=0)).max(1) < 1e-6
            lineales += int((recto & (falta[:-1] == 0) & (falta[1:] == 0)).sum())
    return {"fotogramas": [int(uf[0]), int(uf[-1])], "paso1": [int((np.diff(uf) == 1).sum()), len(uf) - 1],
            "ids": [int(ids.min()), int(ids.max()), len(ids)], "filas_por_fotograma": [int(n.min()), int(n.max())],
            "por_club": [[int(c.min()), int(c.max())] if len(c) else None for c in club],
            "dorsal_nan": int(np.isnan(a[:, SHIRT]).sum()), "ids_mas_de_un_dorsal": varios(SHIRT),
            "ids_mas_de_un_lado": varios(L2R), "ids_mas_de_un_rol": varios(ROLE),
            "huecos_menores_50": [cortos, huecos], "cajas_tramo_lineal_exacto": [lineales, int(vis.sum())],
            "orden_primer_fotograma": pid[fr == uf[0]].tolist()}


def rachas(frames: np.ndarray) -> list[tuple[int, int]]:
    """Tramos de fotogramas consecutivos [f0, f1] de un conjunto ordenado."""
    if len(frames) == 0:
        return []
    cut = np.flatnonzero(np.diff(frames) > 1)
    starts = np.concatenate([[0], cut + 1]); ends = np.concatenate([cut, [len(frames) - 1]])
    return [(int(frames[a]), int(frames[b])) for a, b in zip(starts, ends)]


def tramo_lineal(box: np.ndarray, frames: np.ndarray, min_len: int = 5, tol_px: float = 0.5) -> np.ndarray:
    """Máscara de cajas en tramo lineal: >= min_len fotogramas seguidos con segunda diferencia de la caja < tol_px
    (evaluacion.md §2: las cajas de huecos < 50 fotogramas están interpoladas)."""
    m = np.zeros(len(frames), dtype=bool)
    if len(frames) < 3:
        return m
    seg = (np.diff(frames[:-1]) == 1) & (np.diff(frames[1:]) == 1)
    recto = seg & (np.abs(np.diff(box, 2, axis=0)).max(1) < tol_px)  # recto[i]: i, i+1, i+2 alineados
    i = 0
    while i < len(recto):
        if not recto[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(recto) and recto[j + 1]:
            j += 1
        if j - i + 3 >= min_len:
            m[i:j + 3] = True
        i = j + 1
    return m


def mitad(a: np.ndarray) -> dict:
    fr, pid, vis = a[:, FR].astype(np.int64), a[:, PID].astype(int), np.nan_to_num(a[:, BW]) > 0
    f0, f1 = int(fr.min()), int(fr.max())
    jugadores = {}
    n_rachas, huecos, lineales, n_vis = [], [], 0, 0
    altos = a[vis, BH]
    for p in np.unique(pid):
        s = a[pid == p]
        s = s[np.argsort(s[:, FR])]
        sv = s[np.nan_to_num(s[:, BW]) > 0]
        r = rachas(sv[:, FR].astype(np.int64))
        gaps = [(b0 - a1 - 1) / FPS for (_, a1), (b0, _) in zip(r[:-1], r[1:])]
        huecos += gaps
        lin = tramo_lineal(sv[:, BX:BH + 1], sv[:, FR].astype(np.int64)) if len(sv) else np.zeros(0, bool)
        lineales += int(lin.sum()); n_vis += len(sv)
        n_rachas.append(len(r))
        roles = np.unique(s[:, ROLE][~np.isnan(s[:, ROLE])]).astype(int).tolist()
        jugadores[int(p)] = {
            "club": int(p) // 100, "titular": int(p) % 100 <= 10, "dorsal": sorted({int(x) for x in s[:, SHIRT] if not np.isnan(x)}),
            "roles": roles, "portero_frac": round(float(np.mean(s[:, ROLE] == 1)), 3),
            "presencia": [int(s[0, FR]), int(s[-1, FR])], "entra_s": round((s[0, FR] - f0) / FPS, 1),
            "sale_s": round((f1 - s[-1, FR]) / FPS, 1), "s_con_caja": round(len(sv) / FPS, 1), "rachas": len(r),
            "rachas_1s": sum((b - a_ + 1) >= FPS for a_, b in r),
        }
    # Unicidad de (club, dorsal) por fotograma
    key = (a[:, PID].astype(int) // 100) * 1000 + np.nan_to_num(a[:, SHIRT], nan=-1).astype(int)
    comb = fr * 1_000_000 + key
    dup = int(len(comb) - len(np.unique(comb)))
    h = np.histogram(huecos, bins=HUECOS_S)[0].tolist() if huecos else [0] * (len(HUECOS_S) - 1)
    largos = [v for v in jugadores.values() if v["s_con_caja"] >= 60]
    return {
        "fotogramas": [f0, f1], "minutos": round((f1 - f0 + 1) / FPS / 60, 1), "identidades": len(jugadores),
        "por_club": {c: sum(v["club"] == c for v in jugadores.values()) for c in (1, 2)},
        "suplentes_que_entran": sorted(p for p, v in jugadores.items() if not v["titular"]),
        "salen_antes_del_final_s": {p: v["sale_s"] for p, v in jugadores.items() if v["sale_s"] > 10},
        "club_dorsal_repetido_en_fotograma": dup,
        "rachas_con_caja_por_jugador": {"mediana": float(np.median(n_rachas)), "max": int(max(n_rachas))},
        "R_jugadores_60s": {"n": len(largos), "mediana": float(np.median([v["rachas"] for v in largos])) if largos else None,
                            "mediana_rachas_1s": float(np.median([v["rachas_1s"] for v in largos])) if largos else None},
        "huecos_s": {"bordes": list(HUECOS_S[1:-1]), "n": h},
        "frac_cajas_tramo_lineal": round(lineales / max(n_vis, 1), 4),
        "alto_caja_px": {"p10": float(np.percentile(altos, 10)), "mediana": float(np.median(altos)),
                         "p90": float(np.percentile(altos, 90))} if len(altos) else None,
        "cajas_por_fotograma": round(n_vis / max(len(np.unique(fr)), 1), 2),
        "jugadores": jugadores,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("partidos", nargs="+")
    ap.add_argument("--split", default="train", choices=["train", "valid"])
    args = ap.parse_args()
    if VAL & set(args.partidos):
        raise SystemExit(f"{sorted(VAL & set(args.partidos))} son de evaluación: no se abren para diagnosticar")
    SALIDA.mkdir(parents=True, exist_ok=True)
    for g in args.partidos:
        halves = leer(H5[args.split], g)
        if not halves:
            raise SystemExit(f"{g} no está en {H5[args.split]}")
        out = {"partido": g, "split": args.split, "semantica": {k: semantica(a) for k, a in halves.items()},
               "mitades": {k: mitad(a) for k, a in halves.items()}}
        ids = {k: set(v["jugadores"]) for k, v in out["mitades"].items()}
        out["cruzan_descanso"] = len(set.intersection(*ids.values())) if len(ids) > 1 else None
        (SALIDA / f"{g}.json").write_text(json.dumps(out, indent=1, default=float))
        for k, s in out["semantica"].items():
            m = out["mitades"][k]
            print(f"{g} {k}: fot {s['fotogramas']} paso1 {s['paso1'][0]}/{s['paso1'][1]} | ids {s['ids']} | "
                  f">1 dorsal {s['ids_mas_de_un_dorsal']}, >1 lado {s['ids_mas_de_un_lado']}, >1 rol {s['ids_mas_de_un_rol']} | "
                  f"huecos<50 {s['huecos_menores_50']} | dorsal NaN {s['dorsal_nan']} | filas/fot {s['filas_por_fotograma']} "
                  f"club {s['por_club']}")
            print(f"   identidades {m['identidades']} {m['por_club']}, suplentes {m['suplentes_que_entran']}, "
                  f"(club,dorsal) repetido {m['club_dorsal_repetido_en_fotograma']} | R (≥60 s) {m['R_jugadores_60s']} | "
                  f"huecos {m['huecos_s']['n']} | lineal {m['frac_cajas_tramo_lineal']} | alto {m['alto_caja_px']} | "
                  f"cajas/fot {m['cajas_por_fotograma']}")
        print(f"   ids que cruzan el descanso: {out['cruzan_descanso']}")


if __name__ == "__main__":
    main()
