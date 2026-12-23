"""Paso 1 del estudio de posiciones de nuestro tracking (§7.44): un ``.npz`` por partido con el formato de ``preparar.py``
(``jug`` (T, 22, 9), ``rol``, ``mask``, ``spot``, eventos) construido desde ``tracks_2d.jsonl`` + ``teams.json`` de
``tracking_val.py`` en vez del h5 táctico de FOOTPASS.

- Solo jugadores en plano (``player`` / ``goalkeeper``, nunca árbitros) con posición de campo y velocidad; hasta 22 por paso,
  por confianza. Los que no tienen H en su fotograma se descartan (un sistema honesto no sabe dónde están).
- Posición de campo → 0-1 de FOOTPASS con la orientación que eligió ``tracking_vs_footpass.py`` (``benchmark.json``) o
  ``--orientacion``.
- Velocidad: el suavizado de ``core/kinematics.py`` sobre ``field_xy`` en metros, por tracklet, pasado a las unidades de
  FOOTPASS con un factor ``k`` calibrado en el mismo partido contra la velocidad del h5 (``calibrar_k``: nuestro estimador
  sobre las posiciones perfectas de los jugadores con caja; correlación 0,995).
- Huecos ≤ ``--hueco-max`` s dentro de un tracklet se interpolan linealmente (en plano = 0, sin caja).
- Equipo: ``left_to_right`` como FOOTPASS (1 = el grupo cuyo portero juega en x > 0,5 en esa mitad); sin grupo → 0,5.
- Rol: 0 (los modelos para esta entrada se entrenan con ``sin_rol``); con ``--rol-portero`` el portero lleva el rol 1.
- ``--oraculo``: la misma construcción desde las cajas de FOOTPASS (identidad y posición perfectas, velocidad e
  interpolación nuestras): mide lo que cuesta nuestro estimador de velocidad y prueba el código sin GPU.

Sale en ``datasets/SoccerNet/pcbas-2026/estado_juego_tracking/<variante>/<partido>.npz``.
Uso (contenedor): python scripts/estado_juego/preparar_tracking.py game_18 [--variante base] [--hueco-max 1.0] [--oraculo]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.estado_juego.preparar import IMG_H, IMG_W, N_JUG, OUT as DATOS_FP  # noqa: E402
from scripts.estado_juego.tracking_vs_footpass import CAMPO, ORIENTACIONES, ROLES_JUGADOR, SALIDA, filas_footpass, velocidad_serie  # noqa: E402

DATOS_T = ROOT / "datasets/SoccerNet/pcbas-2026/estado_juego_tracking"
ROL_PORTERO_FP = 1


def series_tracking(tracks_2d: Path, stride: int, flip: tuple[bool, bool], equipo_de: dict[int, int]) -> dict[int, dict]:
    """tracker_id → {"step", "pos" (0-1 de FOOTPASS, nan sin H), "caja" (cx, cy, hh), "conf", "gk", "grupo"}."""
    acc: dict[int, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    with open(tracks_2d) as f:
        for line in f:
            r = json.loads(line)
            fr = int(r["frame_idx"])
            if fr % stride:
                continue
            for t in r["tracks"]:
                if t.get("role") not in ROLES_JUGADOR:
                    continue
                s = acc[t["tracker_id"]]
                x1, y1, x2, y2 = t["xyxy"]
                fxy = t.get("field_xy")
                if fxy is None:
                    pos = (np.nan, np.nan)
                else:
                    X = CAMPO[0] - fxy[0] if flip[0] else fxy[0]
                    Y = CAMPO[1] - fxy[1] if flip[1] else fxy[1]
                    pos = (X / CAMPO[0], Y / CAMPO[1])
                s["step"].append(fr // stride); s["pos"].append(pos)
                s["caja"].append(((x1 + x2) / 2 / IMG_W, (y1 + y2) / 2 / IMG_H, (y2 - y1) / IMG_H))
                s["conf"].append(float(t.get("confidence", 0))); s["gk"].append(t.get("role") == "goalkeeper")
    out = {}
    for tid, s in acc.items():
        o = np.argsort(s["step"], kind="stable")
        out[tid] = {k: np.asarray(v)[o] for k, v in s.items()}
        out[tid]["grupo"] = equipo_de.get(tid)
    return out


def series_oraculo(a: np.ndarray, stride: int) -> dict[int, dict]:
    """Las mismas series desde las filas con caja del h5: identidad y posición perfectas; ``grupo`` = left_to_right."""
    vis = (np.nan_to_num(a[:, 11]) > 0) & (a[:, 0] % stride == 0)
    out = {}
    for pid in np.unique(a[vis, 1]):
        s = a[vis & (a[:, 1] == pid)]; s = s[np.argsort(s[:, 0], kind="stable")]
        out[int(pid)] = {"step": (s[:, 0] // stride).astype(int), "pos": s[:, 5:7].astype(float),
                         "caja": np.stack([(s[:, 9] + s[:, 11] / 2) / IMG_W, (s[:, 10] + s[:, 12] / 2) / IMG_H, s[:, 12] / IMG_H], 1),
                         "conf": np.ones(len(s)), "gk": s[:, 4] == ROL_PORTERO_FP, "grupo": None, "l2r": s[:, 2].astype(float),
                         "vel_fp": s[:, 7:9].astype(float)}
    return out


def calibrar_k(oraculo: dict, stride: int, fps: float) -> tuple[float, float]:
    """(kx, ky): velocidad de FOOTPASS ≈ k · (nuestro estimador en campo 0-1 por paso) sobre las posiciones perfectas de los
    jugadores con caja. El ``k`` de ``degradar._escala_velocidad`` sale sesgado (~×0,6) por las trayectorias imputadas;
    este deja la velocidad en las unidades exactas que vio el modelo al entrenar (error mediano 0,002 frente a std 0,19)."""
    paso_s = stride / fps
    num, den = np.zeros(2), np.zeros(2)
    for s in oraculo.values():
        v_mps = velocidad_serie(s["step"] * stride, s["pos"] * np.array(CAMPO), fps)
        u = v_mps / np.array(CAMPO) * paso_s
        ok = ~np.isnan(u).any(1)
        num += (u[ok] * s["vel_fp"][ok]).sum(0); den += (u[ok] ** 2).sum(0)
    return float(num[0] / den[0]), float(num[1] / den[1])


def left_to_right(series: dict, inicio_h2_step: int, T: int) -> dict[tuple[int, int], float]:
    """(grupo, mitad) → bandera left_to_right de FOOTPASS: 1 para el grupo cuyo portero juega en x > 0,5; si no hay portero
    en esa mitad, el grupo con mayor x medio. Dos grupos siempre llevan banderas opuestas."""
    gk, todos = defaultdict(list), defaultdict(list)
    for s in series.values():
        if s["grupo"] is None:
            continue
        ok = ~np.isnan(s["pos"][:, 0])
        for mitad in (0, 1):
            sel = ok & ((s["step"] >= inicio_h2_step) == bool(mitad))
            if sel.any():
                todos[(s["grupo"], mitad)].extend(s["pos"][sel, 0].tolist())
                if s["gk"].any():
                    gk[(s["grupo"], mitad)].extend(s["pos"][sel & s["gk"], 0].tolist())
    out = {}
    grupos = sorted({g for g, _ in todos})
    for mitad in (0, 1):
        medias = {g: (np.mean(gk[(g, mitad)]) if gk.get((g, mitad)) else np.mean(todos[(g, mitad)]))
                  for g in grupos if todos.get((g, mitad))}
        if not medias:
            continue
        if len(medias) >= 2:
            g_der = max(medias, key=medias.get)
            for g in medias:
                out[(g, mitad)] = 1.0 if g == g_der else 0.0
        else:
            g, = medias
            out[(g, mitad)] = 1.0 if medias[g] > 0.5 else 0.0
    return out


def construir(series: dict, T: int, stride: int, fps: float, k: tuple[float, float], hueco_max_s: float, l2r: dict,
              inicio_h2_step: int, rol_portero: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    paso_s = stride / fps
    hueco_max = int(round(hueco_max_s / paso_s))
    cand: dict[int, list] = defaultdict(list)       # step → [(prioridad, feats(9), rol)]
    stats = {"muestras": 0, "sin_campo": 0, "sin_velocidad": 0, "interpoladas": 0, "sin_grupo": 0}
    for tid, s in series.items():
        st, pos = s["step"], s["pos"]
        ok = ~np.isnan(pos[:, 0])
        stats["muestras"] += len(st); stats["sin_campo"] += int((~ok).sum())
        if ok.sum() < 3:
            continue
        st_ok, pos_ok, caja_ok, conf_ok = st[ok], pos[ok], s["caja"][ok], s["conf"][ok]
        # velocidad en m/s con el estimador del pipeline → unidades de FOOTPASS (k · Δpos por paso, en campo 0-1)
        v_mps = velocidad_serie(st_ok * stride, pos_ok * np.array(CAMPO), fps)
        v_fp = np.stack([v_mps[:, 0] / CAMPO[0] * paso_s * k[0], v_mps[:, 1] / CAMPO[1] * paso_s * k[1]], 1)
        vel_ok = ~np.isnan(v_fp).any(1)
        stats["sin_velocidad"] += int((~vel_ok).sum())
        if s["grupo"] is None and "l2r" not in s:
            stats["sin_grupo"] += int(vis_n := vel_ok.sum())
        rol = ROL_PORTERO_FP if (rol_portero and s["gk"].any()) else 0

        def equipo(i: int) -> float:
            if "l2r" in s:
                return float(s["l2r"][ok][i])
            if s["grupo"] is None:
                return 0.5
            return l2r.get((s["grupo"], int(st_ok[i] >= inicio_h2_step)), 0.5)

        for i in np.flatnonzero(vel_ok):
            x, y = pos_ok[i]; cx, cy, hh = caja_ok[i]
            cand[int(st_ok[i])].append((1.0 + conf_ok[i], [x, y, v_fp[i, 0], v_fp[i, 1], equipo(i), 1.0, cx, cy, hh], rol))
        # huecos cortos: interpolación lineal de posición y velocidad, sin caja
        idx = np.flatnonzero(vel_ok)
        for i0, i1 in zip(idx, idx[1:]):
            g = int(st_ok[i1] - st_ok[i0])
            if 1 < g <= hueco_max:
                for m in range(1, g):
                    w = m / g
                    p = (1 - w) * pos_ok[i0] + w * pos_ok[i1]; v = (1 - w) * v_fp[i0] + w * v_fp[i1]
                    cand[int(st_ok[i0]) + m].append((0.5, [p[0], p[1], v[0], v[1], equipo(i0), 0.0, 0.0, 0.0, 0.0], rol))
                    stats["interpoladas"] += 1
    jug = np.zeros((T, N_JUG, 9), np.float16); rol = np.zeros((T, N_JUG), np.int8); mask = np.zeros((T, N_JUG), bool)
    recortados = 0
    for step, lst in cand.items():
        if not 0 <= step < T:
            continue
        lst.sort(key=lambda z: -z[0])
        recortados += max(0, len(lst) - N_JUG)
        for j, (_, feats, r) in enumerate(lst[:N_JUG]):
            jug[step, j] = np.asarray(feats, np.float16); rol[step, j] = r; mask[step, j] = True
    stats["recortados_a_22"] = recortados
    stats["jugadores_por_paso"] = float(mask.sum(1).mean())
    stats["pasos_con_alguien"] = float((mask.sum(1) > 0).mean())
    return jug, rol, mask, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("game")
    ap.add_argument("--variante", default="base")
    ap.add_argument("--hueco-max", type=float, default=1.0, help="segundos; 0 = sin interpolar")
    ap.add_argument("--orientacion", choices=list(ORIENTACIONES), default=None, help="por defecto la de benchmark.json")
    ap.add_argument("--rol-portero", action="store_true")
    ap.add_argument("--oraculo", action="store_true")
    ap.add_argument("--tracks", type=Path, default=None)
    args = ap.parse_args()

    z = np.load(DATOS_FP / f"{args.game}.npz", allow_pickle=True)
    T, stride, fps = int(z["T"]), int(z["stride"]), float(z["fps"])
    jug_fp = z["jug"].astype(np.float32)
    a, inicio_h2 = filas_footpass(args.game)
    inicio_h2_step = inicio_h2 // stride
    carpeta = SALIDA / args.game
    oraculo = series_oraculo(a, stride)
    k = calibrar_k(oraculo, stride, fps)
    if args.oraculo:
        series = oraculo; l2r = {}
    else:
        tracks = args.tracks or carpeta / "tracks_2d.jsonl"
        flip = ORIENTACIONES[args.orientacion] if args.orientacion else None
        if flip is None:
            bj = carpeta / "benchmark.json"
            if not bj.exists():
                raise SystemExit("falta benchmark.json (corre tracking_vs_footpass.py) o indica --orientacion")
            flip = ORIENTACIONES[json.loads(bj.read_text())["homografia"]["orientacion"]]
        teams = carpeta / "teams.json"
        equipo_de = {t["tracker_id"]: t["team_cluster"] for t in json.loads(teams.read_text())["teams"]} if teams.exists() else {}
        series = series_tracking(tracks, stride, flip, equipo_de)
        l2r = left_to_right(series, inicio_h2_step, T)
    jug, rol, mask, stats = construir(series, T, stride, fps, k, args.hueco_max, l2r, inicio_h2_step, args.rol_portero)
    out = DATOS_T / args.variante / f"{args.game}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    d = {key: z[key] for key in z.files if key not in ("jug", "rol", "mask")}
    d.update(jug=jug, rol=rol, mask=mask)
    np.savez_compressed(out, **d)
    stats.update(k_velocidad=[float(k[0]), float(k[1])], l2r={f"{g}|{m}": v for (g, m), v in l2r.items()},
                 tracklets=len(series), oraculo=args.oraculo, hueco_max_s=args.hueco_max)
    out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=1, default=float))
    print(f"{out}: jugadores/paso {stats['jugadores_por_paso']:.1f} (FOOTPASS en plano {float((jug_fp[..., 5] > 0).sum(1).mean()):.1f}), "
          f"pasos con alguien {100 * stats['pasos_con_alguien']:.0f} %, muestras {stats['muestras']} (sin campo {stats['sin_campo']}, "
          f"sin velocidad {stats['sin_velocidad']}, interpoladas {stats['interpoladas']}, recortadas {stats['recortados_a_22']}), "
          f"k = {k[0]:.1f} / {k[1]:.1f}, l2r {stats['l2r']}")


if __name__ == "__main__":
    main()
