"""Banco de identidad frente a FOOTPASS (evaluacion.md §3, §4 y §8). Sin GPU ni vídeo.

Empareja por IoU ≥ 0,5 (voraz) nuestras cajas con las cajas visibles del h5, en los fotogramas **pares** (comparable
entre paso 1 y paso 2), con **todas las cajas de los tracklets votados jugador o portero**. Guarda los pares una vez
(``pares.npz``) y puntúa sobre ellos la identidad ``u`` (``tracker_id`` o ``player_id``) contra el jugador real ``j``:

- CCN = pares con el nombre correcto / cajas de verdad = recall × CN × EN, en tres niveles de nombre: lectura cruda
  (dorsal de la detección), voto por tracklet e identidad final (``--identidad``). Porteros (``ROLE_ID == 1``) aparte.
- IDR-m (mejor emparejamiento uno a uno u ↔ j / cajas de verdad), CIM (mediana y mínimo), Frag≥1s por jugador y mitad
  (y la definición antigua), PI, reentradas por duración del hueco, ventanas y RP.
- Posición: error en metros por origen de la H y por alto de caja; CU2.
- Cada cifra con y sin las cajas en tramo lineal (interpoladas) e intervalos por remuestreo de bloques de 1 min.

Convenios (§3): el nulo no es identidad; un anónimo es identidad pero no nombre; un nombre sobre una caja sin verdad no
penaliza.

    python scripts/identidad/banco.py game_10 --tracks output/identidad/volcado/game_10/tracks.jsonl \
        --teams output/identidad/volcado/game_10/teams.json --salida output/identidad/banco/game_10/linea_base
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.identidad.h5_identidad import (BH, BW, BX, BY, FR, H5, PID, ROLE, SHIRT, VAL, X, Y,  # noqa: E402
                                            leer, tramo_lineal)

FPS = 25.0
CAMPO = (105.0, 68.0)
ROLES_JUGADOR = {"player", "goalkeeper"}
VENTANAS_S = (30, 60, 120, 300, 600, 1200)
HUECOS_REENTRADA = ((2, 5), (5, 10), (10, 30), (30, 120), (120, 1e9))


# ---------------------------------------------------------------- lectura

def verdad(game: str, split: str, h5: Path | None = None) -> tuple[np.ndarray, int]:
    halves = leer(h5 or H5[split], game)
    if not halves:
        raise SystemExit(f"{game} no está en el h5 de {split}")
    a = np.concatenate([halves[k] for k in sorted(halves)])
    return a, int(halves["H2"][:, FR].min()) if "H2" in halves else 10 ** 9


def leer_tracks(path: Path, id_field: str = "tracker_id") -> dict[int, list[dict]]:
    out = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[int(r["frame_idx"])] = r.get("tracks", [])
    return out


def roles_votados(tracks: dict[int, list[dict]]) -> dict[int, str]:
    c: dict[int, Counter] = defaultdict(Counter)
    for ts in tracks.values():
        for t in ts:
            c[int(t["tracker_id"])][t.get("role")] += 1
    return {tid: cnt.most_common(1)[0][0] for tid, cnt in c.items()}


def leer_origen(path: Path | None) -> dict[int, tuple[str, float]]:
    """frame_idx -> (h_source, h_gap_s) de una caché de homografía (plana o propagada)."""
    out: dict[int, tuple[str, float]] = {}
    if path is None or not Path(path).exists():
        return out
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            src = r.get("source", "model")
            if r.get("homography") is None:
                src = "untrusted" if src == "untrusted" else "none"
            elif src is None:
                src = "untrusted"
            out[int(r["frame_idx"])] = (src, float(r.get("anchor_gap_s", 0.0) or 0.0))
    return out


class Identidad:
    """``<vídeo>.identity.json`` (diseno.md §6): (tracker_id, fotograma) -> player_id y su ficha."""

    def __init__(self, path: Path) -> None:
        d = json.loads(Path(path).read_text())
        self.players = {int(p["player_id"]): p for p in d.get("players", [])}
        self.seg: dict[int, list[tuple[int, int, int | None]]] = defaultdict(list)
        for s in d.get("segments", []):
            self.seg[int(s["tracker_id"])].append((int(s["f0"]), int(s["f1"]),
                                                   None if s.get("player_id") is None else int(s["player_id"])))

    def player(self, tid: int, f: int) -> int | None:
        for f0, f1, pid in self.seg.get(tid, ()):
            if f0 <= f <= f1:
                return pid
        return None


# ---------------------------------------------------------------- pares

def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def _greedy(m: np.ndarray, umbral: float) -> list[tuple[int, int]]:
    pares, ua, ub = [], set(), set()
    for i, j in zip(*np.unravel_index(np.argsort(-m, axis=None), m.shape)):
        if m[i, j] < umbral:
            break
        if i in ua or j in ub:
            continue
        pares.append((int(i), int(j))); ua.add(i); ub.add(j)
    return pares


def construir_pares(gt: np.ndarray, h2_start: int, tracks: dict[int, list[dict]], iou: float = 0.5,
                    solo_pares: bool = True) -> dict[str, np.ndarray]:
    """Una fila por caja de verdad visible en los fotogramas evaluados (pares y presentes en ``tracks``), con su par
    nuestro o −1. Así el denominador (cajas de verdad) y los pares viven en la misma tabla."""
    votado = roles_votados(tracks)
    vis = np.nan_to_num(gt[:, BW]) > 0
    g = gt[vis]
    fr = g[:, FR].astype(np.int64)
    # Tramos lineales por jugador (cajas probablemente interpoladas)
    lineal = np.zeros(len(g), dtype=bool)
    for p in np.unique(g[:, PID]):
        idx = np.flatnonzero(g[:, PID] == p)
        idx = idx[np.argsort(fr[idx])]
        lineal[idx] = tramo_lineal(g[idx, BX:BH + 1], fr[idx])
    keep = np.isin(fr, np.fromiter(tracks.keys(), dtype=np.int64)) & ((fr % 2 == 0) if solo_pares else True)
    g, fr, lineal = g[keep], fr[keep], lineal[keep]
    n = len(g)
    out = {"frame": fr, "pid": g[:, PID].astype(np.int32), "shirt": g[:, SHIRT].astype(np.int32),
           "club": (g[:, PID] // 100).astype(np.int8), "gk": (g[:, ROLE] == 1), "lineal": lineal,
           "half": np.where(fr >= h2_start, 2, 1).astype(np.int8), "alto": g[:, BH].astype(np.float32),
           "gt_xy": np.column_stack([g[:, X] * CAMPO[0], g[:, Y] * CAMPO[1]]).astype(np.float32),
           "tid": np.full(n, -1, np.int64), "jersey": np.full(n, -1, np.int32), "role": np.full(n, "", dtype=object),
           "xy": np.full((n, 2), np.nan, np.float32)}
    order = np.argsort(fr, kind="stable")
    bounds = np.flatnonzero(np.diff(fr[order])) + 1
    for rows in np.split(order, bounds):
        if not len(rows):
            continue
        f = int(fr[rows[0]])
        ours = [t for t in tracks.get(f, []) if votado.get(int(t["tracker_id"])) in ROLES_JUGADOR]
        if not ours:
            continue
        a = np.array([t["xyxy"] for t in ours], dtype=float)
        b = np.column_stack([g[rows, BX], g[rows, BY], g[rows, BX] + g[rows, BW], g[rows, BY] + g[rows, BH]])
        for i, j in _greedy(_iou(a, b), iou):
            r, t = rows[j], ours[i]
            out["tid"][r] = int(t["tracker_id"])
            out["jersey"][r] = -1 if t.get("jersey") is None else int(t["jersey"])
            out["role"][r] = t.get("role") or ""
            if t.get("field_xy") is not None:
                out["xy"][r] = t["field_xy"]
    return out


# ---------------------------------------------------------------- nombres

def mapa_club(team_of: dict[int, int], pares: dict) -> dict[int, int]:
    """Grupo de equipo nuestro (0/1) -> club de FOOTPASS (1/2): la correspondencia que más pares acierta."""
    m = pares["tid"] >= 0
    t = np.array([team_of.get(int(u), -1) for u in pares["tid"][m]])
    c = pares["club"][m]
    directo = int(((t == 0) & (c == 1)).sum() + ((t == 1) & (c == 2)).sum())
    cruzado = int(((t == 0) & (c == 2)).sum() + ((t == 1) & (c == 1)).sum())
    return {0: 1, 1: 2} if directo >= cruzado else {0: 2, 1: 1}


def nombres(pares: dict, nivel: str, team_of: dict[int, int], ident: Identidad | None = None) -> np.ndarray:
    """(club, dorsal) por par, o None. Portero = dorsal −2 (su nombre es (club, portero))."""
    club = mapa_club(team_of, pares)
    out = np.full(len(pares["tid"]), None, dtype=object)
    if nivel == "identidad":
        for r in np.flatnonzero(pares["tid"] >= 0):
            pid = ident.player(int(pares["tid"][r]), int(pares["frame"][r]))
            p = ident.players.get(pid) if pid is not None else None
            if p is None or p.get("state") != "named" or p.get("team") is None:
                continue
            j = -2 if p.get("role") == "goalkeeper" else p.get("jersey")
            if j is not None:
                out[r] = (club[int(p["team"])], int(j))
        return out
    voto: dict[int, int] = {}
    if nivel == "tracklet":
        c: dict[int, Counter] = defaultdict(Counter)
        for u, j in zip(pares["tid"], pares["jersey"]):
            if u >= 0 and j >= 0:
                c[int(u)][int(j)] += 1
        voto = {u: cnt.most_common(1)[0][0] for u, cnt in c.items()}
    for r in np.flatnonzero(pares["tid"] >= 0):
        u = int(pares["tid"][r])
        if u not in team_of:
            continue
        j = int(pares["jersey"][r]) if nivel == "cruda" else voto.get(u, -1)
        if pares["role"][r] == "goalkeeper" and nivel == "cruda":
            j = -2
        if j >= 0 or j == -2:
            out[r] = (club[team_of[u]], j)
    return out


# ---------------------------------------------------------------- métricas

def ccn(pares: dict, nom: np.ndarray, mask: np.ndarray) -> dict:
    """CN, EN y CCN sobre las cajas de verdad de ``mask``; errores partidos en fuera de plantilla y otro jugador."""
    plantilla = {(int(c), int(s)) for c, s in zip(pares["club"], pares["shirt"])}
    n_gt = int(mask.sum())
    emp = mask & (pares["tid"] >= 0)
    con = emp & np.array([x is not None for x in nom], dtype=bool)
    gk = pares["gk"]
    real = np.array([(int(c), -2 if g else int(s)) for c, s, g in zip(pares["club"], pares["shirt"], gk)], dtype=object)
    bien = np.array([n is not None and tuple(n) == tuple(rr) for n, rr in zip(nom, real)], dtype=bool) & con
    fuera = np.array([n is not None and n[1] != -2 and tuple(n) not in plantilla for n in nom], dtype=bool) & con & ~bien
    return {"cajas": n_gt, "recall": _r(emp.sum(), n_gt), "CN": _r(con.sum(), emp.sum()), "EN": _r(bien.sum(), con.sum()),
            "CCN": _r(bien.sum(), n_gt), "err_fuera_plantilla": int(fuera.sum()),
            "err_otro_jugador": int((con & ~bien & ~fuera).sum())}


def _r(a, b) -> float | None:
    return round(float(a) / float(b), 4) if b else None


def contingencia(u: np.ndarray, j: np.ndarray) -> tuple[np.ndarray, list, list]:
    us = sorted(set(u.tolist()) - {-1}); js = sorted(set(j.tolist()))
    iu = {x: k for k, x in enumerate(us)}; ij = {x: k for k, x in enumerate(js)}
    C = np.zeros((len(us), len(js)), dtype=np.int64)
    for a, b in zip(u, j):
        if a >= 0:
            C[iu[int(a)], ij[int(b)]] += 1
    return C, us, js


def idr_m(u: np.ndarray, j: np.ndarray, n_gt: int) -> float | None:
    from scipy.optimize import linear_sum_assignment

    C, _, _ = contingencia(u, j)
    if C.size == 0:
        return 0.0 if n_gt else None
    r, c = linear_sum_assignment(-C)
    return _r(C[r, c].sum(), n_gt)


def identidad_metricas(pares: dict, u: np.ndarray, mask: np.ndarray, paso_s: float, min_caja_s: float = 60) -> dict:
    """IDR-m, CIM, Frag≥1s (y antigua), PI sobre las cajas de verdad de ``mask``. ``u`` = −1 es nulo."""
    j = pares["pid"]
    m = mask
    n_gt = int(m.sum())
    emp = m & (pares["tid"] >= 0)
    C, us, js = contingencia(u[emp], j[emp])
    res = {"IDR_m": idr_m(u[emp], j[emp], n_gt)}
    # CIM: por jugador con >= 60 s de caja; denominador = todos sus pares (incluido el nulo)
    caja_s = Counter(j[m].tolist())
    cim = []
    for k, jj in enumerate(js):
        if caja_s[jj] * paso_s < min_caja_s:
            continue
        tot = int((emp & (j == jj)).sum())
        cim.append(C[:, k].max() / tot if tot and len(us) else 0.0)
    res["CIM"] = {"mediana": round(float(np.median(cim)), 4) if cim else None,
                  "min": round(float(np.min(cim)), 4) if cim else None, "jugadores": len(cim)}
    # Frag≥1s por (jugador, mitad)
    frag, frag_old, nulos = {"titular": [], "suplente": []}, [], []
    for jj in js:
        for h in (1, 2):
            sel = m & (j == jj) & (pares["half"] == h)
            if sel.sum() * paso_s < min_caja_s:
                continue
            uu = u[sel & (pares["tid"] >= 0)]
            uu_nn = uu[uu >= 0]
            cnt = Counter(uu_nn.tolist())
            frag["titular" if jj % 100 <= 10 else "suplente"].append(sum(v * paso_s >= 1.0 for v in cnt.values()))
            frag_old.append(len(cnt))
            nulos.append(float((uu < 0).mean()) if len(uu) else 0.0)
    res["Frag1s"] = {k: (round(float(np.median(v)), 1) if v else None) for k, v in frag.items()}
    res["Frag_antigua_mediana"] = round(float(np.median(frag_old)), 1) if frag_old else None
    res["frac_pares_nulos"] = round(float(np.mean(nulos)), 4) if nulos else None
    # PI
    if C.size:
        res["PI"] = _r(C.max(1).sum(), C.sum())
        res["PI_frac_ids_90"] = _r((C.max(1) / np.maximum(C.sum(1), 1) >= 0.9).sum(), len(us))
    else:
        res["PI"] = res["PI_frac_ids_90"] = None
    res["identidades"] = len(us)
    return res


def reentradas(pares: dict, u: np.ndarray, paso_s: float) -> dict:
    """Huecos de caja de un jugador ≥ 2 s: con qué identidad vuelve. Clases: misma, otra, de otro jugador, nulo."""
    j, f = pares["pid"], pares["frame"]
    C, us, js = contingencia(u, j)
    dueño = {us[k]: js[int(C[k].argmax())] for k in range(len(us))} if C.size else {}
    out = {f"{lo}-{hi if hi < 1e9 else 'inf'} s": Counter() for lo, hi in HUECOS_REENTRADA}
    out["descanso"] = Counter()
    for jj in np.unique(j):
        idx = np.flatnonzero(j == jj)
        idx = idx[np.argsort(f[idx])]
        for a, b in zip(idx[:-1], idx[1:]):
            gap = (f[b] - f[a]) / FPS - paso_s
            if gap < 2:
                continue
            ua, ub = int(u[a]), int(u[b])
            if ua < 0 or ub < 0:
                clase = "nulo"
            elif ua == ub:
                clase = "misma"
            elif dueño.get(ub) not in (None, jj):
                clase = "de_otro_jugador"
            else:
                clase = "otra"
            if pares["half"][a] != pares["half"][b]:
                out["descanso"][clase] += 1
                continue
            for lo, hi in HUECOS_REENTRADA:
                if lo <= gap < hi:
                    out[f"{lo}-{hi if hi < 1e9 else 'inf'} s"][clase] += 1
    tot = sum((c for c in out.values()), Counter())
    no_nulo = tot["misma"] + tot["otra"] + tot["de_otro_jugador"]
    return {"por_hueco": {k: dict(v) for k, v in out.items()}, "misma_sobre_no_nulas": _r(tot["misma"], no_nulo),
            "frac_nulo": _r(tot["nulo"], sum(tot.values()))}


def ventanas(pares: dict, u: np.ndarray, mask: np.ndarray) -> dict:
    """IDR-m en ventanas de 30 s a 20 min, por mitad y partido; RP = IDR-m(mitad) / IDR-m(30 s)."""
    f, j = pares["frame"], pares["pid"]
    res = {}
    for w in VENTANAS_S:
        num = den = 0.0
        for h in (1, 2):
            sel_h = mask & (pares["half"] == h)
            if not sel_h.any():
                continue
            b = ((f - f[sel_h].min()) // int(w * FPS))
            for k in np.unique(b[sel_h]):
                s = sel_h & (b == k)
                e = s & (pares["tid"] >= 0)
                v = idr_m(u[e], j[e], int(s.sum()))
                num += (v or 0.0) * s.sum(); den += s.sum()
        res[f"{w}s"] = _r(num, den)
    num = den = 0.0
    for h in (1, 2):
        s = mask & (pares["half"] == h)
        e = s & (pares["tid"] >= 0)
        if s.any():
            num += (idr_m(u[e], j[e], int(s.sum())) or 0.0) * s.sum(); den += s.sum()
    res["mitad"] = _r(num, den)
    e = mask & (pares["tid"] >= 0)
    res["partido"] = idr_m(u[e], j[e], int(mask.sum()))
    res["RP"] = _r(res["mitad"], res["30s"]) if res["30s"] else None
    return res


def posicion(pares: dict, origen: dict[int, tuple[str, float]], mask: np.ndarray) -> dict:
    """Error en metros por origen de la H y alto de caja; orientación de ejes por mitad (la de menor mediana)."""
    ok = mask & np.isfinite(pares["xy"]).all(1)
    err = np.full(len(ok), np.nan)
    for h in (1, 2):
        s = ok & (pares["half"] == h)
        if not s.any():
            continue
        best = None
        for fx in (False, True):
            for fy in (False, True):
                p = pares["xy"][s].astype(float).copy()
                if fx:
                    p[:, 0] = CAMPO[0] - p[:, 0]
                if fy:
                    p[:, 1] = CAMPO[1] - p[:, 1]
                e = np.linalg.norm(p - pares["gt_xy"][s], axis=1)
                if best is None or np.median(e) < np.median(best):
                    best = e
        err[s] = best
    src = np.array([origen.get(int(fr), ("sin_caché", 0.0))[0] for fr in pares["frame"]])
    alto_med = float(np.median(pares["alto"][mask])) if mask.any() else 0.0

    def resumen(sel: np.ndarray) -> dict:
        e = err[sel & np.isfinite(err)]
        if not len(e):
            return {"n": 0}
        return {"n": int(len(e)), "mediana": round(float(np.median(e)), 3), "p90": round(float(np.percentile(e, 90)), 3),
                "FE5": round(float((e > 5).mean()), 4)}

    return {"global": resumen(ok), "por_origen": {s: resumen(ok & (src == s)) for s in sorted(set(src[ok]))},
            "lejos": resumen(ok & (pares["alto"] < alto_med)), "cerca": resumen(ok & (pares["alto"] >= alto_med)),
            "CU2": _r((np.nan_to_num(err, nan=99) < 2).sum(), mask.sum()),
            "cobertura_h": _r(ok.sum(), (mask & (pares["tid"] >= 0)).sum())}


def intervalo(pares: dict, mask: np.ndarray, fn, reps: int = 200, seed: int = 0) -> list[float] | None:
    """IC 95 % por remuestreo de bloques de 1 min (``fn(sel) -> float``)."""
    rng = np.random.default_rng(seed)
    blk = pares["frame"] // int(60 * FPS)
    ub = np.unique(blk[mask])
    if len(ub) < 5:
        return None
    pos = {b: np.flatnonzero(mask & (blk == b)) for b in ub}
    vals = []
    for _ in range(reps):
        idx = np.concatenate([pos[b] for b in rng.choice(ub, len(ub), replace=True)])
        sel = np.zeros(len(mask), bool)
        cnt = np.bincount(idx, minlength=len(mask))
        sel[cnt > 0] = True  # aproximación: presencia (no multiplicidad) del bloque
        v = fn(sel)
        if v is not None:
            vals.append(v)
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)] if vals else None


def evaluar(pares: dict, team_of: dict[int, int], ident: Identidad | None, origen: dict, paso_s: float,
            con_intervalos: bool = True) -> dict:
    u_trk = pares["tid"].astype(np.int64)
    if ident is not None:
        u = np.array([(-1 if t < 0 else (ident.player(int(t), int(f)) if ident.player(int(t), int(f)) is not None else -1))
                      for t, f in zip(pares["tid"], pares["frame"])], dtype=np.int64)
    else:
        u = u_trk
    out = {"cajas_de_verdad": int(len(u)), "frac_lineal": _r(pares["lineal"].sum(), len(u))}
    niveles = ["cruda", "tracklet"] + (["identidad"] if ident is not None else [])
    for etiqueta, mask in (("todas", np.ones(len(u), bool)), ("sin_lineales", ~pares["lineal"])):
        campo = mask & ~pares["gk"]
        bloque = {"nombres": {nv: ccn(pares, nombres(pares, nv, team_of, ident), campo) for nv in niveles}}
        bloque["porteros"] = {nv: ccn(pares, nombres(pares, nv, team_of, ident), mask & pares["gk"]) for nv in niveles}
        bloque["identidad"] = identidad_metricas(pares, u, mask, paso_s)
        bloque["ventanas"] = ventanas(pares, u, mask)
        out[etiqueta] = bloque
    out["reentradas"] = reentradas(pares, u, paso_s)
    out["posicion"] = posicion(pares, origen, np.ones(len(u), bool))
    if con_intervalos:
        nom = nombres(pares, niveles[-1], team_of, ident)
        campo = ~pares["gk"]
        out["IC95"] = {
            "CCN": intervalo(pares, campo, lambda s: ccn(pares, nom, s & campo)["CCN"]),
            "IDR_m": intervalo(pares, np.ones(len(u), bool),
                               lambda s: idr_m(u[s & (pares["tid"] >= 0)], pares["pid"][s & (pares["tid"] >= 0)], int(s.sum()))),
        }
    return out


def guardar_pares(path: Path, pares: dict) -> None:
    arr = {k: (v.astype(str) if v.dtype == object else v) for k, v in pares.items()}
    with open(path, "wb") as f:
        np.savez(f, **arr)


def cargar_pares(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d["role"] = d["role"].astype(object)
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("partido")
    ap.add_argument("--split", default="train", choices=["train", "valid"])
    ap.add_argument("--tracks", type=Path, required=True, help="tracks.jsonl o tracks_2d.jsonl")
    ap.add_argument("--teams", type=Path, default=None, help="teams.json (tracker_id -> grupo)")
    ap.add_argument("--identidad", type=Path, default=None, help="<vídeo>.identity.json de core/identity")
    ap.add_argument("--homografia", type=Path, default=None, help="caché de H para el origen (plana o propagada)")
    ap.add_argument("--paso", type=int, default=2, help="paso de los fotogramas evaluados (pares: 2)")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--sin-intervalos", action="store_true")
    ap.add_argument("--abrir-val", default="", help="apertura registrada de val: texto del registro (evaluacion.md §1)")
    args = ap.parse_args()
    if args.partido in VAL and not args.abrir_val:
        raise SystemExit(f"{args.partido} es de evaluación: solo con --abrir-val y la configuración congelada")

    args.salida.mkdir(parents=True, exist_ok=True)
    pp = args.salida / "pares.npz"
    if pp.exists():
        pares = cargar_pares(pp)
    else:
        gt, h2 = verdad(args.partido, args.split)
        pares = construir_pares(gt, h2, leer_tracks(args.tracks), args.iou)
        guardar_pares(pp, pares)
    team_of = {}
    if args.teams and args.teams.exists():
        team_of = {int(t["tracker_id"]): int(t["team_cluster"]) for t in json.loads(args.teams.read_text())["teams"]}
    ident = Identidad(args.identidad) if args.identidad else None
    res = evaluar(pares, team_of, ident, leer_origen(args.homografia), args.paso / FPS, not args.sin_intervalos)
    res.update({"partido": args.partido, "tracks": str(args.tracks), "identidad": str(args.identidad) if ident else None})
    (args.salida / "banco.json").write_text(json.dumps(res, indent=1, default=str))
    t = res["todas"]
    nv = list(t["nombres"])[-1]
    print(f"{args.partido}: cajas {res['cajas_de_verdad']} | recall {t['nombres'][nv]['recall']} | "
          + " | ".join(f"CCN {k} {v['CCN']} (CN {v['CN']}, EN {v['EN']})" for k, v in t["nombres"].items()))
    i = t["identidad"]
    print(f"  IDR-m {i['IDR_m']} | CIM {i['CIM']} | Frag≥1s {i['Frag1s']} (antigua {i['Frag_antigua_mediana']}) | "
          f"PI {i['PI']} | RP {t['ventanas']['RP']} | reentradas misma {res['reentradas']['misma_sobre_no_nulas']}")
    print(f"  posición {res['posicion']['global']} CU2 {res['posicion']['CU2']} | IC95 {res.get('IC95')}")


if __name__ == "__main__":
    main()
