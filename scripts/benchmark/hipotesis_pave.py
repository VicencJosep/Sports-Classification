"""Hipótesis de PAVE comprobadas con datos (H1-H10 de output/radiografia_clases/articulos/pave.json), sin GPU.

Importa el protocolo de `radiografia.py` sin tocarlo: candidatos ≥ 0,01, NMS suave de 12 filas (`eval_gt_prf.peaks`),
emparejamiento 1 a 1 greedy por confianza a ±0,5 s (`radiografia.match`) y umbral global óptimo de cada modelo (F1 micro
en las clases comunes; es un oráculo, como en §7.30). La taxonomía de sobrantes es la de `radiografia.analyse` (líneas
252-267) y se comprueba contra `output/radiografia_clases/<conjunto>/_intermedio/<modelo>.json`.

Estado del juego: h5 táctico de FOOTPASS val (`val_tactical_data.h5`). Columnas: 0 fotograma (25 fps, numeración continua
en el partido), 1 id del jugador, 2 lado (left_to_right), 5-6 posición x, y en [0, 1] (x a lo largo, porterías en x = 0 y
x = 1; y a lo ancho, bandas en y = 0 e y = 1), 7-8 velocidad, 9-12 caja en la imagen (NaN fuera de plano), 13 clase del
evento. Caja válida y grupos G1 / G2 / G3 como en `visibilidad_footpass.py` (se comprueba que coinciden).

Qué mide cada hipótesis (enunciados y criterios en pave.json, campo `hypotheses`):
  H1 visibilidad: cinco cajas absolutas y relativas por grupo (de `radiografia_clases/pcbas/eventos.csv`), saques de banda
     perdidos por grupo y F1 con los eventos G2 (o G2 y G3) ignorados.
  H2 repeticiones: sobrantes por hora en fotogramas sin ninguna caja frente a fotogramas con cajas, por tipo de sobrante.
  H3 banda y posición: puerta «algún jugador quieto pegado a la banda o fuera en ±1 s» (cota de un tracking perfecto) y
     repuntuación de THROW IN.
  H4 centro y zona: reetiquetado PASS ↔ CROSS por la zona del ejecutor (regla y regresión logística dejando un partido fuera).
  H5 pase / conducción: confusión cruda PASS ↔ DRIVE según si el siguiente evento es del mismo jugador y según su velocidad.
  H6 a destiempo: Δt de los sobrantes «a destiempo», dobles disparos y desplazamiento por clase con validación cruzada.
  H7 conducciones sin anotar (amateur): sobrantes de DRIVE «sin evento» dentro de secuencia o con el juego parado.
  H8 «hay acción»: curvas sin clase (máximo por clase, 1 − p_fondo, suma de clases) con F1 al mejor umbral y AP.
  H9 cabezazos y duelos: recall y acierto crudo de clase por visibilidad y duelo.
  H10 bloqueo y entrada: clase ganadora cruda por visibilidad, con Middlesbrough de contraste.

Uso (contenedor, sin GPU):
    python -m scripts.benchmark.hipotesis_pave                 # todo
    python -m scripts.benchmark.hipotesis_pave --solo H3 H4    # recalcula esas y reutiliza el resto de pave.json
Salida: output/radiografia_clases/hipotesis/{pave.json, pave.md}.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.benchmark import radiografia as R
from scripts.benchmark import radiografia_clases as RC
from scripts.benchmark import visibilidad_footpass as V
from scripts.benchmark.auditoria_gt_limpia import inside
from scripts.benchmark.eval_gt_prf import ES, load_cache, load_gt, peaks
from scripts.benchmark.eval_prf import prf

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("hipotesis_pave")
OUT = R.ROOT / "output/radiografia_clases/hipotesis"
RCO = R.ROOT / "output/radiografia_clases"
TOL = R.TOL
FPS = V.FPS
TV9 = ["SoccerNetBall_challenge2", "AdaSpot_big", "AdaSpot_small", "SNB_tv3", "SNB_pano1",
       "AdaSpot_big_ctrroi", "AdaSpot_small_ctrroi", "AdaSpot_big_tv1", "AdaSpot_small_tv1"]
TV5 = ["SoccerNetBall_challenge2", "AdaSpot_big", "AdaSpot_small", "SNB_tv3", "SNB_pano1"]
AMA = ["SoccerNetBall_challenge2", "SNB_tv3", "SNB_pano1", "AdaSpot_big", "AdaSpot_big_adabn", "AdaSpot_small",
       "AdaSpot_small_adabn"]
AMA9 = ["SoccerNetBall_challenge2", "AdaSpot_big", "AdaSpot_small", "SNB_tv3", "SNB_pano1", "AdaSpot_big_adabn",
        "AdaSpot_small_adabn", "AdaSpot_big_tv1", "AdaSpot_small_tv1"]
RAREZAS = ("SHOT", "CROSS", "HEADER", "BALL PLAYER BLOCK", "PLAYER SUCCESSFUL TACKLE")
JUEGO = {"PASS", "DRIVE", "HEADER", "HIGH PASS", "SHOT", "CROSS"}
REANUDA = {"THROW IN", "Corner", "FREE KICK", "Foul", "GOAL", "Kick-off", "Penalty"}
GRID_FINO = np.round(np.arange(0.01, 1.0, 0.01), 2)
SHIFTS = np.round(np.arange(-0.40, 0.4001, 0.04), 2)


def short(m: str) -> str:
    return {"FUS_tv3_adaB": "FUS_tv3_adaB", "SNB_tv3s": "SNB_tv3s"}.get(m, RC.short(m))


def es(c: str) -> str:
    return ES.get(c, c)


def f1x(x) -> str:
    return "—" if x is None else f"{100 * x:.1f}".replace(".", ",")


def dec(x, nd=2) -> str:
    return "—" if x is None else f"{x:.{nd}f}".replace(".", ",")


def pc(a, n, nd=0) -> str:
    return "—" if not n else f"{100 * a / n:.{nd}f}".replace(".", ",")


def miles(n) -> str:
    return f"{int(n):,}".replace(",", ".")


def tabla(rows, header) -> list[str]:
    return R.table(rows, header).splitlines()


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


# ----------------------------------------------------------------------------- conjuntos y predicciones
class Conjunto:
    """Partidos, vocabulario y predicciones de un conjunto con el protocolo de radiografia."""

    def __init__(self, ds: str):
        self.ds = ds
        self.games, self.vocab, self.mhp, self.spec = RC.load_set(ds, False)
        self._p: dict[str, list | None] = {}
        self._thr: dict[str, float] = {}
        self.horas = sum(g.span[1] - g.span[0] for g in self.games) / 3600

    def preds(self, m: str):
        if m not in self._p:
            ps = [R.Pred(g, m, self.mhp) for g in self.games]
            self._p[m] = ps if all(p.ok for p in ps) else None
        return self._p[m]

    def clases(self, m: str) -> tuple[list[str], list[str]]:
        p = self.preds(m)[0]
        vm = [c for c in self.vocab if c in p.classes]
        return vm, [c for c in vm if c not in R.EXCLUDED]

    def umbral(self, m: str) -> float:
        """Umbral global óptimo (R.best_thr) y comprobación contra el intermedio de radiografia_clases."""
        if m not in self._thr:
            _, common = self.clases(m)
            thr = R.best_thr(self.games, self.preds(m), common)
            f = RCO / self.ds / "_intermedio" / f"{m}.json"
            if f.exists() and not self.spec["limpia"]:
                ref = json.loads(f.read_text())["res"]["thr"]
                if abs(ref - thr) > 1e-9:
                    raise SystemExit(f"{self.ds} {m}: umbral {thr} distinto del intermedio {ref}")
            self._thr[m] = thr
        return self._thr[m]

    def intermedio(self, m: str) -> dict | None:
        f = RCO / self.ds / "_intermedio" / f"{m}.json"
        return json.loads(f.read_text()) if f.exists() else None


def emparejar(g, p, vocab_m, thr) -> dict:
    out = {}
    for c in vocab_m:
        pk = [x for x in p.peaks.get(c, []) if x[1] >= thr]
        gm, pm = R.match(g.gt.get(c, np.zeros(0)), pk)
        out[c] = (gm, pk, pm)
    return out


def sobrantes(g, p, vocab_m, thr) -> tuple[list[dict], dict]:
    """Sobrantes de un partido con la taxonomía de `radiografia.analyse` (líneas 252-267), con su tiempo."""
    mg = emparejar(g, p, vocab_m, thr)
    all_gt = np.array(sorted(t for c in vocab_m for t in g.gt.get(c, [])))
    out = []
    for c in vocab_m:
        gm, pk, pm = mg[c]
        gts = g.gt.get(c, np.zeros(0))
        for i, (t, s) in enumerate(pk):
            if pm[i] >= 0:
                continue
            if any(mg[c2][0][j2] < 0 and abs(t2 - t) <= TOL for c2 in vocab_m if c2 != c
                   for j2, t2 in enumerate(g.gt.get(c2, []))):
                kind = "otra clase"
            elif any(gm[j] < 0 and TOL < abs(t2 - t) <= 1.5 for j, t2 in enumerate(gts)):
                kind = "a destiempo"
            elif any(gm[j] >= 0 and abs(t2 - t) <= TOL for j, t2 in enumerate(gts)):
                kind = "duplicado"
            elif any(mg[c2][0][j2] >= 0 and abs(t2 - t) <= TOL for c2 in vocab_m if c2 != c
                     for j2, t2 in enumerate(g.gt.get(c2, []))):
                kind = "sobre otro evento"
            else:
                kind = "sin evento"
            fant = kind == "sin evento" and (not len(all_gt) or float(np.abs(all_gt - t).min()) > 1.5)
            out.append({"c": c, "t": float(t), "s": float(s), "kind": kind, "fantasma": bool(fant), "i": i})
    return out, mg


def comprobar_sobrantes(fps_all: list[dict], ref: dict | None) -> bool | None:
    """Recuentos por clase y tipo frente a `fp` del intermedio de radiografia_clases (que ya coincide con analyse)."""
    if ref is None:
        return None
    cnt = defaultdict(Counter)
    for x in fps_all:
        cnt[x["c"]][x["kind"]] += 1
        cnt[x["c"]]["fantasma"] += x["fantasma"]
    return all(cnt[c].get(k, 0) == v for c, d in ref["fp"].items() for k, v in d.items()) and \
        all(ref["fp"].get(c, {}).get(k, 0) == v for c, d in cnt.items() for k, v in d.items() if v)


def ganadora(p, t: float, vocab_m: list[str]) -> str:
    """Clase ganadora cruda en ±0,5 s entre las del vocabulario, como la matriz de confusión de radiografia (§5)."""
    wm = p.window_max(t)
    win = {c: float(wm[p.classes.index(c)]) for c in vocab_m}
    w = max(win, key=win.get)
    return w if win[w] >= 0.05 else "(nada ≥ 0,05)"


# ----------------------------------------------------------------------------- estado del juego (h5 de FOOTPASS val)
class H5:
    """Filas del h5 por partido ordenadas por fotograma, fotogramas cubiertos y con alguna caja, y eventos."""

    def __init__(self):
        import h5py
        partes = defaultdict(list)
        with h5py.File(V.H5, "r") as f:
            for k in sorted(f.keys()):
                partes[k.rsplit("_", 1)[0]].append(f[k][:][:, [0, 1, 2, 5, 6, 7, 8, 9, 11, 13]])
        self.g = {}
        for g, ps in partes.items():
            a = np.concatenate(ps)
            a = a[np.argsort(a[:, 0], kind="stable")]
            fr = a[:, 0].astype(np.int64)
            box = ~np.isnan(a[:, 7]) & (np.nan_to_num(a[:, 8]) > 0)
            n = int(fr.max()) + 1
            cov = np.zeros(n, bool)
            cov[fr] = True
            anyb = np.zeros(n, bool)
            anyb[fr[box]] = True
            ev = np.where(a[:, 9] > 0)[0]
            self.g[g] = {"fr": fr, "pid": a[:, 1].astype(np.int64), "team": a[:, 2].astype(np.int64), "x": a[:, 3],
                         "y": a[:, 4], "v": np.hypot(a[:, 5], a[:, 6]), "box": box, "cov": cov, "anyb": anyb,
                         "ini": np.searchsorted(fr, np.arange(n)), "fin": np.searchsorted(fr, np.arange(n), "right"),
                         "ev": ev, "ev_fr": fr[ev], "ev_cls": a[ev, 9].astype(int),
                         "ev_idx": {int(f): k for k, f in enumerate(fr[ev])}}

    def evento(self, game: str, t: float) -> int | None:
        """Índice (en la lista de eventos del h5) del evento de la verdad en t, a ±2 fotogramas como V.grupo."""
        fr = round(float(f"{t:.2f}") * FPS)
        idx = self.g[game]["ev_idx"]
        for d in (0, -1, 1, -2, 2):
            if fr + d in idx:
                return idx[fr + d]
        return None

    def fila(self, game: str, k: int) -> int:
        return int(self.g[game]["ev"][k])

    def grupo(self, game: str, t: float) -> str:
        k = self.evento(game, t)
        if k is None:
            return "?"
        h = self.g[game]
        r = self.fila(game, k)
        return "G1" if h["box"][r] else ("G3" if h["anyb"][h["fr"][r]] else "G2")

    def estrato(self, game: str, t: float) -> str:
        """Fotograma de un pico: con cajas · sin cajas (cubierto por el h5 sin ninguna caja) · no cubierto."""
        h = self.g[game]
        f = round(t * FPS)
        if f < 0 or f >= len(h["cov"]) or not h["cov"][f]:
            return "no cubierto"
        return "con cajas" if h["anyb"][f] else "sin cajas"


def con_tiempo(tv: Conjunto, h5: H5) -> dict[str, dict[str, float]]:
    """Horas del tramo evaluado en cada estrato (con cajas · sin cajas · no cubierto) por partido."""
    out = {}
    for g in tv.games:
        h = h5.g[g.name]
        f = np.arange(int(round(g.span[0] * FPS)), int(round(g.span[1] * FPS)) + 1)
        ok = f < len(h["cov"])
        cov = np.zeros(len(f), bool)
        cov[ok] = h["cov"][f[ok]]
        anyb = np.zeros(len(f), bool)
        anyb[ok] = h["anyb"][f[ok]]
        out[g.name] = {"con cajas": float((cov & anyb).sum() / FPS / 3600), "sin cajas": float((cov & ~anyb).sum() / FPS / 3600),
                       "no cubierto": float((~cov).sum() / FPS / 3600)}
    return out


# ----------------------------------------------------------------------------- H1
def h1(tv: Conjunto, h5: H5) -> dict:
    """Cinco cajas por grupo (eventos.csv), banda perdida por grupo y F1 con G2 (o G2 + G3) ignorados."""
    rows = list(csv.DictReader(open(RCO / "pcbas/eventos.csv")))
    models = [m for m in TV9 if f"{m}:caja" in rows[0]]
    # la visibilidad de eventos.csv frente a la de este script
    dif = sum(1 for r in rows if h5.grupo(r["partido"], float(r["t_s"])) != r["visibilidad"])
    res = {"n_grupo": dict(Counter(r["visibilidad"] for r in rows)), "difieren_grupo": dif, "cajas": {}, "evid_fn": {},
           "banda_perdida": {}, "f1_ignorando": {}}
    for m in models:
        for key in ("caja", "caja_rel"):
            t = defaultdict(Counter)
            for r in rows:
                t[r["visibilidad"]][r[f"{m}:{key}"]] += 1
            res["cajas"][f"{m}|{key}"] = {gname: dict(v) for gname, v in t.items()}
        ev = defaultdict(Counter)
        for r in rows:
            if r[f"{m}:categoria"] != "acierto":
                x = float(r[f"{m}:su_clase"] or 0)
                ev[r["visibilidad"]]["ciego" if x < 0.05 else "tenue" if x < 0.2 else "visto"] += 1
        res["evid_fn"][m] = {gname: dict(v) for gname, v in ev.items()}
        res["banda_perdida"][m] = dict(Counter(r["visibilidad"] for r in rows
                                               if r["clase"] == "THROW IN" and r[f"{m}:categoria"] != "acierto"))
    # F1 ignorando los eventos invisibles y los picos sobrantes de fotogramas sin cajas
    for m in TV5:
        preds = tv.preds(m)
        vm, common = tv.clases(m)
        thr = tv.umbral(m)
        out = {}
        for nombre, quitar in (("todo", set()), ("sin G2", {"G2"}), ("solo G1", {"G2", "G3"})):
            def cuenta(th):
                cnt = {c: [0, 0, 0] for c in vm}
                for g, p in zip(tv.games, preds):
                    for c in vm:
                        gts = g.gt.get(c, np.zeros(0))
                        pk = [x for x in p.peaks.get(c, []) if x[1] >= th]
                        gm, pm = R.match(gts, pk)
                        ig = [h5.grupo(g.name, t) in quitar for t in gts]
                        cnt[c][0] += sum(1 for j in range(len(gts)) if gm[j] >= 0 and not ig[j])
                        cnt[c][2] += sum(1 for j in range(len(gts)) if gm[j] < 0 and not ig[j])
                        cnt[c][1] += sum(1 for i, (t, _) in enumerate(pk)
                                         if pm[i] < 0 and not (quitar and h5.estrato(g.name, t) != "con cajas"))
                return cnt
            cnt = cuenta(thr)
            per = {c: dict(zip(("tp", "fp", "fn", "p", "r", "f1"), (*cnt[c], *prf(*cnt[c])))) for c in vm}
            tp, fp, fn = (sum(cnt[c][i] for c in common) for i in range(3))
            def micro_de(cnt):
                return prf(*[sum(v[i] for c, v in cnt.items() if c in common) for i in range(3)])
            best = max(R.GRID, key=lambda th: micro_de(cuenta(th))[2]) if m in ("SNB_tv3", "SoccerNetBall_challenge2") else None
            out[nombre] = {"per_class": per, "micro": prf(tp, fp, fn), "tp_fp_fn": [tp, fp, fn]}
            if best is not None:
                cb = cuenta(best)
                tb, fb, nb = (sum(cb[c][i] for c in common) for i in range(3))
                out[nombre]["thr_reopt"] = float(best)
                out[nombre]["micro_reopt"] = prf(tb, fb, nb)
            if nombre == "todo":
                ref = tv.intermedio(m)
                if ref is not None:
                    out[nombre]["coincide_radiografia"] = abs(ref["res"]["micro"][2] - out[nombre]["micro"][2]) < 1e-12
        res["f1_ignorando"][m] = out
    res["umbral"] = {m: tv.umbral(m) for m in TV5}
    return res


# ----------------------------------------------------------------------------- H2
def h2(tv: Conjunto, h5: H5, models: list[str]) -> dict:
    horas = con_tiempo(tv, h5)
    H = {k: sum(v[k] for v in horas.values()) for k in ("con cajas", "sin cajas", "no cubierto")}
    res = {"horas": H, "modelos": {}, "rachas_sin_cajas_s": {}}
    for g in tv.games:                                   # duración de las rachas de fotogramas cubiertos sin ninguna caja
        hh = h5.g[g.name]
        x = np.concatenate([[0], (hh["cov"] & ~hh["anyb"]).astype(np.int8), [0]])
        dx = np.diff(x)
        L_ = (np.flatnonzero(dx == -1) - np.flatnonzero(dx == 1)) / FPS
        res["rachas_sin_cajas_s"][g.name] = {"n": int(len(L_)), "mediana": float(np.median(L_)), "p90": float(np.percentile(L_, 90))}
    for m in models:
        preds = tv.preds(m)
        if preds is None:
            continue
        vm, _ = tv.clases(m)
        thr = tv.umbral(m)
        todos = []
        for g, p in zip(tv.games, preds):
            fps_g, _ = sobrantes(g, p, vm, thr)
            all_c = {c: np.asarray(g.gt.get(c, np.zeros(0))) for c in vm}
            for x in fps_g:
                x["partido"] = g.name
                x["estrato"] = h5.estrato(g.name, x["t"])
                prev = all_c[x["c"]]
                prev = prev[(prev < x["t"] - 1.5) & (prev >= x["t"] - 60)]
                x["misma_clase_60s"] = bool(len(prev))
                x["retardo"] = float(x["t"] - prev.max()) if len(prev) else None
            todos += fps_g
        ok = comprobar_sobrantes(todos, tv.intermedio(m))
        por = defaultdict(Counter)
        for x in todos:
            por[x["estrato"]][x["kind"]] += 1
            por[x["estrato"]]["fantasma"] += x["fantasma"]
            por[x["estrato"]]["_total"] += 1
        cls = defaultdict(Counter)
        for x in todos:
            cls[x["c"]][x["estrato"]] += 1
        rar = defaultdict(Counter)
        for x in todos:
            if x["c"] in RAREZAS:
                rar[x["estrato"]]["n"] += 1
                rar[x["estrato"]]["con_misma_clase_60s"] += x["misma_clase_60s"]
        ret = {e: [x["retardo"] for x in todos if x["c"] in RAREZAS and x["estrato"] == e and x["retardo"] is not None]
               for e in ("con cajas", "sin cajas")}
        res["modelos"][m] = {"thr": thr, "verif": ok, "n": len(todos), "por_estrato": {k: dict(v) for k, v in por.items()},
                             "por_clase": {c: dict(v) for c, v in cls.items()},
                             "rarezas": {k: dict(v) for k, v in rar.items()},
                             "retardo_mediana": {e: (float(np.median(v)) if v else None) for e, v in ret.items()}}
    return res


# ----------------------------------------------------------------------------- H3
def puerta_fotogramas(h: dict, banda: float = 0.02, pct: float = 25.0, con_velocidad: bool = True, ventana: int = 25):
    """Puerta por fotograma: algún jugador a min(y, 1 − y) ≤ banda (incluye fuera del campo) y, si se pide, con |v| por
    debajo del percentil `pct` del partido; abierta si eso pasa en algún fotograma a ±`ventana` (±1 s)."""
    cerca = np.minimum(h["y"], 1 - h["y"]) <= banda
    if con_velocidad:
        cerca &= h["v"] < np.percentile(h["v"], pct)
    gf = np.zeros(len(h["cov"]), bool)
    gf[h["fr"][cerca]] = True
    cs = np.concatenate([[0], np.cumsum(gf)])
    idx = np.arange(len(gf))
    lo, hi = np.clip(idx - ventana, 0, len(gf)), np.clip(idx + ventana + 1, 0, len(gf))
    return (cs[hi] - cs[lo]) > 0


def h3(tv: Conjunto, h5: H5, models: list[str]) -> dict:
    C = "THROW IN"
    res = {"ejecutor": {}, "variantes": {}, "modelos": {}}
    # verificación de las cifras de partida (posición del ejecutor en el fotograma del saque)
    d = []
    for g in tv.games:
        for t in g.gt.get(C, []):
            hh = h5.g[g.name]
            r = h5.fila(g.name, h5.evento(g.name, t))
            d.append(float(hh["y"][r]))
    d = np.array(d)
    m_ = np.minimum(d, 1 - d)
    res["ejecutor"] = {"n": len(d), "mediana_abs": float(np.median(np.abs(m_))), "p90_abs": float(np.percentile(np.abs(m_), 90)),
                       "fuera": int(((d < 0) | (d > 1)).sum()), "dentro_mas_002": int((m_ > 0.02).sum())}
    variantes = (("puerta", {}), ("sin velocidad", {"con_velocidad": False}),
                 ("sin velocidad, banda 0,05", {"con_velocidad": False, "banda": 0.05}),
                 ("sin velocidad, banda 0,05, ±2 s", {"con_velocidad": False, "banda": 0.05, "ventana": 50}))
    for var, kw in variantes:
        P = {g.name: puerta_fotogramas(h5.g[g.name], **kw) for g in tv.games}

        def abierta(gname, t):
            f = round(t * FPS)
            return bool(0 <= f < len(P[gname]) and P[gname][f])
        cub = sum(int(h5.g[g.name]["cov"].sum()) for g in tv.games)
        ab = sum(int((P[g.name] & h5.g[g.name]["cov"]).sum()) for g in tv.games)
        res["variantes"][var] = {"tiempo_abierta": ab / cub}
        for m in models:
            preds = tv.preds(m)
            if preds is None:
                continue
            vm, common = tv.clases(m)
            thr = tv.umbral(m)
            tp = fn = fp = tp_ab = fn_ab = fp_ab = 0
            for g, p in zip(tv.games, preds):
                gts = g.gt.get(C, np.zeros(0))
                pk = [x for x in p.peaks.get(C, []) if x[1] >= thr]
                gm, pm = R.match(gts, pk)
                for j, t in enumerate(gts):
                    if gm[j] >= 0:
                        tp += 1
                        tp_ab += abierta(g.name, t)
                    else:
                        fn += 1
                        fn_ab += abierta(g.name, t)
                for i, (t, s) in enumerate(pk):
                    if pm[i] < 0:
                        fp += 1
                        fp_ab += abierta(g.name, t)

            def cuenta(regla):
                cnt = [0, 0, 0]
                for g, p in zip(tv.games, preds):
                    gts = g.gt.get(C, np.zeros(0))
                    pk = [(t, s) for t, s in p.peaks.get(C, []) if regla(g.name, t, s)]
                    gm, pm = R.match(gts, pk)
                    cnt[0] += int((gm >= 0).sum()); cnt[1] += int((pm < 0).sum()); cnt[2] += int((gm < 0).sum())
                return cnt
            base = cuenta(lambda gn, t, s: s >= thr)
            own = max(R.GRID, key=lambda th: prf(*cuenta(lambda gn, t, s: s >= th))[2])
            base_own = cuenta(lambda gn, t, s: s >= own)
            pu = cuenta(lambda gn, t, s: s >= thr and abierta(gn, t))
            pu02 = cuenta(lambda gn, t, s: s >= 0.2 and abierta(gn, t))
            own_p = max(R.GRID, key=lambda th: prf(*cuenta(lambda gn, t, s: s >= th and abierta(gn, t)))[2])
            pu_own = cuenta(lambda gn, t, s: s >= own_p and abierta(gn, t))
            res["modelos"].setdefault(m, {"thr": thr})[var] = {
                "tp": tp, "fn": fn, "fp": fp, "tp_abierta": tp_ab, "fn_abierta": fn_ab, "fp_abierta": fp_ab,
                "base": base, "base_prf": prf(*base), "own": float(own), "base_own": base_own, "base_own_prf": prf(*base_own),
                "puerta": pu, "puerta_prf": prf(*pu), "puerta02": pu02, "puerta02_prf": prf(*pu02),
                "own_puerta": float(own_p), "puerta_own": pu_own, "puerta_own_prf": prf(*pu_own),
                "techo_sin_sobrantes_prf": prf(base[0], 0, base[2])}
            ref = tv.intermedio(m)
            if ref is not None:
                res["modelos"][m]["coincide_radiografia"] = abs(ref["res"]["per_class"][C]["f1"] - prf(*base)[2]) < 1e-12
    return res


# ----------------------------------------------------------------------------- H4
def zona(x: float, y: float) -> bool:
    return abs(y - 0.5) >= 0.23 and min(x, 1 - x) <= 0.25


def h4(tv: Conjunto, h5: H5, models: list[str]) -> dict:
    """Reetiquetado por la zona del ejecutor (cota: ejecutor del h5 del evento de la verdad más cercano a ±0,5 s)."""
    from sklearn.linear_model import LogisticRegression
    K = ("PASS", "CROSS", "SHOT")
    res = {"partida": {}, "modelos": {}}
    zc = [zona(*pos_ejecutor(h5, g.name, t)) for g in tv.games for t in g.gt.get("CROSS", [])]
    zp = [zona(*pos_ejecutor(h5, g.name, t)) for g in tv.games for t in g.gt.get("PASS", [])]
    zs = [zona(*pos_ejecutor(h5, g.name, t)) for g in tv.games for t in g.gt.get("SHOT", [])]
    res["partida"] = {"centros": len(zc), "centros_en_zona": int(sum(zc)), "pases": len(zp), "pases_en_zona": int(sum(zp)),
                      "tiros": len(zs), "tiros_en_zona": int(sum(zs))}
    for m in models:
        preds = tv.preds(m)
        if preds is None:
            continue
        vm, common = tv.clases(m)
        thr = tv.umbral(m)
        base_all = R.counts_at(tv.games, preds, common, thr)
        # candidatos: picos PASS, CROSS y SHOT ≥ umbral con su evento más cercano de la verdad a ±0,5 s
        cand = []  # (gi, clase del pico, índice del pico, t, s, clase del evento, x, y, pC, pP)
        for gi, (g, p) in enumerate(zip(tv.games, preds)):
            allev = sorted((float(t), c) for c in vm for t in g.gt.get(c, []))
            et = np.array([t for t, _ in allev])
            ci, pi = p.classes.index("CROSS"), p.classes.index("PASS")
            for c in K:
                for i, (t, s) in enumerate(x for x in p.peaks.get(c, []) if x[1] >= thr):
                    k = int(np.argmin(np.abs(et - t)))
                    if abs(et[k] - t) > TOL:
                        cand.append((gi, c, i, t, s, None, None, None, None, None))
                        continue
                    x, y = pos_ejecutor(h5, g.name, et[k])
                    wm = p.window_max(t)
                    cand.append((gi, c, i, t, s, allev[k][1], x, y, float(wm[ci]), float(wm[pi])))

        def puntuar(nueva: dict, juegos=None) -> dict:
            """Recuenta PASS, CROSS y SHOT con las clases nuevas de los candidatos {(gi, clase, i): clase nueva}."""
            cnt = {c: [0, 0, 0] for c in K}
            for gi, (g, p) in enumerate(zip(tv.games, preds)):
                if juegos is not None and gi not in juegos:
                    continue
                pk = {c: [] for c in K}
                for c in K:
                    for i, (t, s) in enumerate(x for x in p.peaks.get(c, []) if x[1] >= thr):
                        pk[nueva.get((gi, c, i), c)].append((t, s))
                for c in K:
                    gm, pm = R.match(g.gt.get(c, np.zeros(0)), pk[c])
                    cnt[c][0] += int((gm >= 0).sum()); cnt[c][1] += int((pm < 0).sum()); cnt[c][2] += int((gm < 0).sum())
            return cnt

        def resumen(cnt, cambios=None):
            tot = [sum(base_all[c][i] for c in common if c not in K) + sum(cnt[c][i] for c in K) for i in range(3)]
            out = {c: {"tp_fp_fn": v, "prf": prf(*v)} for c, v in cnt.items()}
            out["micro"] = prf(*tot)
            if cambios is not None:
                out["cambios"] = cambios
            return out
        out = {"thr": thr, "n_cand": len(cand), "sin_evento_cerca": sum(1 for x in cand if x[5] is None)}
        out["antes"] = resumen(puntuar({}))
        ref = tv.intermedio(m)
        if ref is not None:
            out["coincide_radiografia"] = abs(ref["res"]["micro"][2] - out["antes"]["micro"][2]) < 1e-12
        for nombre, evs, con_tiro in (("regla (evento PASS o CROSS)", ("PASS", "CROSS"), False),
                                      ("regla (evento de cualquier clase)", None, False),
                                      ("regla + tiro (evento PASS, CROSS o SHOT)", ("PASS", "CROSS", "SHOT"), True),
                                      ("solo tiro → centro (evento PASS, CROSS o SHOT)", ("PASS", "CROSS", "SHOT"), "solo")):
            nueva = {}
            for gi, c, i, t, s, ce, x, y, pC, pP in cand:
                if ce is None or (evs is not None and ce not in evs):
                    continue
                if con_tiro == "solo":
                    if c == "SHOT" and pC >= 0.1 and zona(x, y):
                        nueva[(gi, c, i)] = "CROSS"
                    continue
                if c == "PASS" and pC >= 0.1 and zona(x, y):
                    nueva[(gi, c, i)] = "CROSS"
                elif c == "CROSS" and not zona(x, y):
                    nueva[(gi, c, i)] = "PASS"
                elif con_tiro and c == "SHOT" and pC >= 0.1 and zona(x, y):
                    nueva[(gi, c, i)] = "CROSS"
            out[nombre] = resumen(puntuar(nueva), len(nueva))
        # regresión logística dejando un partido fuera (PASS frente a CROSS), con y sin rasgos de posición
        L = [x for x in cand if x[1] in ("PASS", "CROSS") and x[5] in ("PASS", "CROSS")]
        taus = np.round(np.arange(0.05, 0.96, 0.05), 2)
        for nombre, cols in (("logística con posición", (0, 1, 2, 3)), ("logística sin posición", (2, 3))):
            nueva = {}
            for h in range(len(tv.games)):
                tr = [x for x in L if x[0] != h]
                te = [x for x in L if x[0] == h]
                feat = lambda x: np.array([min(x[6], 1 - x[6]), abs(x[7] - 0.5), x[8], x[9]])[list(cols)]
                Xtr = np.array([feat(x) for x in tr])
                ytr = np.array([x[5] == "CROSS" for x in tr])
                mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
                lr = LogisticRegression(C=1.0, max_iter=1000).fit((Xtr - mu) / sd, ytr)
                ptr = lr.predict_proba((Xtr - mu) / sd)[:, 1]
                juegos_tr = {k for k in range(len(tv.games)) if k != h}

                def asignar(xs, ps, tau):
                    return {(x[0], x[1], x[2]): ("CROSS" if q >= tau else "PASS") for x, q in zip(xs, ps)
                            if ("CROSS" if q >= tau else "PASS") != x[1]}
                tau = max(taus, key=lambda tt: sum(v[0] for v in puntuar(asignar(tr, ptr, tt), juegos_tr).values()))
                pte = lr.predict_proba((np.array([feat(x) for x in te]) - mu) / sd)[:, 1] if te else []
                nueva.update(asignar(te, pte, float(tau)))
            out[nombre] = resumen(puntuar(nueva), len(nueva))
        res["modelos"][m] = out
    return res


def pos_ejecutor(h5: H5, game: str, t: float) -> tuple[float, float]:
    hh = h5.g[game]
    r = h5.fila(game, h5.evento(game, t))
    return float(hh["x"][r]), float(hh["y"][r])


# ----------------------------------------------------------------------------- H5
def h5_pase(tv: Conjunto, h5: H5, models: list[str]) -> dict:
    ev = []  # (gi, c, t, mismo_siguiente, mismo_anterior, v)
    for gi, g in enumerate(tv.games):
        hh = h5.g[g.name]
        for c in ("PASS", "DRIVE"):
            for t in g.gt.get(c, []):
                k = h5.evento(g.name, t)
                r = h5.fila(g.name, k)
                sig = h5.fila(g.name, k + 1) if k + 1 < len(hh["ev"]) else None
                ant = h5.fila(g.name, k - 1) if k > 0 else None
                ev.append((gi, c, float(t), sig is not None and hh["pid"][sig] == hh["pid"][r],
                           ant is not None and hh["pid"][ant] == hh["pid"][r], float(hh["v"][r])))
    v = np.array([e[5] for e in ev])
    q1, q2 = np.percentile(v, [100 / 3, 200 / 3])
    terc = lambda x: "T1 lenta" if x < q1 else ("T2 media" if x < q2 else "T3 rápida")
    res = {"terciles": [float(q1), float(q2)], "n": dict(Counter(e[1] for e in ev)), "modelos": {}}
    for m in models:
        preds = tv.preds(m)
        if preds is None:
            continue
        vm, _ = tv.clases(m)
        tab = defaultdict(Counter)
        conf_ref = Counter()
        for gi, c, t, sig, ant, vel in ev:
            w = ganadora(preds[gi], t, vm)
            conf_ref[(c, w)] += 1
            confu = w in ("PASS", "DRIVE") and w != c
            for grupo in ("todos", "sig. mismo jugador" if sig else "sig. otro jugador",
                          "ant. mismo jugador" if ant else "ant. otro jugador", terc(vel)):
                tab[(c, grupo)]["n"] += 1
                tab[(c, grupo)]["conf"] += confu
        ref = tv.intermedio(m)
        ok = None
        if ref is not None:
            ok = all(conf_ref[(c, w)] == n for c in ("PASS", "DRIVE") for w, n in ref["res"]["confusion"][c].items())
        res["modelos"][m] = {"tabla": {f"{c}|{gname}": dict(v) for (c, gname), v in tab.items()}, "verif_confusion": ok}
    return res


# ----------------------------------------------------------------------------- H6
def tp_cubo(tv: Conjunto, preds, vm: list[str], grid, shifts):
    G, C, T, S = len(tv.games), len(vm), len(grid), len(shifts)
    TP = np.zeros((G, C, T, S), np.int64)
    NPK = np.zeros((G, C, T), np.int64)
    NGT = np.zeros((G, C), np.int64)
    for gi, (g, p) in enumerate(zip(tv.games, preds)):
        for ci, c in enumerate(vm):
            gts = g.gt.get(c, np.zeros(0))
            NGT[gi, ci] = len(gts)
            allp = p.peaks.get(c, [])
            for ti, th in enumerate(grid):
                pk = [x for x in allp if x[1] >= th]
                NPK[gi, ci, ti] = len(pk)
                for si, sh in enumerate(shifts):
                    gm, _ = R.match(gts, [(t + sh, s) for t, s in pk])
                    TP[gi, ci, ti, si] = int((gm >= 0).sum())
    return TP, NPK, NGT


def argmax_cerca_de_cero(v: np.ndarray, shifts: np.ndarray) -> int:
    best = np.flatnonzero(v == v.max())
    return int(best[np.argmin(np.abs(shifts[best]))])


def h6(tv: Conjunto, models: list[str]) -> dict:
    grid = R.GRID
    s0 = int(np.flatnonzero(SHIFTS == 0)[0])
    res = {"modelos": {}, "shifts": SHIFTS.tolist()}
    for m in models:
        preds = tv.preds(m)
        if preds is None:
            continue
        vm, common = tv.clases(m)
        thr = tv.umbral(m)
        # 1) Δt de los sobrantes «a destiempo» y 2) dobles disparos
        dts = defaultdict(list)
        dobles = Counter()
        dobles_cls = Counter()
        kinds = Counter()
        todos_fp = []
        for g, p in zip(tv.games, preds):
            fps_g, mg = sobrantes(g, p, vm, thr)
            todos_fp += fps_g
            for x in fps_g:
                kinds[x["kind"]] += 1
                gm, pk, pm = mg[x["c"]]
                gts = np.asarray(g.gt.get(x["c"], np.zeros(0)))
                d = gts - x["t"]
                if x["kind"] == "a destiempo":
                    cand = [(abs(d[j]), j) for j in range(len(gts)) if gm[j] < 0 and TOL < abs(d[j]) <= 1.5]
                    j = min(cand)[1]
                    dts[x["c"]].append(float(x["t"] - gts[j]))
                elif any(gm[j] >= 0 and TOL < abs(d[j]) <= 1.5 for j in range(len(gts))):
                    dobles[x["kind"] + (" (fantasma)" if x["fantasma"] else "")] += 1
                    dobles_cls[x["c"]] += 1
        ref = tv.intermedio(m)
        ad = {c: {"n": len(v), "media": float(np.mean(v)), "mediana": float(np.median(v)),
                  "tarde": int(sum(1 for z in v if z > 0)),
                  "hist": np.histogram(v, bins=[-1.5, -1.25, -1.0, -0.75, -0.5, 0.5, 0.75, 1.0, 1.25, 1.5])[0].tolist()}
              for c, v in dts.items()}
        # 3) desplazamiento constante por clase y global, elegidos en 2 partidos y aplicados al tercero
        TP, NPK, NGT = tp_cubo(tv, preds, vm, grid, SHIFTS)
        ci_com = [vm.index(c) for c in common]

        def f1(tp, npk, ngt):
            return 2 * tp / (npk + ngt) if npk + ngt else 0.0

        def elegir(juegos, modo):
            """(índice del umbral, desplazamiento por clase) que maximizan el F1 micro en `juegos`."""
            best = None
            for ti in range(len(grid)):
                tpc = TP[juegos][:, ci_com, ti, :].sum(0)              # (clases, desplazamientos)
                if modo == "ninguno":
                    sel = [s0] * len(ci_com)
                elif modo == "global":
                    sel = [argmax_cerca_de_cero(tpc.sum(0), SHIFTS)] * len(ci_com)
                else:
                    sel = [argmax_cerca_de_cero(tpc[k], SHIFTS) for k in range(len(ci_com))]
                tp = sum(int(tpc[k, sel[k]]) for k in range(len(ci_com)))
                f = f1(tp, int(NPK[juegos][:, ci_com, ti].sum()), int(NGT[juegos][:, ci_com].sum()))
                if best is None or f > best[0] + 1e-15:
                    best = (f, ti, sel)
            return best[1], best[2]

        def aplicar(juegos, ti, sel):
            tp = sum(int(TP[juegos][:, ci_com[k], ti, sel[k]].sum()) for k in range(len(ci_com)))
            return tp, int(NPK[juegos][:, ci_com, ti].sum()), int(NGT[juegos][:, ci_com].sum())
        todos = list(range(len(tv.games)))
        cv = {}
        for modo in ("ninguno", "global", "por clase"):
            acc = np.zeros(3, np.int64)
            elegidos = []
            for h in todos:
                tr = [k for k in todos if k != h]
                ti, sel = elegir(tr, modo)
                acc += np.array(aplicar([h], ti, sel))
                elegidos.append({"umbral": float(grid[ti]), "desplazamientos": {common[k]: float(SHIFTS[sel[k]]) for k in range(len(sel))}})
            ti, sel = elegir(todos, modo)
            tp_i = aplicar(todos, ti, sel)
            cv[modo] = {"f1_cruzado": f1(*acc), "f1_en_muestra": f1(*tp_i), "umbral_en_muestra": float(grid[ti]),
                        "desplazamientos_en_muestra": {common[k]: float(SHIFTS[sel[k]]) for k in range(len(sel))},
                        "por_pliegue": elegidos}
        # desplazamiento global de −0,16 s al umbral del modelo (la cifra de §7.30), en muestra
        ti0 = int(np.flatnonzero(np.isclose(grid, thr))[0])
        s16 = int(np.flatnonzero(np.isclose(SHIFTS, -0.16))[0])
        g016 = f1(*aplicar(todos, ti0, [s16] * len(ci_com)))
        base = f1(*aplicar(todos, ti0, [s0] * len(ci_com)))
        res["modelos"][m] = {"thr": thr, "sobrantes": dict(kinds), "a_destiempo": ad, "dobles": dict(dobles),
                             "dobles_por_clase": dict(dobles_cls), "dobles_total": int(sum(dobles.values())),
                             "duplicados": int(kinds.get("duplicado", 0)), "cv": cv, "f1_base": base, "f1_global_m016": g016,
                             "verif_sobrantes": comprobar_sobrantes(todos_fp, ref),
                             "timing_aciertos": None if ref is None else {c: ref["res"]["timing"][c]["mean"] for c in common}}
        otros = {}
        for ds in ("efl_val", "vandalia", "la_roca"):
            f = RCO / ds / "_intermedio" / f"{m}.json"
            if f.exists():
                r = json.loads(f.read_text())["res"]
                otros[ds] = {"f1": r["micro"][2], "m016": r["shift"]["grid"]["-0.16"], "m008": r["shift"]["grid"]["-0.08"],
                             "best": r["shift"]["best"], "gain": r["shift"]["gain"],
                             "dt_aciertos": {c: r["timing"][c]["mean"] for c in ("PASS", "DRIVE") if c in r["timing"]}}
        res["modelos"][m]["desplazamiento_otros"] = otros
        if ref is not None:
            res["modelos"][m]["coincide_shift_radiografia"] = abs(ref["res"]["shift"]["grid"]["-0.16"] - g016) < 1e-12
            res["modelos"][m]["coincide_f1"] = abs(ref["res"]["micro"][2] - base) < 1e-12
    return res


# ----------------------------------------------------------------------------- H7
def h7(models: list[str]) -> dict:
    res = {}
    for ds in ("vandalia", "la_roca"):
        A = Conjunto(ds)
        g = A.games[0]
        rows, _ = load_gt(R.ROOT / R.AMATEUR[ds][1], g.span)
        tt = np.array([r["t"] for r in rows])
        cc = [r["cls"] for r in rows]
        res[ds] = {"clases_verdad": dict(Counter(cc)), "modelos": {}}
        for m in models:
            preds = A.preds(m)
            if preds is None:
                continue
            vm, _ = A.clases(m)
            thr = A.umbral(m)
            fps_g, _ = sobrantes(g, preds[0], vm, thr)
            ok = comprobar_sobrantes(fps_g, A.intermedio(m))
            dr = [x for x in fps_g if x["c"] == "DRIVE"]
            cnt = Counter()
            for x in dr:
                cnt["DRIVE total"] += 1
                if x["kind"] != "sin evento":
                    continue
                t = x["t"]
                cnt["sin evento"] += 1
                cnt["fantasma"] += x["fantasma"]
                antes = [(tt[k], k) for k in range(len(tt)) if cc[k] in JUEGO and t - 3 <= tt[k] <= t]
                despues = [(tt[k], k) for k in range(len(tt)) if cc[k] in JUEGO and t <= tt[k] <= t + 3]
                if not (np.abs(tt - t) <= 8).any():
                    cnt["juego parado"] += 1
                elif antes and despues:
                    a, b = max(antes)[0], min(despues)[0]
                    if any(cc[k] in REANUDA and a <= tt[k] <= b for k in range(len(tt))):
                        cnt["otro"] += 1
                    else:
                        cnt["dentro de secuencia"] += 1
                else:
                    cnt["otro"] += 1
            res[ds]["modelos"][m] = {"thr": thr, "verif": ok, **cnt}
    return res


# ----------------------------------------------------------------------------- H8
def curvas(raw: np.ndarray, classes: list[str], cv: list[str]) -> dict[str, np.ndarray]:
    cols = [classes.index(c) for c in cv if c in classes]
    ball = [i for i, k in enumerate(classes) if k != "background"]
    hueco = raw.sum(1) < 1e-6                        # filas sin ninguna predicción (desplazamiento de T-DEED)
    b = 1 - raw[:, classes.index("background")]
    b[hueco] = 0
    return {"a": raw[:, cols].max(1), "b": b, "b2": raw[:, ball].sum(1), "c": raw[:, cols].sum(1)}


def evaluar_curva(curva: np.ndarray, p_raw: np.ndarray, classes, cv, stride, fps, span, gt_t, gt_ign, wins, no_fp,
                  pliega_centro: bool) -> dict:
    pk = peaks(np.stack([1 - curva, curva], 1), ["background", "ANY"], stride, fps, span).get("ANY", [])
    gm, pm = R.match(gt_t, pk)
    cols = [classes.index(c) for c in cv if c in classes]
    nombres = [c for c in cv if c in classes]
    lab = []
    for i, (t, s) in enumerate(pk):
        if pm[i] >= 0:
            lab.append(0 if gt_ign[pm[i]] else 1)
            continue
        if wins and inside(t, wins):
            lab.append(0)
            continue
        if no_fp:
            r = int(round(t * fps / stride))
            lo, hi = max(r - 1, 0), min(r + 2, len(p_raw))
            w = nombres[int(p_raw[lo:hi][:, cols].max(0).argmax())]
            w = "HIGH PASS" if (pliega_centro and w == "CROSS") else w
            if w in no_fp:
                lab.append(0)
                continue
        lab.append(-1)
    G = int(sum(1 for x in gt_ign if not x))
    order = sorted(range(len(pk)), key=lambda i: -pk[i][1])
    conf = np.array([pk[i][1] for i in order])
    lb = np.array([lab[i] for i in order])
    tpc = np.cumsum(lb == 1)
    fpc = np.cumsum(lb == -1)
    ap = float(sum(tpc[k] / (tpc[k] + fpc[k]) for k in range(len(lb)) if lb[k] == 1) / G) if G else 0.0

    def en(th):
        n = int((conf >= th).sum())
        if not n:
            return 0, 0
        return int(tpc[n - 1]), int(fpc[n - 1])
    best = (0.0, None)
    for th in GRID_FINO:
        tp, fp = en(th)
        f = prf(tp, fp, G - tp)[2]
        if f > best[0] + 1e-15:
            best = (f, float(th))
    grid_r = max(R.GRID, key=lambda th: prf(en(th)[0], en(th)[1], G - en(th)[0])[2])
    bins = {}
    for lo, hi in ((0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 9.0)):
        sel = (conf >= lo) & (conf < hi)
        n_tp, n_fp = int((lb[sel] == 1).sum()), int((lb[sel] == -1).sum())
        bins[f"{lo:.1f}-{hi:.1f}" if hi < 9 else f"≥{lo:.1f}"] = [n_tp, n_fp]
    tp_b, fp_b = en(best[1]) if best[1] is not None else (0, 0)
    return {"f1": best[0], "thr": best[1], "prf": prf(tp_b, fp_b, G - tp_b), "ap": ap, "G": G,
            "f1_grid_radiografia": prf(en(grid_r)[0], en(grid_r)[1], G - en(grid_r)[0])[2], "bins": bins}


def h8(conjuntos: dict[str, list[str]]) -> dict:
    res = {}
    for ds, models in conjuntos.items():
        A = Conjunto(ds)
        res[ds] = {}
        for m in models:
            preds = A.preds(m)
            if preds is None:
                continue
            vm, common = A.clases(m)
            cv = list(common)
            if A.mhp and "HIGH PASS" not in cv:
                cv.append("HIGH PASS")                # FOOTPASS: el pase incluye el pase alto (suma en bruto)
            if A.spec["centro_pa"] and "CROSS" not in cv:
                cv.append("CROSS")                    # verdad limpia: el centro predicho cuenta como pase alto
            acc = {}
            for gi, (g, p) in enumerate(zip(A.games, preds)):
                c = load_cache(g.stem.with_name(f"{g.stem.name}.tdeed.{m}.npz"), g.fps)
                gt_t = np.array(sorted(float(t) for k in common for t in g.gt.get(k, [])))
                wins = A.spec["wins"].get(gi, [])
                ign = [bool(wins) and inside(t, wins) for t in gt_t]
                for nombre, curva in curvas(c.probs, c.classes, cv).items():
                    r = evaluar_curva(curva, c.probs, c.classes, cv, c.stride, c.fps, g.span, gt_t, ign, wins,
                                      A.spec["no_fp"], A.spec["centro_pa"])
                    acc.setdefault(nombre, []).append(r)
            out = {}
            assert len(A.games) == 1 or not A.spec["limpia"]
            for nombre, lst in acc.items():
                if len(lst) == 1:
                    out[nombre] = lst[0]
                else:                                  # varios partidos: se suman por umbral (mismo umbral para todos)
                    out[nombre] = sumar_partidos(A, m, nombre, cv, common)
            ref = A.intermedio(m)
            if ref is not None and not A.spec["limpia"]:
                out["verif_any"] = abs(ref["res"]["any"]["f1"] - out["a"]["f1_grid_radiografia"]) < 1e-12
            res[ds][m] = out
    return res


def sumar_partidos(A: Conjunto, m: str, nombre: str, cv, common) -> dict:
    """F1 y AP de una curva sobre varios partidos con un único umbral (picos de todos los partidos juntos)."""
    labs, confs, G = [], [], 0
    for gi, g in enumerate(A.games):
        c = load_cache(g.stem.with_name(f"{g.stem.name}.tdeed.{m}.npz"), g.fps)
        curva = curvas(c.probs, c.classes, cv)[nombre]
        gt_t = np.array(sorted(float(t) for k in common for t in g.gt.get(k, [])))
        pk = peaks(np.stack([1 - curva, curva], 1), ["background", "ANY"], c.stride, c.fps, g.span).get("ANY", [])
        gm, pm = R.match(gt_t, pk)
        labs += [1 if pm[i] >= 0 else -1 for i in range(len(pk))]
        confs += [s for _, s in pk]
        G += len(gt_t)
    order = sorted(range(len(confs)), key=lambda i: -confs[i])
    conf = np.array([confs[i] for i in order])
    lb = np.array([labs[i] for i in order])
    tpc, fpc = np.cumsum(lb == 1), np.cumsum(lb == -1)
    ap = float(sum(tpc[k] / (tpc[k] + fpc[k]) for k in range(len(lb)) if lb[k] == 1) / G) if G else 0.0

    def en(th):
        n = int((conf >= th).sum())
        return (int(tpc[n - 1]), int(fpc[n - 1])) if n else (0, 0)
    best = (0.0, None)
    for th in GRID_FINO:
        tp, fp = en(th)
        f = prf(tp, fp, G - tp)[2]
        if f > best[0] + 1e-15:
            best = (f, float(th))
    grid_r = max(R.GRID, key=lambda th: prf(en(th)[0], en(th)[1], G - en(th)[0])[2])
    bins = {}
    for lo, hi in ((0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 9.0)):
        sel = (conf >= lo) & (conf < hi)
        bins[f"{lo:.1f}-{hi:.1f}" if hi < 9 else f"≥{lo:.1f}"] = [int((lb[sel] == 1).sum()), int((lb[sel] == -1).sum())]
    tp_b, fp_b = en(best[1]) if best[1] is not None else (0, 0)
    return {"f1": best[0], "thr": best[1], "prf": prf(tp_b, fp_b, G - tp_b), "ap": ap, "G": G,
            "f1_grid_radiografia": prf(en(grid_r)[0], en(grid_r)[1], G - en(grid_r)[0])[2], "bins": bins}


# ----------------------------------------------------------------------------- H9
def h9(tv: Conjunto, h5: H5, models: list[str]) -> dict:
    C = "HEADER"
    ev = []
    for gi, g in enumerate(tv.games):
        hh = h5.g[g.name]
        for t in g.gt.get(C, []):
            k = h5.evento(g.name, t)
            r = h5.fila(g.name, k)
            f = int(hh["fr"][r])
            sl = slice(hh["ini"][f], hh["fin"][f])
            otros = np.arange(sl.start, sl.stop)
            otros = otros[otros != r]
            cerca = (np.abs(hh["x"][otros] - hh["x"][r]) <= 0.03) & (np.abs(hh["y"][otros] - hh["y"][r]) <= 0.03)
            rival = cerca & (hh["team"][otros] != hh["team"][r])
            ev.append((gi, float(t), "con caja" if hh["box"][r] else "sin caja", bool(cerca.any()), bool(rival.any())))
    res = {"n": len(ev),
           "grupos": {f"{a}|{'duelo' if b else 'sin duelo'}": n for (a, b), n in Counter((e[2], e[3]) for e in ev).items()},
           "duelo_rival": int(sum(e[4] for e in ev)), "duelo_cualquiera": int(sum(e[3] for e in ev)), "modelos": {}}
    for m in models:
        preds = tv.preds(m)
        if preds is None:
            continue
        vm, _ = tv.clases(m)
        thr = tv.umbral(m)
        acierto = {}
        for gi, (g, p) in enumerate(zip(tv.games, preds)):
            gts = g.gt.get(C, np.zeros(0))
            gm, _ = R.match(gts, [x for x in p.peaks.get(C, []) if x[1] >= thr])
            for j, t in enumerate(gts):
                acierto[(gi, round(float(t), 4))] = bool(gm[j] >= 0)
        tab = defaultdict(Counter)
        for gi, t, caja, duelo, rival in ev:
            ok = acierto[(gi, round(t, 4))]
            w = ganadora(preds[gi], t, vm)
            for key in (f"{caja}|{'duelo' if duelo else 'sin duelo'}", caja, "duelo" if duelo else "sin duelo",
                        f"rival:{'duelo' if rival else 'sin duelo'}", f"{caja}|rival:{'duelo' if rival else 'sin duelo'}",
                        "todos"):
                tab[key]["n"] += 1
                tab[key]["acierto"] += ok
                tab[key]["gana_su_clase"] += w == C
        res["modelos"][m] = {"thr": thr, "tabla": {k: dict(v) for k, v in tab.items()}}
    return res


# ----------------------------------------------------------------------------- H10
def h10(tv: Conjunto, h5: H5, models: list[str]) -> dict:
    res = {"tv": {}, "efl": {}}
    clases = ("PLAYER SUCCESSFUL TACKLE", "BALL PLAYER BLOCK")
    for m in models:
        preds = tv.preds(m)
        if preds is None:
            continue
        vm, _ = tv.clases(m)
        thr = tv.umbral(m)
        out = {}
        for C in clases:
            tab = defaultdict(Counter)
            for gi, (g, p) in enumerate(zip(tv.games, preds)):
                gts = g.gt.get(C, np.zeros(0))
                gm, _ = R.match(gts, [x for x in p.peaks.get(C, []) if x[1] >= thr])
                for j, t in enumerate(gts):
                    grupo = "con caja (G1)" if h5.grupo(g.name, t) == "G1" else "sin caja (G2+G3)"
                    w = ganadora(p, t, vm)
                    tab[grupo][w] += 1
                    tab[grupo]["_n"] += 1
                    tab[grupo]["_acierto"] += bool(gm[j] >= 0)
                    tab[grupo]["_gana_sin_acierto"] += (w == C and gm[j] < 0)
            out[C] = {k: dict(v) for k, v in tab.items()}
        ref = tv.intermedio(m)
        if ref is not None:
            for C in clases:
                tot = Counter()
                for v in out[C].values():
                    tot.update({k: n for k, n in v.items() if not k.startswith("_")})
                out[C]["verif_confusion"] = dict(tot) == ref["res"]["confusion"][C]
        res["tv"][m] = {"thr": thr, **out}
    for m in models:
        f = RCO / "efl_val" / "_intermedio" / f"{m}.json"
        if f.exists():
            r = json.loads(f.read_text())["res"]
            res["efl"][m] = {C: {"confusion": r["confusion"][C], "n": r["gt"][C], "f1": r["per_class"][C]["f1"],
                                 "f1_own": r["per_class"][C]["f1_own"], "thr": r["thr"]} for C in clases}
    return res


# ----------------------------------------------------------------------------- informe
PAVE_F1 = {"THROW IN": 82.8, "CROSS": 76.4, "HEADER": 45.0, "BALL PLAYER BLOCK": 35.4, "PLAYER SUCCESSFUL TACKLE": 12.3}


def _pct(c: Counter | dict, k: str) -> float:
    n = sum(c.values())
    return 100 * c.get(k, 0) / n if n else 0.0


def _r(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def _sig(x: float, nd: int = 1) -> str:
    x = round(x, nd)
    return ("+" if x > 0 else "−" if x < 0 else "±") + _r(abs(x), nd)


def veredictos(d: dict) -> dict:
    """Veredicto de cada hipótesis con el criterio que fija pave.json (campo `test`), y las cifras que lo deciden."""
    V = {}
    # H1
    h = d["H1"]
    rec = {m: {g: _pct(h["cajas"][f"{m}|caja"][g], "acierto") for g in ("G1", "G2", "G3")}
           for m in ("SoccerNetBall_challenge2", "SNB_tv3", "SNB_pano1")}
    bp = h["banda_perdida"]["SNB_tv3"]
    n_bp = sum(bp.values())
    inv = bp.get("G2", 0) + bp.get("G3", 0)
    ok1 = all(r["G2"] <= r["G1"] - 15 for r in rec.values()) and inv / n_bp >= 0.6
    ti = {k: 100 * h["f1_ignorando"]["SNB_tv3"][k]["per_class"]["THROW IN"]["f1"] for k in ("todo", "sin G2", "solo G1")}
    V["H1"] = {"veredicto": "confirmada" if ok1 else "no concluyente", "rec": rec, "banda": (inv, n_bp, bp), "ti": ti}
    # H2
    h = d["H2"]
    H = h["horas"]
    raz = {}
    for m, v in h["modelos"].items():
        pe = v["por_estrato"]
        f = lambda e, k: pe.get(e, {}).get(k, 0) / H[e]
        raz[m] = {k: (f("sin cajas", k) / f("con cajas", k) if f("con cajas", k) else None) for k in ("_total", "sin evento", "fantasma")}
    V["H2"] = {"veredicto": "refutada" if all(r["_total"] <= 1.2 for r in raz.values()) else
               ("confirmada" if all(r["_total"] >= 2 for r in raz.values()) else "no concluyente"), "raz": raz}
    # H3
    x = d["H3"]["modelos"]["SNB_tv3"]["puerta"]
    con = (x["tp_abierta"] + x["fn_abierta"]) / (x["tp"] + x["fn"])
    fp_cerr = (x["fp"] - x["fp_abierta"]) / x["fp"] if x["fp"] else 0
    best = max(100 * d["H3"]["modelos"]["SNB_tv3"][var][k][2] for var in d["H3"]["variantes"]
               for k in ("puerta_prf", "puerta02_prf", "puerta_own_prf"))
    base = 100 * x["base_prf"][2]
    V["H3"] = {"veredicto": "confirmada" if (con >= 0.95 and fp_cerr >= 0.5 and best >= base + 5) else
               ("refutada" if best <= base + 2 else "no concluyente"), "con": con, "fp_cerr": fp_cerr, "best": best, "base": base}
    # H4
    v = d["H4"]["modelos"]["SNB_tv3"]
    c0, p0 = 100 * v["antes"]["CROSS"]["prf"][2], 100 * v["antes"]["PASS"]["prf"][2]
    var_h = ("regla (evento PASS o CROSS)", "regla (evento de cualquier clase)", "logística con posición")
    gan = {k: (100 * v[k]["CROSS"]["prf"][2] - c0, 100 * v[k]["PASS"]["prf"][2] - p0) for k in var_h}
    g_best = max(g for g, _ in gan.values())
    ok4 = any(g >= 5 and p >= -0.5 for g, p in gan.values())
    V["H4"] = {"veredicto": "confirmada" if ok4 else ("refutada" if g_best < 2 else "no concluyente"), "gan": gan, "c0": c0}
    # H5
    t = d["H5"]["modelos"]["SNB_tv3"]["tabla"]

    def tasa(c, g):
        x = t.get(f"{c}|{g}", {"n": 0, "conf": 0})
        return x["conf"] / x["n"] if x["n"] else None, x["n"]

    def resto(c, g):
        tot, x = t[f"{c}|todos"], t.get(f"{c}|{g}", {"n": 0, "conf": 0})
        n = tot["n"] - x["n"]
        return (tot["conf"] - x["conf"]) / n if n else None
    pares = []
    for c in ("PASS", "DRIVE"):
        for g in ("sig. mismo jugador", "sig. otro jugador", "T1 lenta", "T2 media", "T3 rápida"):
            r, n = tasa(c, g)
            rr = resto(c, g)
            if r is not None and rr:
                pares.append((c, g, r, rr, n))
    ok5 = [p for p in pares if p[2] >= 2 * p[3] and p[4] >= 30]
    vel = [p for p in pares if p[1].startswith("T")]
    plano_vel = all(abs(p[2] / t[f"{p[0]}|todos"]["conf"] * t[f"{p[0]}|todos"]["n"] - 1) <= 0.2 for p in vel)
    V["H5"] = {"veredicto": "confirmada" if ok5 else ("refutada" if plano_vel else "no concluyente"), "pares": pares,
               "ok": ok5, "plano_vel": plano_vel}
    # H6
    v = d["H6"]["modelos"]["SNB_tv3"]
    uni = [(c, x) for c, x in v["a_destiempo"].items() if x["n"] >= 20 and abs(x["media"]) >= 0.15
           and max(x["tarde"], x["n"] - x["tarde"]) / x["n"] >= 0.7]
    dcv = v["cv"]["por clase"]["f1_cruzado"] - v["cv"]["global"]["f1_cruzado"]
    desf = bool(uni) and 100 * dcv >= 1
    doble = v["dobles_total"] >= v["sobrantes"].get("a destiempo", 0)
    sim = all(0.3 <= x["tarde"] / x["n"] <= 0.7 for x in v["a_destiempo"].values() if x["n"] >= 20)
    V["H6"] = {"veredicto": "confirmada" if (desf or doble) else ("refutada" if sim and v["dobles_total"] < 50 else "no concluyente"),
               "uni": uni, "dcv": dcv, "doble": doble}
    # H7
    h = d["H7"]
    sec = {ds: {m: (x.get("dentro de secuencia", 0) / x["sin evento"], x.get("juego parado", 0) / x["sin evento"])
                for m, x in v["modelos"].items()} for ds, v in h.items()}
    V["H7"] = {"veredicto": "no concluyente", "sec": sec}
    # H8
    h = d["H8"]
    fondo_basta, empate = [], []
    for m in AMA:
        g = [100 * (max(h[ds][m]["b"]["f1"], h[ds][m]["c"]["f1"]) - h[ds][m]["a"]["f1"]) for ds in ("vandalia", "la_roca")]
        fondo_basta.append((m, g))
        e = [max(abs(100 * (h[ds][m][k]["f1"] - h[ds][m]["a"]["f1"])) for k in ("b", "c")) for ds in ("vandalia", "la_roca")]
        empate.append((m, e))
    ok_fondo = [m for m, g in fondo_basta if min(g) >= 2]
    V["H8"] = {"veredicto": "refutada" if not ok_fondo else "confirmada", "fondo": fondo_basta, "empate": empate, "ok_fondo": ok_fondo}
    # H9
    out = {}
    for m, v in d["H9"]["modelos"].items():
        t = v["tabla"]
        r_sd = t["sin caja|duelo"]["acierto"] / t["sin caja|duelo"]["n"]
        r_nd = t["sin duelo"]["acierto"] / t["sin duelo"]["n"]
        out[m] = 100 * (r_sd - r_nd)
    tdeed = [out[m] for m in ("SNB_tv3", "SoccerNetBall_challenge2")]
    V["H9"] = {"veredicto": "confirmada" if min(tdeed) >= -5 else ("refutada" if min(tdeed) < -15 else "no concluyente"), "dif": out}
    # H10
    h = d["H10"]["tv"]
    res10 = {}
    for m, v in h.items():
        for C in ("PLAYER SUCCESSFUL TACKLE", "BALL PLAYER BLOCK"):
            for g, x in v[C].items():
                if g == "verif_confusion":
                    continue
                n = x["_n"]
                res10[(m, C, g)] = {"n": n, "dps": sum(x.get(k, 0) for k in ("DRIVE", "PASS", "SHOT")) / n,
                                    "su": x.get(C, 0) / n, "nada": x.get("(nada ≥ 0,05)", 0) / n, "acierto": x["_acierto"] / n}
    defin = all(res10[(m, C, "con caja (G1)")]["dps"] >= 0.5 for m in ("SNB_tv3", "SoccerNetBall_challenge2")
                for C in ("PLAYER SUCCESSFUL TACKLE", "BALL PLAYER BLOCK"))
    ocl = all(res10[(m, C, "sin caja (G2+G3)")]["nada"] >= 0.5 for m in ("SNB_tv3", "SoccerNetBall_challenge2")
              for C in ("PLAYER SUCCESSFUL TACKLE", "BALL PLAYER BLOCK"))
    conf_ = any(res10[(m, C, "con caja (G1)")]["su"] >= 0.4 for m in ("SNB_tv3", "SoccerNetBall_challenge2")
                for C in ("PLAYER SUCCESSFUL TACKLE", "BALL PLAYER BLOCK"))
    V["H10"] = {"veredicto": "confirmada" if (defin and ocl) else ("refutada" if conf_ else "no concluyente"),
                "defin": defin, "ocl": ocl, "res": res10}
    return V


def informe(d: dict) -> str:
    V = veredictos(d)
    L = ["# Hipótesis de PAVE comprobadas con datos (2026-12-15)", "",
         "Comprueba, sin GPU, las diez hipótesis de `output/radiografia_clases/articulos/pave.json` (campo `hypotheses`: "
         "enunciado, modelos y criterio de cada una). Script: `scripts/benchmark/hipotesis_pave.py`; todas las cifras están en "
         "`pave.json`, en esta misma carpeta, y se regeneran con `python -m scripts.benchmark.hipotesis_pave` (contenedor, sin GPU).", "",
         "**Protocolo**: el de `radiografia.py`, que no se toca. Candidatos ≥ 0,01, NMS suave de 12 filas, emparejamiento 1 a 1 a "
         "±0,5 s y umbral global óptimo de cada modelo, que es un oráculo. **Estado del juego**: h5 táctico de FOOTPASS val, con la "
         "posición anotada de los 22 jugadores, también fuera de plano. Lo que lo usa es la cota de un tracking perfecto, no lo que "
         "daría nuestro pipeline. FOOTPASS val = game_18, game_24 y game_47: 6.070 eventos, 5,11 h, pase alto fundido en pase.", ""]
    # resumen
    v1, v2, v3, v4, v5, v6, v7, v8, v9, v10 = (V[f"H{k}"] for k in range(1, 11))
    h1d, h6d = d["H1"], d["H6"]["modelos"]["SNB_tv3"]
    raz_tv3 = v2["raz"]["SNB_tv3"]
    h4v = d["H4"]["modelos"]["SNB_tv3"]
    st = h4v["solo tiro → centro (evento PASS, CROSS o SHOT)"]
    cv = h6d["cv"]
    filas = [
        ["H1 visibilidad", v1["veredicto"],
         f"acierto G1 → G2: T-DEED {_r(v1['rec']['SoccerNetBall_challenge2']['G1'], 0)} → {_r(v1['rec']['SoccerNetBall_challenge2']['G2'], 0)} %, "
         f"`SNB_tv3` {_r(v1['rec']['SNB_tv3']['G1'], 0)} → {_r(v1['rec']['SNB_tv3']['G2'], 0)} %; {v1['banda'][0]} de los {v1['banda'][1]} saques de banda que pierde "
         f"`SNB_tv3` son invisibles; sin G2, su F1 de banda pasa de {_r(v1['ti']['todo'])} a {_r(v1['ti']['sin G2'])} (PAVE 82,8)"],
        ["H2 repeticiones", v2["veredicto"],
         f"sobrantes por hora en tramos sin cajas / con cajas: {_r(min(r['_total'] for r in v2['raz'].values()), 2)}-"
         f"{_r(max(r['_total'] for r in v2['raz'].values()), 2)}× (criterio ≥ 2×); hallazgo: los «fantasma» sí se concentran "
         f"en `SNB_tv3` ({_r(raz_tv3['fantasma'], 2)}×), `SNB_pano1` y los tv1"],
        ["H3 banda y posición", v3["veredicto"],
         f"la puerta de pave.json abre en {_r(100 * v3['con'], 0)} % de los saques; mejor F1 de banda con puerta {_r(v3['best'])} frente a "
         f"{_r(v3['base'])}; techo sin ningún sobrante {_r(100 * d['H3']['modelos']['SNB_tv3']['puerta']['techo_sin_sobrantes_prf'][2])}"],
        ["H4 centro y zona", v4["veredicto"],
         f"pase ↔ centro por zona: centro {_r(v4['c0'])} → {', '.join(_r(v4['c0'] + g) for g, _ in v4['gan'].values())}; "
         f"hallazgo: tiro → centro por zona da {_r(100 * st['CROSS']['prf'][2])} en centro y {_r(100 * st['SHOT']['prf'][2])} en tiro "
         f"(antes {_r(100 * h4v['antes']['SHOT']['prf'][2])}), pase igual"],
        ["H5 pase / conducción", v5["veredicto"],
         "; ".join(f"{es(c).lower()} con el {g.replace('sig.', 'siguiente evento de')}: {_r(100 * r)} % frente a {_r(100 * rr)} % (n = {miles(n)})"
                   for c, g, r, rr, n in v5["ok"])
         + "; pase al primer toque 9,8 % frente a 3,9 % (grupo añadido a posteriori); la velocidad no separa"],
        ["H6 a destiempo", v6["veredicto"] + " (por clase, refutada)",
         f"«a destiempo» casi siempre tarde (pase {h6d['a_destiempo']['PASS']['tarde']} de {h6d['a_destiempo']['PASS']['n']}); "
         f"adelanto global cruzado {_r(100 * cv['ninguno']['f1_cruzado'])} → {_r(100 * cv['global']['f1_cruzado'])}, "
         f"por clase {_r(100 * cv['por clase']['f1_cruzado'])}; el mismo adelanto resta en Middlesbrough "
         f"({_sig(100 * (h6d['desplazamiento_otros']['efl_val']['m016'] - h6d['desplazamiento_otros']['efl_val']['f1']))}): es el ancla de FOOTPASS; "
         f"dobles disparos {h6d['dobles_total']} (< {h6d['sobrantes']['a destiempo']}), en T-DEED {d['H6']['modelos']['SoccerNetBall_challenge2']['dobles_total']}"],
        ["H7 conducciones sin anotar", v7["veredicto"],
         f"«sin evento» de DRIVE dentro de secuencia: Vandalia {_r(100 * min(x[0] for x in v7['sec']['vandalia'].values()), 0)}-"
         f"{_r(100 * max(x[0] for x in v7['sec']['vandalia'].values()), 0)} %, La Roca {_r(100 * min(x[0] for x in v7['sec']['la_roca'].values()), 0)}-"
         f"{_r(100 * max(x[0] for x in v7['sec']['la_roca'].values()), 0)} % (criterio ≥ 60 %); juego parado ≤ "
         f"{_r(100 * max(x[1] for s in v7['sec'].values() for x in s.values()), 0)} %; auditoría: 17 y 14 de 25 conducciones de la muestra son reales"],
        ["H8 «hay acción»", v8["veredicto"],
         f"1 − p_fondo o la suma frente al máximo por clase, en amateur: {_sig(min(min(g) for _, g in v8['fondo']))} a "
         f"{_sig(max(max(g) for _, g in v8['fondo']))} puntos de F1; ningún modelo gana 2 en los dos partidos"],
        ["H9 cabezazo y duelos", v9["veredicto"],
         f"acierto sin caja y en duelo menos acierto sin duelo: `SNB_tv3` {_sig(v9['dif']['SNB_tv3'], 0)}, T-DEED "
         f"{_sig(v9['dif']['SoccerNetBall_challenge2'], 0)}, AdaSpot-b {_sig(v9['dif']['AdaSpot_big'], 0)} puntos (n = 30 y 69)"],
        ["H10 bloqueo y entrada", "confirmada (definición); refutada (oclusión)" if (v10["defin"] and not v10["ocl"]) else v10["veredicto"],
         f"con caja, DRIVE/PASS/SHOT ganan el {_r(100 * v10['res'][('SNB_tv3', 'BALL PLAYER BLOCK', 'con caja (G1)')]['dps'], 0)} % de los bloqueos y el "
         f"{_r(100 * v10['res'][('SNB_tv3', 'PLAYER SUCCESSFUL TACKLE', 'con caja (G1)')]['dps'], 0)} % de las entradas (`SNB_tv3`); sin caja, «nada ≥ 0,05» es el "
         f"{_r(100 * max(v10['res'][(m, C, 'sin caja (G2+G3)')]['nada'] for m in ('SNB_tv3', 'SoccerNetBall_challenge2') for C in ('BALL PLAYER BLOCK', 'PLAYER SUCCESSFUL TACKLE')), 0)} % "
         "en `SNB_tv3` y T-DEED; T-DEED reconoce el bloqueo en el 61 % de Middlesbrough y el 11 % de FOOTPASS con caja"],
    ]
    L += ["## Resumen", ""] + tabla(filas, ["Hipótesis", "Veredicto", "Cifras que lo deciden"]) + [""]
    L += sec_h1(d, v1) + sec_h2(d, v2) + sec_h3(d, v3) + sec_h4(d, v4) + sec_h5(d, v5) + sec_h6(d, v6) + sec_h7(d, v7)
    L += sec_h8(d, v8) + sec_h9(d, v9) + sec_h10(d, v10) + sec_final(d, V)
    return "\n".join(L) + "\n"


def sec_h1(d, v) -> list[str]:
    h = d["H1"]
    L = ["## H1. Visibilidad del ejecutor", "",
         "**Hipótesis.** Los eventos sin caja del ejecutor concentran los perdidos de todos los spotters y explican casi toda la "
         "ventaja de PAVE en saque de banda (82,8 frente a 74-77): su estado del juego tiene la posición aunque el plano no la enseñe.", "",
         f"**Prueba.** Grupos del h5: G1 ejecutor con caja ({miles(h['n_grupo']['G1'])}), G2 fotograma sin ninguna caja ({miles(h['n_grupo']['G2'])}), "
         f"G3 ejecutor sin caja con otros en plano ({miles(h['n_grupo']['G3'])}). Coinciden evento a evento con la columna `visibilidad` de "
         f"`radiografia_clases/pcbas/eventos.csv` ({h['difieren_grupo']} diferencias). Acierto = recall al umbral global; cajas absolutas (corte 0,2) y "
         "relativas (línea de fondo de cada modelo), las de `cinco_cajas.md`.", ""]
    rows = []
    for m in TV9:
        ca, cr = h["cajas"][f"{m}|caja"], h["cajas"][f"{m}|caja_rel"]
        a = {g: _pct(ca[g], "acierto") for g in ("G1", "G2", "G3")}
        rows.append([short(m), " · ".join(_r(a[g], 0) for g in ("G1", "G2", "G3")), _sig(a["G2"] - a["G1"], 0),
                     " · ".join(_r(_pct(ca[g], "deteccion"), 0) for g in ("G1", "G2", "G3")),
                     " · ".join(_r(_pct(cr[g], "deteccion"), 0) for g in ("G1", "G2", "G3"))])
    L += tabla(rows, ["Modelo", "Acierto % G1 · G2 · G3", "G2 − G1 (puntos)", "Detección absoluta % G1 · G2 · G3",
                      "Detección relativa % G1 · G2 · G3"]) + [""]
    rows = []
    for m in TV5:
        e = h["evid_fn"][m]
        cell = lambda g: " · ".join(_r(_pct(e[g], k), 0) for k in ("ciego", "tenue", "visto"))
        bp = h["banda_perdida"][m]
        rows.append([short(m), cell("G1"), cell("G2"), cell("G3"),
                     f"{sum(bp.values())}: {bp.get('G1', 0)} · {bp.get('G2', 0)} · {bp.get('G3', 0)}"])
    L += ["Evidencia de su clase en los perdidos (máximo en ±0,5 s: ciego < 0,05 · tenue 0,05-0,2 · visto ≥ 0,2, en % de los "
          "perdidos de cada grupo) y saques de banda perdidos por grupo:", ""]
    L += tabla(rows, ["Modelo", "Perdidos G1", "Perdidos G2", "Perdidos G3", "Banda perdida: total: G1 · G2 · G3"]) + [""]
    rows = []
    for m in TV5:
        f = h["f1_ignorando"][m]
        rows.append([short(m), " · ".join(_r(100 * f[k]["micro"][2]) for k in ("todo", "sin G2", "solo G1")),
                     " · ".join(_r(100 * f[k]["per_class"]["THROW IN"]["f1"]) for k in ("todo", "sin G2", "solo G1"))])
    L += ["F1 al mismo umbral sin contar los invisibles. «Sin G2»: no cuentan los eventos G2, los picos emparejados con ellos "
          "ni los sobrantes de fotogramas sin cajas o fuera del h5. «Solo G1»: lo mismo quitando también G3 (como el protocolo "
          "de ventanas ignoradas de la auditoría amateur). Con el umbral reoptimizado en cada variante, `SNB_tv3` y T-DEED quedan "
          "en el mismo umbral y la misma cifra:", ""]
    L += tabla(rows, ["Modelo", "F1 micro: todo · sin G2 · solo G1", "F1 de banda: todo · sin G2 · solo G1"]) + [""]
    r = v["rec"]
    L += [f"**Veredicto: {v['veredicto']}.**",
          f"- Criterio 1 (recall de G2 ≤ recall de G1 − 15 en los T-DEED): T-DEED {_sig(r['SoccerNetBall_challenge2']['G2'] - r['SoccerNetBall_challenge2']['G1'], 0)}, "
          f"`SNB_tv3` {_sig(r['SNB_tv3']['G2'] - r['SNB_tv3']['G1'], 0)}, `SNB_pano1` {_sig(r['SNB_pano1']['G2'] - r['SNB_pano1']['G1'], 0)} puntos. "
          "Los AdaSpot caen todavía más.",
          f"- Criterio 2 (≥ 60 % de los saques que pierde `SNB_tv3` en G2 o G3): {v['banda'][0]} de {v['banda'][1]} "
          f"({_r(100 * v['banda'][0] / v['banda'][1], 0)} %); {v['banda'][2].get('G2', 0)} en G2.",
          f"- Sin los G2, el F1 de banda de `SNB_tv3` sube de {_r(v['ti']['todo'])} a {_r(v['ti']['sin G2'])}: por encima de los 82,8 "
          "de PAVE, que sí cuenta los G2. La ventaja de PAVE en banda son los saques que la tele no enseña.",
          f"- En G2 todavía se ve algo: «visto» es el {_r(_pct(h['evid_fn']['SNB_tv3']['G2'], 'visto'), 0)} % de los perdidos de `SNB_tv3` y el "
          f"{_r(_pct(h['evid_fn']['SoccerNetBall_challenge2']['G2'], 'visto'), 0)} % de los de T-DEED. Los G2 no son todos imposibles, pero ahí el ejecutor "
          "no está en la imagen y el modelo adivina por el contexto.",
          f"- Contar G2 cuesta {_r(100 * (h['f1_ignorando']['SNB_tv3']['sin G2']['micro'][2] - h['f1_ignorando']['SNB_tv3']['todo']['micro'][2]))} "
          f"puntos de F1 micro a `SNB_tv3` y {_r(100 * (h['f1_ignorando']['SoccerNetBall_challenge2']['sin G2']['micro'][2] - h['f1_ignorando']['SoccerNetBall_challenge2']['todo']['micro'][2]))} a T-DEED.", ""]
    return L


def sec_h2(d, v) -> list[str]:
    h = d["H2"]
    H = h["horas"]
    n1 = d["H1"]["n_grupo"]
    L = ["## H2. Sobrantes en las repeticiones", "",
         "**Hipótesis.** Los sobrantes «sin evento» (y sus «fantasma») se concentran en los tramos sin cajas, porque el modelo "
         "dispara sobre la repetición de una acción ya anotada. Criterio: sobrantes por hora dentro ≥ 2× fuera (refuta ≤ 1,2×).", "",
         f"**Prueba.** Estrato de cada sobrante según el fotograma de su pico. El tramo evaluado tiene {_r(H['con cajas'], 2)} h con "
         f"cajas, {_r(H['sin cajas'], 2)} h sin ninguna caja ({_r(100 * H['sin cajas'] / sum(H.values()), 0)} %) y {_r(H['no cubierto'], 2)} h "
         f"fuera del h5. Los tramos sin cajas son rachas largas (mediana de {_r(min(x['mediana'] for x in h['rachas_sin_cajas_s'].values()), 0)} a "
         f"{_r(max(x['mediana'] for x in h['rachas_sin_cajas_s'].values()), 0)} s según el partido, p90 de {_r(min(x['p90'] for x in h['rachas_sin_cajas_s'].values()), 0)} a "
         f"{_r(max(x['p90'] for x in h['rachas_sin_cajas_s'].values()), 0)} s): repeticiones, primeros planos y parones. Ahí caen "
         f"{n1['G2']} eventos ({miles(round(n1['G2'] / H['sin cajas']))} por hora), frente a {miles(n1['G1'] + n1['G3'])} con cajas "
         f"({miles(round((n1['G1'] + n1['G3']) / H['con cajas']))} por hora). La taxonomía de sobrantes es la de `radiografia.analyse` "
         "y coincide en los 9 modelos con `_intermedio/<modelo>.json`.", ""]
    rows = []
    for m in TV9:
        x = h["modelos"][m]
        pe = x["por_estrato"]
        f = lambda e, k: pe.get(e, {}).get(k, 0) / H[e]
        r = v["raz"][m]
        rows.append([short(m), _r(x["thr"], 2), f"{_r(f('con cajas', '_total'), 0)} · {_r(f('sin cajas', '_total'), 0)} ({_r(r['_total'], 2)}×)",
                     f"{_r(f('con cajas', 'sin evento'), 0)} · {_r(f('sin cajas', 'sin evento'), 0)} ({_r(r['sin evento'], 2)}×)",
                     f"{_r(f('con cajas', 'fantasma'), 0)} · {_r(f('sin cajas', 'fantasma'), 0)} ({_r(r['fantasma'], 2)}×)",
                     f"{pe.get('sin cajas', {}).get('fantasma', 0)} de {miles(x['n'])}"])
    L += tabla(rows, ["Modelo", "Umbral", "Sobrantes/h con · sin cajas", "«Sin evento»/h", "«Fantasma»/h",
                      "Fantasma sin cajas / sobrantes"]) + [""]
    t3, t0 = h["modelos"]["SNB_tv3"], h["modelos"]["SoccerNetBall_challenge2"]
    L += [f"**Veredicto: {v['veredicto']}.**",
          f"- En los tramos sin cajas hay menos sobrantes por hora que fuera en los 9 modelos "
          f"({_r(min(r['_total'] for r in v['raz'].values()), 2)}-{_r(max(r['_total'] for r in v['raz'].values()), 2)}×): son sobre todo parones y "
          "allí hay cinco veces menos acciones. Por evento anotado sí hay más (`SNB_tv3`: "
          f"{_r(t3['por_estrato']['sin cajas']['_total'] / n1['G2'], 2)} sobrantes por evento G2 frente a "
          f"{_r(t3['por_estrato']['con cajas']['_total'] / (n1['G1'] + n1['G3']), 2)} con cajas), pero ese no era el criterio.",
          f"- **Hallazgo**: los «fantasma» (a más de 1,5 s de cualquier anotación) sí se concentran sin cajas en los modelos que vieron "
          f"FOOTPASS train o panorámica: `SNB_tv3` {_r(v['raz']['SNB_tv3']['fantasma'], 2)}×, AdaSpot-b tv1 {_r(v['raz']['AdaSpot_big_tv1']['fantasma'], 2)}×, "
          f"AdaSpot-s tv1 {_r(v['raz']['AdaSpot_small_tv1']['fantasma'], 2)}×, `SNB_pano1` {_r(v['raz']['SNB_pano1']['fantasma'], 2)}×; frente a "
          f"T-DEED {_r(v['raz']['SoccerNetBall_challenge2']['fantasma'], 2)}× y AdaSpot-b {_r(v['raz']['AdaSpot_big']['fantasma'], 2)}×. "
          "En los afinados con FOOTPASS encaja con que `build_labels.py` entrena como positivos sus eventos en fotogramas sin cajas "
          "(8.568 en train; pave.json, limitación 14): aprenden a disparar en repeticiones y primeros planos. `SNB_pano1` no vio "
          "FOOTPASS y también los concentra, así que no es la única causa. Son "
          f"{t3['por_estrato']['sin cajas']['fantasma']} de los {t3['n']} sobrantes de `SNB_tv3`.",
          f"- Indicio de «repetición de una acción anotada» (sobrante de una clase rara con un evento de su clase en los 60 s "
          f"anteriores): `SNB_tv3` {t3['rarezas'].get('sin cajas', {}).get('con_misma_clase_60s', 0)} de {t3['rarezas'].get('sin cajas', {}).get('n', 0)} sin cajas frente a "
          f"{t3['rarezas']['con cajas']['con_misma_clase_60s']} de {t3['rarezas']['con cajas']['n']} con cajas; T-DEED "
          f"{t0['rarezas'].get('sin cajas', {}).get('con_misma_clase_60s', 0)} de {t0['rarezas'].get('sin cajas', {}).get('n', 0)} frente a "
          f"{t0['rarezas']['con cajas']['con_misma_clase_60s']} de {t0['rarezas']['con cajas']['n']}. Con n < 30 sin cajas no se puede decir nada.", ""]
    return L


def sec_h3(d, v) -> list[str]:
    h = d["H3"]
    e = h["ejecutor"]
    L = ["## H3. Saque de banda y posición", "",
         "**Hipótesis.** Lo que le falta al spotter en banda frente a PAVE es la posición: una puerta «algún jugador quieto pegado "
         "a la banda o fuera del campo en ±1 s» quitaría falsos y dejaría bajar el umbral. Criterio: ≥ 95 % de los saques con la "
         "puerta abierta, ≥ 50 % de los sobrantes con ella cerrada y F1 ≥ 79 (+5); refuta +2 o menos.", "",
         f"**Prueba.** Cota con las posiciones del h5. Comprobación de partida (pave.json): el ejecutor está a una mediana de "
         f"{_r(e['mediana_abs'], 3)} de la banda (p90 {_r(e['p90_abs'], 3)}), {e['fuera']} de {e['n']} fuera del campo y {e['dentro_mas_002']} dentro "
         "a más de 0,02. La puerta de pave.json pide |v| por debajo del percentil 25 del partido; se prueban también tres "
         "variantes más anchas.", ""]
    rows = []
    for var, x in h["variantes"].items():
        y = h["modelos"]["SNB_tv3"][var]
        rows.append([{"puerta": "la de pave.json: quieto (|v| < p25), banda 0,02, ±1 s"}.get(var, var), _r(100 * x["tiempo_abierta"], 0),
                     f"{y['tp_abierta'] + y['fn_abierta']} de {y['tp'] + y['fn']}",
                     f"{y['fp'] - y['fp_abierta']} de {y['fp']}", _r(100 * y["puerta_prf"][2]), _r(100 * y["puerta02_prf"][2]),
                     f"{_r(100 * y['puerta_own_prf'][2])} ({_r(y['own_puerta'], 2)})"])
    y = h["modelos"]["SNB_tv3"]["puerta"]
    L += [f"`SNB_tv3` (umbral 0,55). Sin puerta: F1 de banda {_r(100 * y['base_prf'][2])} al umbral global y "
          f"{_r(100 * y['base_own_prf'][2])} al propio; techo si se quitaran todos sus sobrantes sin perder nada: "
          f"{_r(100 * y['techo_sin_sobrantes_prf'][2])}.", ""]
    L += tabla(rows, ["Puerta", "% del tiempo abierta", "Saques con la puerta abierta", "Sobrantes con la puerta cerrada",
                      "F1 con puerta", "Puerta y umbral 0,2", "Puerta y umbral propio"]) + [""]
    rows = []
    for m, x in h["modelos"].items():
        b = max(((var, x[var][k][2]) for var in h["variantes"] for k in ("puerta_prf", "puerta02_prf", "puerta_own_prf")), key=lambda z: z[1])
        rows.append([short(m), _r(x["thr"], 2), _r(100 * x["puerta"]["base_prf"][2]), _r(100 * x["puerta"]["base_own_prf"][2]),
                     f"{_r(100 * b[1])} ({'pave.json' if b[0] == 'puerta' else b[0]})", _r(100 * x["puerta"]["techo_sin_sobrantes_prf"][2])])
    L += tabla(rows, ["Modelo", "Umbral", "F1 banda (umbral global)", "F1 (umbral propio)", "Mejor F1 con puerta", "Techo sin sobrantes"]) + [""]
    L += [f"**Veredicto: {v['veredicto']}.**",
          f"- La puerta de pave.json solo está abierta en el {_r(100 * v['con'], 0)} % de los saques reales: en el resto, a ±1 s no hay "
          "ningún jugador a ≤ 0,02 de la línea con |v| por debajo del percentil 25. Sin la condición de velocidad llega al "
          f"{pc(h['modelos']['SNB_tv3']['sin velocidad']['tp_abierta'] + h['modelos']['SNB_tv3']['sin velocidad']['fn_abierta'], 97)} %, y con banda 0,05 al "
          f"{pc(h['modelos']['SNB_tv3']['sin velocidad, banda 0,05']['tp_abierta'] + h['modelos']['SNB_tv3']['sin velocidad, banda 0,05']['fn_abierta'], 97)} %, "
          f"pero entonces está abierta el {_r(100 * h['variantes']['sin velocidad, banda 0,05']['tiempo_abierta'], 0)}-"
          f"{_r(100 * h['variantes']['sin velocidad, banda 0,05, ±2 s']['tiempo_abierta'], 0)} % del tiempo y ya no filtra.",
          f"- Ninguna variante gana más de 1 punto a `SNB_tv3` (mejor {_r(v['best'])} frente a {_r(v['base'])}). Tiene solo "
          f"{y['fp']} sobrantes de banda: aunque se quitaran todos, el techo es {_r(100 * y['techo_sin_sobrantes_prf'][2])}.",
          f"- Lo que falta es recall, y está en los saques invisibles: 27 de sus 33 perdidos son G2 (H1). La posición no "
          "devuelve lo que la imagen no enseña, salvo que el modelo la reciba como entrada (que es lo que hace PAVE).",
          "- En T-DEED la puerta sí ayuda algo, pero sobre todo por el umbral: su F1 de banda pasa de 59,2 a 76,7 solo con su "
          "umbral propio; la mejor puerta añade menos de 1 punto.", ""]
    return L


def sec_h4(d, v) -> list[str]:
    h = d["H4"]
    p = h["partida"]
    L = ["## H4. Centro y zona del ejecutor", "",
         "**Hipótesis.** La ventaja de PAVE en centro (76,4 frente a 60 de `SNB_tv3` al umbral global) es la zona del ejecutor. "
         "Reetiquetar por zona: un pico PASS con p(CROSS) ≥ 0,1 y el ejecutor en zona pasa a CROSS; un pico CROSS fuera de zona "
         "pasa a PASS. Criterio: centro +5 con el pase ≥ −0,5; refuta menos de +2.", "",
         f"**Prueba.** Zona = |y − 0,5| ≥ 0,23 y a ≤ 0,25 de la línea de meta. Cota: el ejecutor es el del evento de la verdad más "
         f"cercano al pico (±0,5 s), sacado del h5. Comprobación de partida: {p['centros_en_zona']} de {p['centros']} centros y "
         f"{p['pases_en_zona']} de {miles(p['pases'])} pases salen de la zona; de los tiros, {p['tiros_en_zona']} de {p['tiros']}. "
         "Variantes: la regla tal cual (evento PASS o CROSS); la regla con el evento de cualquier clase; regresión logística "
         "dejando un partido fuera sobre min(x, 1 − x), |y − 0,5|, p(CROSS) y p(PASS), con y sin los dos rasgos de posición; y, "
         "fuera de la hipótesis, «tiro → centro»: un pico SHOT con p(CROSS) ≥ 0,1 y el ejecutor en zona pasa a CROSS.", ""]
    ks = ["regla (evento PASS o CROSS)", "regla (evento de cualquier clase)", "logística con posición", "logística sin posición",
          "solo tiro → centro (evento PASS, CROSS o SHOT)", "regla + tiro (evento PASS, CROSS o SHOT)"]
    nom = ["Regla", "Regla, cualquier evento", "Logística con posición", "Logística sin posición", "Solo tiro → centro", "Regla + tiro"]
    rows = []
    for m, x in h["modelos"].items():
        c0 = 100 * x["antes"]["CROSS"]["prf"][2]
        rows.append([short(m), _r(x["thr"], 2), _r(c0)] + [f"{_r(100 * x[k]['CROSS']['prf'][2])} ({_sig(100 * x[k]['CROSS']['prf'][2] - c0)})" for k in ks])
    L += ["F1 de centro (cambio):", ""] + tabla(rows, ["Modelo", "Umbral", "Antes"] + nom) + [""]
    rows = []
    for m, x in h["modelos"].items():
        cell = lambda k: " · ".join(_sig(100 * (x[k][c]["prf"][2] - x["antes"][c]["prf"][2]), 2 if c == "PASS" else 1) for c in ("PASS", "SHOT")) + \
            f" · {_sig(100 * (x[k]['micro'][2] - x['antes']['micro'][2]), 2)}"
        rows.append([short(m)] + [cell(k) for k in ks])
    L += ["Cambio en pase · tiro · F1 micro (puntos):", ""] + tabla(rows, ["Modelo"] + nom) + [""]
    g = v["gan"]
    st = h["modelos"]["SNB_tv3"]["solo tiro → centro (evento PASS, CROSS o SHOT)"]
    L += [f"**Veredicto: {v['veredicto']}** (pase ↔ centro).",
          f"- Con `SNB_tv3`, la regla de pave.json baja el centro ({_sig(g['regla (evento PASS o CROSS)'][0])}): en la zona hay cinco pases por "
          f"cada centro y los picos PASS con algo de CROSS que cambia son pases de verdad. La logística con posición da "
          f"{_sig(g['logística con posición'][0])}, y sin posición {_sig(100 * h['modelos']['SNB_tv3']['logística sin posición']['CROSS']['prf'][2] - v['c0'])}: la "
          "zona aporta poco más de un punto.",
          f"- **Hallazgo**: la zona sí separa el centro del tiro (solo {p['tiros_en_zona']} de {p['tiros']} tiros salen de ella). «Solo tiro → centro» "
          f"cambia {st['cambios']} picos de `SNB_tv3`: centro {_r(v['c0'])} → {_r(100 * st['CROSS']['prf'][2])}, tiro "
          f"{_r(100 * h['modelos']['SNB_tv3']['antes']['SHOT']['prf'][2])} → {_r(100 * st['SHOT']['prf'][2])}, pase igual y F1 micro "
          f"{_sig(100 * (st['micro'][2] - h['modelos']['SNB_tv3']['antes']['micro'][2]), 2)}. El mismo signo en los cuatro modelos. Es una cota: "
          "necesita saber quién toca el balón y dónde está, que en TV daría tracking + homografía + balón.",
          "- Con 111 centros y 67 tiros, cada punto de F1 son 1-2 eventos: el orden de magnitud es fiable, la cifra exacta no.", ""]
    return L


def sec_h5(d, v) -> list[str]:
    h = d["H5"]
    q1, q2 = h["terciles"]
    L = ["## H5. Pase frente a conducción", "",
         "**Hipótesis.** La confusión pase ↔ conducción que queda se concentra donde el siguiente evento es del mismo jugador o "
         "el ejecutor va rápido, que es lo que desambigua el estado del juego. Criterio: tasa ≥ 2× la del resto en algún grupo; "
         "refuta si las tasas son planas (±20 %).", "",
         f"**Prueba.** Tasa de confusión = la clase ganadora cruda en ±0,5 s (la de la matriz de confusión de radiografía, que "
         f"coincide) es la otra de las dos. Jugador del evento siguiente y del anterior por `player_id` del h5; velocidad del "
         f"ejecutor en terciles de los {miles(sum(h['n'].values()))} pases y conducciones (cortes {_r(q1, 3)} y {_r(q2, 3)}). La agrupación "
         "por el evento anterior no estaba en la hipótesis: se añade después de ver los datos.", ""]
    grupos = ["todos", "sig. mismo jugador", "sig. otro jugador", "ant. mismo jugador", "ant. otro jugador", "T1 lenta", "T2 media", "T3 rápida"]
    rows = []
    for g in grupos:
        row = [g]
        for c in ("PASS", "DRIVE"):
            n = h["modelos"]["SNB_tv3"]["tabla"].get(f"{c}|{g}", {"n": 0})["n"]
            row.append(miles(n))
            for m in ("SNB_tv3", "SoccerNetBall_challenge2", "AdaSpot_big"):
                x = h["modelos"][m]["tabla"].get(f"{c}|{g}", {"n": 0, "conf": 0})
                row.append(pc(x["conf"], x["n"], 1))
        rows.append(row)
    L += tabla(rows, ["Grupo", "Pases", "% → DRIVE `SNB_tv3`", "T-DEED", "AdaSpot-b", "Conducciones", "% → PASS `SNB_tv3`", "T-DEED", "AdaSpot-b"]) + [""]
    t = h["modelos"]["SNB_tv3"]["tabla"]
    L += [f"**Veredicto: {v['veredicto']}** en la identidad del jugador; la velocidad no separa.",
          f"- `SNB_tv3`: una conducción cuyo siguiente evento es de otro jugador se confunde con pase el "
          f"{pc(t['DRIVE|sig. otro jugador']['conf'], t['DRIVE|sig. otro jugador']['n'], 1)} % de las veces, frente al "
          f"{pc(t['DRIVE|sig. mismo jugador']['conf'], t['DRIVE|sig. mismo jugador']['n'], 1)} % cuando sigue el mismo (n = {t['DRIVE|sig. otro jugador']['n']}). "
          f"Un pase al primer toque (anterior de otro jugador) se confunde con conducción el {pc(t['PASS|ant. otro jugador']['conf'], t['PASS|ant. otro jugador']['n'], 1)} %, "
          f"frente al {pc(t['PASS|ant. mismo jugador']['conf'], t['PASS|ant. mismo jugador']['n'], 1)} % tras una conducción propia.",
          f"- Los pases seguidos de una acción del mismo jugador son solo {t['PASS|sig. mismo jugador']['n']}: no se pueden usar.",
          "- Por velocidad, las tasas de `SNB_tv3` quedan dentro de ±20 % de la media en las dos clases. En T-DEED el pase rápido sí "
          "se confunde más (29,0 % frente a 16,8 % el lento), pero T-DEED no vio FOOTPASS.",
          f"- Lo que hay en juego es pequeño: en los grupos con tasa doble hay {t['DRIVE|sig. otro jugador']['conf']} + "
          f"{t['PASS|ant. otro jugador']['conf']} confusiones crudas de `SNB_tv3` sobre 6.070 eventos. Es un rasgo útil para la fase 2 "
          "(quién toca antes y después), pero necesita identidad de jugador fiable, que hoy no tenemos (pave.json, limitación 1).", ""]
    return L


def sec_h6(d, v) -> list[str]:
    h = d["H6"]["modelos"]
    L = ["## H6. A destiempo: desfase o doble disparo", "",
         "**Hipótesis.** Los «a destiempo» de `SNB_tv3` (18 % de los perdidos y 28 % de los sobrantes) son el mismo evento con el "
         "pico desplazado, y el desplazamiento es sistemático por clase. Aparte quedan los dobles disparos. Criterio de desfase: "
         "Δt unimodal con |media| ≥ 0,15 s en alguna clase con ≥ 20 casos y ≥ +1 de F1 micro cruzado sobre el desplazamiento "
         "global. Criterio de doble disparo: dobles ≥ «a destiempo».", "",
         "**Prueba.** Δt = pico − evento perdido de su clase más cercano a 0,5-1,5 s (positivo = tarde). Doble disparo = sobrante "
         "a 0,5-1,5 s de un evento de su clase ya acertado. Desplazamiento constante de −0,40 a +0,40 s (paso 0,04), global o por "
         "clase, eligiendo desplazamiento y umbral en dos partidos y aplicándolo al tercero.", ""]
    rows = []
    for c in ("PASS", "DRIVE", "THROW IN", "HEADER", "SHOT"):
        row = [es(c)]
        for m in ("SNB_tv3", "SNB_tv3s", "SoccerNetBall_challenge2"):
            x = h[m]["a_destiempo"].get(c)
            row.append("—" if not x else f"{x['n']} · {pc(x['tarde'], x['n'])} % · {_sig(x['mediana'], 2)} s")
        rows.append(row)
    L += ["Sobrantes «a destiempo»: n · % tarde · mediana de Δt:", ""] + tabla(rows, ["Clase", "`SNB_tv3`", "`SNB_tv3s`", "T-DEED"]) + [""]
    rows = []
    for m in ("SNB_tv3", "SNB_tv3s", "SoccerNetBall_challenge2"):
        x = h[m]
        cv = x["cv"]
        rows.append([short(m), _r(x["thr"], 2), str(x["sobrantes"].get("a destiempo", 0)),
                     f"{x['dobles_total']} ({', '.join(f'{es(c)} {n}' for c, n in sorted(x['dobles_por_clase'].items(), key=lambda z: -z[1]) if n >= 5)})",
                     str(x["duplicados"]),
                     f"{_r(100 * cv['ninguno']['f1_cruzado'])} · {_r(100 * cv['global']['f1_cruzado'])} · {_r(100 * cv['por clase']['f1_cruzado'])}",
                     f"{_r(100 * x['f1_base'])} → {_r(100 * x['f1_global_m016'])}"])
    L += tabla(rows, ["Modelo", "Umbral", "A destiempo", "Dobles disparos (clases con ≥ 5)", "Duplicados ≤ 0,5 s",
                      "F1 cruzado: sin desplazar · global · por clase", "F1 en muestra con −0,16 s"]) + [""]
    rows = []
    for m in ("SNB_tv3", "SoccerNetBall_challenge2"):
        o = h[m]["desplazamiento_otros"]
        row = [short(m), f"{_r(100 * h[m]['f1_base'])} → {_r(100 * h[m]['f1_global_m016'])} ({_sig(100 * (h[m]['f1_global_m016'] - h[m]['f1_base']))})"]
        for ds in ("efl_val", "vandalia", "la_roca"):
            y = o[ds]
            row.append(f"{_r(100 * y['f1'])} → {_r(100 * y['m016'])} ({_sig(100 * (y['m016'] - y['f1']))})")
        ms_ = lambda z: f"{1000 * z:+.0f}".replace("-", "−")
        row.append(" · ".join(ms_(o[ds]['dt_aciertos'].get('PASS', 0)) for ds in ("efl_val", "vandalia", "la_roca")) +
                   f" (FOOTPASS {ms_((h[m]['timing_aciertos'] or {}).get('PASS', 0))})")
        rows.append(row)
    L += ["El mismo adelanto de −0,16 s en los demás conjuntos (F1 al umbral global, en muestra; `res.shift` de "
          "`radiografia_clases/<conjunto>/_intermedio`) y desfase medio de los pases acertados (ms):", ""]
    L += tabla(rows, ["Modelo", "FOOTPASS", "Middlesbrough", "Vandalia", "La Roca", "Pase acertado: Middlesbrough · Vandalia · La Roca"]) + [""]
    x = h["SNB_tv3"]
    dsp = x["cv"]["por clase"]["desplazamientos_en_muestra"]
    o = x["desplazamiento_otros"]
    L += [f"**Veredicto: {v['veredicto']}** con su criterio. La parte por clase, refutada; lo que hay es un retraso común "
          "frente al ancla de FOOTPASS.",
          f"- Los «a destiempo» de `SNB_tv3` son casi siempre el mismo evento disparado tarde: pase "
          f"{x['a_destiempo']['PASS']['tarde']} de {x['a_destiempo']['PASS']['n']} tarde (mediana {_sig(x['a_destiempo']['PASS']['mediana'], 2)} s), conducción "
          f"{x['a_destiempo']['DRIVE']['tarde']} de {x['a_destiempo']['DRIVE']['n']}. Esa parte del criterio se cumple.",
          f"- El desplazamiento por clase no gana al global: {_r(100 * x['cv']['por clase']['f1_cruzado'])} frente a "
          f"{_r(100 * x['cv']['global']['f1_cruzado'])} cruzado ({_sig(100 * v['dcv'], 2)}). Con los tres partidos, los desplazamientos por clase "
          f"salen casi iguales en las clases grandes (pase {_sig(dsp['PASS'], 2)} s, conducción {_sig(dsp['DRIVE'], 2)} s, tiro {_sig(dsp['SHOT'], 2)} s).",
          f"- El global sí aguanta la validación cruzada en FOOTPASS: `SNB_tv3` {_r(100 * x['cv']['ninguno']['f1_cruzado'])} → "
          f"{_r(100 * x['cv']['global']['f1_cruzado'])}, `SNB_tv3s` {_r(100 * h['SNB_tv3s']['cv']['ninguno']['f1_cruzado'])} → "
          f"{_r(100 * h['SNB_tv3s']['cv']['global']['f1_cruzado'])}; los pliegues eligen −0,16 a −0,24 s.",
          f"- **Hallazgo: el retraso es del ancla de FOOTPASS, no del modelo.** El mismo −0,16 s resta en Middlesbrough "
          f"({_sig(100 * (o['efl_val']['m016'] - o['efl_val']['f1']))}), Vandalia ({_sig(100 * (o['vandalia']['m016'] - o['vandalia']['f1']))}) y La Roca "
          f"({_sig(100 * (o['la_roca']['m016'] - o['la_roca']['f1']))}). Allí los pases acertados van mucho menos tarde "
          f"({1000 * o['efl_val']['dt_aciertos']['PASS']:+.0f} ms en Middlesbrough, {1000 * o['vandalia']['dt_aciertos']['PASS']:+.0f} y "
          f"{1000 * o['la_roca']['dt_aciertos']['PASS']:+.0f} ms en amateur, frente a {1000 * x['timing_aciertos']['PASS']:+.0f} en FOOTPASS). `build_labels.py` suma +0,17 s al "
          "pase de FOOTPASS al entrenar para llevarlo al ancla de SN-BAS (`FOOTPASS_MAP`), y `SNB_tv3_anc`, con las anclas medidas, "
          "no cambió nada (§7.32). **No hay que adelantar los picos en producción.** Al comparar con PAVE en FOOTPASS hay que "
          "decir que una parte de nuestros perdidos y sobrantes es esta convención (+1,5 de F1).",
          f"- Doble disparo: {x['dobles_total']} en `SNB_tv3`, por debajo de los {x['sobrantes']['a destiempo']} «a destiempo». En T-DEED sí domina: "
          f"{h['SoccerNetBall_challenge2']['dobles_total']} dobles frente a {h['SoccerNetBall_challenge2']['sobrantes']['a destiempo']} «a destiempo», "
          f"{h['SoccerNetBall_challenge2']['dobles_por_clase'].get('DRIVE', 0)} de ellos en conducción: un segundo DRIVE a mitad de la carrera, el mismo "
          "error que vio la auditoría amateur (§3.5). El afinado con FOOTPASS lo quitó casi todo.", ""]
    return L


def sec_h7(d, v) -> list[str]:
    h = d["H7"]
    L = ["## H7. Conducciones sin anotar en amateur", "",
         "**Hipótesis.** Buena parte de los sobrantes de conducción de Vandalia y La Roca son conducciones reales sin anotar. "
         "Criterio: ≥ 60 % de los sobrantes «sin evento» de DRIVE dentro de secuencia y ≥ 70 % de una muestra revisada que sean "
         "conducciones reales; refuta si la mayoría cae en juego parado o menos del 40 % son reales.", "",
         "**Prueba.** Dos partes. (1) Aquí: al umbral global de cada modelo, los sobrantes de DRIVE «sin evento» (incluye los "
         "fantasma) con la verdad completa del usuario (`eval_gt_prf.load_gt`, que conserva faltas, córneres y saques iniciales): "
         "«dentro de secuencia» si hay acciones de juego a ≤ 3 s a los dos lados sin reanudación entre medias, «juego parado» si "
         "no hay nada anotado a ±8 s. (2) La revisión a ojo ya la hizo la auditoría (`output/auditoria_gt/informe.md`, §3.2-3.3): "
         "dos revisores, 25 grupos de conducción por partido, tomados al azar entre los que ven ≥ 3 de 5 modelos sin anotación a ±1 s.", ""]
    rows = []
    for ds in ("vandalia", "la_roca"):
        for m, x in h[ds]["modelos"].items():
            n = x["sin evento"]
            rows.append([ds.replace("_", " ").title(), short(m), _r(x["thr"], 2), str(x["DRIVE total"]), str(n),
                         pc(x.get("dentro de secuencia", 0), n), pc(x.get("juego parado", 0), n), pc(x.get("otro", 0), n)])
    L += tabla(rows, ["Partido", "Modelo", "Umbral", "Sobrantes DRIVE", "«Sin evento»", "% dentro de secuencia", "% juego parado", "% resto"]) + [""]
    lo_v, hi_v = wilson(17, 25)
    lo_r, hi_r = wilson(14, 25)
    L += ["Auditoría (muestra de 25 grupos de conducción por partido, §3.2-3.3 del informe):",
          f"- Vandalia: 11 faltan, 6 están anotadas pero ancladas 1,3-2,8 s tarde, 2 no son nada y 6 dudosas: 17 de 25 conducciones "
          f"reales (68 %, Wilson {_r(100 * lo_v, 0)}-{_r(100 * hi_v, 0)} %); sin los dudosos, 17 de 19. Extrapolado: unas 42 (25-60) sin anotar y 23 (11-41) mal ancladas.",
          f"- La Roca: 10 faltan (9 conducciones y 1 pase), 5 mal ancladas, 2 nada y 8 dudosas: 14 de 25 conducciones reales (56 %, "
          f"Wilson {_r(100 * lo_r, 0)}-{_r(100 * hi_r, 0)} %); sin los dudosos, 14 de 17. Extrapolado: unas 25 (14-38) sin anotar y 14 (6-27) mal ancladas.",
          "- Definición: SN-BAS tiene 0,86 conducciones por pase y la verdad del usuario 0,47 (Vandalia) y 0,66 (La Roca). BAS llama "
          "DRIVE a casi cualquier recepción controlada; el usuario anota «controla y avanza».", "",
          f"**Veredicto: {v['veredicto']}** con su criterio, aunque apunta a que sí.",
          f"- Vandalia queda en el límite: {_r(100 * min(x[0] for x in v['sec']['vandalia'].values()), 0)}-"
          f"{_r(100 * max(x[0] for x in v['sec']['vandalia'].values()), 0)} % dentro de secuencia ({sum(x[0] >= 0.6 for x in v['sec']['vandalia'].values())} "
          f"de {len(v['sec']['vandalia'])} modelos llegan al 60 %) y 68 % de conducciones reales en la muestra (criterio 70 %). La Roca no llega: "
          f"{_r(100 * min(x[0] for x in v['sec']['la_roca'].values()), 0)}-{_r(100 * max(x[0] for x in v['sec']['la_roca'].values()), 0)} % y 56 %. "
          f"No se refuta en ninguno: el juego parado es ≤ {_r(100 * max(x[1] for sx in v['sec'].values() for x in sx.values()), 0)} % y en la "
          "muestra hay más del 40 % de reales.",
          "- En La Roca, el «resto» (ni secuencia ni parado) incluye los tramos con juego que se quedaron sin anotar (37:02-37:34, "
          "41:22-42:01, 45:05-46:00 y 28:51-29:15; auditoría §0). Ahí no hay anotaciones a los dos lados que definan secuencia.",
          "- Para medir, la consecuencia es la misma que ya fijó la auditoría con el protocolo (v): DRIVE solo en recall. Su "
          "precisión amateur está infravalorada en unos 10-20 puntos (auditoría §5).", ""]
    return L


def sec_h8(d, v) -> list[str]:
    h = d["H8"]
    L = ["## H8. «Hay acción»: ¿sirve el fondo como eventness?", "",
         "**Hipótesis.** Si la columna de fondo ya funciona como «hay acción», 1 − p_fondo o Σ p_c separarán acción de fondo mejor "
         "que el máximo por clase. Si no, falta una cabeza explícita de eventness (PC-SSAS). Criterio del primer caso: (b) o (c) ≥ "
         "(a) + 2 de F1 en los dos partidos amateur. Criterio del segundo: las tres empatan (±1) y la precisión de los picos de "
         "confianza media sigue por debajo del 50 %.", "",
         "**Prueba.** Picos (NMS de siempre) de cuatro curvas sin clase: (a) máximo por clase del vocabulario evaluado (la curva "
         "«cualquier acción» de radiografía, y coincide con su F1 en los cuatro conjuntos originales); (b) 1 − p_fondo; (b′) suma "
         "de todas las clases de balón; (c) suma de las clases del vocabulario. Emparejamiento 1 a 1 a ±0,5 s con todos los "
         "eventos, F1 al mejor umbral (paso 0,01) y AP. En las verdades limpias, con el protocolo (v): dudosos ignorados, picos "
         "sobrantes cuya clase ganadora es DRIVE sin contar y el centro como pase alto.",
         "",
         "**Ojo con T-DEED** (producción, `SNB_tv3` y `SNB_pano1`): la caché guarda las probabilidades ya movidas por la cabeza de "
         "desplazamiento con un máximo (`core/ball_spotting.py`, `scatter_reduce` «amax»). El fondo de una fila es el máximo de "
         "los fondos que caen en ella, así que 1 − p_fondo sale por debajo de lo que daría la red. Además hay filas vacías (suma "
         "0): en game_18, 2.525 de 74.825 en `SNB_tv3`. Aquí cuentan como «no hay acción». En AdaSpot las filas suman 1 y (b) = (b′).", ""]
    rows = []
    for ds in ("vandalia", "la_roca", "vandalia_limpia", "la_roca_limpia", "pcbas", "efl_val"):
        for m, x in h[ds].items():
            if not isinstance(x, dict) or "a" not in x:
                continue
            b = x["a"]["bins"]
            prec = lambda k: pc(b[k][0], b[k][0] + b[k][1]) + f" ({b[k][0] + b[k][1]})"
            rows.append([ds, short(m), " · ".join(_r(100 * x[k]["f1"]) for k in ("a", "b", "b2", "c")),
                         " · ".join(_r(100 * x[k]["ap"]) for k in ("a", "b", "b2", "c")), prec("0.5-0.7"), prec("0.7-0.9")])
    L += tabla(rows, ["Conjunto", "Modelo", "F1 (a) · (b) · (b′) · (c)", "AP (a) · (b) · (b′) · (c)",
                      "Precisión de (a) a 0,5-0,7 (picos)", "A 0,7-0,9"]) + [""]
    def rango(dss, k, modelos=None):
        xs = [100 * (h[ds][m][k]["f1"] - h[ds][m]["a"]["f1"]) for ds in dss for m in h[ds]
              if isinstance(h[ds][m], dict) and "a" in h[ds][m] and (modelos is None or m in modelos)]
        return f"{_sig(min(xs))} a {_sig(max(xs))}"
    T3 = ("SoccerNetBall_challenge2", "SNB_tv3", "SNB_pano1")
    ADA = ("AdaSpot_big", "AdaSpot_big_adabn", "AdaSpot_small", "AdaSpot_small_adabn")
    TODOS = ("vandalia", "la_roca", "vandalia_limpia", "la_roca_limpia", "pcbas", "efl_val")
    b3 = lambda ds: h[ds]["SNB_tv3"]["a"]["bins"]
    pr = lambda ds, k: pc(b3(ds)[k][0], sum(b3(ds)[k]))
    L += [f"**Veredicto: {v['veredicto']}** (el fondo no hace de eventness).",
          f"- En amateur, (b) o (c) frente a (a): de {_sig(min(min(g) for _, g in v['fondo']))} a {_sig(max(max(g) for _, g in v['fondo']))} puntos de F1. "
          "Ningún modelo gana 2 puntos en los dos partidos. El único que gana 3 es AdaSpot-b en La Roca (de 28,9 a 32,0 con la "
          "suma): su máximo por clase está hundido por la ceguera y la suma recoge algo más.",
          f"- (c) − (a): verdad original {rango(('vandalia', 'la_roca'), 'c')}; verdad limpia {rango(('vandalia_limpia', 'la_roca_limpia'), 'c')}; "
          f"TV {rango(('pcbas', 'efl_val'), 'c')}. (b) − (a): en los T-DEED {rango(TODOS, 'b', T3)}, por el formato de la caché; en los "
          f"AdaSpot {rango(TODOS, 'b', ADA)}.",
          "- La otra rama (falta una cabeza de eventness) queda **no concluyente**. Las curvas empatan, pero la precisión de los "
          f"picos de confianza media solo baja del 50 % contra la verdad original (`SNB_tv3`: {pr('vandalia', '0.5-0.7')} y {pr('vandalia', '0.7-0.9')} % en "
          f"Vandalia a 0,5-0,7 y 0,7-0,9; {pr('la_roca', '0.5-0.7')} y {pr('la_roca', '0.7-0.9')} % en La Roca). Con la verdad limpia y el protocolo (v), "
          f"que no cuenta los sobrantes cuya clase ganadora es DRIVE (cota alta de la precisión), sube a {pr('vandalia_limpia', '0.5-0.7')} y "
          f"{pr('vandalia_limpia', '0.7-0.9')} % y a {pr('la_roca_limpia', '0.5-0.7')} y {pr('la_roca_limpia', '0.7-0.9')} %. Buena parte de la «falta de eventness» "
          f"era verdad incompleta: la detección sin clase de `SNB_tv3` pasa de {_r(100 * h['vandalia']['SNB_tv3']['a']['f1'])} a "
          f"{_r(100 * h['vandalia_limpia']['SNB_tv3']['a']['f1'])} en Vandalia y de {_r(100 * h['la_roca']['SNB_tv3']['a']['f1'])} a "
          f"{_r(100 * h['la_roca_limpia']['SNB_tv3']['a']['f1'])} en La Roca.",
          "- Qué no se puede decir: si una cabeza de eventness entrenada con focal mejoraría la detección. Las curvas de la "
          "softmax no la sustituyen, pero tampoco enseñan un hueco que ella llenaría. Solo se sabe entrenándola (GPU).", ""]
    return L


def sec_h9(d, v) -> list[str]:
    h = d["H9"]
    L = ["## H9. Cabezazo en duelo y sin caja", "",
         "**Hipótesis.** El punto fuerte de T-DEED frente a PAVE es el cabezazo (`SNB_tv3` 62-70 frente a 45): la imagen completa "
         "ve el balón alto y no necesita identificar al rematador, que en duelos y oclusiones se pierde. Criterio: recall con duelo "
         "y sin caja ≥ recall sin duelo − 5; refuta si cae más de 15.", "",
         f"**Prueba.** {h['n']} cabezazos. Duelo = otro jugador a ≤ 0,03 en x y en y (≈ 3 × 2 m) en el fotograma del evento "
         f"({h['duelo_cualquiera']} con cualquier jugador, {h['duelo_rival']} con un rival). Acierto al umbral global y «gana su clase» = "
         "clase ganadora cruda en ±0,5 s. `SNB_pano1` no da ningún HEADER (acierto 0 en todos los grupos) y no se muestra.", ""]
    grupos = ["todos", "con caja", "sin caja", "duelo", "sin duelo", "con caja|duelo", "con caja|sin duelo", "sin caja|duelo",
              "sin caja|sin duelo", "rival:duelo", "sin caja|rival:duelo"]
    rows = []
    for g in grupos:
        n = h["modelos"]["SNB_tv3"]["tabla"][g]["n"]
        row = [g.replace("|", ", ").replace("rival:", "rival, "), str(n)]
        for m in ("SNB_tv3", "SoccerNetBall_challenge2", "AdaSpot_big", "AdaSpot_small"):
            x = h["modelos"][m]["tabla"][g]
            row.append(f"{pc(x['acierto'], n)} · {pc(x['gana_su_clase'], n)}")
        rows.append(row)
    L += tabla(rows, ["Grupo", "n", "`SNB_tv3` acierto · gana %", "T-DEED", "AdaSpot-b", "AdaSpot-s"]) + [""]
    t3 = h["modelos"]["SNB_tv3"]["tabla"]
    cj = {m: (d["H1"]["cajas"][f"{m}|caja"]) for m in ("SNB_tv3", "SoccerNetBall_challenge2")}
    caida = {m: _pct(c["G1"], "acierto") - 100 * (c["G2"].get("acierto", 0) + c["G3"].get("acierto", 0)) /
             (sum(c["G2"].values()) + sum(c["G3"].values())) for m, c in cj.items()}
    L += [f"**Veredicto: {v['veredicto']}** para los T-DEED.",
          f"- `SNB_tv3` acierta el {pc(t3['sin caja|duelo']['acierto'], t3['sin caja|duelo']['n'])} % de los cabezazos sin caja y en duelo, frente al "
          f"{pc(t3['sin duelo']['acierto'], t3['sin duelo']['n'])} % sin duelo ({_sig(v['dif']['SNB_tv3'], 0)}); T-DEED {_sig(v['dif']['SoccerNetBall_challenge2'], 0)}. "
          f"Con caja o sin ella, su acierto es casi el mismo ({pc(t3['con caja']['acierto'], t3['con caja']['n'])} y {pc(t3['sin caja']['acierto'], t3['sin caja']['n'])} %), "
          f"cuando con todas las clases juntas perder la caja (G2 + G3) cuesta {_r(caida['SNB_tv3'], 0)} puntos a `SNB_tv3` y "
          f"{_r(caida['SoccerNetBall_challenge2'], 0)} a T-DEED (H1).",
          f"- AdaSpot-b queda en medio ({_sig(v['dif']['AdaSpot_big'], 0)}) y AdaSpot-s cae en los sin caja sin duelo: su rama de detalle sí depende "
          "de ver al jugador.",
          "- n = 30 y 69: un evento son 3 y 1,5 puntos. La dirección es clara; la cifra, no.",
          "- Lo que el cabezazo pierde en `SNB_tv3` no es visibilidad sino tipo y confianza (§7.38): la imagen completa es el punto "
          "fuerte que hay que conservar en cualquier arquitectura nueva.", ""]
    return L


def sec_h10(d, v) -> list[str]:
    h = d["H10"]
    L = ["## H10. Bloqueo y entrada: definición u oclusión", "",
         "**Hipótesis.** Bloqueo y entrada se hunden en FOOTPASS (`SNB_tv3`: 25 y 0) por la definición (FOOTPASS no las define "
         "como SN-BAS y en el afinado van a ANY) más la oclusión, no por capacidad. Criterio: con caja, DRIVE, PASS o SHOT ganan "
         "en ≥ 50 % (definición), y sin caja domina «nada ≥ 0,05» (oclusión). Refuta si con caja gana la clase correcta en ≥ 40 % "
         "sin pasar el umbral (sería confianza).", "",
         "**Prueba.** Clase ganadora cruda en ±0,5 s (la matriz de confusión de radiografía; coincide) por grupo de visibilidad. "
         "Contraste: Middlesbrough, que anota con la definición de SN-BAS (`efl_val/_intermedio`).", ""]
    rows = []
    for m in ("SNB_tv3", "SoccerNetBall_challenge2", "AdaSpot_big", "AdaSpot_small", "SNB_pano1"):
        for C in ("BALL PLAYER BLOCK", "PLAYER SUCCESSFUL TACKLE"):
            for g in ("con caja (G1)", "sin caja (G2+G3)"):
                x = v["res"][(m, C, g)]
                rows.append([short(m), es(C), f"{g} ({x['n']})", _r(100 * x["dps"], 0), _r(100 * x["su"], 0), _r(100 * x["nada"], 0), _r(100 * x["acierto"], 0)])
    L += tabla(rows, ["Modelo", "Clase", "Grupo (n)", "% gana DRIVE, PASS o SHOT", "% gana su clase", "% nada ≥ 0,05", "% acierto"]) + [""]
    rows = []
    for m, x in h["efl"].items():
        cells = []
        for C in ("BALL PLAYER BLOCK", "PLAYER SUCCESSFUL TACKLE"):
            y = x[C]
            cells.append(f"{pc(y['confusion'].get(C, 0), y['n'])} % · {_r(100 * y['f1'])} · {_r(100 * y['f1_own'])}")
        g1 = [v["res"][(m, C, "con caja (G1)")]["su"] for C in ("BALL PLAYER BLOCK", "PLAYER SUCCESSFUL TACKLE")]
        rows.append([short(m)] + cells + [f"{_r(100 * g1[0], 0)} · {_r(100 * g1[1], 0)}"])
    L += ["Contraste con Middlesbrough (definición SN-BAS): % de eventos en que gana su clase · F1 al umbral global · F1 al umbral "
          "propio; y, a la derecha, % en que gana su clase en FOOTPASS con caja:", ""]
    L += tabla(rows, ["Modelo", "Bloqueo, Middlesbrough (28)", "Entrada, Middlesbrough (12)", "FOOTPASS con caja: bloqueo · entrada"]) + [""]
    r = v["res"]
    L += ["**Veredicto: confirmada la definición; refutada la oclusión.**",
          f"- Definición: con el ejecutor en plano, DRIVE, PASS o SHOT ganan el {_r(100 * r[('SNB_tv3', 'BALL PLAYER BLOCK', 'con caja (G1)')]['dps'], 0)} % de "
          f"los bloqueos y el {_r(100 * r[('SNB_tv3', 'PLAYER SUCCESSFUL TACKLE', 'con caja (G1)')]['dps'], 0)} % de las entradas en `SNB_tv3`, y el "
          f"{_r(100 * r[('SoccerNetBall_challenge2', 'BALL PLAYER BLOCK', 'con caja (G1)')]['dps'], 0)} % y "
          f"{_r(100 * r[('SoccerNetBall_challenge2', 'PLAYER SUCCESSFUL TACKLE', 'con caja (G1)')]['dps'], 0)} % en T-DEED. T-DEED reconoce su clase en el 61 % de los "
          f"bloqueos de Middlesbrough y solo en el {_r(100 * r[('SoccerNetBall_challenge2', 'BALL PLAYER BLOCK', 'con caja (G1)')]['su'], 0)} % de los de FOOTPASS con caja: "
          "el mismo modelo, otra etiqueta.",
          f"- Oclusión: sin caja no se callan. «Nada ≥ 0,05» es el {_r(100 * r[('SNB_tv3', 'BALL PLAYER BLOCK', 'sin caja (G2+G3)')]['nada'], 0)} % en `SNB_tv3` y T-DEED; "
          "siguen viendo una acción, de otra clase. Solo los AdaSpot enmudecen algo más.",
          "- No es confianza: la clase correcta gana como mucho en el 25 % con caja (entradas de `SNB_tv3`, 4 de 16).",
          "- Efecto secundario del afinado: `SNB_tv3` reconoce su clase en el 32 % de los bloqueos de Middlesbrough (9 de 28) "
          "frente al 61 % de producción (17 de 28). Entrenar con la definición de FOOTPASS (bloqueo y entrada como ANY) diluye la "
          "de SN-BAS.",
          "- n: 61 bloqueos y 16 entradas con caja; 28 y 12 en Middlesbrough. Cada entrada son 6-8 puntos.", ""]
    return L


def sec_final(d, V) -> list[str]:
    h6 = d["H6"]["modelos"]["SNB_tv3"]["cv"]
    st = d["H4"]["modelos"]["SNB_tv3"]["solo tiro → centro (evento PASS, CROSS o SHOT)"]
    f1i = d["H1"]["f1_ignorando"]["SNB_tv3"]
    L = ["## Qué cambia para mejorar el afinado", "",
         "Ordenado por lo que aportan los datos, no por coste:",
         f"1. **FOOTPASS: no contar ni entrenar los eventos G2** (H1, H2). Medir con «sin G2» además de la cifra completa "
         f"(`SNB_tv3`: {_r(100 * f1i['todo']['micro'][2])} → {_r(100 * f1i['sin G2']['micro'][2])}), y marcar como «ignorar» en `build_labels.py` los eventos "
         "de fotogramas sin cajas (radio 1 s, como los «not shown» de SN-v2). Podría quitar parte de los fantasma que los afinados "
         "con FOOTPASS concentran en repeticiones (H2). La ventaja de PAVE en banda es justo esto.",
         f"2. **No adelantar los picos en producción** (H6). En FOOTPASS, −0,16 s da {_r(100 * h6['ninguno']['f1_cruzado'])} → "
         f"{_r(100 * h6['global']['f1_cruzado'])} con validación cruzada, pero resta en Middlesbrough y en amateur: es la convención de ancla de "
         "FOOTPASS. Al comparar con PAVE, dar las dos cifras. El desplazamiento por clase no aporta nada sobre el global.",
         "3. **Bloqueo y entrada**: es definición, no capacidad (H10). Sacarlas de la cifra de FOOTPASS o fundirlas, en vez de "
         "entrenar más. Y vigilar que el afinado no borre la definición de SN-BAS (bloqueo de Middlesbrough: 61 % → 32 %).",
         f"4. **Posición del ejecutor en la fase 2, para tiro ↔ centro** (H4): cota de +{_r(100 * st['CROSS']['prf'][2] - 100 * d['H4']['modelos']['SNB_tv3']['antes']['CROSS']['prf'][2])} en "
         "centro y +3,7 en tiro. No para banda (H3) ni para pase ↔ centro (H4). Necesita saber quién toca el balón.",
         "5. **Quién toca antes y después, para pase ↔ conducción** (H5): tasa doble en dos grupos, pero pocos eventos y hace "
         "falta identidad fiable. Baja prioridad.",
         "6. **Cabeza de eventness** (H8): las curvas de la softmax no la sustituyen, pero no hay evidencia de que falte. Solo "
         "con GPU y como experimento barato (2 semillas).",
         "7. **Conservar la imagen completa**: el cabezazo no depende de ver al ejecutor (H9).", "",
         "## Verificaciones", "",
         "- Visibilidad: 0 diferencias de grupo con `eventos.csv`; cifras de partida de pave.json reproducidas (banda: mediana "
         "0,010, p90 0,063, 32 fuera, 27 dentro a más de 0,02; centros en zona 94 de 111; pases en zona 463).",
         "- Umbral global de cada modelo recalculado con `radiografia.best_thr`, igual al de `_intermedio/<modelo>.json`.",
         "- Taxonomía de sobrantes por clase y tipo idéntica a la del intermedio (9 modelos de TV en H2, 9 amateur en H7, H6).",
         "- F1 micro «todo» de H1, F1 de banda de H3, F1 «antes» de H4, matriz de confusión de H5 y H10, F1 base y desplazamiento "
         "de −0,16 s de H6, y F1 de la curva (a) de H8 (cuatro conjuntos originales): iguales a los de radiografía.", "",
         "## Salvedades", "",
         "- El umbral global es un oráculo por conjunto, como en §7.30. H6 es la única con elección cruzada por partidos.",
         "- Todo lo que usa el h5 (H3, H4, H5, H9) es cota de un tracking perfecto con identidad: nuestro pipeline no lo da hoy.",
         "- FOOTPASS val entra en la pérdida de validación que eligió `SNB_tv3` (pave.json, limitación 16).",
         "- n < 30: H2 (rarezas sin cajas), H9 (grupos de 23-30), H10 (16 entradas con caja, 12 en Middlesbrough).", ""]
    return L


# ----------------------------------------------------------------------------- principal
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solo", nargs="*", default=None, help="hipótesis a recalcular (H1 ... H10); el resto se reutiliza")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "pave.json"
    datos = json.loads(path.read_text()) if (a.solo is not None and path.exists()) else {}
    hacer = set(a.solo) if a.solo is not None else {f"H{k}" for k in range(1, 11)}
    t0 = time.time()
    tv = Conjunto("pcbas") if hacer else None
    h5 = H5() if hacer & {"H1", "H2", "H3", "H4", "H5", "H9", "H10"} else None
    paso = {
        "H1": lambda: h1(tv, h5),
        "H2": lambda: h2(tv, h5, TV9),
        "H3": lambda: h3(tv, h5, ["SNB_tv3", "SoccerNetBall_challenge2", "FUS_tv3_adaB", "AdaSpot_big", "AdaSpot_big_tv1"]),
        "H4": lambda: h4(tv, h5, ["SNB_tv3", "SoccerNetBall_challenge2", "FUS_tv3_adaB", "AdaSpot_big"]),
        "H5": lambda: h5_pase(tv, h5, ["SNB_tv3", "SoccerNetBall_challenge2", "AdaSpot_big"]),
        "H6": lambda: h6(tv, ["SNB_tv3", "SNB_tv3s", "SoccerNetBall_challenge2"]),
        "H7": lambda: h7(AMA9),
        "H8": lambda: h8({"vandalia": AMA, "la_roca": AMA, "vandalia_limpia": AMA, "la_roca_limpia": AMA,
                          "pcbas": TV5, "efl_val": TV5}),
        "H9": lambda: h9(tv, h5, ["SNB_tv3", "SoccerNetBall_challenge2", "AdaSpot_big", "SNB_pano1", "AdaSpot_small"]),
        "H10": lambda: h10(tv, h5, ["SNB_tv3", "SoccerNetBall_challenge2", "AdaSpot_big", "SNB_pano1", "AdaSpot_small"]),
    }
    for k in sorted(hacer, key=lambda s: int(s[1:])):
        t1 = time.time()
        datos[k] = paso[k]()
        log.info("%s hecho en %.0f s", k, time.time() - t1)
        path.write_text(json.dumps(datos, ensure_ascii=False, indent=1, default=float))
    (OUT / "pave.md").write_text(informe(datos))
    log.info("total %.0f s → %s y pave.md", time.time() - t0, path)


if __name__ == "__main__":
    main()
