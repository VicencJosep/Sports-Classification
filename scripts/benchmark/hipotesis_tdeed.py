"""Comprobación con datos de las hipótesis TD-H1 a TD-H10 sobre T-DEED (`output/radiografia_clases/articulos/tdeed.json`).

Cada hipótesis se prueba como dice su campo «test»; las adaptaciones van escritas en el informe, junto a su prueba. Todo sale
de las cachés ya puntuadas (`<vídeo>.tdeed.<modelo>.npz`) y de las verdades, sin GPU. Importa sin modificarlos el protocolo
de `radiografia.py` (candidatos ≥ 0,01, NMS suave de 12 filas, emparejamiento 1 a 1 a ±0,5 s, umbral global óptimo, que es
un oráculo) y los conjuntos de `radiografia_clases.py`. Las categorías por evento al punto de trabajo («bajo el umbral»,
cajas) se leen de `output/radiografia_clases/<conjunto>/_intermedio/<modelo>.json` solo si su clave coincide con la de las
cachés actuales; el umbral, el F1 y los aciertos se recalculan aquí y se comparan con ese fichero (sección «Verificación»).

Definiciones comunes:
  - fila vaciada: la suma de la fila de la caché (fondo + clases, en float32) es < 0,45. Solo en T-DEED: sus filas no suman 1
    porque la recolocación por desplazamiento deja filas sin masa (las de AdaSpot suman 1, así que V = 0 por construcción);
  - V: fracción de filas vaciadas en el tramo evaluado; a_e: filas vaciadas a ±4 filas de la fila del evento,
    round(t·fps/paso);
  - evidencia: máximo de su clase en ±0,5 s (`Pred.window_max`); ganadora: la clase del vocabulario con el máximo en ±0,5 s
    (la «confusión» de `radiografia.analyse`);
  - acierto: emparejado 1 a 1 con un pico de su clase sobre el umbral global óptimo del modelo en ese conjunto.

Uso (contenedor, sin GPU):
    python -m scripts.benchmark.hipotesis_tdeed [--solo TD-H1 TD-H5]
Salida: output/radiografia_clases/hipotesis/tdeed.{md,json}. Con --solo se reescriben solo esas hipótesis en el JSON y el
informe se rehace con lo que haya.
"""
from __future__ import annotations

import argparse
import bisect
import json
import logging
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import stats

from scripts.benchmark import radiografia as R
from scripts.benchmark import radiografia_clases as RC
from scripts.benchmark import visibilidad_footpass as V
from scripts.benchmark.eval_bas import LABELS_ROOT, TDEED_DIR, candidates, merge_high_pass
from scripts.benchmark.eval_gt_prf import load_cache, peaks, soft_nms
from scripts.benchmark.eval_prf import prf

log = logging.getLogger("hipotesis_tdeed")
OUT = R.ROOT / "output/radiografia_clases/hipotesis"
ARTICULO = R.ROOT / "output/radiografia_clases/articulos/tdeed.json"
ETIQUETAS = R.ROOT / "output/spotter_tv/etiquetas_resumen.md"
AUDITORIA = R.ROOT / "output/auditoria_gt"
MODELOS_DIR = R.ROOT / "models/tdeed"

C2, TV3, PANO, TV3B = "SoccerNetBall_challenge2", "SNB_tv3", "SNB_pano1", "SNB_tv3_bas"
ADAB, ADAS = "AdaSpot_big", "AdaSpot_small"
T3 = [C2, TV3, PANO]
CORTO = {C2: "challenge2", ADAB: "AdaSpot-b", ADAS: "AdaSpot-s", "SoccerNetBall_test": "T-DEED 200MF"}
PRINC = ["efl_val", "pcbas", "vandalia", "la_roca"]
NOMBRE = {"efl_val": "Middlesbrough", "efl_test": "Stoke + Reading", "pcbas": "FOOTPASS val", "st2": "SoccerTrack valid",
          "vandalia": "Vandalia", "la_roca": "La Roca", "mallorca": "Mallorca", "espanyol": "Espanyol",
          "vandalia_limpia": "Vandalia (limpia)", "la_roca_limpia": "La Roca (limpia)"}
DOMINIO = {"efl_val": "TV", "efl_test": "TV", "pcbas": "TV", "st2": "panorámica", "vandalia": "amateur",
           "la_roca": "amateur", "mallorca": "amateur", "espanyol": "amateur"}
AMATEUR4 = ["vandalia", "la_roca", "mallorca", "espanyol"]
VACIA = 0.45      # fila vaciada (TD-H1): suma < 0,45 en float32
RADIO = 4         # radi_displacement de challenge2 (filas)
TOL = R.TOL
BAS12 = ["PASS", "DRIVE", "HEADER", "HIGH PASS", "OUT", "CROSS", "THROW IN", "SHOT", "BALL PLAYER BLOCK",
         "PLAYER SUCCESSFUL TACKLE", "FREE KICK", "GOAL"]
BLOQ, ENTR = "BALL PLAYER BLOCK", "PLAYER SUCCESSFUL TACKLE"
HALLAZGOS: list[dict] = []
VERIF: list[dict] = []


# ----------------------------------------------------------------------------- formato
def corto(m: str) -> str:
    return CORTO.get(m, m)


def es(c: str) -> str:
    return RC.es(c)


def _fin(x) -> bool:
    return x is not None and isinstance(x, (int, float, np.integer, np.floating)) and math.isfinite(float(x))


def num(x, nd=1, signo=False) -> str:
    if not _fin(x):
        return "—"
    s = f"{float(x):+.{nd}f}" if signo else f"{float(x):.{nd}f}"
    return s.replace("-", "−").replace(".", ",")


def pc(x, nd=0, signo=False) -> str:
    return num(100 * float(x), nd, signo) if _fin(x) else "—"


def pval(p) -> str:
    if not _fin(p):
        return "—"
    return "< 0,001" if p < 0.001 else num(p, 3)


def tabla(header: list[str], rows: list[list]) -> str:
    esc = lambda x: str(x).replace("|", "\\|")  # noqa: E731  (una | dentro de una celda rompería la tabla)
    out = ["| " + " | ".join(esc(h) for h in header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(esc(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def media(x) -> float | None:
    x = [float(v) for v in x]
    return float(np.mean(x)) if x else None


def mediana(x) -> float | None:
    x = [float(v) for v in x]
    return float(np.median(x)) if x else None


def limpio(o):
    """Para json: numpy → nativo, NaN/inf → None, claves no str → str."""
    if isinstance(o, dict):
        return {(k if isinstance(k, str) else "|".join(map(str, k)) if isinstance(k, tuple) else str(k)): limpio(v)
                for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [limpio(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return limpio(o.tolist())
    return o


def hallazgo(hid: str, texto: str, cifras: str, fuente: str) -> None:
    HALLAZGOS.append({"id": hid, "texto": texto, "cifras": cifras, "fuente": fuente})


# ----------------------------------------------------------------------------- conjuntos y predicciones
_CONJ: dict = {}
_PRED: dict = {}


def conj(ds: str) -> SimpleNamespace:
    if ds not in _CONJ:
        games, vocab, merge_hp, spec = RC.load_set(ds, False)
        cj = SimpleNamespace(ds=ds, games=games, vocab=vocab, merge_hp=merge_hp, spec=spec,
                             hours=sum(g.span[1] - g.span[0] for g in games) / 3600.0,
                             events=RC.gt_events(games, vocab), vis=None, con_caja=None)
        if ds == "pcbas":
            cj.vis, cj.con_caja = RC.visibilidad(ds, games, cj.events)
        _CONJ[ds] = cj
    return _CONJ[ds]


def picos(probs, classes, stride, fps, span, ventanas: dict | None = None):
    """`eval_gt_prf.peaks` con una ventana de NMS suave propia para algunas clases (TD-H10); sin `ventanas`, la original."""
    if not ventanas:
        return peaks(probs, classes, stride, fps, span)
    w = max(1, round(12 * 2 / stride))
    lo = max(0, int((span[0] - 5.0) * fps / stride))
    hi = min(len(probs), int((span[1] + 5.0) * fps / stride) + 1)
    grupos = defaultdict(list)
    for e in candidates(probs[lo:hi], tuple(classes), 0.01):
        grupos[ventanas.get(e["label"], w)].append(e)
    ev = sorted((x for ww, lst in grupos.items() for x in soft_nms(lst, ww, 0.01)), key=lambda e: e["frame"])
    out = defaultdict(list)
    for e in ev:
        t = (lo + e["frame"]) * stride / fps
        if span[0] <= t <= span[1]:
            out[e["label"]].append((t, e["score"]))
    return out


def nueva_pred(g, model: str, merge_hp: bool, pre=None, post=None, ventanas=None):
    """Como `radiografia.Pred`, con transformaciones de las probabilidades antes (`pre`) o después (`post`) de fundir el pase
    alto, y `raw` = la caché sin tocar (para las sumas de fila)."""
    path = g.stem.with_name(f"{g.stem.name}.tdeed.{model}.npz")
    if not path.exists():
        return None
    c = load_cache(path, g.fps)
    probs = c.probs
    if pre is not None:
        probs = pre(probs, c.classes)
    if merge_hp and "HIGH PASS" in c.classes:
        probs = merge_high_pass(probs, tuple(c.classes))
    if post is not None:
        probs = post(probs, c.classes)
    p = R.Pred.__new__(R.Pred)
    p.ok, p.classes, p.stride, p.fps, p.probs, p.raw = True, c.classes, c.stride, c.fps, probs, c.probs
    p.peaks = picos(probs, c.classes, c.stride, c.fps, g.span, ventanas)
    p.path = path
    return p


def pred(ds: str, model: str):
    k = (ds, model)
    if k not in _PRED:
        cj = conj(ds)
        ps = [nueva_pred(g, model, cj.merge_hp) for g in cj.games]
        _PRED[k] = None if any(p is None for p in ps) else ps
    return _PRED[k]


def olvidar(sets_keep=(), models_keep=()) -> None:
    for k in list(_PRED):
        if k[0] not in sets_keep or k[1] not in models_keep:
            del _PRED[k]


def vocab_de(cj, ps):
    vm = [c for c in cj.vocab if c in ps[0].classes]
    return vm, [c for c in vm if c not in R.EXCLUDED]


def evaluar(cj, ps, thr=None) -> dict:
    """Punto de trabajo como `radiografia.analyse`: umbral global óptimo (F1 micro de las clases comunes) y recuentos."""
    vm, common = vocab_de(cj, ps)
    if thr is None:
        thr = R.best_thr(cj.games, ps, common)
    cnt = R.counts_at(cj.games, ps, vm, thr)
    gt = {c: int(sum(len(g.gt.get(c, [])) for g in cj.games)) for c in vm}
    per = {c: prf(*cnt[c]) for c in vm}
    macro = float(np.mean([per[c][2] for c in common if gt[c]]))
    return {"thr": float(thr), "micro": R.micro_f1(cnt, common), "macro": macro, "cnt": cnt, "per": per, "gt": gt,
            "fp_h": sum(cnt[c][1] for c in common) / cj.hours, "vocab": vm, "common": common}


def por_partido(cj, ps, ev) -> dict:
    """F1 al umbral global del conjunto y umbral óptimo de cada partido (`res["games"]` de `analyse`)."""
    out = {}
    for g, p in zip(cj.games, ps):
        cg = R.counts_at([g], [p], ev["common"], ev["thr"])
        out[g.name] = {"f1": R.micro_f1(cg, ev["common"])[2], "thr_own": R.best_thr([g], [p], ev["common"]),
                       "n_gt": int(sum(len(g.gt.get(c, [])) for c in ev["common"]))}
    return out


def umbral_por_clase(cj, ps, c) -> float:
    return float(max(R.GRID, key=lambda t: R.micro_f1(R.counts_at(cj.games, ps, [c], t), [c])[2]))


def emparejar(cj, ps, clases, thr):
    """({(gi, c, j): índice del pico o −1}, [(gi, c, t, s, j o −1)] de los picos ≥ umbral; thr número o {clase: umbral})."""
    hit, lista = {}, []
    for gi, (g, p) in enumerate(zip(cj.games, ps)):
        for c in clases:
            th = thr[c] if isinstance(thr, dict) else thr
            pk = [x for x in p.peaks.get(c, []) if x[1] >= th]
            gm, pm = R.match(g.gt.get(c, np.zeros(0)), pk)
            for j in range(len(gm)):
                hit[(gi, c, j)] = int(gm[j])
            for i, (t, s) in enumerate(pk):
                lista.append((gi, c, float(t), float(s), int(pm[i])))
    return hit, lista


NADA = "(nada ≥ 0,05)"


def ganadora(p, t, vm):
    """Clase ganadora de `analyse` (máximo en ±0,5 s entre las clases del vocabulario) y los valores."""
    wm = p.window_max(t)
    vals = {c: float(wm[p.classes.index(c)]) for c in vm}
    w = max(vals, key=vals.get)
    return (w if vals[w] >= 0.05 else NADA), vals


def filas_tramo(p, g):
    t = np.arange(len(p.raw)) * p.stride / p.fps
    return (t >= g.span[0]) & (t <= g.span[1]), t


def intermedio(ds: str, model: str):
    """`_intermedio/<modelo>.json` de radiografia_clases si corresponde a las cachés y verdad actuales; si no, None."""
    cj = conj(ds)
    f = RC.OUT / ds / "_intermedio" / f"{model}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    if d.get("key") != RC.cache_key(model, cj.games, cj.vocab, cj.merge_hp, cj.spec):
        log.warning("%s · %s: lo intermedio no corresponde a las cachés actuales; no se usa", ds, model)
        return None
    d["ev"] = {(int(gi), c, int(j)): e for gi, c, j, e in d["events"]}
    return d


_VERIFICADOS: set = set()


def verificar(ds: str, model: str) -> None:
    """Punto de trabajo, F1 por partido, aciertos evento a evento y picos frente a radiografia_clases / `radiografia.Pred`."""
    if (ds, model) in _VERIFICADOS:
        return
    _VERIFICADOS.add((ds, model))
    cj = conj(ds)
    ps = pred(ds, model)
    if ps is None:
        return
    ev = evaluar(cj, ps)
    hit, _ = emparejar(cj, ps, ev["vocab"], ev["thr"])
    picos_ok = all(R.Pred(g, model, cj.merge_hp).peaks == p.peaks for g, p in zip(cj.games, ps))
    d = intermedio(ds, model)
    fila = {"ds": ds, "modelo": model, "picos_igual_a_Pred": picos_ok}
    if d is None:
        fila["intermedio"] = "no disponible"
    else:
        res = d["res"]
        pg = por_partido(cj, ps, ev)
        fila.update({
            "umbral": abs(res["thr"] - ev["thr"]) < 1e-9,
            "micro": all(abs(a - b) < 1e-9 for a, b in zip(res["micro"], ev["micro"])),
            "macro": abs(res["macro"] - ev["macro"]) < 1e-9,
            "partidos": all(abs(res["games"][k]["f1"] - v["f1"]) < 1e-9 and abs(res["games"][k]["thr_own"] - v["thr_own"]) < 1e-9
                            for k, v in pg.items()),
            "aciertos_distintos": int(sum((hit[k] >= 0) != (e["cat"] == "acierto") for k, e in d["ev"].items() if k in hit)),
            "eventos": len(d["ev"])})
    VERIF.append(fila)


# ----------------------------------------------------------------------------- estadística
def spearman(x, y):
    if len(x) < 3:
        return None, None
    r = stats.spearmanr(x, y)
    return float(r.correlation), float(r.pvalue)


def spearman_parcial(x, y, z):
    """ρ de Spearman parcial de x e y controlando z (correlación parcial de los rangos) y su p (t con n − 3 g. l.)."""
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    rxy, rxz, ryz = np.corrcoef(rx, ry)[0, 1], np.corrcoef(rx, rz)[0, 1], np.corrcoef(ry, rz)[0, 1]
    r = float((rxy - rxz * ryz) / math.sqrt(max((1 - rxz ** 2) * (1 - ryz ** 2), 1e-12)))
    n = len(x)
    tt = r * math.sqrt(max(n - 3, 1) / max(1 - r * r, 1e-12))
    return r, float(2 * stats.t.sf(abs(tt), max(n - 3, 1)))


def mw(a, b):
    if len(a) < 2 or len(b) < 2:
        return None
    return float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)


def wilson(k, n, z=1.96):
    if not n:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# ----------------------------------------------------------------------------- TD-H1
def h1() -> dict:
    sets = ["efl_val", "efl_test", "pcbas", "st2", "vandalia", "la_roca", "mallorca", "espanyol"]
    tdeed = [C2, TV3, PANO, "SNB_tv3L", TV3B, "SoccerNetBall_test"]
    ctrl = [ADAB, ADAS]
    pares, evs, minutos = [], [], []
    for ds in sets:
        cj = conj(ds)
        for m in tdeed + ctrl:
            ps = pred(ds, m)
            if ps is None:
                continue
            ev = evaluar(cj, ps)
            hit, _ = emparejar(cj, ps, ev["common"], ev["thr"])
            pg = por_partido(cj, ps, ev)
            for gi, (g, p) in enumerate(zip(cj.games, ps)):
                ins, tt = filas_tramo(p, g)
                s = p.raw.sum(1)
                vac = s < VACIA
                pares.append({"ds": ds, "partido": g.name, "modelo": m, "familia": "T-DEED" if m in tdeed else "AdaSpot",
                              "V45": float(vac[ins].mean()), "V50": float((s[ins] < 0.5).mean()),
                              "S105": float((s[ins] > 1.05).mean()),
                              "p99": float(np.percentile(p.raw[ins, 1:].max(1), 99)), "thr_own": pg[g.name]["thr_own"],
                              "f1": pg[g.name]["f1"], "thr_conj": ev["thr"], "n_gt": pg[g.name]["n_gt"]})
                n = len(s)
                ev_min = defaultdict(lambda: [0, 0])
                for c in ev["common"]:
                    for j, t in enumerate(g.gt.get(c, [])):
                        r = p.row(t)
                        a = int(vac[max(r - RADIO, 0): min(r + RADIO + 1, n)].sum())
                        acc = float(p.window_max(t)[1:].max())
                        ok = bool(hit[(gi, c, j)] >= 0)
                        evs.append({"ds": ds, "partido": g.name, "modelo": m, "clase": c, "a": a, "hit": ok, "acc": acc})
                        k = int((t - g.span[0]) // 60)
                        ev_min[k][0] += 1
                        ev_min[k][1] += ok
                if m in tdeed:
                    mins = ((tt[ins] - g.span[0]) // 60).astype(int)
                    vmin = np.bincount(mins, weights=vac[ins].astype(float)) / np.maximum(np.bincount(mins), 1)
                    xs = [(vmin[k], h / n_) for k, (n_, h) in ev_min.items() if n_ >= 5 and 0 <= k < len(vmin)]
                    if len(xs) >= 10:
                        rho, pv = spearman([x for x, _ in xs], [y for _, y in xs])
                        minutos.append({"ds": ds, "partido": g.name, "modelo": m, "rho": rho, "p": pv, "n_min": len(xs)})
        olvidar(PRINC, T3 + [ADAB, ADAS])
    T = [x for x in pares if x["familia"] == "T-DEED"]

    def corr(rows):
        if len(rows) < 4:
            return None
        g = lambda k: [r[k] for r in rows]  # noqa: E731
        return {"n": len(rows), "V45_thr": spearman(g("V45"), g("thr_own")), "V45_f1": spearman(g("V45"), g("f1")),
                "V50_thr": spearman(g("V50"), g("thr_own")), "V50_f1": spearman(g("V50"), g("f1")),
                "p99_thr": spearman(g("p99"), g("thr_own")), "V45_p99": spearman(g("V45"), g("p99")),
                "parcial_thr": spearman_parcial(g("V45"), g("thr_own"), g("p99")),
                "parcial_f1": spearman_parcial(g("V45"), g("f1"), g("p99"))}
    subsets = {"todos los pares T-DEED": T, "solo TV (EFL y FOOTPASS)": [x for x in T if DOMINIO[x["ds"]] == "TV"],
               "solo challenge2, SNB_tv3 y SNB_pano1": [x for x in T if x["modelo"] in T3],
               "solo amateur": [x for x in T if DOMINIO[x["ds"]] == "amateur"]}
    cor = {k: corr(v) for k, v in subsets.items()}

    def brecha(rows):
        hi = [r["hit"] for r in rows if r["a"] >= 2]
        lo = [r["hit"] for r in rows if r["a"] < 2]
        rh, rl = media(hi), media(lo)
        return {"n_hi": len(hi), "n_lo": len(lo), "R_hi": rh, "R_lo": rl,
                "brecha": (rh - rl) if rh is not None and rl is not None else None}
    casos = []
    for ds in sets:
        for m in T3 + ["SNB_tv3L", TV3B, "SoccerNetBall_test"]:
            rows = [e for e in evs if e["ds"] == ds and e["modelo"] == m]
            if not rows:
                continue
            casos.append({"ds": ds, "partido": "(todos)", "modelo": m, **brecha(rows),
                          "vistos": brecha([e for e in rows if e["acc"] >= 0.2])})
            if len(conj(ds).games) > 1:
                for g in conj(ds).games:
                    rg = [e for e in rows if e["partido"] == g.name]
                    casos.append({"ds": ds, "partido": g.name, "modelo": m, **brecha(rg),
                                  "vistos": brecha([e for e in rg if e["acc"] >= 0.2])})
    por_clase = []
    for ds in PRINC:
        for m in T3:
            rows = [e for e in evs if e["ds"] == ds and e["modelo"] == m]
            for c in sorted({e["clase"] for e in rows}, key=lambda c: -sum(e["clase"] == c for e in rows)):
                b = brecha([e for e in rows if e["clase"] == c])
                por_clase.append({"ds": ds, "modelo": m, "clase": c, **b})
    # criterios
    ood = [x for x in casos if x["modelo"] == C2 and ((x["ds"] == "pcbas" and x["partido"] in ("game_18", "game_47"))
                                                        or (x["ds"] in AMATEUR4))]
    gaps = [x["brecha"] for x in ood if x["brecha"] is not None]
    rho_all = cor["todos los pares T-DEED"]["V45_thr"][0]
    parc = cor["todos los pares T-DEED"]["parcial_thr"][0]
    c1, c2_, c3 = rho_all >= 0.7, (min(gaps) >= 0.20 if gaps else False), parc >= 0.4
    refuta = parc < 0.2 or (mediana(gaps) is not None and mediana(gaps) < 0.05)
    ver = "confirmada" if (c1 and c2_ and c3) else "refutada" if refuta else "no concluyente"
    # sonda: challenge2 en FOOTPASS
    sonda = {x["partido"]: x for x in T if x["ds"] == "pcbas" and x["modelo"] == C2}
    tv3_pc = [x for x in T if x["ds"] == "pcbas" and x["modelo"] == TV3]
    md = []
    md.append("**Prueba (1): V por partido y modelo.** Celda = V (filas con suma < 0,45, % del tramo) · umbral óptimo del "
              "partido · F1 del partido al umbral global del conjunto (el de la radiografía).")
    filas = []
    for ds in sets:
        for g in conj(ds).games:
            cells = []
            for m in T3:
                x = next((y for y in T if y["ds"] == ds and y["partido"] == g.name and y["modelo"] == m), None)
                cells.append(f"{pc(x['V45'], 2)} · {num(x['thr_own'], 2)} · {pc(x['f1'], 1)}" if x else "—")
            filas.append([f"{NOMBRE[ds]} · {g.name}" if len(conj(ds).games) > 1 else NOMBRE[ds], DOMINIO[ds], *cells])
    md.append(tabla(["Partido", "Dominio", "challenge2", "SNB_tv3", "SNB_pano1"], filas))
    md.append("")
    md.append("Correlaciones de Spearman entre pares partido × modelo (familia T-DEED: challenge2, SNB_tv3, SNB_pano1, "
              "SNB_tv3L, SNB_tv3_bas y SoccerNetBall_test; un par por partido y modelo con caché). «Parcial» = ρ de V con el "
              "umbral propio controlando el percentil 99 de la curva «cualquier acción» del tramo (máximo de las clases de "
              "balón por fila).")
    filas = []
    for k, c in cor.items():
        if not c:
            continue
        filas.append([k, c["n"], f"{num(c['V45_thr'][0], 2)} (p {pval(c['V45_thr'][1])})",
                      f"{num(c['V45_f1'][0], 2)} (p {pval(c['V45_f1'][1])})", num(c["V50_thr"][0], 2), num(c["V50_f1"][0], 2),
                      num(c["p99_thr"][0], 2), f"{num(c['parcial_thr'][0], 2)} (p {pval(c['parcial_thr'][1])})",
                      num(c["parcial_f1"][0], 2)])
    md.append(tabla(["Pares", "n", "ρ(V, umbral)", "ρ(V, F1)", "ρ(V<0,5, umbral)", "ρ(V<0,5, F1)", "ρ(p99, umbral)",
                     "ρ parcial (V, umbral | p99)", "ρ parcial (V, F1 | p99)"], filas))
    md.append("")
    ctrl_rows = [x for x in pares if x["familia"] == "AdaSpot"]
    md.append("Control sin desplazamiento (AdaSpot, sus filas suman 1): V = "
              f"{pc(max(x['V45'] for x in ctrl_rows), 2)} % como máximo en {len(ctrl_rows)} pares, y aun así su umbral "
              f"propio va de {num(min(x['thr_own'] for x in ctrl_rows), 2)} a {num(max(x['thr_own'] for x in ctrl_rows), 2)} "
              f"(ρ(p99, umbral) = {num(spearman([x['p99'] for x in ctrl_rows], [x['thr_own'] for x in ctrl_rows])[0], 2)}).")
    md.append("")
    if sonda:
        md.append("Reproducción de la sonda (challenge2 en FOOTPASS, game_18 / game_47 / game_24): V < 0,5 = "
                  + " / ".join(pc(sonda[k]["V50"], 2) for k in ("game_18", "game_47", "game_24")) + " %; V < 0,45 = "
                  + " / ".join(pc(sonda[k]["V45"], 2) for k in ("game_18", "game_47", "game_24")) + " %; umbral propio "
                  + " / ".join(num(sonda[k]["thr_own"], 2) for k in ("game_18", "game_47", "game_24")) + "; F1 "
                  + " / ".join(pc(sonda[k]["f1"], 0) for k in ("game_18", "game_47", "game_24")) + ". SNB_tv3: V < 0,45 de "
                  + f"{pc(min(x['V45'] for x in tv3_pc), 2)} a {pc(max(x['V45'] for x in tv3_pc), 2)} % con umbral "
                  + f"{num(min(x['thr_own'] for x in tv3_pc), 2)}-{num(max(x['thr_own'] for x in tv3_pc), 2)}.")
        md.append("")
    md.append("**Prueba (2): recall al umbral global según a_e** (filas vaciadas a ±4 filas del evento). Celda = recall con "
              "a_e ≥ 2 / con a_e < 2 (n) → brecha en puntos; entre corchetes, la brecha solo en los eventos con alguna clase "
              "≥ 0,2 a ±0,5 s («vistos»).")
    filas = []
    for x in casos:
        if x["modelo"] not in T3:
            continue
        filas.append([NOMBRE[x["ds"]] + ("" if x["partido"] == "(todos)" else f" · {x['partido']}"), corto(x["modelo"]),
                      f"{pc(x['R_hi'])} / {pc(x['R_lo'])} ({x['n_hi']} / {x['n_lo']})", pc(x["brecha"], 0, True),
                      f"[{pc(x['vistos']['brecha'], 0, True)}]"])
    md.append(tabla(["Conjunto", "Modelo", "Recall a_e ≥ 2 / < 2 (n)", "Brecha", "Brecha en vistos"], filas))
    md.append("")
    md.append("Por clase (challenge2): " + "; ".join(
        f"{NOMBRE[x['ds']]} {es(x['clase'])} {pc(x['brecha'], 0, True)} ({x['n_hi']}/{x['n_lo']})"
        for x in por_clase if x["modelo"] == C2 and x["brecha"] is not None and min(x["n_hi"], x["n_lo"]) >= 10) + ".")
    md.append("")
    md.append("**Prueba (3) y por minuto.** Dentro de cada partido, ρ de Spearman entre V del minuto y recall del minuto "
              "(minutos con ≥ 5 eventos; partidos con ≥ 10 minutos así): " + "; ".join(
        f"{corto(m)} mediana {num(mediana([x['rho'] for x in minutos if x['modelo'] == m]), 2)} "
        f"({sum(x['rho'] > 0 for x in minutos if x['modelo'] == m)} de {sum(x['modelo'] == m for x in minutos)} partidos con ρ > 0, "
        f"{sum(x['rho'] > 0 and x['p'] < 0.05 for x in minutos if x['modelo'] == m)} con p < 0,05)"
        for m in T3 if any(x["modelo"] == m for x in minutos)) + ".")
    datos = {"pares": pares, "correlaciones": cor, "brechas": casos, "brechas_por_clase": por_clase, "minutos": minutos,
             "criterios": {"rho_todos": rho_all, "brechas_fuera_de_dominio_c2": {f"{x['ds']}|{x['partido']}": x["brecha"] for x in ood},
                           "rho_parcial": parc, "c1_rho>=0,7": c1, "c2_brecha>=20": c2_, "c3_parcial>=0,4": c3}}
    resumen = (f"ρ(V, umbral) = {num(rho_all, 2)} en {cor['todos los pares T-DEED']['n']} pares (TV: "
               f"{num(cor['solo TV (EFL y FOOTPASS)']['V45_thr'][0], 2)}); ρ parcial controlando el p99 = {num(parc, 2)}; brecha de "
               f"recall fuera de dominio (challenge2) de {pc(min(gaps), 0, True)} a {pc(max(gaps), 0, True)} puntos")
    return {"veredicto": ver, "resumen": resumen, "md": md, "datos": datos}


# ----------------------------------------------------------------------------- TD-H2
def suma_vecinas(k: int, tope: bool = True):
    """q_c = min(1, Σ p_c a ±k filas) (la prueba escrita) o, sin tope, la media de esas 2k + 1 filas (mismo orden de los
    picos que la suma, sin saturar en 1)."""
    def f(probs, classes):
        q = probs.copy()
        b = probs[:, 1:]
        acc = b.copy()
        for d in range(1, k + 1):
            acc[d:] += b[:-d]
            acc[:-d] += b[d:]
        q[:, 1:] = np.minimum(acc, 1.0) if tope else acc / (2 * k + 1)
        return q
    return f


H2_VAR = (("k1", 1, True, "±1 con tope"), ("k2", 2, True, "±2 con tope"), ("m1", 1, False, "±1 media"),
          ("m2", 2, False, "±2 media"))


def h2() -> dict:
    filas = []
    for m in T3:
        for ds in PRINC:
            cj = conj(ds)
            ps0 = pred(ds, m)
            verificar(ds, m)
            ev0 = evaluar(cj, ps0)
            hit0, _ = emparejar(cj, ps0, ev0["vocab"], ev0["thr"])
            d = intermedio(ds, m)
            bajo = [k for k, e in d["ev"].items() if e["cat"] == "bajo el umbral" and k[1] in ev0["common"]] if d else []
            keys = [k for k in hit0 if k[1] in ev0["common"]]
            n_hit0 = sum(hit0[x] >= 0 for x in keys)
            fila = {"modelo": m, "ds": ds, "n_bajo": len(bajo),
                    "base": {"thr": ev0["thr"], "f1": ev0["micro"][2], "macro": ev0["macro"], "fp_h": ev0["fp_h"],
                             "thr_partidos": {k: v["thr_own"] for k, v in por_partido(cj, ps0, ev0).items()}}}
            for key, k, tope, _ in H2_VAR:
                ps = [nueva_pred(g, m, cj.merge_hp, post=suma_vecinas(k, tope)) for g in cj.games]
                ev = evaluar(cj, ps)
                hit, _ = emparejar(cj, ps, ev["vocab"], ev["thr"])
                fila[key] = {"thr": ev["thr"], "f1": ev["micro"][2], "macro": ev["macro"], "fp_h": ev["fp_h"],
                             "recuperados": (sum(hit[x] >= 0 for x in bajo) / len(bajo)) if bajo else None,
                             "perdidos": sum(hit0[x] >= 0 and hit[x] < 0 for x in keys) / max(n_hit0, 1),
                             "ganados": sum(hit0[x] < 0 and hit[x] >= 0 for x in keys),
                             "thr_partidos": {kk: v["thr_own"] for kk, v in por_partido(cj, ps, ev).items()}}
            filas.append(fila)
    claves = ["base"] + [v[0] for v in H2_VAR]

    def rango(vals):
        vals = list(vals)
        return {"dif": max(vals) - min(vals), "cociente": max(vals) / min(vals), "log": math.log(max(vals) / min(vals)),
                "en_el_borde": max(vals) >= 0.95}
    rangos = {}
    for m in T3:
        fp = next(f for f in filas if f["modelo"] == m and f["ds"] == "pcbas")
        fa = [f for f in filas if f["modelo"] == m and f["ds"] in ("vandalia", "la_roca")]
        rangos[m] = {key: {"FOOTPASS": rango(fp[key]["thr_partidos"].values()),
                           "amateur": rango([fa[0][key]["thr"], fa[1][key]["thr"]])} for key in claves}
    # fuera de dominio: FOOTPASS para challenge2 y SNB_pano1; amateur para los tres
    ood = [f for f in filas if (f["ds"] == "pcbas" and f["modelo"] != TV3) or f["ds"] in ("vandalia", "la_roca")]
    exito = {key: [(f["modelo"], f["ds"]) for f in ood if f[key]["recuperados"] is not None and f[key]["recuperados"] >= 0.2
                   and f[key]["f1"] - f["base"]["f1"] >= 0.01] for key, *_ in H2_VAR}
    # «el rango se reduce a la mitad»: solo donde la dispersión de partida es material (cociente ≥ 1,5; por debajo, un paso de
    # la rejilla de 0,05 ya la mueve) y sin censura en 0,95; mitad en escala logarítmica (cociente → su raíz cuadrada)
    mitad = {key: [(m, dom) for m in T3 for dom in ("FOOTPASS", "amateur")
                   if rangos[m]["base"][dom]["cociente"] >= 1.5 and not rangos[m][key][dom]["en_el_borde"]
                   and rangos[m][key][dom]["log"] <= rangos[m]["base"][dom]["log"] / 2] for key, *_ in H2_VAR}
    gana = [(f["modelo"], f["ds"], key) for f in filas for key, *_ in H2_VAR if f[key]["f1"] - f["base"]["f1"] >= 0.01]
    c2_fp_mitad = any((C2, "FOOTPASS") in v for v in mitad.values())
    conf = any(len(exito[k]) > len(ood) / 2 or len(mitad[k]) >= 2 for k in exito) or c2_fp_mitad
    ver = "confirmada" if conf else "refutada" if not gana else "no concluyente"
    md = ["Curvas q_c(t) = min(1, Σ p_c a ±k filas) solo en las columnas de balón (el fondo no se toca), como dice la prueba; "
          "en FOOTPASS después de fundir el pase alto. Mismo protocolo (candidatos ≥ 0,01, NMS suave de 12 filas, ±0,5 s) y "
          "umbral global óptimo recalculado para cada curva. **Adaptación:** con el tope en 1 las curvas se saturan (muchos "
          "picos valen 1 y el umbral óptimo se pega al borde de la rejilla, 0,95), así que se añade la misma suma sin tope, "
          "dividida entre 2k + 1 (media de las filas: mismo orden de los picos, sin saturar). «Recuperados» = de los eventos que "
          "la radiografía clasifica «bajo el umbral» con la curva original, % que pasan a acierto; «perdidos» = aciertos "
          "originales que dejan de serlo. Ganancia material = ΔF1 ≥ +1 punto (el ruido entre dos semillas de SNB_tv3 medido en "
          "§7.32 es de 0,8 de F1 en Middlesbrough y 1,2 en FOOTPASS).", ""]
    rows = []
    for f in filas:
        for key, _, _, lab in H2_VAR:
            x = f[key]
            rows.append([corto(f["modelo"]), NOMBRE[f["ds"]], lab, f"{num(f['base']['thr'], 2)} → {num(x['thr'], 2)}",
                         f"{pc(x['recuperados'])} de {f['n_bajo']}", pc(x["perdidos"], 1),
                         pc(x["f1"] - f["base"]["f1"], 1, True), pc(x["macro"] - f["base"]["macro"], 1, True),
                         num(x["fp_h"] - f["base"]["fp_h"], 0, True)])
    md.append(tabla(["Modelo", "Conjunto", "Curva", "Umbral", "Recuperados («bajo el umbral») %", "Perdidos %", "ΔF1 micro",
                     "ΔF1 macro", "ΔFP/h"], rows))
    md.append("")
    md.append("Umbral óptimo por partido y su dispersión (cociente máximo/mínimo; «borde» = algún umbral en 0,95, el tope de la "
              "rejilla, así que el rango está censurado). FOOTPASS = los tres partidos de val; amateur = Vandalia frente a La Roca.")
    rows = []
    for m in T3:
        for key, lab in [("base", "original")] + [(v[0], v[3]) for v in H2_VAR]:
            fpv = next(f for f in filas if f["modelo"] == m and f["ds"] == "pcbas")[key]["thr_partidos"]
            fa = {f["ds"]: f[key]["thr"] for f in filas if f["modelo"] == m and f["ds"] in ("vandalia", "la_roca")}
            rr = rangos[m][key]
            rows.append([corto(m), lab, " / ".join(num(fpv[g], 2) for g in ("game_18", "game_24", "game_47")),
                         f"×{num(rr['FOOTPASS']['cociente'], 2)}" + (" (borde)" if rr["FOOTPASS"]["en_el_borde"] else ""),
                         f"{num(fa['vandalia'], 2)} / {num(fa['la_roca'], 2)}",
                         f"×{num(rr['amateur']['cociente'], 2)}" + (" (borde)" if rr["amateur"]["en_el_borde"] else "")])
    md.append(tabla(["Modelo", "Curva", "Umbral game_18 / 24 / 47", "Dispersión FOOTPASS", "Umbral Vandalia / La Roca",
                     "Dispersión amateur"], rows))
    datos = {"filas": filas, "rangos": rangos, "exito_fuera_de_dominio": exito, "rango_a_la_mitad": mitad,
             "ganancias_de_1_punto": gana, "dispersion_challenge2_footpass_a_la_mitad": c2_fp_mitad}
    d1 = [f[key]["f1"] - f["base"]["f1"] for f in filas for key, *_ in H2_VAR]
    resumen = (f"ΔF1 micro de {pc(min(d1), 1, True)} a {pc(max(d1), 1, True)} puntos en 12 modelo × conjunto × 4 curvas; "
               f"{len(gana)} casos con ≥ +1; recupera {pc(min(f[k]['recuperados'] for f in filas for k, *_ in H2_VAR if f[k]['recuperados'] is not None))}-"
               f"{pc(max(f[k]['recuperados'] for f in filas for k, *_ in H2_VAR if f[k]['recuperados'] is not None))} % de los «bajo el umbral»; "
               f"dispersión del umbral de challenge2 en FOOTPASS ×{num(rangos[C2]['base']['FOOTPASS']['cociente'], 1)} → "
               + ", ".join(f"×{num(rangos[C2][v[0]]['FOOTPASS']['cociente'], 1)} ({v[3]})" for v in H2_VAR))
    return {"veredicto": ver, "resumen": resumen, "md": md, "datos": datos}


# ----------------------------------------------------------------------------- TD-H3
def picos_sobre(ps, clases, thr_c) -> list[tuple]:
    return [(gi, c, float(t), float(s)) for gi, p in enumerate(ps) for c in clases for t, s in p.peaks.get(c, [])
            if s >= thr_c[c]]


def contar(cj, lista, clases):
    by = defaultdict(list)
    for gi, c, t, s in lista:
        by[(gi, c)].append((t, s))
    cnt = {c: [0, 0, 0] for c in clases}
    flags = {}
    for gi, g in enumerate(cj.games):
        for c in clases:
            pk = by.get((gi, c), [])
            gm, pm = R.match(g.gt.get(c, np.zeros(0)), pk)
            cnt[c][0] += int((gm >= 0).sum())
            cnt[c][1] += int((pm < 0).sum())
            cnt[c][2] += int((gm < 0).sum())
            for i, (t, s) in enumerate(pk):
                flags[(gi, c, round(t, 6))] = bool(pm[i] >= 0)
    return cnt, flags


def nms_entre(lista, thr_c, tol_s):
    """NMS entre clases: por orden de s/umbral_c, un pico se queda si no hay ya uno de OTRA clase a ±tol_s."""
    kept = defaultdict(list)
    out = []
    for gi, c, t, s in sorted(lista, key=lambda x: -x[3] / thr_c[x[1]]):
        lst = kept[gi]
        i = bisect.bisect_left(lst, (t - tol_s, ""))
        bad = False
        while i < len(lst) and lst[i][0] <= t + tol_s:
            if lst[i][1] != c:
                bad = True
                break
            i += 1
        if not bad:
            bisect.insort(lst, (t, c))
            out.append((gi, c, t, s))
    return out


def h3() -> dict:
    filas, pares_cls = [], {}
    for m in T3:
        for ds in PRINC:
            cj = conj(ds)
            ps = pred(ds, m)
            ev = evaluar(cj, ps)
            vm, common = ev["vocab"], ev["common"]
            row_s = ps[0].stride / ps[0].fps
            thr_g = {c: ev["thr"] for c in vm}
            thr_c = {c: umbral_por_clase(cj, ps, c) for c in vm}
            # filas con dos clases altas o suma > 1,05 (en el tramo, caché original)
            s105, dos = [], []
            for g, p in zip(cj.games, ps):
                ins, _ = filas_tramo(p, g)
                s105.append(p.raw[ins].sum(1) > 1.05)
                b = np.sort(p.raw[ins, 1:], 1)
                dos.append(b[:, -2] >= 0.2)
            base = picos_sobre(ps, vm, thr_g)
            cnt0, fl0 = contar(cj, base, vm)
            # (1) vecinos de otra clase a ±2 filas
            tol2 = 2 * row_s + 1e-6
            por_g = defaultdict(list)
            for gi, c, t, s in base:
                por_g[gi].append((t, c, s))
            for gi in por_g:
                por_g[gi].sort()
            n_fp = n_fp_vec = n_fp_vec_tp = 0
            n_pares = 0
            pc_cnt = Counter()
            for gi, lst in por_g.items():
                ts = np.array([x[0] for x in lst])
                for i, (t, c, s) in enumerate(lst):
                    lo, hi = np.searchsorted(ts, t - tol2, "left"), np.searchsorted(ts, t + tol2, "right")
                    vec = [lst[k] for k in range(lo, hi) if k != i and lst[k][1] != c]
                    n_pares += sum(1 for k in range(lo, hi) if k > i and lst[k][1] != c)
                    if fl0[(gi, c, round(t, 6))]:
                        continue
                    if c not in common:
                        continue
                    n_fp += 1
                    alto = [v for v in vec if v[2] > s]
                    if alto:
                        n_fp_vec += 1
                        top = max(alto, key=lambda v: v[2])
                        pc_cnt[(c, top[1])] += 1
                        n_fp_vec_tp += fl0[(gi, top[1], round(top[0], 6))]
            fila = {"modelo": m, "ds": ds, "thr": ev["thr"], "n_picos": len(base), "n_fp": n_fp,
                    "fp_con_vecino_mas_alto": n_fp_vec / max(n_fp, 1), "vecino_es_acierto": n_fp_vec_tp / max(n_fp_vec, 1),
                    "pares_otra_clase_2filas": n_pares, "filas_suma_1,05": float(np.concatenate(s105).mean()),
                    "filas_dos_clases_0,2": float(np.concatenate(dos).mean()), "nms": {}}
            pares_cls[(m, ds)] = pc_cnt.most_common(6)
            for modo, th in (("global", thr_g), ("por clase", thr_c)):
                b = picos_sobre(ps, vm, th)
                cb, _ = contar(cj, b, vm)
                tp0, fp0 = sum(cb[c][0] for c in common), sum(cb[c][1] for c in common)
                f0 = R.micro_f1(cb, common)[2]
                for k in (2, 3):
                    kept = nms_entre(b, th, k * row_s + 1e-6)
                    ck, _ = contar(cj, kept, vm)
                    tp, fp = sum(ck[c][0] for c in common), sum(ck[c][1] for c in common)
                    perd_cls = {c: (cb[c][0] - ck[c][0]) / cb[c][0] for c in common if cb[c][0]}
                    fila["nms"][f"{modo}|{k}"] = {"f1_0": f0, "f1": R.micro_f1(ck, common)[2], "fp_quitados": (fp0 - fp) / max(fp0, 1),
                                                   "aciertos_perdidos": (tp0 - tp) / max(tp0, 1), "fp_h_0": fp0 / cj.hours,
                                                   "fp_h": fp / cj.hours, "perdidos_por_clase": perd_cls}
            # umbral global reoptimizado con NMS entre clases a ±2
            best = (None, -1)
            for t in R.GRID:
                th = {c: float(t) for c in vm}
                ck, _ = contar(cj, nms_entre(picos_sobre(ps, vm, th), th, 2 * row_s + 1e-6), vm)
                f = R.micro_f1(ck, common)[2]
                if f > best[1]:
                    best = (float(t), f)
            fila["nms"]["global|2|reoptimizado"] = {"thr": best[0], "f1": best[1], "f1_0": ev["micro"][2]}
            filas.append(fila)
    md = ["**Prueba (1).** Picos ≥ umbral global de clases distintas a ±2 filas, y sobrantes con un pico más alto de otra "
          "clase a ±2 filas («vecino»); «vecino acierto» = ese pico más alto está emparejado con la verdad. Filas del tramo "
          "con suma > 1,05 y con la segunda clase de balón ≥ 0,2 (caché original).", ""]
    rows = []
    for f in filas:
        rows.append([corto(f["modelo"]), NOMBRE[f["ds"]], num(f["thr"], 2), f["n_picos"], f["pares_otra_clase_2filas"],
                     f["n_fp"], pc(f["fp_con_vecino_mas_alto"], 1), pc(f["vecino_es_acierto"]), pc(f["filas_suma_1,05"], 2),
                     pc(f["filas_dos_clases_0,2"], 2),
                     ", ".join(f"{es(a)}→{es(b)} {n}" for (a, b), n in pares_cls[(f["modelo"], f["ds"])][:3])])
    md.append(tabla(["Modelo", "Conjunto", "Umbral", "Picos", "Pares a ±2", "Sobrantes", "Con vecino %", "Vecino acierto %",
                     "Filas suma > 1,05 %", "Filas 2.ª clase ≥ 0,2 %", "Pares más frecuentes (sobrante → vecino)"], rows))
    md.append("")
    md.append("**Prueba (2): NMS entre clases** (a ±k filas sobrevive el mayor p_c/umbral_c; umbral global o umbral propio de "
              "cada clase, que también es un oráculo). Al mismo umbral que la base; «reoptimizado» = umbral global vuelto a "
              "elegir con el NMS puesto.")
    rows = []
    for f in filas:
        for key in ("global|2", "global|3", "por clase|2"):
            x = f["nms"][key]
            rows.append([corto(f["modelo"]), NOMBRE[f["ds"]], key.replace("|", " ±"), pc(x["fp_quitados"], 1),
                         pc(x["aciertos_perdidos"], 1), f"{pc(x['f1_0'], 1)} → {pc(x['f1'], 1)}",
                         f"{num(x['fp_h_0'], 0)} → {num(x['fp_h'], 0)}"])
        x = f["nms"]["global|2|reoptimizado"]
        rows.append([corto(f["modelo"]), NOMBRE[f["ds"]], f"global ±2 reoptimizado (umbral {num(x['thr'], 2)})", "", "",
                     f"{pc(x['f1_0'], 1)} → {pc(x['f1'], 1)}", ""])
    md.append(tabla(["Modelo", "Conjunto", "NMS", "Sobrantes quitados %", "Aciertos perdidos %", "F1 micro", "FP/h"], rows))
    ok = [f for f in filas if f["nms"]["global|2"]["fp_quitados"] >= 0.2 and f["nms"]["global|2"]["aciertos_perdidos"] <= 0.02
          and f["nms"]["global|2"]["f1"] - f["nms"]["global|2"]["f1_0"] >= 0.01]
    pocos = [f for f in filas if f["fp_con_vecino_mas_alto"] < 0.05]
    ver = "confirmada" if len(ok) > len(filas) / 2 else "refutada" if len(pocos) > len(filas) / 2 else "no concluyente"
    d_f1 = [f["nms"]["global|2"]["f1"] - f["nms"]["global|2"]["f1_0"] for f in filas]
    resumen = (f"sobrantes con un vecino más alto de otra clase a ±2 filas: {pc(min(f['fp_con_vecino_mas_alto'] for f in filas), 1)}-"
               f"{pc(max(f['fp_con_vecino_mas_alto'] for f in filas), 1)} %; el NMS entre clases a ±2 quita "
               f"{pc(min(f['nms']['global|2']['fp_quitados'] for f in filas), 1)}-{pc(max(f['nms']['global|2']['fp_quitados'] for f in filas), 1)} % "
               f"de los sobrantes, pierde {pc(min(f['nms']['global|2']['aciertos_perdidos'] for f in filas), 1)}-"
               f"{pc(max(f['nms']['global|2']['aciertos_perdidos'] for f in filas), 1)} % de los aciertos y mueve el F1 "
               f"{pc(min(d_f1), 1, True)} a {pc(max(d_f1), 1, True)} puntos")
    return {"veredicto": ver, "resumen": resumen, "md": md,
            "datos": {"filas": filas, "pares_por_clase": {f"{m}|{ds}": v for (m, ds), v in pares_cls.items()}}}


# ----------------------------------------------------------------------------- TD-H4
RARAS = [BLOQ, ENTR, "CROSS", "HEADER", "HIGH PASS", "THROW IN"]


def leer_etiquetas() -> dict:
    """Filas de la tabla de output/spotter_tv/etiquetas_resumen.md: (fuente, partición) → {columna: valor}."""
    rows, header = {}, None
    for line in ETIQUETAS.read_text().splitlines():
        if line.startswith("| Fuente"):
            header = [x.strip() for x in line.strip().strip("|").split("|")]
        elif header and line.startswith("| ") and not line.startswith("|---"):
            vals = [x.strip() for x in line.strip().strip("|").split("|")]
            if len(vals) == len(header):
                rows[(vals[0], vals[1])] = dict(zip(header, vals))
    return rows


def conteo_fuente(row: dict, snbas_train: dict) -> Counter:
    """Recuentos por clase BAS de una fila del resumen: GOAL/SHOT → GOAL; PASS/HIGH PASS repartido con la proporción de
    SN-BAS train; ANY (bloqueo y entrada de FOOTPASS) fuera: no enseña ninguna clase."""
    cnt = Counter()
    for c in BAS12:
        cnt[c] += float(row.get(c, 0) or 0)
    cnt["GOAL"] += float(row.get("GOAL/SHOT", 0) or 0)
    pp = float(row.get("PASS/HIGH PASS", 0) or 0)
    if pp:
        a, b = float(snbas_train["PASS"]), float(snbas_train["HIGH PASS"])
        cnt["PASS"] += pp * a / (a + b)
        cnt["HIGH PASS"] += pp * b / (a + b)
    return cnt


def mezcla(args_json: Path) -> dict:
    a = json.loads(args_json.read_text())
    return {k: float(v) for k, v in (x.split("=") for x in a["mix"].split(","))}


def priors() -> dict:
    """π_c por modelo (frecuencia en sus etiquetas de entrenamiento, con +1 de Laplace por clase)."""
    out = {}
    names = [g["video"] for g in json.loads((TDEED_DIR / "data/soccernetball/train_challenge.json").read_text())]
    cnt = Counter()
    for n in names:
        for a in json.loads((LABELS_ROOT / n / "Labels-ball.json").read_text())["annotations"]:
            cnt[a["label"]] += 1
    tot = sum(cnt[c] for c in BAS12) + len(BAS12)
    out[C2] = {c: (cnt[c] + 1) / tot for c in BAS12}
    out["_c2_conteos"] = dict(cnt)
    rows = leer_etiquetas()
    snb = rows[("snbas", "train")]
    mix = mezcla(MODELOS_DIR / TV3 / "args.json")
    pi = Counter()
    for src, w in mix.items():
        cs = conteo_fuente(rows[(src, "train")], snb)
        t = sum(cs[c] for c in BAS12) + len(BAS12)
        for c in BAS12:
            pi[c] += w * (cs[c] + 1) / t
    z = sum(pi.values())
    out[TV3] = {c: pi[c] / z for c in BAS12}
    cs = conteo_fuente(rows[("soccertrack", "train")], snb)
    t = sum(cs[c] for c in BAS12) + len(BAS12)
    out[PANO] = {c: (cs[c] + 1) / t for c in BAS12}
    out["_mezcla_tv3"] = mix
    return out


def ajuste_prior(pi: dict, tau: float):
    def f(probs, classes):
        w = np.array([pi[c] ** (-tau) for c in classes[1:]], np.float32)
        q = probs.copy()
        b = probs[:, 1:] * w
        S = probs[:, 1:].sum(1, keepdims=True)
        Z = b.sum(1, keepdims=True)
        q[:, 1:] = np.divide(b * S, Z, out=np.zeros_like(b), where=Z > 0)
        return q
    return f


def h4() -> dict:
    # (a) rango de la clase verdadera
    ev_rows = []
    for m in T3:
        for ds in PRINC:
            cj = conj(ds)
            ps = pred(ds, m)
            vm, _ = vocab_de(cj, ps)
            d = intermedio(ds, m)
            for gi, c, j, t in cj.events:
                if c not in RARAS or c not in vm:
                    continue
                p = ps[gi]
                cols = np.array([p.classes.index(x) for x in vm])
                ci = p.classes.index(c)
                w = int(round(TOL * p.fps / p.stride))
                r = p.row(t)
                lo, hi = max(r - w, 0), min(r + w + 1, len(p.probs))
                seg = p.probs[lo:hi]
                out = {}
                for nm, rr in (("r1", int(seg[:, ci].argmax())), ("r2", int(seg[:, cols].max(1).argmax()))):
                    v = seg[rr, cols]
                    pt = seg[rr, ci]
                    otros = v[cols != ci]
                    out[nm] = (1 + int((v > pt).sum()), float(otros.max() - pt) if len(otros) else 0.0)
                win, _ = ganadora(p, t, vm)
                caja = d["ev"][(gi, c, j)]["caja"] if d else None
                ev_rows.append({"modelo": m, "ds": ds, "clase": c, "rango_r1": out["r1"][0], "margen_r1": out["r1"][1],
                                "rango_r2": out["r2"][0], "margen_r2": out["r2"][1], "ganadora": win,
                                "mal": win not in (c, NADA), "caja": caja})
    resumen_rangos = []
    for m in T3:
        for ds in PRINC:
            rows = [e for e in ev_rows if e["modelo"] == m and e["ds"] == ds]
            if not rows:
                continue
            mal = [e for e in rows if e["mal"]]
            tipo = [e for e in rows if e["caja"] == "tipo"]
            resumen_rangos.append({"modelo": m, "ds": ds, "n": len(rows), "n_mal": len(mal),
                                   "top2_r2_mal": media([e["rango_r2"] <= 2 for e in mal]),
                                   "top2_r1_mal": media([e["rango_r1"] <= 2 for e in mal]),
                                   "margen_r2_mal": mediana([e["margen_r2"] for e in mal]),
                                   "n_tipo": len(tipo), "top2_r2_tipo": media([e["rango_r2"] <= 2 for e in tipo]),
                                   "por_clase": {c: {"n": sum(e["clase"] == c for e in rows), "n_mal": sum(e["clase"] == c for e in mal),
                                                     "top2": media([e["rango_r2"] <= 2 for e in mal if e["clase"] == c])}
                                                 for c in RARAS if any(e["clase"] == c for e in rows)}})
    todos_mal = [e for e in ev_rows if e["mal"]]
    top2_global = media([e["rango_r2"] <= 2 for e in todos_mal])
    # (b) ajuste por prior
    pis = priors()
    taus = (0.0, 0.25, 0.5, 1.0)
    prior_res = {}
    for m in T3:
        for ds in PRINC:
            cj = conj(ds)
            for tau in taus:
                if tau == 0.0:
                    ps = pred(ds, m)
                else:
                    ps = [nueva_pred(g, m, cj.merge_hp, pre=ajuste_prior(pis[m], tau)) for g in cj.games]
                ev = evaluar(cj, ps)
                prior_res[(m, ds, tau)] = {"thr": ev["thr"], "micro": ev["micro"][2], "macro": ev["macro"],
                                           "f1": {c: ev["per"][c][2] for c in ev["common"] if ev["gt"][c]}}
    elegido = {m: max(taus, key=lambda tau: (round(prior_res[(m, "efl_val", tau)]["macro"], 9), -tau)) for m in T3}
    aplic = []
    for m in T3:
        tau = elegido[m]
        for ds in PRINC:
            b, x = prior_res[(m, ds, 0.0)], prior_res[(m, ds, tau)]
            aplic.append({"modelo": m, "ds": ds, "tau": tau, "dmacro": x["macro"] - b["macro"], "dmicro": x["micro"] - b["micro"],
                          "raras": {c: x["f1"][c] - b["f1"][c] for c in RARAS if c in b["f1"]}})
    fuera = [a for a in aplic if a["ds"] != "efl_val" and a["tau"] > 0]
    exito = [a for a in fuera if a["dmacro"] >= 0.02 and a["dmicro"] >= -0.005]
    if top2_global is not None and top2_global < 0.4:
        ver = "refutada"
    elif top2_global is not None and top2_global >= 0.7 and len(exito) > len(fuera) / 2 and fuera:
        ver = "confirmada"
    else:
        ver = "no concluyente"
    md = ["**Prueba (a): rango de la clase verdadera** en los eventos de clases raras. r1 = fila del máximo de su clase a "
          "±0,5 s; r2 = fila del máximo de la curva «cualquier acción» (máximo de las clases del vocabulario) a ±0,5 s. «Mal "
          "tipado» = la ganadora a ±0,5 s (la de la radiografía) no es su clase; «caja tipo» = caja absoluta TIPO de "
          "radiografia_clases.", ""]
    rows = []
    for x in resumen_rangos:
        rows.append([corto(x["modelo"]), NOMBRE[x["ds"]], x["n"], x["n_mal"], pc(x["top2_r2_mal"]), pc(x["top2_r1_mal"]),
                     num(x["margen_r2_mal"], 2), f"{pc(x['top2_r2_tipo'])} de {x['n_tipo']}",
                     "; ".join(f"{es(c)} {pc(v['top2'])} de {v['n_mal']}" for c, v in x["por_clase"].items() if v["n_mal"])])
    md.append(tabla(["Modelo", "Conjunto", "Eventos raros", "Mal tipados", "Top-2 en r2 %", "Top-2 en r1 %",
                     "Margen mediano en r2", "Top-2 en r2 (caja tipo)", "Top-2 en r2 por clase (mal tipados)"], rows))
    md.append("")
    por_modelo = {m: {"n_mal": sum(e["mal"] for e in ev_rows if e["modelo"] == m),
                      "top2_r2": media([e["rango_r2"] <= 2 for e in todos_mal if e["modelo"] == m]),
                      "top2_r1": media([e["rango_r1"] <= 2 for e in todos_mal if e["modelo"] == m])} for m in T3}
    md.append(f"En total, {len(todos_mal)} eventos raros mal tipados: su clase es top-2 en r2 en el {pc(top2_global)} % y en r1 en "
              f"el {pc(media([e['rango_r1'] <= 2 for e in todos_mal]))} %. Por modelo (r2 / r1): " + "; ".join(
                  f"{corto(m)} {pc(v['top2_r2'])} / {pc(v['top2_r1'])} % de {v['n_mal']}" for m, v in por_modelo.items()) + ".")
    md.append("")
    md.append("**Prueba (b): ajuste por prior** q_c ∝ p_c/π_c^τ en las 12 clases, conservando el fondo y la masa de balón de la "
              "fila. π_c: challenge2 = 6 partidos de SN-BAS train_challenge (Labels-ball, conteo directo); SNB_tv3 = mezcla "
              "de las fuentes de su receta con sus pesos (" + ", ".join(f"{k} {num(v, 2)}" for k, v in pis["_mezcla_tv3"].items())
              + ") sobre las filas train de `etiquetas_resumen.md` (el «PASS/HIGH PASS» de FOOTPASS repartido con la "
              "proporción de SN-BAS y sin los ANY); SNB_pano1 = SoccerTrack train. +1 de Laplace por clase. τ se elige en "
              "Middlesbrough por F1 macro y se aplica a los demás conjuntos; el umbral global se reoptimiza en cada caso.")
    md.append("")
    md.append("π_c (%): " + "; ".join(f"{corto(m)}: " + ", ".join(f"{es(c)} {pc(pis[m][c], 1)}" for c in BAS12) for m in T3) + ".")
    md.append("")
    rows = []
    for m in T3:
        for ds in PRINC:
            cells = [f"{pc(prior_res[(m, ds, t)]['macro'], 1)} / {pc(prior_res[(m, ds, t)]['micro'], 1)}" for t in taus]
            rows.append([corto(m), NOMBRE[ds], *cells])
    md.append(tabla(["Modelo", "Conjunto"] + [f"τ = {num(t, 2)} (macro / micro)" for t in taus], rows))
    md.append("")
    md.append("τ elegido en Middlesbrough: " + ", ".join(f"{corto(m)} {num(elegido[m], 2)}" for m in T3) + ". Aplicado:")
    rows = []
    for a in aplic:
        rows.append([corto(a["modelo"]), NOMBRE[a["ds"]], num(a["tau"], 2), pc(a["dmacro"], 1, True), pc(a["dmicro"], 1, True),
                     "; ".join(f"{es(c)} {pc(v, 0, True)}" for c, v in a["raras"].items())])
    md.append(tabla(["Modelo", "Conjunto", "τ", "ΔF1 macro", "ΔF1 micro", "ΔF1 de las raras (puntos)"], rows))
    resumen = (f"la clase verdadera es top-2 en el pico de «cualquier acción» en el {pc(top2_global)} % de {len(todos_mal)} eventos raros "
               f"mal tipados; τ elegido en Middlesbrough = " + ", ".join(f"{corto(m)} {num(elegido[m], 2)}" for m in T3) +
               "; fuera de Middlesbrough Δmacro " + ", ".join(f"{corto(a['modelo'])}/{NOMBRE[a['ds']]} {pc(a['dmacro'], 1, True)}"
                                                           for a in fuera))
    return {"veredicto": ver, "resumen": resumen, "md": md,
            "datos": {"rangos": resumen_rangos, "top2_global": top2_global, "n_mal": len(todos_mal), "por_modelo": por_modelo,
                      "top2_global_r1": media([e["rango_r1"] <= 2 for e in todos_mal]),
                      "priors": {m: pis[m] for m in T3}, "c2_conteos": pis["_c2_conteos"], "mezcla_tv3": pis["_mezcla_tv3"],
                      "prior": {f"{m}|{ds}|{t}": v for (m, ds, t), v in prior_res.items()}, "tau_elegido": elegido,
                      "aplicado": aplic}}


# ----------------------------------------------------------------------------- TD-H5
H5_VARIANTES = [C2, TV3, "SNB_tv3_s1", "SNB_tv3L", TV3B, "SNB_tv4a_s0", "SNB_tv4a_s1", "SNB_tv4b_s0", "SNB_tv4b_s1",
                "SNB_tv4c_s0", "SNB_tv4c_s1", "SNB_tv2", "SNB_tv2_bas", PANO]


def p99_fondo_clase(cj, ps, c) -> float:
    vals = []
    for g, p in zip(cj.games, ps):
        ins, t = filas_tramo(p, g)
        gt = np.asarray(g.gt.get(c, []), float)
        m = ins
        if len(gt):
            k = np.clip(np.searchsorted(gt, t), 1, len(gt)) - 1
            d = np.minimum(np.abs(t - gt[k]), np.abs(t - gt[np.minimum(k + 1, len(gt) - 1)]))
            m = ins & (d > 1.5)
        vals.append(p.probs[m, p.classes.index(c)])
    return float(np.percentile(np.concatenate(vals), 99))


def muestreo_esperado() -> dict:
    """Emula el muestreo de eventos de `fase1_data.Corpus` sobre las etiquetas train: peso ∝ max(w, 0,1)/√frecuencia de la
    clave de su primera clase objetivo (los ANY de FOOTPASS caen en la clave «bas1», la del pase). Devuelve, por fuente, la
    probabilidad de que un clip centrado en evento caiga en cada etiqueta."""
    from scripts.spotter_tv import fase1_data as FD
    out = {}
    for src in ("footpass", "snbas", "soccertrack"):
        evs = []
        for f in sorted((R.ROOT / "datasets/spotter_tv/labels" / src).glob("*.json")):
            lab = json.loads(f.read_text())
            if lab["split"] != "train":
                continue
            for e in lab["events"]:
                tg = e["targets"]
                if tg and tg[0] == "ANY":
                    bas, et = list(range(1, FD.N_BAS)), "ANY:" + e.get("source_label", "")
                else:
                    bas, et = [FD.BAS[x] for x in tg if x in FD.BAS], "|".join(tg)
                if bas:
                    evs.append((f"bas{bas[0]}", float(e.get("weight", 1.0)), et))
        freq = Counter(k for k, _, _ in evs)
        pw = np.array([max(w, 0.1) / math.sqrt(freq[k]) for k, w, _ in evs])
        pw /= pw.sum()
        acc = defaultdict(float)
        n = Counter()
        for (k, w, et), q in zip(evs, pw):
            acc[et] += q
            n[et] += 1
        out[src] = {"p": dict(acc), "n": dict(n), "clave": {et: k for k, _, et in evs}, "freq_clave": dict(freq)}
    return out


def comprobar_codigo_h5() -> dict:
    """Lo que la hipótesis atribuye al código, comprobado ejecutándolo: mapeo de FOOTPASS, clases completas y máscaras de
    `fase1_data.clip_targets` en una fila de evento ANY y en una fila de fondo de FOOTPASS."""
    from scripts.spotter_tv import build_labels as BL
    from scripts.spotter_tv import fase1_data as FD
    neg = np.zeros(FD.N_BAS, np.float32)
    neg[0] = 1
    for name, idx in FD.BAS.items():
        if name not in BL.FOOTPASS_COMPLETE:
            neg[idx] = 1
    v = {"neg_allowed": neg, "ignore": [], "events": [(500, list(range(1, FD.N_BAS)), 1.0, -1)], "source": "footpass"}
    allowed, w, displ, _ = FD.clip_targets(v, 400)
    inv = {i: n for n, i in FD.BAS.items()}
    inv[0] = "fondo"
    fila_ev = [inv[i] for i in np.nonzero(allowed[50])[0]]
    fila_fondo = [inv[i] for i in np.nonzero(allowed[5])[0]]
    return {"tackle": BL.FOOTPASS_MAP[7][1], "block": BL.FOOTPASS_MAP[8][1],
            "BLOCK_completa": BLOQ in BL.FOOTPASS_COMPLETE, "TACKLE_completa": ENTR in BL.FOOTPASS_COMPLETE,
            "permitidas_fila_ANY": fila_ev, "peso_fila_ANY": float(w[50]), "permitidas_fila_fondo": fila_fondo,
            "SOCCERTRACK_COMPLETE_tiene_BLOCK": BLOQ in BL.SOCCERTRACK_COMPLETE,
            "SOCCERTRACK_COMPLETE_tiene_TACKLE": ENTR in BL.SOCCERTRACK_COMPLETE}


def medidas_h5(cj, ps, c, filtro=None, neg=None) -> dict | None:
    ev = [(gi, j, t) for gi, cc, j, t in cj.events if cc == c and (filtro is None or filtro(gi, cc, j))]
    if not ev:
        return None
    vm, _ = vocab_de(cj, ps)
    vals = [float(ps[gi].window_max(t)[ps[gi].classes.index(c)]) for gi, j, t in ev]
    gan = [ganadora(ps[gi], t, vm)[0] == c for gi, j, t in ev]
    return {"n": len(ev), "mediana": mediana(vals), "media": media(vals), "visto": media([v >= 0.2 for v in vals]),
            "p99_fondo": p99_fondo_clase(cj, ps, c), "auc": RC.auc(vals, neg[c]) if neg is not None else None,
            "ganadora_ok": media(gan)}


def h5() -> dict:
    codigo = comprobar_codigo_h5()
    mues = muestreo_esperado()
    mixes = {}
    for m in H5_VARIANTES:
        f = MODELOS_DIR / m / "args.json"
        if f.exists():
            a = json.loads(f.read_text())
            mixes[m] = {**mezcla(f), "_epocas": a["epochs"], "_clips": a["clips_per_epoch"], "_p_event": a["p_event"]}
    esperados = {}
    for m, mx in mixes.items():
        nclip = mx["_epocas"] * mx["_clips"] * mx["_p_event"]
        e = Counter()
        for src in ("footpass", "snbas", "soccertrack"):
            for et, q in mues[src]["p"].items():
                e[et] += nclip * mx.get(src, 0.0) * q
        esperados[m] = {"BLOCK": e[BLOQ], "TACKLE": e[ENTR], "ANY": sum(v for k, v in e.items() if k.startswith("ANY")),
                        "clips_footpass": mx["_epocas"] * mx["_clips"] * mx.get("footpass", 0.0)}
    medidas = {}
    for ds, filtro, lab in (("efl_val", None, "Middlesbrough"), ("pcbas", "G1", "FOOTPASS G1"), ("efl_test", None, "Stoke + Reading")):
        cj = conj(ds)
        fil = (lambda gi, c, j, cj=cj: cj.vis.get((gi, c, j)) == "G1") if filtro else None
        for m in H5_VARIANTES:
            ps = pred(ds, m)
            if ps is None:
                continue
            neg, _, _ = RC.fondo(ps, cj.games, cj.spec, cj.con_caja)
            ev = evaluar(cj, ps)
            fila = {}
            for c in (BLOQ, ENTR):
                x = medidas_h5(cj, ps, c, fil, neg)
                if x is None:
                    continue
                th = umbral_por_clase(cj, ps, c) if filtro is None else None
                x["thr_propio"] = th
                x["f1_propio"] = R.micro_f1(R.counts_at(cj.games, ps, [c], th), [c])[2] if filtro is None else None
                x["f1_global"] = ev["per"][c][2] if filtro is None else None
                fila[c] = x
            fila["macro"] = ev["macro"] if filtro is None else None
            medidas[(lab, m)] = fila
        olvidar(PRINC, T3 + [ADAB, ADAS])

    def ratio(lab, m, c, key="mediana"):
        a, b = medidas.get((lab, m), {}).get(c), medidas.get((lab, C2), {}).get(c)
        return (a[key] / b[key]) if a and b and b[key] else None
    crit = {lab: {c: {"tv3": ratio(lab, TV3, c), "bas": ratio(lab, TV3B, c)} for c in (BLOQ, ENTR)}
            for lab in ("Middlesbrough", "FOOTPASS G1", "Stoke + Reading")}
    mb = crit["Middlesbrough"][BLOQ]
    fg = crit["FOOTPASS G1"][BLOQ]
    if mb["tv3"] is not None and mb["bas"] is not None and mb["tv3"] <= 0.7 and mb["bas"] >= 0.9:
        ver = "confirmada"
    elif mb["bas"] is not None and mb["tv3"] is not None and mb["bas"] <= 0.7:
        ver = "refutada"
    else:
        ver = "no concluyente"
    # dosis: cuota de FOOTPASS y de SN-BAS frente a la mediana relativa del bloqueo
    dosis = []
    for m, mx in mixes.items():
        for lab in ("Middlesbrough", "FOOTPASS G1"):
            x = medidas.get((lab, m), {}).get(BLOQ)
            y = medidas.get((lab, m), {}).get(ENTR)
            if x:
                dosis.append({"modelo": m, "lab": lab, "fp": mx.get("footpass", 0.0), "snbas": mx.get("snbas", 0.0),
                              "st": mx.get("soccertrack", 0.0), "med_bloq": x["mediana"], "auc_bloq": x["auc"],
                              "med_entr": y["mediana"] if y else None, "auc_entr": y["auc"] if y else None,
                              "esp_bloq": esperados[m]["BLOCK"], "esp_entr": esperados[m]["TACKLE"]})
    corr_dosis = {}
    for lab in ("Middlesbrough", "FOOTPASS G1"):
        rows = [d for d in dosis if d["lab"] == lab and d["modelo"] not in ("SNB_tv2", "SNB_tv2_bas")]
        corr_dosis[lab] = {k: spearman([d[k] for d in rows], [d["med_bloq"] for d in rows]) for k in ("fp", "snbas", "esp_bloq")}
        corr_dosis[lab]["n"] = len(rows)
    md = ["**Lo que la hipótesis atribuye al código, ejecutado** (`build_labels.py` y `fase1_data.clip_targets` con un evento "
          "ANY de FOOTPASS en un clip de prueba):",
          f"- tackle → {codigo['tackle']}, block → {codigo['block']}; bloqueo y entrada en FOOTPASS_COMPLETE: "
          f"{'sí' if codigo['BLOCK_completa'] and codigo['TACKLE_completa'] else 'no'}.",
          f"- Fila de un evento ANY: clases permitidas = {', '.join(codigo['permitidas_fila_ANY'])} (todas las de balón, sin "
          f"el fondo), peso {num(codigo['peso_fila_ANY'], 0)}: enseña «hay acción», no cuál; el bloqueo y la entrada no se "
          "castigan ahí, pero tampoco se piden.",
          f"- Fila de fondo de FOOTPASS: permitidas = {', '.join(codigo['permitidas_fila_fondo'])}: toda masa en bloqueo o "
          "entrada se castiga. En las filas de los demás eventos de FOOTPASS solo se permiten sus objetivos, así que también se "
          "castigan. En las filas ANY, −log Σ p_c sobre las 12 clases sube todas las de balón en proporción a la masa que ya "
          "tienen, sin cambiar el reparto entre ellas. Confirmado: desde FOOTPASS, bloqueo y entrada nunca ganan cuota frente "
          "a las demás clases y se castigan en todas las demás filas.",
          f"- SoccerTrack sí los declara completos y los anota (positivos): bloqueo "
          f"{'sí' if codigo['SOCCERTRACK_COMPLETE_tiene_BLOCK'] else 'no'}, entrada {'sí' if codigo['SOCCERTRACK_COMPLETE_tiene_TACKLE'] else 'no'} "
          f"en SOCCERTRACK_COMPLETE; train tiene {mues['soccertrack']['n'].get(BLOQ, 0)} bloqueos y {mues['soccertrack']['n'].get(ENTR, 0)} "
          f"entradas, frente a {mues['snbas']['n'].get(BLOQ, 0)} y {mues['snbas']['n'].get(ENTR, 0)} de SN-BAS train.",
          f"- Muestreo (emulado sobre las etiquetas train): los ANY de FOOTPASS ({sum(v for k, v in mues['footpass']['n'].items() if k.startswith('ANY'))} "
          f"eventos) comparten la clave de frecuencia del pase (`bas1`, {mues['footpass']['freq_clave'].get('bas1', 0)} eventos), así que se "
          "muestrean como un pase más.",
          "", "Clips centrados en un evento esperados en el entrenamiento (épocas × clips × p_event × cuota de la fuente × "
          "probabilidad del evento en el muestreo):"]
    rows = [[m, num(mixes[m].get("footpass", 0), 2), num(mixes[m].get("snbas", 0), 2), num(mixes[m].get("soccertrack", 0), 2),
             num(esperados[m]["BLOCK"], 0), num(esperados[m]["TACKLE"], 0), num(esperados[m]["ANY"], 0),
             num(esperados[m]["clips_footpass"], 0)] for m in mixes]
    md.append(tabla(["Modelo", "FOOTPASS", "SN-BAS", "SoccerTrack", "Clips en bloqueo", "Clips en entrada",
                     "Clips en ANY (FOOTPASS)", "Clips de FOOTPASS (negativos)"], rows))
    md.append("")
    md.append("**Medidas.** Para los bloqueos y entradas verdaderos: mediana del máximo de su clase a ±0,5 s (y la razón frente a "
              "challenge2), % con ≥ 0,2, percentil 99 de p_c en filas a más de 1,5 s de cualquier verdad de esa clase (nivel de "
              "fondo), AUC frente a las filas de fondo de radiografia_clases, % con la ganadora correcta y F1 de la clase al "
              "umbral propio (oráculo). Middlesbrough: n = 28 bloqueos y 12 entradas; FOOTPASS G1: 61 y 16; Stoke + Reading: "
              "67 y 28 (n < 30 en las entradas: orienta).")
    for lab in ("Middlesbrough", "FOOTPASS G1", "Stoke + Reading"):
        rows = []
        for m in H5_VARIANTES:
            f = medidas.get((lab, m))
            if not f:
                continue
            cells = []
            for c in (BLOQ, ENTR):
                x = f.get(c)
                if not x:
                    cells += ["—"] * 2
                    continue
                r = ratio(lab, m, c)
                cells.append(f"{num(x['mediana'], 3)} (×{num(r, 2)}) · {pc(x['visto'])} % · {num(x['p99_fondo'], 3)} · "
                             f"{num(x['auc'], 3)} · {pc(x['ganadora_ok'])} %")
                cells.append(pc(x["f1_propio"]) if x["f1_propio"] is not None else "—")
            rows.append([m, *cells, pc(f["macro"], 1) if f.get("macro") is not None else "—"])
        md.append("")
        md.append(f"{lab} (n = " + " / ".join(str((medidas.get((lab, C2), {}).get(c) or {}).get("n", 0)) for c in (BLOQ, ENTR)) + "):")
        md.append(tabla(["Modelo", "Bloqueo: mediana (×c2) · ≥ 0,2 · p99 fondo · AUC · ganadora ok", "F1 propio bloqueo",
                         "Entrada: lo mismo", "F1 propio entrada", "Macro"], rows))
    md.append("")
    md.append("Dosis (variantes de la misma receta con otras cuotas; SNB_tv2 / SNB_tv2_bas fuera porque llevan el signo del "
              "desplazamiento cambiado). ρ de Spearman de la mediana del bloqueo con la cuota de FOOTPASS, con la de SN-BAS y "
              "con los clips de bloqueo esperados: " + "; ".join(
                  f"{lab} (n = {v['n']}): FOOTPASS {num(v['fp'][0], 2)}, SN-BAS {num(v['snbas'][0], 2)}, clips {num(v['esp_bloq'][0], 2)}"
                  for lab, v in corr_dosis.items()) + ".")
    resumen = ("bloqueo, mediana frente a challenge2: Middlesbrough SNB_tv3 ×" + num(mb["tv3"], 2) + " y SNB_tv3_bas ×"
               + num(mb["bas"], 2) + "; FOOTPASS G1 ×" + num(fg["tv3"], 2) + " y ×" + num(fg["bas"], 2) + "; entrada Middlesbrough ×"
               + num(crit["Middlesbrough"][ENTR]["tv3"], 2) + " y ×" + num(crit["Middlesbrough"][ENTR]["bas"], 2))
    return {"veredicto": ver, "resumen": resumen, "md": md,
            "datos": {"codigo": codigo, "muestreo": {k: {"n": v["n"], "p": v["p"]} for k, v in mues.items()},
                      "mezclas": mixes, "esperados": esperados,
                      "medidas": {f"{lab}|{m}": v for (lab, m), v in medidas.items()}, "criterio": crit,
                      "dosis": dosis, "corr_dosis": corr_dosis}}


# ----------------------------------------------------------------------------- TD-H6
def h6() -> dict:
    ds = "efl_val"
    cj = conj(ds)
    g = cj.games[0]
    modelos = [C2, TV3, PANO, ADAB, ADAS]
    clases = ["OUT", "THROW IN", "PASS"]
    edges = [-1.5, -0.96, -0.64, -0.32, -0.16, 0.16, 0.32, 0.64, 0.96, 1.5]
    res, perfiles = {}, {}
    for m in modelos:
        ps = pred(ds, m)
        if ps is None:
            continue
        p = ps[0]
        s = p.raw.sum(1)
        vac = s < VACIA
        n = len(s)
        d = intermedio(ds, m)
        for c in clases:
            pk = p.peaks.get(c, [])
            tp_ = np.array([t for t, _ in pk])
            sc = np.array([x for _, x in pk])
            dts, aes, prof = [], [], []
            for j, t in enumerate(g.gt.get(c, [])):
                msk = np.abs(tp_ - t) <= 1.5 if len(tp_) else np.zeros(0, bool)
                if msk.any():
                    i = np.flatnonzero(msk)[int(sc[msk].argmax())]
                    dts.append(float(tp_[i] - t))
                r = p.row(t)
                aes.append(int(vac[max(r - RADIO, 0): min(r + RADIO + 1, n)].sum()))
                if 8 <= r < n - 8:
                    prof.append(s[r - 8: r + 9])
            dts = np.array(dts)
            cats = Counter(d["ev"][(0, c, j)]["cat"] for j in range(len(g.gt.get(c, [])))) if d else Counter()
            res[(m, c)] = {"n": len(g.gt.get(c, [])), "con_pico": len(dts),
                           "fuera_032": float((np.abs(dts) > 0.32 + 1e-9).mean()) if len(dts) else None,
                           "dt_mediana": float(np.median(dts)) if len(dts) else None,
                           "absdt_mediana": float(np.median(np.abs(dts))) if len(dts) else None,
                           "hist": np.histogram(dts, bins=edges)[0].tolist() if len(dts) else None,
                           "a_e": media(aes), "a_e_mediana": mediana(aes),
                           "a_e_ge2": media([a >= 2 for a in aes]), "cats": dict(cats)}
            if prof and m in T3:
                perfiles[(m, c)] = np.mean(prof, 0).tolist()
    crit = {}
    for m in T3:
        o, pa = res[(m, "OUT")], res[(m, "PASS")]
        crit[m] = {"fuera_032": o["fuera_032"], "ratio_ae": o["a_e"] / pa["a_e"] if pa["a_e"] else None}
    conf = [m for m in T3 if crit[m]["fuera_032"] >= 0.3 and crit[m]["ratio_ae"] <= 0.5]
    igual = [m for m in T3 if 0.8 <= crit[m]["ratio_ae"] <= 1.25]
    ver = "confirmada" if len(conf) >= 2 else "refutada" if len(igual) >= 2 else "no concluyente"
    md = ["Middlesbrough (75 fueras, 54 saques de banda, 585 pases). Mejor pico = el de más confianza de su clase (todos los "
          "picos ≥ 0,01 tras el NMS suave) a ±1,5 s de cada evento; Δt = pico − verdad. a_e = filas vaciadas a ±4 filas. "
          "AdaSpot no tiene desplazamiento: sirve de control de cuánto de la dispersión es del instante anotado.", ""]
    rows = []
    for m in modelos:
        for c in clases:
            x = res.get((m, c))
            if not x:
                continue
            rows.append([corto(m), es(c), x["n"], x["con_pico"], pc(x["fuera_032"]), num(x["dt_mediana"], 2, True),
                         num(x["absdt_mediana"], 2), " ".join(str(v) for v in x["hist"]) if x["hist"] else "—",
                         num(x["a_e"], 2) if m in T3 else "—", pc(x["a_e_ge2"]) if m in T3 else "—",
                         ", ".join(f"{k} {v}" for k, v in sorted(x["cats"].items(), key=lambda kv: -kv[1]) if k != "acierto")])
    md.append(tabla(["Modelo", "Clase", "n", "Con pico a ±1,5 s", "|Δt| > 0,32 s %", "Δt mediano (s)", "|Δt| mediano (s)",
                     "Histograma de Δt (bordes " + " ".join(num(e, 2) for e in edges) + ")", "a_e medio", "a_e ≥ 2 %",
                     "Fallos al umbral global (radiografía)"], rows))
    md.append("")
    md.append("Perfil medio de la suma de fila de −8 a +8 filas alrededor de la verdad (fila 0 = la del evento):")
    rows = []
    for (m, c), v in perfiles.items():
        rows.append([corto(m), es(c)] + [num(x, 2) for x in v])
    md.append(tabla(["Modelo", "Clase"] + [str(k) for k in range(-8, 9)], rows))
    resumen = "; ".join(f"{corto(m)}: fueras con |Δt| > 0,32 s {pc(crit[m]['fuera_032'])} % (pases "
                        f"{pc(res[(m, 'PASS')]['fuera_032'])} %), a_e fuera/pase = {num(crit[m]['ratio_ae'], 2)}" for m in T3)
    resumen += f"; AdaSpot-b (sin desplazamiento): fueras {pc(res[(ADAB, 'OUT')]['fuera_032'])} %"
    return {"veredicto": ver, "resumen": resumen, "md": md,
            "datos": {"res": {f"{m}|{c}": v for (m, c), v in res.items()}, "perfiles": {f"{m}|{c}": v for (m, c), v in perfiles.items()},
                      "criterio": crit}}


# ----------------------------------------------------------------------------- TD-H7
def cajas_h5() -> dict:
    """(partido, fotograma) → (roi_x, roi_y, roi_w, roi_h) del ejecutor de cada evento del h5 de val (píxeles, 1920 × 1080)."""
    import h5py
    out = {}
    with h5py.File(V.H5, "r") as f:
        for k in f.keys():
            a = f[k][:]
            gname = k.rsplit("_", 1)[0]
            for row in a[a[:, 13] > 0]:
                out[(gname, int(row[0]))] = row[9:13].astype(float)
    return out


def caja_evento(cajas, partido, t):
    fr = round(t * V.FPS)
    for d in (0, -1, 1, -2, 2):
        if (partido, fr + d) in cajas:
            return cajas[(partido, fr + d)]
    return None


def h7() -> dict:
    modelos = [C2, TV3, ADAB, PANO, ADAS]
    grupos_y = ("arriba", "centro", "abajo")
    filas, valid = [], {}
    cajas = cajas_h5()
    for ds in ("efl_val", "pcbas"):
        cj = conj(ds)
        clases = [c for c in ("PASS", "DRIVE", "HEADER", "HIGH PASS") if c in cj.vocab]
        rois = []
        for g in cj.games:
            z = np.load(g.stem.with_name(f"{g.stem.name}.tdeed.{ADAB}.npz"))
            rois.append((z["roi_used"].astype(float), int(z["stride"]), float(z["fps"])))
        info = {}
        for gi, c, j, t in cj.events:
            if c not in clases:
                continue
            roi, st, fps = rois[gi]
            r = int(round(t * fps / st))
            if r >= len(roi) or (roi[r] == 0).all():
                continue
            y, x = roi[r]
            e = {"clase": c, "t": float(t), "y": y, "x": x, "gy": 0 if y < 1 / 3 else 1 if y < 2 / 3 else 2,
                 "gx": 0 if abs(x - 0.5) < 1 / 6 else 1 if abs(x - 0.5) < 1 / 3 else 2}
            if ds == "pcbas" and cj.vis.get((gi, c, j)) == "G1":
                b = caja_evento(cajas, cj.games[gi].name, t)
                if b is not None and np.isfinite(b).all() and b[3] > 0:
                    e["by"] = (b[1] + b[3] / 2) / 1080.0
                    e["bx"] = (b[0] + b[2] / 2) / 1920.0
                    e["bh"] = float(b[3])
            info[(gi, c, j)] = e
        if ds == "pcbas":
            con = [e for e in info.values() if "by" in e]
            valid = {"n": len(con), "rho_y": spearman([e["y"] for e in con], [e["by"] for e in con]),
                     "rho_x": spearman([e["x"] for e in con], [e["bx"] for e in con]),
                     "mad_y": mediana([abs(e["y"] - e["by"]) for e in con]), "mad_x": mediana([abs(e["x"] - e["bx"]) for e in con])}
            hs = np.array([e["bh"] for e in con])
            q1, q2 = np.percentile(hs, [100 / 3, 200 / 3])
            for e in con:
                e["gh"] = 0 if e["bh"] < q1 else 1 if e["bh"] < q2 else 2
                e["gby"] = 0 if e["by"] < 1 / 3 else 1 if e["by"] < 2 / 3 else 2
            valid["terciles_altura_px"] = (float(q1), float(q2))
            # terciles de altura DENTRO de cada partido: cada partido tiene su zoom de cámara, y el partido ya cambia el recall
            alturas = defaultdict(list)
            for (gi, c, j), e in info.items():
                if "bh" in e:
                    alturas[gi].append(e["bh"])
            cortes = {gi: np.percentile(v, [100 / 3, 200 / 3]) for gi, v in alturas.items()}
            for (gi, c, j), e in info.items():
                if "bh" in e:
                    a_, b_ = cortes[gi]
                    e["ghp"] = 0 if e["bh"] < a_ else 1 if e["bh"] < b_ else 2
                e["partido"] = cj.games[gi].name
            valid["altura_mediana_por_partido"] = {cj.games[gi].name: float(np.median(v)) for gi, v in alturas.items()}
        for m in modelos:
            ps = pred(ds, m)
            if ps is None:
                continue
            ev = evaluar(cj, ps)
            hit, _ = emparejar(cj, ps, ev["vocab"], ev["thr"])
            for k, e in info.items():
                gi, c, j = k
                p = ps[gi]
                filas.append({"ds": ds, "modelo": m, **e, "hit": hit[k] >= 0,
                              "evid": float(p.window_max(e["t"])[p.classes.index(c)])})

    def agrupa(rows, key, ng=3):
        out = []
        for k in range(ng):
            x = [r for r in rows if r.get(key) == k]
            out.append({"n": len(x), "recall": media([r["hit"] for r in x]), "evid": mediana([r["evid"] for r in x])})
        return out
    tabla_g = {}
    for ds in ("efl_val", "pcbas"):
        for m in modelos:
            rows = [r for r in filas if r["ds"] == ds and r["modelo"] == m]
            if not rows:
                continue
            gy = agrupa(rows, "gy")
            arriba = gy[0]["recall"]
            resto = media([r["hit"] for r in rows if r["gy"] in (1, 2)])
            tabla_g[(ds, m, "roi_y")] = {"grupos": gy, "brecha": (arriba - resto) if arriba is not None and resto is not None else None}
            tabla_g[(ds, m, "roi_x")] = {"grupos": agrupa(rows, "gx")}
            if ds == "pcbas":
                rb = [r for r in rows if "gh" in r]
                gby = agrupa(rb, "gby")
                tabla_g[(ds, m, "caja_y")] = {"grupos": gby, "brecha": (gby[0]["recall"] - media([r["hit"] for r in rb if r["gby"] in (1, 2)]))
                                              if gby[0]["recall"] is not None else None}
                gh = agrupa(rb, "gh")
                tabla_g[(ds, m, "caja_altura")] = {"grupos": gh, "brecha": (gh[0]["recall"] - media([r["hit"] for r in rb if r["gh"] in (1, 2)]))}
                ghp = agrupa(rb, "ghp")
                tabla_g[(ds, m, "caja_altura_partido")] = {"grupos": ghp, "brecha": (ghp[0]["recall"] - media([r["hit"] for r in rb if r["ghp"] in (1, 2)]))}
                gaps = []
                for gname in sorted({r["partido"] for r in rb}):
                    rg = [r for r in rb if r["partido"] == gname]
                    top = [r["hit"] for r in rg if r["gby"] == 0]
                    rest = [r["hit"] for r in rg if r["gby"] in (1, 2)]
                    if top and rest:
                        gaps.append((len(top), media(top) - media(rest)))
                tabla_g[(ds, m, "caja_y_partido")] = {"brecha": sum(n * g for n, g in gaps) / sum(n for n, _ in gaps) if gaps else None,
                                                      "por_partido": gaps}
                tabla_g[(ds, m, "por_partido")] = {gname: {"n": sum(r["partido"] == gname for r in rb),
                                                           "recall": media([r["hit"] for r in rb if r["partido"] == gname])}
                                                   for gname in sorted({r["partido"] for r in rb})}
    crit = {}
    for ds in ("efl_val", "pcbas"):
        crit[ds] = {m: tabla_g[(ds, m, "roi_y")]["brecha"] for m in (C2, TV3, ADAB) if (ds, m, "roi_y") in tabla_g}
    conf = [ds for ds in crit if crit[ds][C2] <= -0.08 and crit[ds][ADAB] >= -0.03]
    plano = [ds for ds in crit if abs(crit[ds][C2]) <= 0.03]
    # adaptación: posición real (caja del ejecutor, FOOTPASS G1) y brechas dentro de cada partido; «plano» = ±3 puntos
    plano_caja = all(abs(round(100 * tabla_g[("pcbas", m, "caja_y_partido")]["brecha"])) <= 3
                     and tabla_g[("pcbas", m, "caja_altura_partido")]["brecha"] >= -0.03 for m in (C2, TV3))
    crit["caja_dentro_de_partido"] = {m: {"arriba": tabla_g[("pcbas", m, "caja_y_partido")]["brecha"],
                                          "pequeno": tabla_g[("pcbas", m, "caja_altura_partido")]["brecha"]} for m in modelos
                                      if ("pcbas", m, "caja_y_partido") in tabla_g}
    ver = ("confirmada" if len(conf) == 2 else "refutada" if len(plano) == 2 or plano_caja else "no concluyente")
    md = ["Posición aproximada del balón = `roi_used` (centro (y, x) normalizado del recorte de alta resolución) de la caché de "
          "AdaSpot-b en la fila de cada evento; clases pase, conducción, cabezazo y pase alto (este solo en Middlesbrough). "
          "Tercios de y: arriba < 1/3 (lado lejano), centro, abajo ≥ 2/3; |x − 0,5|: < 1/6, 1/6-1/3, ≥ 1/3. Celda = recall al "
          "umbral global del modelo · evidencia mediana (máximo de su clase a ±0,5 s), con n. Brecha = recall arriba − recall "
          "de los dos tercios de abajo juntos.", ""]
    for ds in ("efl_val", "pcbas"):
        rows = []
        for m in modelos:
            x = tabla_g.get((ds, m, "roi_y"))
            if not x:
                continue
            gx = tabla_g[(ds, m, "roi_x")]["grupos"]
            rows.append([corto(m)] + [f"{pc(gr['recall'])} · {num(gr['evid'], 2)} ({gr['n']})" for gr in x["grupos"]]
                        + [pc(x["brecha"], 0, True)] + [f"{pc(gr['recall'])} ({gr['n']})" for gr in gx])
        md.append(f"{NOMBRE[ds]}:")
        md.append(tabla(["Modelo", "y arriba", "y centro", "y abajo", "Brecha arriba", "|x−0,5| < 1/6", "1/6-1/3", "≥ 1/3"], rows))
        md.append("")
    md.append(f"**Adaptación en FOOTPASS G1: la caja del ejecutor del h5** (posición real del jugador que hace la acción, en "
              f"vez de la RoI de AdaSpot). Validez de la RoI como aproximación: ρ(y RoI, y caja) = {num(valid['rho_y'][0], 2)}, "
              f"ρ(x RoI, x caja) = {num(valid['rho_x'][0], 2)}, |Δy| mediano {num(valid['mad_y'], 2)} y |Δx| mediano "
              f"{num(valid['mad_x'], 2)} (n = {valid['n']}). Terciles de altura de la caja: < {num(valid['terciles_altura_px'][0], 0)} px "
              f"(jugador pequeño o lejano), hasta {num(valid['terciles_altura_px'][1], 0)} px, y mayor.")
    rows = []
    for m in modelos:
        a = tabla_g.get(("pcbas", m, "caja_y"))
        b = tabla_g.get(("pcbas", m, "caja_altura"))
        if not a:
            continue
        rows.append([corto(m)] + [f"{pc(gr['recall'])} ({gr['n']})" for gr in a["grupos"]] + [pc(a["brecha"], 0, True)]
                    + [f"{pc(gr['recall'])} · {num(gr['evid'], 2)} ({gr['n']})" for gr in b["grupos"]] + [pc(b["brecha"], 0, True)])
    md.append(tabla(["Modelo", "Caja y arriba", "centro", "abajo", "Brecha arriba", "Jugador pequeño", "mediano", "grande",
                     "Brecha pequeño"], rows))
    md.append("")
    alt = valid["altura_mediana_por_partido"]
    md.append("Control del partido (cada partido tiene su zoom): altura mediana de la caja del ejecutor por partido = "
              + ", ".join(f"{g} {num(v, 0)} px" for g, v in alt.items()) + ". Recall en G1 por partido y por tercil de altura "
              "calculado dentro de cada partido:")
    rows = []
    for m in modelos:
        pp = tabla_g.get(("pcbas", m, "por_partido"))
        b = tabla_g.get(("pcbas", m, "caja_altura_partido"))
        if not pp:
            continue
        rows.append([corto(m)] + [f"{pc(pp[g]['recall'])} ({pp[g]['n']})" for g in alt]
                    + [f"{pc(gr['recall'])} ({gr['n']})" for gr in b["grupos"]] + [pc(b["brecha"], 0, True)])
    md.append(tabla(["Modelo"] + [f"Recall {g}" for g in alt] + ["Pequeño (en su partido)", "Mediano", "Grande",
                                                              "Brecha pequeño"], rows))
    md.append("")
    md.append("Brecha del tercio de arriba con la caja del ejecutor calculada dentro de cada partido (media de las brechas de "
              "cada partido ponderada por sus eventos de arriba): " + "; ".join(
                  f"{corto(m)} {pc(tabla_g[('pcbas', m, 'caja_y_partido')]['brecha'], 0, True)}" for m in modelos
                  if ('pcbas', m, 'caja_y_partido') in tabla_g) + ".")
    resumen = "; ".join(f"RoI en {NOMBRE[ds]}: brecha del tercio de arriba challenge2 {pc(crit[ds][C2], 0, True)}, SNB_tv3 "
                        f"{pc(crit[ds][TV3], 0, True)}, AdaSpot-b {pc(crit[ds][ADAB], 0, True)} puntos" for ds in ("efl_val", "pcbas"))
    cd = crit["caja_dentro_de_partido"]
    resumen += ("; caja del ejecutor dentro de cada partido (FOOTPASS G1): arriba challenge2 " + pc(cd[C2]["arriba"], 0, True)
                + ", SNB_tv3 " + pc(cd[TV3]["arriba"], 0, True) + ", AdaSpot-b " + pc(cd[ADAB]["arriba"], 0, True)
                + "; jugador pequeño challenge2 " + pc(cd[C2]["pequeno"], 0, True) + ", SNB_tv3 " + pc(cd[TV3]["pequeno"], 0, True)
                + ", AdaSpot-b " + pc(cd[ADAB]["pequeno"], 0, True))
    return {"veredicto": ver, "resumen": resumen, "md": md,
            "datos": {"grupos": {f"{ds}|{m}|{k}": v for (ds, m, k), v in tabla_g.items()}, "validez_roi": valid, "criterio": crit}}


# ----------------------------------------------------------------------------- TD-H8
def h8() -> dict:
    sets = {"efl_val": ["HIGH PASS", "CROSS", "SHOT", "PASS", "DRIVE"], "pcbas": ["CROSS", "SHOT", "PASS", "DRIVE"]}
    vuelo = {"HIGH PASS", "CROSS", "SHOT"}
    res = []
    for m in (C2, TV3):
        datos = defaultdict(list)
        for ds, clases in sets.items():
            cj = conj(ds)
            ps = pred(ds, m)
            vm, _ = vocab_de(cj, ps)
            vacs = [p.raw.sum(1) < VACIA for p in ps]
            for gi, c, j, t in cj.events:
                if c not in clases:
                    continue
                p = ps[gi]
                v = vacs[gi]
                r = p.row(t)
                vp = int(v[r + 1: min(r + 5, len(v))].sum())
                vn = int(v[max(r - 4, 0): r].sum())
                win = ganadora(p, t, vm)[0]
                if win != NADA:          # sin ninguna clase ≥ 0,05 no hay tipo que juzgar
                    datos[(ds, c)].append((win == c, vp, vn))
        for c in ("HIGH PASS", "CROSS", "SHOT", "PASS", "DRIVE"):
            unidades = [(ds,) for ds in sets if (ds, c) in datos]
            for ds in [u[0] for u in unidades]:
                x = datos[(ds, c)]
                bien, mal = [e for e in x if e[0]], [e for e in x if not e[0]]
                junto = min(len(bien), len(mal)) < 20 and len(unidades) > 1
                res.append(fila_h8(m, ds, c, bien, mal, vuelo))
                res[-1]["agrupar"] = junto
            if len(unidades) > 1:
                x = [e for ds in sets for e in datos.get((ds, c), [])]
                res.append(fila_h8(m, "juntos", c, [e for e in x if e[0]], [e for e in x if not e[0]], vuelo))
    # criterio: por clase de vuelo, la fila que corresponde (juntos si algún grupo < 20)
    decid = []
    for m in (C2, TV3):
        for c in ("HIGH PASS", "CROSS", "SHOT", "PASS", "DRIVE"):
            rows = [r for r in res if r["modelo"] == m and r["clase"] == c]
            usa = [r for r in rows if r["ds"] == "juntos"] if any(r.get("agrupar") for r in rows) else [r for r in rows if r["ds"] != "juntos"]
            decid += usa
    vu = [r for r in decid if r["clase"] in vuelo and r["n_mal"] >= 5]
    ctrl = [r for r in decid if r["clase"] not in vuelo]
    conf = [r for r in vu if r["dif_vmas"] is not None and r["dif_vmas"] <= -1 and r["p_vmas"] is not None and r["p_vmas"] < 0.01]
    ctrl_ok = all(r["p_vmas"] is None or r["p_vmas"] >= 0.01 for r in ctrl)
    sin_dif = [r for r in vu if r["p_vmas"] is None or r["p_vmas"] >= 0.05]
    ver = ("confirmada" if conf and len(conf) > len(vu) / 2 and ctrl_ok else
           "refutada" if len(sin_dif) > len(vu) / 2 else "no concluyente")
    md = ["v+ = filas vaciadas (suma < 0,45) en +1…+4 filas tras la fila de la verdad; v− = lo mismo en −4…−1. «Bien tipado» = "
          "la ganadora a ±0,5 s es su clase. Mann-Whitney bilateral de v+ y de v+ − v− entre bien y mal tipados. Si un grupo "
          "baja de 20, la fila que decide es la de Middlesbrough y FOOTPASS juntos (marcada «juntos»).", ""]
    rows = []
    for r in res:
        rows.append([corto(r["modelo"]), NOMBRE.get(r["ds"], r["ds"]), es(r["clase"]), f"{r['n_bien']} / {r['n_mal']}",
                     f"{num(r['vmas_bien'], 2)} / {num(r['vmas_mal'], 2)}", num(r["dif_vmas"], 2, True), pval(r["p_vmas"]),
                     f"{num(r['dd_bien'], 2)} / {num(r['dd_mal'], 2)}", pval(r["p_dd"]),
                     f"{num(r['vmenos_bien'], 2)} / {num(r['vmenos_mal'], 2)}"])
    md.append(tabla(["Modelo", "Conjunto", "Clase", "n bien / mal", "v+ medio bien / mal", "Δ v+ (mal − bien)", "p v+",
                     "v+ − v− medio bien / mal", "p (v+ − v−)", "v− medio bien / mal"], rows))
    resumen = "; ".join(f"{corto(r['modelo'])} {es(r['clase'])} ({NOMBRE.get(r['ds'], r['ds'])}): Δv+ {num(r['dif_vmas'], 2, True)} "
                        f"(p {pval(r['p_vmas'])}, n {r['n_bien']}/{r['n_mal']})" for r in vu)
    return {"veredicto": ver, "resumen": resumen, "md": md, "datos": {"filas": res, "deciden": decid}}


def fila_h8(m, ds, c, bien, mal, vuelo):
    vb, vm_ = [e[1] for e in bien], [e[1] for e in mal]
    db, dm = [e[1] - e[2] for e in bien], [e[1] - e[2] for e in mal]
    return {"modelo": m, "ds": ds, "clase": c, "vuelo": c in vuelo, "n_bien": len(bien), "n_mal": len(mal),
            "vmas_bien": media(vb), "vmas_mal": media(vm_), "dif_vmas": (media(vm_) - media(vb)) if vb and vm_ else None,
            "p_vmas": mw(vb, vm_), "dd_bien": media(db), "dd_mal": media(dm), "p_dd": mw(db, dm),
            "vmenos_bien": media([e[2] for e in bien]), "vmenos_mal": media([e[2] for e in mal])}


# ----------------------------------------------------------------------------- TD-H9
def desplazamientos(cj, ps, ev, paso=0.04):
    out = {}
    for sh in np.round(np.arange(-0.40, 0.4001, paso), 2):
        sh = 0.0 if abs(sh) < 1e-9 else float(sh)
        q = []
        for p in ps:
            x = R.Pred.__new__(R.Pred)
            x.peaks = {c: [(t + sh, s) for t, s in v] for c, v in p.peaks.items()}
            q.append(x)
        out[f"{sh:+.2f}"] = R.micro_f1(R.counts_at(cj.games, q, ev["common"], ev["thr"]), ev["common"])[2]
    best = max(out, key=out.get)
    return best, out[best] - out["+0.00"], out


def h9() -> dict:
    casos = (("vandalia", ["HEADER", "PASS"]), ("la_roca", ["HEADER", "PASS"]), ("efl_val", ["HEADER", "OUT", "PASS"]),
             ("pcbas", ["HEADER", "PASS"]))
    res, shifts = {}, {}
    for ds, clases in casos:
        cj = conj(ds)
        for m in T3:
            ps = pred(ds, m)
            ev = evaluar(cj, ps)
            hit, _ = emparejar(cj, ps, ev["vocab"], ev["thr"])
            for c in clases:
                evs = [(gi, j, t) for gi, cc, j, t in cj.events if cc == c]
                vals = [float(ps[gi].window_max(t)[ps[gi].classes.index(c)]) for gi, j, t in evs]
                gan = Counter(ganadora(ps[gi], t, ev["vocab"])[0] for gi, j, t in evs)
                sobre = {gi: [x for x in p.peaks.get(c, []) if x[1] >= ev["thr"]] for gi, p in enumerate(ps)}
                dts = [sobre[gi][hit[(gi, c, j)]][0] - t for gi, j, t in evs if hit[(gi, c, j)] >= 0]
                res[(ds, m, c)] = {"n": len(evs), "visto": media([v >= 0.2 for v in vals]),
                                   "recall": media([hit[(gi, c, j)] >= 0 for gi, j, t in evs]),
                                   "ganadoras": dict(gan.most_common(4)), "dt_mediano": mediana(dts), "n_dt": len(dts),
                                   "thr": ev["thr"]}
            b8 = desplazamientos(cj, ps, ev, 0.08)
            b4 = desplazamientos(cj, ps, ev, 0.04)
            shifts[(ds, m)] = {"mejor_008": b8[0], "ganancia_008": b8[1], "mejor_004": b4[0], "ganancia_004": b4[1]}
            d = intermedio(ds, m)
            if d is not None:
                shifts[(ds, m)]["radiografia"] = d["res"]["shift"]["best"]
    rows_l = leer_etiquetas()
    st, sb = rows_l[("soccertrack", "train")], rows_l[("snbas", "train")]
    codigo_pano = (R.ROOT / "scripts/shot_benchmark/tdeed_finetune.py").read_text()
    usa_repo = "ActionSpotDataset" in codigo_pano and "complete" not in codigo_pano
    crit = {}
    for ds in ("vandalia", "la_roca"):
        crit[ds] = {"dif_header": res[(ds, PANO, "HEADER")]["visto"] - res[(ds, C2, "HEADER")]["visto"],
                    "dif_pass": res[(ds, PANO, "PASS")]["visto"] - res[(ds, C2, "PASS")]["visto"],
                    "n_header": res[(ds, C2, "HEADER")]["n"]}
    # «PASS no cae»: el control no puede caer tanto como lo que se le exige al cabezazo (15 puntos)
    conf = all(crit[ds]["dif_header"] <= -0.15 and crit[ds]["dif_pass"] > -0.15 for ds in crit)
    igual = all(abs(crit[ds]["dif_header"]) < 0.05 for ds in crit)
    ver = "confirmada" if conf else "refutada" if igual else "no concluyente"
    md = [f"Datos de entrenamiento (de `etiquetas_resumen.md`, train): SoccerTrack tiene {st['HEADER']} cabezazos y "
          f"{st['OUT']} fueras frente a {st['PASS']} pases ({pc(float(st['HEADER']) / float(st['PASS']), 1)} % de cabezazos por "
          f"pase); SN-BAS train, {sb['HEADER']} cabezazos por {sb['PASS']} pases ({pc(float(sb['HEADER']) / float(sb['PASS']), 1)} %). "
          f"`tdeed_finetune.py` entrena con el `ActionSpotDataset` del repo y no declara clases completas: "
          f"{'sí, todas las filas sin evento son fondo para las 12 clases' if usa_repo else 'no se pudo confirmar'}. La "
          "carpeta `datasets/tdeed_pano` con las etiquetas exactas de SNB_pano1 ya no está en disco; se usan las de SoccerTrack train.", "",
          "Cabezazo (y pase de control, y fuera en Middlesbrough): % con su clase ≥ 0,2 a ±0,5 s («visto»), recall al umbral "
          "global del modelo, Δt mediano de los aciertos (pico − verdad) y las clases ganadoras crudas más frecuentes.", ""]
    rows = []
    for ds, clases in casos:
        for c in clases:
            for m in T3:
                x = res[(ds, m, c)]
                rows.append([NOMBRE[ds], es(c), corto(m), x["n"], pc(x["visto"]), pc(x["recall"]), num(x["dt_mediano"], 2, True),
                             ", ".join(f"{es(k)} {v}" for k, v in x["ganadoras"].items())])
    md.append(tabla(["Conjunto", "Clase", "Modelo", "n", "Visto %", "Recall %", "Δt mediano aciertos (s)", "Ganadoras crudas"], rows))
    md.append("")
    md.append("Mejor desplazamiento constante de todos los picos (F1 micro al umbral global; rejilla de 0,08 s como la radiografía "
              "y de 0,04 s): " + "; ".join(
                  f"{NOMBRE[ds]} {corto(m)} {shifts[(ds, m)]['mejor_008']} s ({pc(shifts[(ds, m)]['ganancia_008'], 1, True)}) / "
                  f"{shifts[(ds, m)]['mejor_004']} s ({pc(shifts[(ds, m)]['ganancia_004'], 1, True)})"
                  for ds, _ in casos for m in T3) + ".")
    resumen = "; ".join(f"{NOMBRE[ds]}: cabezazo visto SNB_pano1 {pc(res[(ds, PANO, 'HEADER')]['visto'])} % frente a challenge2 "
                        f"{pc(res[(ds, C2, 'HEADER')]['visto'])} % (n = {res[(ds, C2, 'HEADER')]['n']}), pase {pc(res[(ds, PANO, 'PASS')]['visto'])} "
                        f"frente a {pc(res[(ds, C2, 'PASS')]['visto'])} %" for ds, _ in casos)
    resumen += "; desplazamiento óptimo SNB_pano1: " + ", ".join(f"{NOMBRE[ds]} {shifts[(ds, PANO)]['mejor_004']} s" for ds, _ in casos)
    return {"veredicto": ver, "resumen": resumen, "md": md,
            "datos": {"res": {f"{ds}|{m}|{c}": v for (ds, m, c), v in res.items()},
                      "desplazamientos": {f"{ds}|{m}": v for (ds, m), v in shifts.items()}, "criterio": crit,
                      "entreno": {"soccertrack_train": st, "snbas_train": sb}, "pano_usa_ce_repo": usa_repo}}


# ----------------------------------------------------------------------------- TD-H10
def cambios_auditoria(partido: str) -> np.ndarray:
    import csv
    f = AUDITORIA / partido / "cambios.csv"
    ts = []
    for r in csv.DictReader(f.open()):
        if r["accion"] in ("añadir", "mover") and r["t_nuevo"]:
            ts.append(float(r["t_nuevo"]))
    return np.array(sorted(ts))


TRAMOS_TXT = {  # tramos con juego sin anotar (output/auditoria_gt/informe.md §3.4 punto 3 y §5 punto 5), minuto del vídeo
    "la_roca": [("10:30", "11:19"), ("13:28", "13:42"), ("28:51", "29:15"), ("37:02", "37:34"), ("41:22", "42:01"), ("45:05", "46:00")],
    "vandalia": [("50:50", "51:45")]}


def _mmss(x: str) -> float:
    m, s = x.split(":")
    return int(m) * 60 + float(s)


TRAMOS = {k: [(_mmss(a), _mmss(b)) for a, b in v] for k, v in TRAMOS_TXT.items()}


def contexto(ann, fp_t, tp_t, aud, excluir=()) -> dict:
    """Tiempo desde la anotación anterior, hasta la siguiente y hueco, para sobrantes (fp_t) y aciertos (tp_t: instante de su
    verdad, sin contarse a sí mismo); fuera los que caen en `excluir`."""
    ann = np.asarray(ann, float)
    dentro = lambda t: any(a <= t <= b for a, b in excluir)  # noqa: E731

    def ctx(t, propio):
        a = ann[np.abs(ann - t) > 1e-6] if propio else ann
        prev, nxt = a[a <= t], a[a > t]
        if not len(prev) or not len(nxt):
            return None
        return t - prev[-1], nxt[0] - t, nxt[0] - prev[-1]
    c_fp = [x for x in (ctx(t, False) for t in fp_t if not dentro(t)) if x]
    c_tp = [x for x in (ctx(t, True) for t in tp_t if not dentro(t)) if x]
    ks = {k: (float(stats.ks_2samp([x[i] for x in c_fp], [x[i] for x in c_tp]).pvalue) if len(c_fp) > 1 and len(c_tp) > 1 else None)
          for i, k in enumerate(("previo", "siguiente", "hueco"))}
    fp_in = [t for t in fp_t if not dentro(t)]
    return {"n_fp": len(c_fp), "n_tp": len(c_tp), "ks_p": ks,
            "fp_hueco_lt6": media([x[2] < 6 for x in c_fp]), "fp_hueco_gt10": media([x[2] > 10 for x in c_fp]),
            "tp_hueco_lt6": media([x[2] < 6 for x in c_tp]), "tp_hueco_gt10": media([x[2] > 10 for x in c_tp]),
            "fp_previo_med": mediana([x[0] for x in c_fp]), "tp_previo_med": mediana([x[0] for x in c_tp]),
            "fp_hueco_med": mediana([x[2] for x in c_fp]), "tp_hueco_med": mediana([x[2] for x in c_tp]),
            "fp_junto_a_cambio_auditoria": media([bool(len(aud)) and float(np.abs(aud - t).min()) <= 1.0 for t in fp_in])}


def h10() -> dict:
    filas, contextos = [], {}
    for m in T3:
        for ds in PRINC:
            cj = conj(ds)
            ps = pred(ds, m)
            ev = evaluar(cj, ps)
            thr = ev["thr"]
            hit, lista = emparejar(cj, ps, ["DRIVE"], thr)
            dr = sorted(((gi, t, s, j) for gi, c, t, s, j in lista), key=lambda x: (x[0], x[1]))
            inter = [b[1] - a[1] for a, b in zip(dr, dr[1:]) if a[0] == b[0]]
            fps_ = [x for x in dr if x[3] < 0]
            cerca = 0
            por_g = {gi: (np.array([x[1] for x in dr if x[0] == gi]), np.array([x[2] for x in dr if x[0] == gi]))
                     for gi in {x[0] for x in dr}}
            for gi, t, s, j in fps_:
                ts, ss = por_g[gi]
                lo, hi = np.searchsorted(ts, t - 2.0, "left"), np.searchsorted(ts, t + 2.0, "right")
                if (ss[lo:hi] > s).any():
                    cerca += 1
            n_tp0 = sum(1 for x in dr if x[3] >= 0)
            fila = {"modelo": m, "ds": ds, "thr": thr, "n_picos": len(dr), "n_fp": len(fps_), "n_tp": n_tp0,
                    "intervalo_mediano": mediana(inter), "intervalos_le2": media([x <= 2.0 for x in inter]),
                    "fp_junto_a_mas_alto": cerca / max(len(fps_), 1), "f1_drive": ev["per"]["DRIVE"][2],
                    "fp_h_drive": ev["cnt"]["DRIVE"][1] / cj.hours, "ventanas": {}}
            for w in (25, 37):
                psw = [nueva_pred(g, m, cj.merge_hp, ventanas={"DRIVE": w}) for g in cj.games]
                cnt = R.counts_at(cj.games, psw, ["DRIVE"], thr)["DRIVE"]
                f1w = prf(*cnt)[2]
                thr2 = float(max(R.GRID, key=lambda t: prf(*R.counts_at(cj.games, psw, ["DRIVE"], t)["DRIVE"])[2]))
                cnt2 = R.counts_at(cj.games, psw, ["DRIVE"], thr2)["DRIVE"]
                evw = evaluar(cj, psw, thr)
                fila["ventanas"][w] = {"df1": f1w - fila["f1_drive"], "dfp_h": cnt[1] / cj.hours - fila["fp_h_drive"],
                                       "aciertos_perdidos": (n_tp0 - cnt[0]) / max(n_tp0, 1), "dmicro": evw["micro"][2] - ev["micro"][2],
                                       "thr_drive": thr2, "df1_reopt": prf(*cnt2)[2] - fila["f1_drive"]}
            filas.append(fila)
            if ds in ("vandalia", "la_roca"):
                aud = cambios_auditoria(ds)
                gts = cj.games[0].gt.get("DRIVE", np.zeros(0))
                fp_t = [t for gi, t, s, j in fps_]
                tp_t = [float(gts[j]) for gi, t, s, j in dr if j >= 0]
                contextos[(m, ds, "original")] = contexto(cj.spec["anotadas"][0], fp_t, tp_t, aud)
                contextos[(m, ds, "sin tramos")] = contexto(cj.spec["anotadas"][0], fp_t, tp_t, aud, TRAMOS[ds])
                cjl = conj(ds + "_limpia")
                assert cjl.games[0].span == cj.games[0].span
                gl = cjl.games[0].gt.get("DRIVE", np.zeros(0))
                pk = [x for x in ps[0].peaks.get("DRIVE", []) if x[1] >= thr]
                gm, pm = R.match(gl, pk)
                dud = [tuple(w) for w in cjl.spec["wins"].get(0, [])]
                contextos[(m, ds, "verdad limpia")] = contexto(
                    cjl.spec["anotadas"][0], [t for (t, s), j in zip(pk, pm) if j < 0], [float(gl[j]) for j in range(len(gm)) if gm[j] >= 0],
                    aud, dud)
    trenes = [f for f in filas if f["fp_junto_a_mas_alto"] >= 0.3 and f["ventanas"][25]["df1"] >= 0.02
              and f["ventanas"][25]["aciertos_perdidos"] <= 0.03]
    orig = {k: v for k, v in contextos.items() if k[2] == "original"}
    ks_min = lambda v: min([x for x in v["ks_p"].values() if x is not None] or [1.0])  # noqa: E731
    incomp = [k for k, v in orig.items() if ks_min(v) > 0.05 and v["fp_hueco_lt6"] >= 0.6]
    aislados = [k for k, v in orig.items() if v["fp_hueco_gt10"] > v["fp_hueco_lt6"]]
    aislados_t = [f for f in filas if f["fp_junto_a_mas_alto"] < 0.3]
    ver_t = ("confirmada" if len(trenes) > len(filas) / 2 else
             "refutada" if not trenes and len(aislados_t) > len(filas) / 2 else "no concluyente")
    ver_i = "confirmada" if len(incomp) > len(orig) / 2 else "refutada" if len(aislados) > len(orig) / 2 else "no concluyente"
    ver = ver_t if ver_t == ver_i else "no concluyente"   # dos afirmaciones: si discrepan, el informe da las dos
    md = ["**Trenes de picos (1) y (2).** Picos de conducción ≥ umbral global; «junto a uno más alto» = sobrante con otro pico "
          "de conducción más alto a ≤ 2 s. Ventana de NMS suave propia para la conducción (25 y 37 filas; las demás clases "
          "siguen en 12), al mismo umbral global; «reopt.» = umbral propio de la conducción reoptimizado.", ""]
    rows = []
    for f in filas:
        w25, w37 = f["ventanas"][25], f["ventanas"][37]
        rows.append([corto(f["modelo"]), NOMBRE[f["ds"]], num(f["thr"], 2), f["n_picos"], f"{f['n_tp']} / {f['n_fp']}",
                     num(f["intervalo_mediano"], 2), pc(f["intervalos_le2"]), pc(f["fp_junto_a_mas_alto"]),
                     f"{pc(w25['df1'], 1, True)} / {pc(w37['df1'], 1, True)}", f"{pc(w25['aciertos_perdidos'], 1)} / {pc(w37['aciertos_perdidos'], 1)}",
                     f"{num(w25['dfp_h'], 0, True)} / {num(w37['dfp_h'], 0, True)}", f"{pc(w25['df1_reopt'], 1, True)} / {pc(w37['df1_reopt'], 1, True)}",
                     f"{pc(w25['dmicro'], 1, True)} / {pc(w37['dmicro'], 1, True)}"])
    md.append(tabla(["Modelo", "Conjunto", "Umbral", "Picos cond.", "Aciertos / sobrantes", "Intervalo mediano (s)",
                     "Intervalos ≤ 2 s %", "Sobrantes junto a uno más alto %", "ΔF1 cond. 25 / 37", "Aciertos perdidos 25 / 37 %",
                     "ΔFP/h cond. 25 / 37", "ΔF1 cond. reopt. 25 / 37", "ΔF1 micro 25 / 37"], rows))
    md.append("")
    md.append("**Verdad incompleta (3), solo amateur.** Para sobrantes y aciertos de conducción: tiempo desde la anotación "
              "anterior, hasta la siguiente y hueco entre las dos (todas las anotaciones del CSV, también faltas, saques y "
              "córneres; en los aciertos sin contar su propio evento). KS de dos muestras. «Junto a un cambio de la auditoría» = "
              "a ≤ 1 s de una acción añadida o movida en `output/auditoria_gt/<partido>/cambios.csv` (solo se revisó una muestra: "
              "cota inferior). Variantes: «original» = tu verdad (la prueba escrita); «sin tramos» = sin los sobrantes ni aciertos "
              "que caen en los tramos con juego sin anotar que lista la auditoría (`output/auditoria_gt/informe.md` §3.4 y §5: "
              "La Roca " + ", ".join(f"{a}-{b}" for a, b in TRAMOS_TXT["la_roca"]) + "; Vandalia "
              + ", ".join(f"{a}-{b}" for a, b in TRAMOS_TXT["vandalia"]) + "), porque allí un hueco largo no es una parada; «verdad "
              "limpia» = sobrantes y aciertos frente a `verdad_limpia.csv` al mismo umbral, sin los que caen en las ventanas de "
              "los dudosos.")
    rows = []
    for (m, ds, var), v in contextos.items():
        rows.append([corto(m), NOMBRE[ds], var, f"{v['n_tp']} / {v['n_fp']}", " · ".join(pval(v["ks_p"][k]) for k in ("previo", "siguiente", "hueco")),
                     f"{pc(v['fp_hueco_lt6'])} / {pc(v['tp_hueco_lt6'])}", f"{pc(v['fp_hueco_gt10'])} / {pc(v['tp_hueco_gt10'])}",
                     f"{num(v['fp_hueco_med'], 1)} / {num(v['tp_hueco_med'], 1)}", pc(v["fp_junto_a_cambio_auditoria"])])
    md.append(tabla(["Modelo", "Partido", "Verdad", "Aciertos / sobrantes", "KS p (anterior · siguiente · hueco)",
                     "Hueco < 6 s sobrantes / aciertos %", "Hueco > 10 s sobrantes / aciertos %", "Hueco mediano (s)",
                     "Sobrantes junto a un cambio de la auditoría %"], rows))
    resumen = (f"trenes: sobrantes de conducción junto a uno más alto a ≤ 2 s {pc(min(f['fp_junto_a_mas_alto'] for f in filas))}-"
               f"{pc(max(f['fp_junto_a_mas_alto'] for f in filas))} %, ΔF1 de la conducción con ventana 25 de "
               f"{pc(min(f['ventanas'][25]['df1'] for f in filas), 1, True)} a {pc(max(f['ventanas'][25]['df1'] for f in filas), 1, True)} puntos "
               f"(veredicto {ver_t}); verdad incompleta: sobrantes en huecos < 6 s "
               f"{pc(min(v['fp_hueco_lt6'] for v in orig.values()))}-{pc(max(v['fp_hueco_lt6'] for v in orig.values()))} %, KS p mínima "
               f"{pval(min(ks_min(v) for v in orig.values()))}-{pval(max(ks_min(v) for v in orig.values()))}, "
               f"sobrantes a ≤ 1 s de un cambio de la auditoría {pc(min(v['fp_junto_a_cambio_auditoria'] for v in orig.values()))}-"
               f"{pc(max(v['fp_junto_a_cambio_auditoria'] for v in orig.values()))} % (veredicto {ver_i})")
    return {"veredicto": ver, "veredicto_trenes": ver_t, "veredicto_verdad_incompleta": ver_i, "resumen": resumen, "md": md,
            "datos": {"filas": filas, "contextos": {f"{m}|{ds}|{v}": x for (m, ds, v), x in contextos.items()}}}


# ----------------------------------------------------------------------------- informe
# Adaptaciones de cada prueba y lectura del veredicto (texto escrito tras ver los datos; las cifras citadas salen de las
# tablas de su sección, que genera este mismo script).
LECTURAS: dict[str, dict[str, str]] = {
    "TD-H1": {
        "adaptacion": "Se usan las seis cachés T-DEED que nombra la hipótesis en los ocho conjuntos: 61 pares partido × modelo con "
                      "caché (SNB_pano1 no tiene Stoke + Reading; SNB_tv3_bas solo Middlesbrough y FOOTPASS; SNB_tv3L, ni EFL test ni "
                      "SoccerTrack; el 200MF, ni SoccerTrack ni Espanyol). El umbral propio y el F1 de cada partido son los de "
                      "`radiografia.analyse` (`res[\"games\"]`), recalculados aquí. «Por minuto» = ρ entre V y recall dentro de cada "
                      "partido. AdaSpot-b y -s entran como control: sin desplazamiento, V ≈ 0 por construcción.",
        "lectura": "La correlación bruta se cumple (ρ(V, umbral) = 0,82 en 61 pares; 0,81 solo en TV) y la sonda se reproduce "
                   "exacta (challenge2 en game_18 / 47 / 24: V < 0,45 = 0,48 / 0,91 / 6,56 %, umbral 0,15 / 0,25 / 0,45, F1 54 / "
                   "66 / 75). Pero V es sobre todo un síntoma de la confianza general del modelo en el partido: el percentil 99 de "
                   "«cualquier acción» predice el umbral igual o mejor (ρ = 0,85) y, controlándolo, el ρ parcial de V baja a 0,31 "
                   "(p 0,017; 0,23 en TV y 0,18 en los tres modelos principales, sin significación). AdaSpot, sin desplazamiento "
                   "(V ≤ 0,11 %), mueve su umbral propio de 0,02 a 0,35 con ρ(p99, umbral) = 0,96. Por evento, la brecha de recall "
                   "entre a_e ≥ 2 y a_e < 2 es grande pero no es propia de fuera de dominio: +25 en Middlesbrough y +20 en Stoke + "
                   "Reading (dominio de challenge2), +43 / +26 en game_18 / game_47, +38 / +35 en Vandalia / La Roca y +4 / +16 en "
                   "Mallorca / Espanyol (solo 13 y 57 eventos con a_e ≥ 2). Dentro de cada partido, los minutos con más filas "
                   "vaciadas tienen más recall en 60 de 61 pares partido × modelo (50 con p < 0,05). Cumple el criterio 1 (ρ ≥ 0,7), no el 3 (0,31 < 0,4) y el 2 "
                   "solo en parte (Mallorca +4 con n = 13); tampoco se cumple la refutación (0,31 > 0,2). Separar causa de síntoma "
                   "exige repuntuar con la salida cruda del desplazamiento (idea 5, GPU)."},
    "TD-H2": {
        "adaptacion": "Con el tope en 1 que pide la prueba, las curvas se saturan y el umbral óptimo se pega al borde de la rejilla "
                      "(0,95), así que se añade la misma suma sin tope dividida entre 2k + 1 (la media de las filas: mismo orden de los "
                      "picos, sin saturar). «ΔF1 ≤ 0» se lee con margen de ruido: ganancia material = ≥ +1 punto (el ruido entre dos "
                      "semillas de SNB_tv3 en §7.32 es de 0,8 de F1 en Middlesbrough y 1,2 en FOOTPASS). «El rango se reduce a la mitad» se mide como cociente máximo/mínimo en escala "
                      "logarítmica, sin umbrales censurados en 0,95 y solo donde la dispersión de partida es material (≥ ×1,5).",
        "lectura": "Con la suma con tope, las curvas se saturan: el umbral óptimo se va a 0,60-0,95 y el F1 micro cae en "
                   "11 de 12 casos con ±1 (hasta −19,8) y en los 12 con ±2 (−5,4 a −29,2); solo challenge2 en La Roca sube +0,5. "
                   "Recupera el 19-65 % de los «bajo el umbral» de Middlesbrough solo porque deja pasar mucho más (FP/h +227 a "
                   "+1.408). Sin el tope, el F1 micro se queda entre −0,7 y +0,9 en los 24 casos y recupera el 0-14 % de los «bajo "
                   "el umbral»: ningún caso llega a +1. La dispersión del umbral de challenge2 entre los partidos de FOOTPASS (0,15 "
                   "/ 0,45 / 0,25, ×3,0) no baja: ×3,3 y ×3,0 sin tope; con tope baja a ×1,9 y ×1,1 solo porque los umbrales se "
                   "pegan a 0,95. Solo SNB_pano1 en FOOTPASS la reduce a la mitad (×1,6 → ×1,2 con ±2), sin ganar F1 (−22,1 con "
                   "tope, −0,1 sin él). Los fallos «bajo el umbral» no son masa repartida en filas vecinas: al pico le falta altura."},
    "TD-H3": {
        "adaptacion": "«Candidatos ≥ umbral» = los picos que ya pasaron el NMS suave por clase y superan el umbral, que es lo que la "
                      "radiografía cuenta como sobrantes. El NMS entre clases se prueba al umbral global (orden por p) y al umbral propio "
                      "de cada clase (orden por p/umbral_c); además se vuelve a elegir el umbral global con el NMS puesto.",
        "lectura": "Casi no hay dobles de clase. Solo el 0,0-6,0 % de los sobrantes tiene a ±2 filas un pico más alto de otra clase, "
                   "por debajo del 5 % en 10 de los 12 modelo × conjunto (el 20 % que pedía la confirmación queda lejos). Las filas "
                   "con suma > 1,05 son el 0,10-0,99 % del tramo y las que tienen la segunda clase ≥ 0,2, el 0,47-2,87 %. El NMS "
                   "entre clases a ±2 filas mueve el F1 micro entre −0,7 y +0,4 puntos al umbral global y entre −0,5 y +0,4 con "
                   "el umbral reoptimizado; con el umbral propio de cada clase gana como mucho +0,8 y en SNB_pano1 Vandalia pierde "
                   "7,8 porque se lleva el 24 % de los aciertos. "
                   "El único par frecuente es conducción ↔ pase de challenge2 en FOOTPASS (30 + 20 sobrantes), su confusión ya "
                   "conocida. Los sobrantes «sobre otro evento» u «otra clase» de la radiografía no salen de dos clases altas en la "
                   "misma fila."},
    "TD-H4": {
        "adaptacion": "«Mal tipado» = la ganadora de la radiografía a ±0,5 s no es su clase (sin contar los eventos sin ninguna clase "
                      "≥ 0,05). El rango se mide en las dos filas que pide la prueba; los umbrales de 70 % y 40 % se aplican en la fila "
                      "del pico de «cualquier acción» (r2), que es donde se decide el tipo, y se da también la fila del máximo de su "
                      "clase (r1). π_c con +1 de Laplace; para SNB_tv3, la distribución de cada fuente pesada con su cuota en la receta; "
                      "para SNB_pano1, SoccerTrack train (`datasets/tdeed_pano` ya no está). τ se elige por F1 macro en Middlesbrough.",
        "lectura": "No es un problema de prior en general. En el pico de «cualquier acción», la clase verdadera de los 1.373 eventos raros "
                   "mal tipados es top-2 solo en el 27 % (challenge2 28 %, SNB_tv3 44 %, SNB_pano1 17 %); en la fila del máximo de "
                   "su clase, el 43 % (46 / 67 / 28 %). La ganadora le saca un margen mediano de 0,14 a 0,62. Para challenge2, el "
                   "ajuste de prior elegido en Middlesbrough (τ = 0,25, macro +2,4) empeora fuera: macro −1,1 / −1,8 / −2,1 en "
                   "FOOTPASS / Vandalia / La Roca. La excepción útil es SNB_tv3: con τ = 0,25 su macro sube +2,2 / +2,5 / +7,7 / "
                   "+4,6 (Middlesbrough / FOOTPASS / Vandalia / La Roca) con el micro entre −0,3 y +0,7, así que cumple el segundo "
                   "criterio en los cuatro conjuntos; gana bloqueo (+12 / +7) y entrada (+11 / +10) en TV y cabezazo y pase alto en "
                   "Vandalia (+18 / +17). Cuadra con TD-H5: la receta de SNB_tv3 rebajó las clases raras, y devolverles peso a "
                   "posteriori recupera parte. SNB_pano1 solo gana macro porque el cabezazo sale de cero (+32 a +57 puntos), a costa "
                   "del micro (−1,1 a −6,0)."},
    "TD-H5": {
        "adaptacion": "Además de Middlesbrough y Stoke + Reading, se mide en FOOTPASS G1 (lo pide la tarea) y se añaden las variantes "
                      "de la misma receta con otras cuotas y semillas (SNB_tv3_s1, SNB_tv3L, SNB_tv4a/b/c con dos semillas; SNB_tv2 y "
                      "SNB_tv2_bas llevan el signo del desplazamiento cambiado y quedan fuera de las correlaciones) y los clips de "
                      "bloqueo y entrada que muestrea cada receta (emulación del muestreador de `fase1_data.Corpus` sobre las etiquetas "
                      "train). La AUC usa las filas de fondo de radiografia_clases. n pequeño: 28 bloqueos y 12 entradas en "
                      "Middlesbrough.",
        "lectura": "Vale con la verdad de SN-BAS, con n pequeño. El código hace lo que dice la hipótesis: tackle y block de "
                   "FOOTPASS van a ANY (en su fila se permiten las 12 clases de balón, sin el fondo) y bloqueo y entrada están en "
                   "FOOTPASS_COMPLETE, así que en las filas de fondo y en las de los demás eventos de FOOTPASS su masa se castiga, y en "
                   "las filas ANY solo suben en proporción a lo que ya tenían: desde FOOTPASS nunca ganan cuota frente a las demás "
                   "clases. En Middlesbrough la mediana del bloqueo queda en ×0,67 de "
                   "challenge2 con SNB_tv3 y en ×0,92 con SNB_tv3_bas (entrada: ×0,65 y ×1,16); la ganadora correcta del bloqueo "
                   "baja del 61 al 32 % (control: 61 %) y la macro queda en 75,8 frente a 80,9 del control, las cifras de la "
                   "hipótesis. Las diez recetas con FOOTPASS dejan el bloqueo entre ×0,44 y ×0,70; las dos de solo SN-BAS, en ×0,92. "
                   "No es falta de positivos: SNB_tv3L muestrea 374 clips de bloqueo (más que los 246 del control) y queda en ×0,52, "
                   "y la mediana no sigue a los clips esperados (ρ = −0,02). La AUC del bloqueo frente al fondo no cambia (0,993-0,998): "
                   "el afinado no lo vuelve invisible, le quita escala y cede la fila a otras clases. Stoke + Reading (67 / 28, sin "
                   "control) va en la misma dirección: ×0,79 y ×0,67, y la ganadora correcta del bloqueo baja del 37 al 9 %. En "
                   "FOOTPASS G1 ocurre lo contrario (×1,85 el bloqueo, ×3,50 la entrada): allí siguen la definición de FOOTPASS, que "
                   "`build_labels.py` da por distinta de la de BAS, y ningún modelo los tipa bien (ganadora correcta del bloqueo "
                   "2-13 %)."},
    "TD-H6": {
        "adaptacion": "«Mejor pico» = el de más confianza de su clase (todos los picos del NMS suave, ≥ 0,01) a ±1,5 s. Se añade el "
                      "saque de banda, que la hipótesis también lista, y AdaSpot-b y -s como control sin desplazamiento.",
        "lectura": "Se cumple tal como está escrita: el 65 % (challenge2), 57 % (SNB_tv3) y 88 % (SNB_pano1) de los mejores picos "
                   "de fuera caen a más de 0,32 s (pases: 16 / 16 / 34 %), y alrededor del fuera la cabeza de desplazamiento no "
                   "actúa: a_e medio 0,04 / 0,00 / 0,00 frente a 1,82 / 2,05 / 1,63 en el pase, con la suma de fila ≈ 1 de −8 a +8 "
                   "filas (el pase y el saque de banda tienen el valle de las filas vaciadas). El control matiza la causa: AdaSpot, "
                   "que no tiene desplazamiento, dispersa el fuera igual o más (75 y 83 % fuera de ±0,32 s) y con el signo contrario "
                   "(Δt mediano +0,40 s frente a −0,20 / −0,34 s de challenge2 / SNB_tv3). La señal del fuera está repartida en el "
                   "tiempo y su ancla es ambigua para todos; ampliar el radio del desplazamiento no basta por sí solo."},
    "TD-H7": {
        "adaptacion": "La prueba escrita usa la RoI de AdaSpot-b como posición del balón; se comprueba lo buena que es esa "
                      "aproximación frente a la caja del ejecutor del h5 de FOOTPASS y se repite la prueba con esa caja en G1 (posición "
                      "real del jugador y su altura en píxeles como medida de tamaño). Como cada partido tiene su zoom de cámara y el "
                      "partido ya cambia mucho el recall, las brechas con la caja se calculan dentro de cada partido.",
        "lectura": "La RoI de AdaSpot-b aproxima bien al ejecutor (ρ = 0,81 en y y 0,84 en x frente a su caja en FOOTPASS "
                   "G1) y con ella todos los modelos pierden en el tercio de arriba: Middlesbrough challenge2 −5, SNB_tv3 −8 y "
                   "AdaSpot-b −12 (solo 75 eventos arriba); FOOTPASS −18, −11 y −16 (252). AdaSpot-b cae tanto o más que T-DEED: no "
                   "hay la complementariedad que pedía la prueba. Con la caja real del ejecutor y dentro de cada partido, T-DEED "
                   "queda plano: arriba challenge2 −3 (−2,8 / −3,4 / −2,8 en los tres partidos) y SNB_tv3 +1; con el jugador pequeño, "
                   "challenge2 +4 y SNB_tv3 0. Quien pierde con los jugadores pequeños es AdaSpot (−10 el -b y −10 el -s). Las "
                   "brechas que salen al juntar los partidos (challenge2 −10 arriba y +17 con los pequeños) son del partido: game_18 "
                   "tiene las cajas más grandes (107 px de mediana, frente a 77 y 86) y es donde challenge2 se hunde (recall en G1 "
                   "52 %, frente a 88 y 73 %). Este motivo no justifica un token de RoI."},
    "TD-H8": {
        "adaptacion": "Los eventos sin ninguna clase ≥ 0,05 a ±0,5 s no tienen tipo que juzgar y quedan fuera. Si un grupo (bien o "
                      "mal tipados) baja de 20, decide la fila con Middlesbrough y FOOTPASS juntos; el pase alto solo existe en "
                      "Middlesbrough (en FOOTPASS va fundido en el pase).",
        "lectura": "Como está escrita, no se cumple: en ninguna clase de vuelo los mal tipados tienen una fila menos de v+ (la mayor "
                   "diferencia es −0,65 en el centro de challenge2, p < 0,001) y el control falla, porque en el pase y la conducción "
                   "los mal tipados también tienen menos v+ (challenge2 −0,34 y −0,14; SNB_tv3 −0,21 y −0,32; todos p < 0,001). Es "
                   "el patrón general de TD-H1: donde la cabeza de desplazamiento actúa, el modelo está más seguro. Lo único propio "
                   "de las clases de vuelo es la asimetría v+ − v− de challenge2 en centro (p 0,036) y tiro (p 0,015), que no "
                   "aparece en el pase (p 0,58) ni en SNB_tv3; no basta para justificar un radio asimétrico."},
    "TD-H9": {
        "adaptacion": "Las etiquetas exactas de SNB_pano1 (`datasets/tdeed_pano`) ya no están en disco; se usan las de SoccerTrack "
                      "train de `etiquetas_resumen.md`. «PASS no cae» se lee como «no cae 15 puntos o más», el mismo margen que se le "
                      "exige al cabezazo. Con las cachés de TV ya puntuadas se añaden Middlesbrough (cabezazo y fuera) y FOOTPASS. El "
                      "desplazamiento constante se busca con la rejilla de la radiografía (0,08 s) y con otra de 0,04 s.",
        "lectura": "Con todo el peso posible: SNB_pano1 no ve ningún cabezazo (su clase ≥ 0,2 en 0 de 361: Vandalia "
                   "0/25, La Roca 0/47, Middlesbrough 0/127 y FOOTPASS 0/162, frente a 76 / 55 / 99 / 65 % de challenge2) y se los "
                   "queda el pase. El pase de control no se hunde (77 frente a 88 % en Vandalia; 76 frente a 63 % en La Roca). "
                   "Cuadra con sus datos: SoccerTrack train tiene 19 cabezazos para 5.360 pases (0,4 %, frente al 15,1 % de SN-BAS) "
                   "y `tdeed_finetune.py` trata todas las filas sin evento como fondo, así que los cabezazos sin anotar se le "
                   "enseñaron como fondo. También perdió el fuera (Middlesbrough: visto 55 frente a 92 %, recall 13 frente a 53 %). "
                   "Ancla: sus aciertos de pase van −0,24 a −0,27 s adelantados en Vandalia, La Roca y Middlesbrough (challenge2, "
                   "−0,16 a +0,04) y el mejor desplazamiento constante es +0,28 / +0,12 / +0,32 s (+2,9 / +1,0 / +2,0 de F1); en "
                   "FOOTPASS, cuya ancla es otra, 0."},
    "TD-H10": {
        "adaptacion": "«Junto a un DRIVE más alto» = otro pico de conducción ≥ umbral y más alto a ≤ 2 s. La ventana propia de la "
                      "conducción se aplica solo a su NMS suave (25 y 37 filas), al mismo umbral global, y también con el umbral de "
                      "la conducción reoptimizado. En (3) se añaden los dos análisis de sensibilidad que pide la propia auditoría: sin "
                      "los tramos con juego sin anotar y con la verdad limpia.",
        "lectura": "Trenes: no como causa general. Solo challenge2 y SNB_pano1 en FOOTPASS (fuera de dominio) tienen muchos sobrantes "
                   "junto a una conducción más alta (48 y 35 %); en los otros diez casos, 3-27 %. Una ventana de 25 filas da +2,6 a "
                   "challenge2 en FOOTPASS pero le quita el 6,9 % de los aciertos (el criterio pedía ≤ 3 %); en el resto va de −1,1 "
                   "a +1,1, y con 37 filas de −6,3 a +0,4. Verdad incompleta: compatible, pero el test no la demuestra. En Vandalia "
                   "el 78-81 % de los sobrantes cae en huecos de juego (< 6 s), como los aciertos (71-80 %); en La Roca solo el "
                   "41-57 %, pero allí los huecos largos incluyen tramos con juego sin anotar: sin ellos, SNB_tv3 y SNB_pano1 ya no "
                   "distinguen sobrantes de aciertos (KS p ≥ 0,06) y el 65-68 % cae en huecos de juego. El KS sí separa en Vandalia, "
                   "porque los sobrantes caen en huecos aún más cortos (mediana 3,1-3,2 s frente a 3,7-4,1 s): conducciones entre dos "
                   "acciones anotadas, que es lo esperable si faltan. Cota inferior directa: el 9-15 % de los sobrantes está a ≤ 1 s "
                   "de una acción que la auditoría añadió o movió, y solo se revisó una muestra."},
}
# Hallazgos por el camino (mismo criterio: cada cifra sale de una tabla de este informe o del fichero que se cita).
HALLAZGOS_TXT: list[dict[str, str]] = [
    {"id": "Hallazgo 1 (semillas)",
     "texto": "La macro-F1 de Middlesbrough cambia hasta 4,9 puntos entre dos semillas de la misma receta, y casi todo es de las "
              "clases raras (28 bloqueos y 12 entradas). Comparar recetas por esa macro necesita varias semillas.",
     "cifras": "macro SNB_tv3 75,8 frente a SNB_tv3_s1 72,5; SNB_tv4a s0 / s1 78,6 / 73,7; SNB_tv4b 77,8 / 74,3; SNB_tv4c 73,4 / "
               "73,5; mediana del bloqueo ×0,67 frente a ×0,53 y de la entrada ×0,65 frente a ×0,36 entre las dos semillas de SNB_tv3",
     "fuente": "este informe, TD-H5, tabla de Middlesbrough (columna Macro)"},
    {"id": "Hallazgo 2 (muestreo de los ANY)",
     "texto": "El muestreador de la fase 1 agrupa los ANY de FOOTPASS (entradas y bloqueos) con los pases en la misma clave de "
              "frecuencia, porque toma la primera clase objetivo y ANY se expande a las 12 clases empezando por PASS. Se muestrean "
              "como un pase más. Si FOOTPASS debe enseñar «aquí hay un duelo», necesitan clave propia.",
     "cifras": "1.554 ANY de FOOTPASS train en la clave `bas1` con 45.621 pases (47.175 en total); SNB_tv3 centra 39 clips en ellos "
               "en todo su entrenamiento, frente a 125 en bloqueos y 83 en entradas de SN-BAS y SoccerTrack",
     "fuente": "scripts/spotter_tv/fase1_data.py (Corpus: `bas = list(range(1, N_BAS))` para ANY y `_cls_name` = «bas» + primera "
               "clase); emulación en este informe, TD-H5"},
    {"id": "Hallazgo 3 (zoom de la cámara)",
     "texto": "El hundimiento de challenge2 en FOOTPASS sigue al zoom de la cámara de cada partido, no a la distancia del jugador "
              "dentro del partido. Con tres partidos es una pista, no una prueba; se puede comprobar con aumentos de escala o recorte "
              "en el afinado.",
     "cifras": "altura mediana de la caja del ejecutor 107 / 86 / 77 px en game_18 / game_47 / game_24, y para challenge2 recall en "
               "G1 52 / 73 / 88 %, V 0,48 / 0,91 / 6,56 % y F1 54 / 66 / 75; dentro de cada partido, jugador pequeño +4",
     "fuente": "este informe, TD-H7 (control del partido) y TD-H1 (prueba 1)"},
    {"id": "Hallazgo 4 (AdaSpot y lo pequeño)",
     "texto": "AdaSpot pierde con los jugadores pequeños y T-DEED no: su recorte de alta resolución no le da ventaja en lo pequeño "
              "en FOOTPASS.",
     "cifras": "dentro de cada partido de FOOTPASS G1, tercil de cajas más pequeñas frente a los otros dos: AdaSpot-b 69 frente a 79 "
               "y 81 % (−10), AdaSpot-s −10, challenge2 +4, SNB_tv3 0",
     "fuente": "este informe, TD-H7"},
    {"id": "Hallazgo 5 (prior a posteriori en SNB_tv3)",
     "texto": "Reponderar por el prior de entrenamiento sin reentrenar (q_c ∝ p_c/π_c^0,25) sube la macro de SNB_tv3, el modelo de "
              "producción, en los cuatro conjuntos sin perder micro: palanca barata para las clases raras. A challenge2 no le sirve. "
              "Es con umbral global oráculo en cada conjunto, como el resto del informe.",
     "cifras": "SNB_tv3 macro +2,2 / +2,5 / +7,7 / +4,6 y micro +0,1 / −0,3 / +0,6 / +0,7 (Middlesbrough / FOOTPASS / Vandalia / La "
               "Roca); challenge2 macro −1,1 / −1,8 / −2,1 fuera de Middlesbrough",
     "fuente": "este informe, TD-H4 (b)"},
    {"id": "Hallazgo 6 (el fuera no usa el desplazamiento)",
     "texto": "La cabeza de desplazamiento no actúa alrededor del fuera en ningún T-DEED, y los modelos ni coinciden en el signo de "
              "su desfase: el instante del fuera sale solo de la cabeza de clase y su ancla es ambigua.",
     "cifras": "a_e del fuera 0,00-0,04 frente a 0,98-2,05 del pase y del saque de banda; Δt mediano del mejor pico: challenge2 "
               "−0,20 s, SNB_tv3 −0,34, SNB_pano1 −0,84, AdaSpot-b y -s +0,40",
     "fuente": "este informe, TD-H6"},
    {"id": "Hallazgo 7 (ancla de SNB_tv3 en FOOTPASS)",
     "texto": "SNB_tv3 sigue marcando tarde en FOOTPASS: adelantar todos sus picos 0,20 s le da +1,7 de F1 micro. Es el desfase de "
              "ancla ya visto en §7.30; en Middlesbrough y en amateur su mejor desplazamiento es 0 o +0,08 s.",
     "cifras": "mejor desplazamiento −0,16 s (+1,5) con la rejilla de 0,08 s y −0,20 s (+1,7) con la de 0,04 s",
     "fuente": "este informe, TD-H9 (desplazamientos)"},
]

TITULOS = {"TD-H1": "El desplazamiento se apaga fuera de dominio y eso mueve el umbral y el F1",
           "TD-H2": "Picos partidos o esparcidos: sumar ±1 fila los recupera",
           "TD-H3": "Dos clases altas en la misma acción: NMS entre clases",
           "TD-H4": "Las clases raras se pierden por el prior, no por falta de evidencia",
           "TD-H5": "La receta de SNB_tv3 apaga bloqueo y entrada (FOOTPASS los enseña como negativos)",
           "TD-H6": "El fuera se dispersa porque su señal queda fuera del radio del desplazamiento",
           "TD-H7": "Las acciones del lado lejano (arriba de la imagen) pesan poco en T-DEED",
           "TD-H8": "Las clases de vuelo se tipan bien cuando el desplazamiento trae las filas posteriores",
           "TD-H9": "SNB_pano1 apagó el cabezazo y arrastra la ancla de SoccerTrack",
           "TD-H10": "La conducción da trenes de picos y, en amateur, parte de sus sobrantes es verdad incompleta"}
FUNCS = {"TD-H1": h1, "TD-H2": h2, "TD-H3": h3, "TD-H4": h4, "TD-H5": h5, "TD-H6": h6, "TD-H7": h7, "TD-H8": h8,
         "TD-H9": h9, "TD-H10": h10}


def subveredicto(r: dict) -> str:
    """TD-H10 son dos afirmaciones con su propio veredicto."""
    if r.get("veredicto_trenes"):
        return f" (trenes: {r['veredicto_trenes']}; verdad incompleta: {r['veredicto_verdad_incompleta']})"
    return ""


def informe(resultados: dict, hip_art: dict, lecturas: dict) -> str:
    L = ["# Hipótesis de T-DEED comprobadas con datos (TD-H1 a TD-H10)", "",
         f"Generado por `scripts/benchmark/hipotesis_tdeed.py` el {time.strftime('%Y-%m-%d %H:%M')} (contenedor, sin GPU). "
         "Hipótesis y pruebas: `output/radiografia_clases/articulos/tdeed.json` (campo `hypotheses`). Datos completos: "
         "`output/radiografia_clases/hipotesis/tdeed.json`.", "",
         "**Método común.** Cachés ya puntuadas (`<vídeo>.tdeed.<modelo>.npz`) y protocolo de `radiografia.py` sin tocarlo: "
         "candidatos ≥ 0,01, NMS suave de 12 filas, emparejamiento 1 a 1 a ±0,5 s y umbral global óptimo de cada modelo en cada "
         "conjunto (un oráculo). Conjuntos: Middlesbrough (EFL val, 1 partido), FOOTPASS val (game_18, game_24 y game_47, pase "
         "alto fundido en pase), Vandalia y La Roca (tu verdad original; la limpia solo donde se dice), y para TD-H1 también "
         "Stoke + Reading (EFL test), SoccerTrack valid (4 partes), Mallorca y Espanyol. Fila vaciada = suma de la fila de la "
         "caché < 0,45 (float32). Con n < 30 se avisa: las cifras orientan, no deciden.", "",
         "## Resumen", "",
         tabla(["Hipótesis", "Veredicto", "Cifras clave"],
               [[f"{h} — {TITULOS[h]}", f"**{r['veredicto']}**{subveredicto(r)}", r["resumen"]] for h, r in resultados.items()]), ""]
    for h, r in resultados.items():
        L.append(f"## {h} — {TITULOS[h]}")
        L.append("")
        a = hip_art.get(h, {})
        if a:
            L.append(f"**Hipótesis (resumen del artículo):** {a.get('hypothesis', '')[:600]}{'…' if len(a.get('hypothesis', '')) > 600 else ''}")
            L.append("")
            L.append(f"**Prueba escrita:** {a.get('test', '')}")
            L.append("")
        if h in lecturas and lecturas[h].get("adaptacion"):
            L.append(f"**Adaptaciones:** {lecturas[h]['adaptacion']}")
            L.append("")
        L += r["md"]
        L.append("")
        L.append(f"**Veredicto: {r['veredicto']}{subveredicto(r)}.** " + (lecturas.get(h, {}).get("lectura", "") or r["resumen"]))
        L.append("")
    if HALLAZGOS:
        L.append("## Hallazgos por el camino")
        L.append("")
        for x in HALLAZGOS:
            L.append(f"- **{x['id']}.** {x['texto']} Cifras: {x['cifras']}. Fuente: {x['fuente']}.")
        L.append("")
    L.append("## Verificación")
    L.append("")
    L.append("Para cada modelo y conjunto principal: los picos de este script son idénticos a los de `radiografia.Pred`, y el "
             "umbral global, el F1 micro y macro, el F1 y el umbral de cada partido y los aciertos evento a evento coinciden con "
             "`output/radiografia_clases/<conjunto>/_intermedio/<modelo>.json` (que a su vez coincide con `radiografia.analyse`).")
    L.append("")
    L.append(tabla(["Conjunto", "Modelo", "Picos = Pred", "Umbral", "Micro", "Macro", "Partidos", "Aciertos distintos / eventos"],
                   [[NOMBRE.get(v["ds"], v["ds"]), corto(v["modelo"]), "sí" if v["picos_igual_a_Pred"] else "NO",
                     *(["sí" if v.get(k) else "NO" for k in ("umbral", "micro", "macro", "partidos")] if "umbral" in v else ["—"] * 4),
                     f"{v.get('aciertos_distintos', '—')} / {v.get('eventos', '—')}"] for v in VERIF]))
    L.append("")
    L.append("## Reproducir")
    L.append("")
    L.append("```\ndocker exec -w /app Sports-Classification bash -c 'PYTHONPATH=/app OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= "
             "python -m scripts.benchmark.hipotesis_tdeed'\n```")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--solo", nargs="*", default=None, help="hipótesis a calcular (por defecto, todas)")
    ap.add_argument("--salida", default=str(OUT), help="carpeta de salida (por defecto output/radiografia_clases/hipotesis)")
    ap.add_argument("--solo-informe", action="store_true", help="rehace tdeed.md desde tdeed.json sin recalcular nada")
    a = ap.parse_args()
    out = Path(a.salida)
    out.mkdir(parents=True, exist_ok=True)
    art = json.loads(ARTICULO.read_text())
    hip_art = {h["id"]: h for h in art["hypotheses"]}
    f_json = out / "tdeed.json"
    if a.solo_informe:
        d = json.loads(f_json.read_text())
        VERIF.extend(d["verificacion"])
        HALLAZGOS.extend(HALLAZGOS_TXT)
        d["hallazgos"] = HALLAZGOS
        f_json.write_text(json.dumps(limpio(d), ensure_ascii=False, indent=1))
        (out / "tdeed.md").write_text(informe(d["hipotesis"], hip_art, LECTURAS))
        log.info("-> %s (solo el informe)", out / "tdeed.md")
        return
    previo = json.loads(f_json.read_text()) if f_json.exists() and a.solo else {"hipotesis": {}, "hallazgos": [], "verificacion": []}
    pedidas = a.solo or list(FUNCS)
    resultados = {}
    for h in FUNCS:
        if h in pedidas:
            t0 = time.time()
            log.info("== %s ...", h)
            r = FUNCS[h]()
            log.info("== %s: %s (%.0f s) — %s", h, r["veredicto"], time.time() - t0, r["resumen"])
            resultados[h] = r
        elif h in previo["hipotesis"]:
            resultados[h] = previo["hipotesis"][h]
    for v in previo.get("verificacion", []):
        if not any(x["ds"] == v["ds"] and x["modelo"] == v["modelo"] for x in VERIF):
            VERIF.append(v)
    HALLAZGOS.extend(HALLAZGOS_TXT)
    ids_nuevos = {x["id"] for x in HALLAZGOS}
    for x in previo.get("hallazgos", []):
        if x["id"] not in ids_nuevos and not any(x["id"].startswith(h) for h in pedidas):
            HALLAZGOS.append(x)
    f_json.write_text(json.dumps(limpio({"hipotesis": resultados, "hallazgos": HALLAZGOS, "verificacion": VERIF}),
                                 ensure_ascii=False, indent=1))
    (out / "tdeed.md").write_text(informe(resultados, hip_art, LECTURAS))
    log.info("-> %s", out / "tdeed.md")


if __name__ == "__main__":
    main()
