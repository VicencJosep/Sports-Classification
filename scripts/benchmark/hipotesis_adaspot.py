"""Comprobación con datos de las hipótesis H1-H11 sobre AdaSpot (output/radiografia_clases/articulos/adaspot.json).

Sin GPU, sobre las cachés ya puntuadas (<vídeo>.tdeed.<modelo>.npz) y con la verdad de la radiografía. Importa el
protocolo de `radiografia.py` y `radiografia_clases.py` sin modificarlos: conjuntos (`load_set`), picos (NMS suave de 12
filas), emparejamiento 1 a 1 a ±0,5 s (`match`), umbral global óptimo y categorías por evento (`per_model`, que se lee
de `output/radiografia_clases/<conjunto>/_intermedio/<modelo>.json` si su clave coincide y si no se calcula y se guarda
en `output/radiografia_clases/hipotesis/_intermedio/`).

Recetas comunes (cada hipótesis dice si se aparta de ellas):
  - AUC «receta H1»: positivos = máximo de p_c en ±1 fila de la fila del evento; negativos = p_c en cada fila del tramo
    a más de 1,5 s de cualquier anotación (3 s en amateur, H6). Mann-Whitney con empates a ½ (`radiografia_clases.auc`).
    Intervalo del 95 % por remuestreo de los positivos (2.000 réplicas, negativos fijos).
  - Ciego: máximo de su clase en ±0,5 s < 0,05 (radiografia.py, línea 272).
  - Ejecutor «vista» / «ciega» (criterio de §7.14, `adaspot_roi_report.selector`): el centro de la caja del ejecutor
    (pista de `adaspot_gt_roi._pcbas`, muestreada a paso 2 como `roi_gt`) cae dentro del recorte de 112×112 sobre
    796×448 centrado en `roi_saliency` de la caché del modelo (media de los dos clips; centro truncado a píxel y acotado
    a la imagen). «Sin dato» si la pista no tiene valor en la fila del evento.
  - RoI abajo: y del centro de saliencia ≥ 0,85. Filas con centro (0, 0) (cola del vídeo sin clip) fuera.
  - Clase ganadora: la de mayor máximo en ±0,5 s entre las clases evaluadas del conjunto (radiografia.py, líneas 274-276).
  - Proporciones con intervalo de Wilson del 95 %.

Las partes que piden GPU (cabezas auxiliares de H2, H6 y H11, rama alta apagada en H11) no se ejecutan aquí: quedan como
pendientes (el análisis de ramas lo lleva `scripts/benchmark/adaspot_ramas.py`).

Uso (contenedor, sin GPU):
    python -m scripts.benchmark.hipotesis_adaspot                # todas
    python -m scripts.benchmark.hipotesis_adaspot --solo H1 H4   # algunas (el informe solo lleva esas)
    python -m scripts.benchmark.hipotesis_adaspot --mosaico      # solo el mosaico de tramos sin cajas (H3)
Salida: output/radiografia_clases/hipotesis/{adaspot.md, adaspot.json, h3_tramos_sin_cajas_{1,2}.jpg, h3_tramos.csv}.
La revisión visual de los 20 tramos de H3 se lee de h3_revision_visual.json (la escribe quien mira el mosaico).
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.benchmark import radiografia as R
from scripts.benchmark import radiografia_clases as RC
from scripts.benchmark import visibilidad_footpass as V
from scripts.benchmark.auditoria_gt_limpia import inside
from scripts.benchmark.eval_prf import prf

log = logging.getLogger("hipotesis_adaspot")
OUT = R.ROOT / "output/radiografia_clases/hipotesis"
ART = R.ROOT / "output/radiografia_clases/articulos/adaspot.json"
GT_ROI = R.ROOT / "output/benchmark/adaspot_gt_roi/resumen.json"
TOL = R.TOL
FONDO_S = 1.5          # negativos de la receta H1: a más de 1,5 s de cualquier anotación
FONDO_AMATEUR_S = 3.0  # H6
CIEGO = 0.05
MUDO = 0.01
W_IMG, H_IMG, ROI = 796, 448, 112
ABAJO = 0.85
SALTO = 0.25           # H10: salto de RoI (fracción del fotograma) a ±0,5 s
B_BOOT = 2000
N_MIN = 15             # mínimo por grupo que piden H2 y H4

C2, TV3, PANO = "SoccerNetBall_challenge2", "SNB_tv3", "SNB_pano1"
AB, AB1, AB2, ABSN, ABC, ABA = ("AdaSpot_big", "AdaSpot_big_tv1", "AdaSpot_big_tv2r2", "AdaSpot_big_tv2sn",
                                "AdaSpot_big_ctrroi", "AdaSpot_big_adabn")
AS, AS1, ASC, ASA = "AdaSpot_small", "AdaSpot_small_tv1", "AdaSpot_small_ctrroi", "AdaSpot_small_adabn"
CORTO = {C2: "T-DEED", TV3: "SNB_tv3", PANO: "SNB_pano1", AB: "AdaSpot-b", AB1: "AdaSpot-b tv1", AB2: "AdaSpot-b tv2r2",
         ABSN: "AdaSpot-b tv2sn", ABC: "AdaSpot-b centro", ABA: "AdaSpot-b AdaBN", AS: "AdaSpot-s", AS1: "AdaSpot-s tv1",
         ASC: "AdaSpot-s centro", ASA: "AdaSpot-s AdaBN"}
ES = {"PASS": "pase", "DRIVE": "conducción", "HEADER": "cabezazo", "HIGH PASS": "pase alto", "OUT": "fuera",
      "CROSS": "centro", "THROW IN": "banda", "SHOT": "tiro", "BALL PLAYER BLOCK": "bloqueo",
      "PLAYER SUCCESSFUL TACKLE": "entrada", "FREE KICK": "libre directo", "GOAL": "gol"}
TITULO_DS = {"pcbas": "FOOTPASS val", "efl_val": "Middlesbrough", "vandalia": "Vandalia", "la_roca": "La Roca",
             "vandalia_limpia": "Vandalia (verdad limpia)", "la_roca_limpia": "La Roca (verdad limpia)"}


# ----------------------------------------------------------------------------- formato
def es(c: str) -> str:
    return ES.get(c, c)


def corto(m: str) -> str:
    return CORTO.get(m, m)


def _num(x, nd: int) -> str:
    return f"{x:.{nd}f}".replace("-", "−").replace(".", ",")


def d3(x) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else _num(x, 3)


def d2(x) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else _num(x, 2)


def sg(x, nd: int = 3) -> str:
    """Con signo (diferencias)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    s = f"{x:+.{nd}f}".replace(".", ",")
    return s.replace("-", "−")


def pc(x, nd: int = 1) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else _num(100 * x, nd) + " %"


def pp(x, nd: int = 1) -> str:
    """Puntos porcentuales con signo."""
    return "—" if x is None else sg(100 * x, nd)


def ms(x) -> str:
    return "—" if x is None else f"{1000 * x:.0f} ms".replace("-", "−")


def ent(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def tabla(header: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return out


def ic_txt(lo, hi, f=d3) -> str:
    return "" if lo is None else f" [{f(lo)}-{f(hi)}]"


def pc_ic(k: int, n: int) -> str:
    if not n:
        return "—"
    lo, hi = wilson(k, n)
    return f"{pc(k / n)} [{_num(100 * lo, 0)}-{_num(100 * hi, 0)}] (n = {n})"


# ----------------------------------------------------------------------------- estadística
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    if not n:
        return None, None
    p = k / n
    den = 1 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(cen - half, 0.0), min(cen + half, 1.0)


def _u(pos, neg_sorted: np.ndarray) -> np.ndarray:
    """Aporte de cada positivo a la AUC (fracción de negativos por debajo + ½ empates)."""
    pos = np.asarray(pos, np.float64)
    lo, hi = np.searchsorted(neg_sorted, pos, "left"), np.searchsorted(neg_sorted, pos, "right")
    return (lo + 0.5 * (hi - lo)) / len(neg_sorted)


def auc_ic(pos, neg, seed: int = 0) -> dict:
    """AUC (Mann-Whitney, empates a ½) e intervalo del 95 % remuestreando los positivos."""
    pos = np.asarray(pos, np.float64)
    neg = np.asarray(neg, np.float64)
    if not len(pos) or not len(neg):
        return {"auc": None, "lo": None, "hi": None, "n": int(len(pos)), "n_neg": int(len(neg))}
    s = np.sort(neg)
    u = _u(pos, s)
    rng = np.random.default_rng(seed)
    bs = u[rng.integers(0, len(u), (B_BOOT, len(u)))].mean(1)
    # TPR a FPR fija: positivos por encima del percentil 99 y 99,9 de los negativos (régimen de alta precisión)
    q1, q01 = s[min(int(np.ceil(0.99 * len(s))), len(s) - 1)], s[min(int(np.ceil(0.999 * len(s))), len(s) - 1)]
    return {"auc": float(u.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
            "n": int(len(pos)), "n_neg": int(len(neg)), "tpr1": float((pos > q1).mean()), "tpr01": float((pos > q01).mean()),
            "q1": float(q1), "q01": float(q01)}


def auc_dif_ic(pos_a, pos_b, neg, seed: int = 0) -> dict:
    """AUC(a) − AUC(b) con los mismos negativos e intervalo del 95 % (remuestreo independiente de cada grupo)."""
    s = np.sort(np.asarray(neg, np.float64))
    if not len(pos_a) or not len(pos_b) or not len(s):
        return {"dif": None, "lo": None, "hi": None}
    ua, ub = _u(pos_a, s), _u(pos_b, s)
    rng = np.random.default_rng(seed)
    da = ua[rng.integers(0, len(ua), (B_BOOT, len(ua)))].mean(1)
    db = ub[rng.integers(0, len(ub), (B_BOOT, len(ub)))].mean(1)
    d = da - db
    return {"dif": float(ua.mean() - ub.mean()), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}


def rr_ic(a: int, n1: int, c: int, n2: int) -> tuple[float | None, float | None, float | None]:
    """Razón de proporciones (a/n1) / (c/n2) con intervalo del 95 % de Katz (logaritmo)."""
    if not (a and c and n1 and n2):
        return None, None, None
    rr = (a / n1) / (c / n2)
    se = math.sqrt(1 / a - 1 / n1 + 1 / c - 1 / n2)
    return rr, rr * math.exp(-1.96 * se), rr * math.exp(1.96 * se)


def spearman(x, y) -> tuple[float, float]:
    from scipy.stats import spearmanr
    r = spearmanr(x, y)
    return float(r.statistic), float(r.pvalue)


# ----------------------------------------------------------------------------- datos
class Conj:
    """Conjunto con el protocolo de radiografia_clases: partidos, vocabulario, eventos (partido, clase, índice, t),
    anotaciones para el fondo, predicciones por modelo y, en FOOTPASS, visibilidad y pista del ejecutor."""

    def __init__(self, ds: str):
        self.ds = ds
        self.games, self.vocab, self.merge_hp, self.spec = RC.load_set(ds, False)
        self.events = RC.gt_events(self.games, self.vocab)
        self.hours = sum(g.span[1] - g.span[0] for g in self.games) / 3600.0
        self.anot = self.spec["anotadas"]
        self.wins = self.spec["wins"]
        self.ign = ({(gi, c, j): bool(self.wins.get(gi)) and inside(t, self.wins[gi]) for gi, c, j, t in self.events}
                    if self.spec["limpia"] else {})
        self.vis, self.con_caja = RC.visibilidad(ds, self.games, self.events)
        self._p, self._roi, self._d, self._pista = {}, {}, {}, {}

    def pred(self, m: str) -> list:
        if m not in self._p:
            t0 = time.time()
            ps = [R.Pred(g, m, self.merge_hp) for g in self.games]
            if not all(p.ok for p in ps):
                raise SystemExit(f"{self.ds}: falta la caché de {m}")
            self._p[m] = ps
            log.info("%s · %s: predicciones cargadas (%.0f s)", self.ds, m, time.time() - t0)
        return self._p[m]

    def roi(self, m: str, gi: int) -> np.ndarray:
        """Centro de saliencia (y, x) normalizado por fila; NaN en las filas sin clip (centro 0, 0)."""
        if (m, gi) not in self._roi:
            g = self.games[gi]
            z = np.load(g.stem.with_name(f"{g.stem.name}.tdeed.{m}.npz"))
            r = z["roi_saliency"].astype(np.float64)
            r[(r == 0).all(1)] = np.nan
            self._roi[(m, gi)] = r
        return self._roi[(m, gi)]

    def datos(self, m: str) -> dict:
        """Salida de radiografia_clases.per_model (umbral, categorías por evento, sobrantes, fondo)."""
        if m in self._d:
            return self._d[m]
        key = RC.cache_key(m, self.games, self.vocab, self.merge_hp, self.spec)
        mios = OUT / "_intermedio_adaspot" / self.ds / f"{m}.json"
        for f in (RC.OUT / RC.out_name(self.ds, self.spec) / "_intermedio" / f"{m}.json", mios):
            if f.exists():
                d = json.loads(f.read_text())
                if d.get("key") == key:
                    self._d[m] = d
                    log.info("%s · %s: reutilizo %s", self.ds, m, f.relative_to(R.ROOT))
                    return d
        t0 = time.time()
        log.info("%s · %s: calculando per_model ...", self.ds, m)
        d = RC.per_model(m, self.games, self.vocab, self.merge_hp, self.hours, self.spec, self.vis, self.con_caja)
        if d is None:
            raise SystemExit(f"{self.ds}: falta la caché de {m}")
        d["key"] = key
        mios.parent.mkdir(parents=True, exist_ok=True)
        mios.write_text(json.dumps(d, ensure_ascii=False))
        log.info("%s · %s: %.0f s", self.ds, m, time.time() - t0)
        self._d[m] = d
        return d

    def eventos_cat(self, m: str) -> dict:
        """(partido, clase, índice) -> dict del evento en per_model (cat, ev, caja_rel, ...)."""
        return {(gi, c, j): e for gi, c, j, e in self.datos(m)["events"]}

    def mascara(self, gi: int, p, sep: float = FONDO_S) -> np.ndarray:
        """Filas del tramo a más de `sep` s de cualquier anotación (y fuera de las ventanas de dudosos)."""
        g = self.games[gi]
        t = np.arange(len(p.probs)) * p.stride / p.fps
        m = (t >= g.span[0]) & (t <= g.span[1])
        ann = self.anot[gi]
        if len(ann):
            k = np.clip(np.searchsorted(ann, t), 1, len(ann)) - 1
            d = np.minimum(np.abs(t - ann[k]), np.abs(t - ann[np.minimum(k + 1, len(ann) - 1)]))
            m &= d > sep
        for lo, hi in self.wins.get(gi, []):
            m &= ~((t >= lo - sep) & (t <= hi + sep))
        return m

    def pista(self, gi: int) -> np.ndarray:
        """FOOTPASS: centro del ejecutor (y, x) normalizado por fila de caché (pista de adaspot_gt_roi._pcbas, paso 2)."""
        if gi in self._pista:
            return self._pista[gi]
        g = self.games[gi]
        f = OUT / "_intermedio_adaspot" / f"pista_{g.name}.npy"
        if f.exists():
            tr = np.load(f)
        else:
            import cv2

            from scripts.benchmark.adaspot_gt_roi import _pcbas
            video = g.stem.with_suffix(".mp4")
            cap = cv2.VideoCapture(str(video))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            tr = _pcbas(video, n)[::2].astype(np.float32)
            f.parent.mkdir(parents=True, exist_ok=True)
            np.save(f, tr)
        self._pista[gi] = tr
        return tr

    def estados(self, m: str) -> dict:
        """FOOTPASS: (partido, clase, índice) -> «vista» / «ciega» / «sin dato» con la RoI de saliencia del modelo m."""
        out = {}
        for gi, g in enumerate(self.games):
            sal, tr = self.roi(m, gi), self.pista(gi)
            for gi2, c, j, t in self.events:
                if gi2 != gi:
                    continue
                r = int(round(t * 25 / 2))
                if r >= len(tr) or r >= len(sal) or not np.isfinite(tr[r]).all() or not np.isfinite(sal[r]).all():
                    out[(gi, c, j)] = "sin dato"
                    continue
                out[(gi, c, j)] = "vista" if dentro_recorte(sal[r:r + 1], tr[r:r + 1].astype(np.float64))[0] else "ciega"
        return out


def dentro_recorte(sal: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """§7.14 (adaspot_roi_report.selector): el ejecutor cae en el recorte de 112×112 de la saliencia."""
    cy = np.clip(np.floor(sal[:, 0] * H_IMG), ROI // 2, H_IMG - ROI // 2 - 1)
    cx = np.clip(np.floor(sal[:, 1] * W_IMG), ROI // 2, W_IMG - ROI // 2 - 1)
    with np.errstate(invalid="ignore"):
        return (np.abs(gt[:, 0] * H_IMG - cy) <= ROI / 2) & (np.abs(gt[:, 1] * W_IMG - cx) <= ROI / 2)


def pos_pm1(p, t: float, col: int) -> float:
    """Máximo de la columna en ±1 fila de la fila del evento."""
    r = p.row(t)
    lo, hi = max(r - 1, 0), min(r + 2, len(p.probs))
    return float(p.probs[lo:hi, col].max()) if hi > lo else 0.0


def ev05(p, t: float, col: int) -> float:
    return float(p.window_max(t)[col])


def ganadora(p, t: float, vocab_m: list[str]) -> tuple[str, float]:
    """Clase ganadora en ±0,5 s entre las clases evaluadas (radiografia.py, líneas 274-276) y su valor."""
    wm = p.window_max(t)
    win = {c: float(wm[p.classes.index(c)]) for c in vocab_m}
    w = max(win, key=win.get)
    return w, win[w]


def auc_receta(cj: Conj, m: str, c: str, eventos=None, gis=None, sep: float = FONDO_S, seed: int = 0) -> dict:
    """AUC receta H1 de la clase c con el modelo m: positivos (todos los eventos de c, o los de `eventos`) frente a las
    filas de fondo de los partidos `gis` (todos por defecto)."""
    P = cj.pred(m)
    gis = range(len(cj.games)) if gis is None else gis
    pos, neg = [], []
    for gi in gis:
        p, g = P[gi], cj.games[gi]
        col = p.classes.index(c)
        neg.append(p.probs[cj.mascara(gi, p, sep), col])
        for j, t in enumerate(g.gt.get(c, [])):
            if cj.ign.get((gi, c, j)):
                continue
            if eventos is None or (gi, c, j) in eventos:
                pos.append(pos_pm1(p, t, col))
    return auc_ic(pos, np.concatenate(neg), seed)


def ciegos(cj: Conj, m: str, c: str, eventos=None) -> tuple[int, int, int]:
    """(n, ciegos < 0,05, mudos < 0,01) con el máximo de su clase en ±0,5 s."""
    P = cj.pred(m)
    n = b = s = 0
    for gi, c2, j, t in cj.events:
        if c2 != c or cj.ign.get((gi, c, j)) or (eventos is not None and (gi, c, j) not in eventos):
            continue
        p = P[gi]
        v = ev05(p, t, p.classes.index(c))
        n += 1
        b += v < CIEGO
        s += v < MUDO
    return n, b, s


def emparejados(cj: Conj, m: str, thr_c: dict[str, float], clases: list[str]) -> dict:
    """Emparejamiento por clase con umbral por clase: (partido, clase, índice) -> desfase (pico − verdad) de los aciertos,
    y recuentos TP/FP/FN por clase."""
    P = cj.pred(m)
    dt, cnt = {}, {c: [0, 0, 0] for c in clases}
    for gi, (g, p) in enumerate(zip(cj.games, P)):
        for c in clases:
            pk = [x for x in p.peaks.get(c, []) if x[1] >= thr_c[c]]
            gm, pm = R.match(g.gt.get(c, np.zeros(0)), pk)
            cnt[c][0] += int((gm >= 0).sum())
            cnt[c][1] += int((pm < 0).sum())
            cnt[c][2] += int((gm < 0).sum())
            for j, t in enumerate(g.gt.get(c, [])):
                if gm[j] >= 0:
                    dt[(gi, c, j)] = pk[gm[j]][0] - t
    return {"dt": dt, "cnt": cnt}


def sobrantes(cj: Conj, m: str, thr_c: dict[str, float]) -> dict:
    """Taxonomía de sobrantes de radiografia.analyse (líneas 230-267) con un umbral por clase. Devuelve recuentos por
    clase y tipo, la lista de sobrantes (partido, t, clase, tipo) y TP/FN por clase."""
    P = cj.pred(m)
    vocab_m = [c for c in cj.vocab if c in P[0].classes]
    fpk = {c: Counter() for c in vocab_m}
    lista, rec = [], {c: [0, 0] for c in vocab_m}
    for gi, (g, p) in enumerate(zip(cj.games, P)):
        all_gt = np.array(sorted(t for c in vocab_m for t in g.gt.get(c, [])))
        mg, mp = {}, {}
        for c in vocab_m:
            pk = [x for x in p.peaks.get(c, []) if x[1] >= thr_c[c]]
            gm, pm = R.match(g.gt.get(c, np.zeros(0)), pk)
            mg[c], mp[c] = (gm, pk), pm
            rec[c][0] += int((gm >= 0).sum())
            rec[c][1] += int((gm < 0).sum())
        for c in vocab_m:
            gm, pk = mg[c]
            pm = mp[c]
            gts = g.gt.get(c, np.zeros(0))
            for i, (t, s) in enumerate(pk):
                if pm[i] >= 0:
                    continue
                kind = "sin evento"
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
                fpk[c][kind] += 1
                fant = kind == "sin evento" and (not len(all_gt) or np.abs(all_gt - t).min() > 1.5)
                if fant:
                    fpk[c]["fantasma"] += 1
                lista.append((gi, float(t), c, kind, bool(fant)))
    return {"fp": {c: dict(v) for c, v in fpk.items()}, "lista": lista, "rec": rec}


def suma_fp(fp: dict, clases) -> int:
    return sum(v for c in clases for k, v in fp.get(c, {}).items() if k != "fantasma")


# ----------------------------------------------------------------------------- verificación de la pista del ejecutor
def verificar_contencion(cj: Conj) -> dict:
    """Reproduce el «acierto del selector» de §7.14 (resumen.json, pcbas/{big,small}) con la pista y las cachés."""
    ref = json.loads(GT_ROI.read_text())
    out = {}
    for m, k in ((AB, "pcbas/big"), (AS, "pcbas/small")):
        st = cj.estados(m)
        con = [(c, s) for (gi, c, j), s in st.items() if s != "sin dato"]
        r = ref[k]["selector"]
        per = {c: {"n": sum(1 for c2, _ in con if c2 == c),
                   "hit": round(100 * np.mean([s == "vista" for c2, s in con if c2 == c]), 1)} for c in cj.vocab}
        out[m] = {"aqui": {"con_dato": len(con), "hit": round(100 * np.mean([s == "vista" for _, s in con]), 1),
                           "per_class": per},
                  "ref": {"con_dato": sum(v["n"] for v in r["per_class"].values()), "hit": r["event_hit"],
                          "per_class": r["per_class"]}}
    return out


# ----------------------------------------------------------------------------- H1
H1_CLS = ["PASS", "DRIVE", "CROSS", "SHOT", "HEADER", "BALL PLAYER BLOCK"]
H1_CRIT = ["PASS", "DRIVE", "CROSS"]


def h1(tv: dict[str, Conj]) -> dict:
    pcb, efl = tv["pcbas"], tv["efl_val"]
    mods = [AB, AB1, C2]
    aucs = {}   # (partido, clase, modelo) -> dict
    blind = {}  # (conjunto, clase, modelo) -> (n, ciegos, mudos)
    for cj in (pcb, efl):
        for m in mods:
            for gi, g in enumerate(cj.games):
                for c in H1_CLS:
                    aucs[(g.name, c, m)] = auc_receta(cj, m, c, gis=[gi])
            for c in H1_CLS:
                aucs[(cj.ds, c, m)] = auc_receta(cj, m, c)
                blind[(cj.ds, c, m)] = ciegos(cj, m, c)
    partidos = [g.name for g in pcb.games]
    crit = {}
    for m in (AB, AB1):
        for c in H1_CLS:
            d = [aucs[(gn, c, m)]["auc"] - aucs[(gn, c, C2)]["auc"] for gn in partidos]
            crit[(m, c)] = {"dif": d, "abs01": sum(abs(x) <= 0.01 for x in d), "no_peor01": sum(x >= -0.01 for x in d),
                            "peor02": sum(x <= -0.02 for x in d)}
    # (3) umbral propio elegido en Middlesbrough y aplicado a FOOTPASS
    umb = {}
    for m in (AB, AB1, C2):
        dp, de = pcb.datos(m), efl.datos(m)
        thr_g = dp["thr"]
        thr_c = {c: de["res"]["per_class"][c]["thr_own"] for c in H1_CLS}
        ev = pcb.eventos_cat(m)
        em = emparejados(pcb, m, thr_c, H1_CLS)
        thr_o = {c: dp["res"]["per_class"][c]["thr_own"] for c in H1_CLS}
        em_o = emparejados(pcb, m, thr_o, H1_CLS)
        fila = {}
        for c in H1_CLS:
            bajo = [k for k, e in ev.items() if k[1] == c and e["cat"] == "bajo el umbral"]
            sinr = [k for k, e in ev.items() if k[1] == c and e["cat"] == "sin respuesta"]
            recup = sum(1 for k in bajo if k in em["dt"])
            recup_o = sum(1 for k in bajo if k in em_o["dt"])
            pcg = dp["res"]["per_class"][c]
            tp, fp, fn = em["cnt"][c]
            p_, r_, f_ = prf(tp, fp, fn)
            p_o = prf(*em_o["cnt"][c])[0]
            fila[c] = {"thr_g": thr_g, "thr_efl": thr_c[c], "thr_own_pcbas": pcg["thr_own"], "bajo": len(bajo),
                       "sin_respuesta": len(sinr), "recup": recup, "p_g": pcg["p"], "r_g": pcg["r"], "f1_g": pcg["f1"],
                       "p_c": p_, "r_c": r_, "f1_c": f_, "f1_own_pcbas": pcg["f1_own"], "tp_g": pcg["tp"],
                       "fp_g": pcg["fp"], "tp_c": tp, "fp_c": fp, "recup_o": recup_o, "p_o": p_o,
                       "tp_o": em_o["cnt"][c][0], "fp_o": em_o["cnt"][c][1]}
        tot = {k: sum(fila[c][k] for c in H1_CLS) for k in ("bajo", "sin_respuesta", "recup", "tp_g", "fp_g", "tp_c", "fp_c",
                                                            "recup_o", "tp_o", "fp_o")}
        tot["p_o"] = tot["tp_o"] / max(tot["tp_o"] + tot["fp_o"], 1)
        tot["p_g"] = tot["tp_g"] / max(tot["tp_g"] + tot["fp_g"], 1)
        tot["p_c"] = tot["tp_c"] / max(tot["tp_c"] + tot["fp_c"], 1)
        umb[m] = {"clases": fila, "total": tot}
    # cajas relativas al fondo y AUC de cinco_cajas (receta de radiografia_clases, de su _intermedio)
    rel = {}
    for cj in (pcb, efl):
        for m in (AB, AB1, AS, C2, TV3):
            d = cj.datos(m)
            ev = cj.eventos_cat(m)
            for c in H1_CLS:
                es_ = [(k, e) for k, e in ev.items() if k[1] == c]
                g1 = [(k, e) for k, e in es_ if cj.vis and cj.vis.get(k) == "G1"]
                cnt = Counter(e["caja_rel"] for _, e in es_)
                cnt1 = Counter(e["caja_rel"] for _, e in g1)
                rel[(cj.ds, m, c)] = {"n": len(es_), "conf": cnt["confianza"] / max(len(es_), 1),
                                      "det": cnt["deteccion"] / max(len(es_), 1), "auc": d["fondo"]["auc"].get(c),
                                      "n_g1": len(g1), "conf_g1": cnt1["confianza"] / max(len(g1), 1) if g1 else None,
                                      "det_g1": cnt1["deteccion"] / max(len(g1), 1) if g1 else None,
                                      "auc_g1": d["fondo"].get("auc_g1", {}).get(c), "L": d["fondo"]["L"].get(c)}
    # ¿los ciegos tienen la masa repartida en filas vecinas? Σ p_c en ±0,5 s de los eventos ciegos
    masa = {}
    for m in (AB, C2):
        P = pcb.pred(m)
        for c in ("PASS", "DRIVE"):
            vals = []
            for gi, c2, j, t in pcb.events:
                if c2 != c:
                    continue
                p = P[gi]
                col = p.classes.index(c)
                if ev05(p, t, col) >= CIEGO:
                    continue
                r, w = p.row(t), int(round(TOL * p.fps / p.stride))
                vals.append(float(p.probs[max(r - w, 0):min(r + w + 1, len(p.probs)), col].sum()))
            masa[(m, c)] = {"n": len(vals), "n_02": int(sum(v >= 0.2 for v in vals)),
                            "mediana": float(np.median(vals)) if vals else None}
    # veredicto
    A = {m: all(crit[(m, c)]["abs01"] >= 2 for c in H1_CRIT) for m in (AB, AB1)}
    A1 = {m: all(crit[(m, c)]["no_peor01"] >= 2 for c in H1_CRIT) for m in (AB, AB1)}
    Bc = {m: umb[m]["total"]["recup"] >= 0.5 * umb[m]["total"]["bajo"] and
          umb[m]["total"]["p_c"] - umb[m]["total"]["p_g"] >= -0.05 for m in (AB, AB1)}
    refut = {m: [c for c in H1_CLS if crit[(m, c)]["peor02"] >= 2] for m in (AB, AB1)}
    t = umb[AB]["total"]
    sin_rec = sum(umb[AB]["clases"][c]["sin_respuesta"] for c in H1_CLS)
    if A[AB] and Bc[AB]:
        ver = "confirmada"
    elif len([c for c in refut[AB] if c in H1_CRIT]) >= 2:
        ver = "refutada"
    else:
        ver = "no concluyente"
    # texto
    L = ["**Prueba (1), AUC por partido** (receta H1). Diferencia con T-DEED (challenge2) por partido de FOOTPASS; el "
         "criterio pide |Δ| ≤ 0,01 en al menos 2 de 3 partidos en pase, conducción y centro, y refuta con Δ ≤ −0,02 en la "
         "mayoría.", ""]
    rows = []
    for c in H1_CLS:
        for gn in partidos + ["pcbas", "efl_val"]:
            a = {m: aucs[(gn, c, m)] for m in mods}
            nombre = {"pcbas": "FOOTPASS (3 partidos)", "efl_val": "Middlesbrough"}.get(gn, gn)
            rows.append([es(c), nombre, a[AB]["n"], d3(a[AB]["auc"]), d3(a[AB1]["auc"]), d3(a[C2]["auc"]),
                         sg(a[AB]["auc"] - a[C2]["auc"]), sg(a[AB1]["auc"] - a[C2]["auc"])])
    L += tabla(["Clase", "Partido", "n", "AdaSpot-b", "AdaSpot-b tv1", "T-DEED", "Δ b − T-DEED", "Δ tv1 − T-DEED"], rows)
    L += ["", "Cumplimiento por clase en los 3 partidos de FOOTPASS (partidos con |Δ| ≤ 0,01 · con Δ ≥ −0,01 · con "
          "Δ ≤ −0,02):", ""]
    rows = [[es(c)] + [f"{crit[(m, c)]['abs01']} · {crit[(m, c)]['no_peor01']} · {crit[(m, c)]['peor02']}" for m in (AB, AB1)]
            for c in H1_CLS]
    L += tabla(["Clase", "AdaSpot-b", "AdaSpot-b tv1"], rows)
    L += ["", "**Prueba (2), ciegos** (máximo de su clase a ±0,5 s < 0,05) y, de ellos, mudos (< 0,01):", ""]
    rows = []
    for ds in ("pcbas", "efl_val"):
        for c in H1_CLS:
            cells = []
            for m in mods:
                n, b, s = blind[(ds, c, m)]
                cells.append(f"{pc(b / max(n, 1))} · {pc(s / max(n, 1))}")
            rows.append([TITULO_DS[ds], es(c), blind[(ds, c, AB)][0]] + cells)
    L += tabla(["Conjunto", "Clase", "n", "AdaSpot-b", "AdaSpot-b tv1", "T-DEED"], rows)
    L += ["", "**Prueba (3), umbral propio por clase elegido en Middlesbrough** (óptimo de F1 por clase de la radiografía) "
          "y aplicado a FOOTPASS, frente al punto de trabajo de FOOTPASS (umbral global óptimo, oráculo). «Bajo el umbral» "
          "y «sin respuesta» son las categorías de la radiografía en ese punto de trabajo.", ""]
    rows = []
    for m in (AB, AB1, C2):
        for c in H1_CLS:
            f = umb[m]["clases"][c]
            rows.append([corto(m), es(c), d2(f["thr_g"]), d2(f["thr_efl"]), f["bajo"], f["sin_respuesta"],
                         f"{f['recup']} ({pc(f['recup'] / max(f['bajo'], 1), 0)})", pp(f["p_c"] - f["p_g"]),
                         f"{_num(100 * f['f1_g'], 1)} → {_num(100 * f['f1_c'], 1)}",
                         f"{d2(f['thr_own_pcbas'])}: {f['recup_o']} ({pc(f['recup_o'] / max(f['bajo'], 1), 0)}) · "
                         f"{pp(f['p_o'] - f['p_g'])} · F1 {_num(100 * f['f1_own_pcbas'], 1)}"])
        t_ = umb[m]["total"]
        rows.append([corto(m), "**6 clases**", "", "", t_["bajo"], t_["sin_respuesta"],
                     f"{t_['recup']} ({pc(t_['recup'] / max(t_['bajo'], 1), 0)})", pp(t_["p_c"] - t_["p_g"]), "",
                     f"{t_['recup_o']} ({pc(t_['recup_o'] / max(t_['bajo'], 1), 0)}) · {pp(t_['p_o'] - t_['p_g'])}"])
    L += tabla(["Modelo", "Clase", "Umbral FOOTPASS", "Umbral Middlesbrough", "FN bajo el umbral", "FN sin respuesta",
                "Recuperados", "Δ precisión (pp)", "F1 global → con umbral de Middlesbrough",
                "Oráculo de FOOTPASS por clase: umbral: recuperados · Δ precisión · F1"], rows)
    L += ["", "**Separabilidad en el régimen de alta precisión** (receta H1): % de eventos por encima del percentil 99 y 99,9 "
          "de las filas de fondo de su clase (TPR a FPR del 1 % y del 0,1 % por fila). La AUC la decide el grueso del fondo, "
          "casi nulo en los dos modelos; el umbral de trabajo vive en la cola alta del fondo.", ""]
    rows = []
    for ds in ("pcbas", "efl_val"):
        for c in H1_CLS:
            rows.append([TITULO_DS[ds], es(c), aucs[(ds, c, AB)]["n"]]
                        + [f"{pc(aucs[(ds, c, m)]['tpr1'], 0)} · {pc(aucs[(ds, c, m)]['tpr01'], 0)}" for m in mods])
    L += tabla(["Conjunto", "Clase", "n", "AdaSpot-b (FPR 1 % · 0,1 %)", "AdaSpot-b tv1", "T-DEED"], rows)
    L += ["", "**Escala frente a separabilidad con la receta de cinco_cajas** (`output/radiografia_clases/<conjunto>/"
          "_intermedio/<modelo>.json`: AUC con ±0,5 s en positivos y negativos, fondo sin G2 en FOOTPASS; cajas relativas "
          "a la línea de fondo L_c = p99). «Conf.» = FN con su clase sobre su línea; «det.» = ninguna clase sobre su línea.", ""]
    rows = []
    for ds in ("pcbas", "efl_val"):
        for c in H1_CLS:
            cells = []
            for m in (AB, C2, TV3):
                x = rel[(ds, m, c)]
                cells.append(f"{d3(x['auc'])} · {pc(x['conf'], 0)} · {pc(x['det'], 0)}")
            g1 = ""
            if ds == "pcbas":
                g1 = " / ".join(f"{d3(rel[(ds, m, c)]['auc_g1'])} · {pc(rel[(ds, m, c)]['det_g1'], 0)}" for m in (AB, C2))
            rows.append([TITULO_DS[ds], es(c), rel[(ds, AB, c)]["n"]] + cells + [g1])
    L += tabla(["Conjunto", "Clase", "n", "AdaSpot-b (AUC · conf. · det.)", "T-DEED", "SNB_tv3",
                "Solo G1: AUC · det. (AdaSpot-b / T-DEED)"], rows)
    L += ["", "Masa repartida de los ciegos (Σ p_c en ±0,5 s, FOOTPASS): " + "; ".join(
        f"{corto(m)} {es(c)}: {v['n_02']} de {v['n']} ciegos con Σ ≥ 0,2 (mediana {d2(v['mediana'])})"
        for (m, c), v in masa.items()) + "."]
    lineas = {c: rel[("pcbas", AB, c)]["L"] for c in H1_CLS}
    L += ["", f"Líneas de fondo L_c de AdaSpot-b en FOOTPASS: " + ", ".join(f"{es(c)} {d3(v)}" for c, v in lineas.items())
          + f"; su umbral global es {d2(pcb.datos(AB)['thr'])}."]
    pas = {m: aucs[("pcbas", "PASS", m)]["auc"] for m in mods}
    resumen = (f"(1) AUC por partido: AdaSpot-b cumple |Δ| ≤ 0,01 frente a T-DEED en "
               + ", ".join(f"{es(c)} {crit[(AB, c)]['abs01']}/3" for c in H1_CRIT)
               + f" partidos (Δ ≥ −0,01: " + ", ".join(f"{es(c)} {crit[(AB, c)]['no_peor01']}/3" for c in H1_CRIT)
               + "); Δ ≤ −0,02 en la mayoría de partidos: " + (", ".join(es(c) for c in refut[AB]) or "ninguna clase")
               + f". (2) Ciegos en FOOTPASS, AdaSpot-b frente a T-DEED: "
               + ", ".join(f"{es(c)} {pc(blind[('pcbas', c, AB)][1] / blind[('pcbas', c, AB)][0])} / "
                           f"{pc(blind[('pcbas', c, C2)][1] / blind[('pcbas', c, C2)][0])}" for c in H1_CLS)
               + f". (3) Con el umbral por clase de Middlesbrough, AdaSpot-b recupera {t['recup']} de {t['bajo']} FN «bajo el "
               f"umbral» ({pc(t['recup'] / max(t['bajo'], 1))}) con Δ precisión {pp(t['p_c'] - t['p_g'])} pp (sus umbrales de "
               f"Middlesbrough quedan por encima del óptimo global de FOOTPASS, {d2(umb[AB]['clases']['PASS']['thr_g'])}); el "
               f"oráculo por clase de FOOTPASS recupera {t['recup_o']} ({pc(t['recup_o'] / max(t['bajo'], 1))}); otros "
               f"{sin_rec} FN son «sin respuesta» (T-DEED: {umb[C2]['total']['sin_respuesta']}). Añadido: a FPR del 1 % por fila, "
               f"AdaSpot-b deja por encima del fondo el {pc(aucs[('pcbas', 'PASS', AB)]['tpr1'], 0)} de los pases (T-DEED "
               f"{pc(aucs[('pcbas', 'PASS', C2)]['tpr1'], 0)}) y el {pc(aucs[('pcbas', 'SHOT', AB)]['tpr1'], 0)} de los tiros "
               f"(T-DEED {pc(aucs[('pcbas', 'SHOT', C2)]['tpr1'], 0)}); detección relativa al fondo (cinco_cajas): pase "
               f"{pc(rel[('pcbas', AB, 'PASS')]['det'], 0)} frente a {pc(rel[('pcbas', C2, 'PASS')]['det'], 0)}, tiro "
               f"{pc(rel[('pcbas', AB, 'SHOT')]['det'], 0)} frente a {pc(rel[('pcbas', C2, 'SHOT')]['det'], 0)}. Ciegos de pase "
               f"con la masa repartida (Σ p_c ≥ 0,2 a ±0,5 s): {masa[(AB, 'PASS')]['n_02']} de {masa[(AB, 'PASS')]['n']}. Lectura: "
               f"escala en pase, conducción y centro de FOOTPASS; ceguera real en tiro y en Middlesbrough; y la escala no se "
               f"arregla con un umbral por clase.")
    return {"veredicto": ver, "resumen": resumen, "texto": L,
            "datos": {"auc": {"|".join(k): v for k, v in aucs.items()}, "ciegos": {"|".join(k): v for k, v in blind.items()},
                      "criterio_auc": {f"{m}|{c}": v for (m, c), v in crit.items()}, "umbral": umb,
                      "relativas": {"|".join(k): v for k, v in rel.items()},
                      "cumple": {"A_abs": A, "A_unilateral": A1, "B": Bc, "refuta_clases": refut}, "auc_pase_pcbas": pas,
                      "masa_ciegos": {"|".join(k): v for k, v in masa.items()}}}


# ----------------------------------------------------------------------------- H2
def grupo_borde(roi_row: np.ndarray) -> str | None:
    y, x = roi_row
    if not np.isfinite(roi_row).all():
        return None
    return "borde" if (x < 0.2 or x > 0.8 or y >= ABAJO) else "lejos"


def h2(tv: dict[str, Conj]) -> dict:
    pcb, efl = tv["pcbas"], tv["efl_val"]
    ada = [AB, AB1, AB2, ABSN, AS]
    res = {"efl": {}, "pcbas": {}, "ctr": {}, "todas": {}}
    # Middlesbrough: grupos por la RoI media de la caché de cada AdaSpot en la fila del evento
    grupos_ab = {}
    for m in ada:
        gr = {}
        for gi, c, j, t in efl.events:
            if c in ("OUT", "THROW IN"):
                roi = efl.roi(m, gi)
                r = min(efl.pred(m)[gi].row(t), len(roi) - 1)
                gr[(gi, c, j)] = grupo_borde(roi[r])
        if m == AB:
            grupos_ab = gr
        for c in ("OUT", "THROW IN"):
            for gname in ("lejos", "borde"):
                evs = {k for k, v in gr.items() if k[1] == c and v == gname}
                res["efl"][(m, c, gname)] = auc_receta(efl, m, c, eventos=evs)
            evs_l = {k for k, v in gr.items() if k[1] == c and v == "lejos"}
            evs_b = {k for k, v in gr.items() if k[1] == c and v == "borde"}
            res["efl"][(m, c, "dif")] = _dif_grupos(efl, m, c, evs_l, evs_b)
    for m in (C2, TV3):
        for c in ("OUT", "THROW IN"):
            for gname in ("lejos", "borde"):
                evs = {k for k, v in grupos_ab.items() if k[1] == c and v == gname}
                res["efl"][(m, c, gname)] = auc_receta(efl, m, c, eventos=evs)
    # FOOTPASS: banda con el ejecutor dentro o fuera del recorte de cada AdaSpot
    st_ab = pcb.estados(AB)
    for m in ada:
        st = pcb.estados(m)
        for gname in ("vista", "ciega", "sin dato"):
            evs = {k for k, v in st.items() if k[1] == "THROW IN" and v == gname}
            res["pcbas"][(m, gname)] = auc_receta(pcb, m, "THROW IN", eventos=evs)
        res["pcbas"][(m, "dif")] = _dif_grupos(pcb, m, "THROW IN", {k for k, v in st.items() if k[1] == "THROW IN" and v == "vista"},
                                               {k for k, v in st.items() if k[1] == "THROW IN" and v == "ciega"})
    for m in (C2, TV3):
        for gname in ("vista", "ciega", "sin dato"):
            evs = {k for k, v in st_ab.items() if k[1] == "THROW IN" and v == gname}
            res["pcbas"][(m, gname)] = auc_receta(pcb, m, "THROW IN", eventos=evs)
    # banda de FOOTPASS por visibilidad del ejecutor (G1 con caja, G2 sin cajas, G3 ejecutor sin caja)
    for m in (AB, C2, TV3):
        for gname in ("G1", "G2", "G3"):
            evs = {k for k, v in pcb.vis.items() if k[1] == "THROW IN" and v == gname}
            res["pcbas"][(m, gname)] = auc_receta(pcb, m, "THROW IN", eventos=evs)
    # ¿único déficit? AUC receta H1 de todas las clases, AdaSpot-b frente a T-DEED
    for cj in (efl, pcb):
        vocab_m = [c for c in cj.vocab if c in cj.pred(AB)[0].classes and c not in R.EXCLUDED]
        for c in vocab_m:
            res["todas"][(cj.ds, c)] = {m: auc_receta(cj, m, c) for m in (AB, C2)}
    # recorte central (sustituto parcial de la prueba con GPU): AUC de fuera y banda con la rama alta mirando el centro
    for cj in (efl, pcb):
        for m in (AB, ABC, AS, ASC):
            for c in ("OUT", "THROW IN"):
                if c in cj.vocab:
                    res["ctr"][(cj.ds, m, c)] = auc_receta(cj, m, c)
    # criterio
    cumple, n_ok = {}, {}
    for c in ("OUT", "THROW IN"):
        a_l, a_b = res["efl"][(AB, c, "lejos")], res["efl"][(AB, c, "borde")]
        n_ok[("efl_val", c)] = min(a_l["n"], a_b["n"]) >= N_MIN
        cumple[("efl_val", c)] = (n_ok[("efl_val", c)] and a_l["auc"] - a_b["auc"] <= 0.02
                              and all(res["efl"][(C2, c, gname)]["auc"] >= 0.97 for gname in ("lejos", "borde")))
    a_v, a_c = res["pcbas"][(AB, "vista")], res["pcbas"][(AB, "ciega")]
    n_ok[("pcbas", "THROW IN")] = min(a_v["n"], a_c["n"]) >= N_MIN
    cumple[("pcbas", "THROW IN")] = (n_ok[("pcbas", "THROW IN")] and a_v["auc"] - a_c["auc"] <= 0.02
                                     and all(res["pcbas"][(C2, gname)]["auc"] >= 0.97 for gname in ("vista", "ciega")))
    deficit = {k: v[AB]["auc"] - v[C2]["auc"] for k, v in res["todas"].items()}
    otras = {k: d for k, d in deficit.items() if k[1] not in ("OUT", "THROW IN") and d <= -0.02}
    otras_n30 = {k: d for k, d in otras.items() if res["todas"][k][AB]["n"] >= 30}
    # texto
    L = ["**Middlesbrough**: fuera y banda según la RoI media de la caché en la fila del evento («borde»: x < 0,2, x > 0,8 "
         "o y ≥ 0,85; «lejos»: el resto). Cada AdaSpot con su propia RoI; T-DEED y SNB_tv3 con los grupos de AdaSpot-b. "
         "AUC receta H1 con intervalo del 95 %.", ""]
    rows = []
    for c in ("OUT", "THROW IN"):
        for m in ada + [C2, TV3]:
            a_l, a_b = res["efl"][(m, c, "lejos")], res["efl"][(m, c, "borde")]
            dif = res["efl"].get((m, c, "dif"))
            rows.append([es(c), corto(m), f"{a_l['n']} / {a_b['n']}", d3(a_l["auc"]) + ic_txt(a_l["lo"], a_l["hi"]),
                         d3(a_b["auc"]) + ic_txt(a_b["lo"], a_b["hi"]),
                         (sg(dif["dif"]) + ic_txt(dif["lo"], dif["hi"], sg)) if dif else "—"])
    L += tabla(["Clase", "Modelo", "n lejos / borde", "AUC lejos", "AUC borde", "lejos − borde"], rows)
    L += ["", "**FOOTPASS**: banda con el ejecutor dentro («vista») o fuera («ciega») del recorte de 112×112 de cada AdaSpot "
          "(criterio de §7.14); T-DEED y SNB_tv3 con los grupos de AdaSpot-b.", ""]
    rows = []
    for m in ada + [C2, TV3]:
        a = {gname: res["pcbas"][(m, gname)] for gname in ("vista", "ciega", "sin dato")}
        dif = res["pcbas"].get((m, "dif"))
        rows.append([corto(m), f"{a['vista']['n']} / {a['ciega']['n']} / {a['sin dato']['n']}"]
                    + [d3(a[gname]["auc"]) + ic_txt(a[gname]["lo"], a[gname]["hi"]) for gname in ("vista", "ciega", "sin dato")]
                    + [(sg(dif["dif"]) + ic_txt(dif["lo"], dif["hi"], sg)) if dif else "—"])
    L += tabla(["Modelo", "n vista / ciega / sin dato", "AUC vista", "AUC ciega", "AUC sin dato", "vista − ciega"], rows)
    L += ["", "Banda de FOOTPASS por visibilidad (G1 ejecutor con caja · G2 fotograma sin cajas · G3 ejecutor sin caja):", ""]
    L += tabla(["Modelo", "G1", "G2", "G3"],
               [[corto(m)] + [f"{d3(res['pcbas'][(m, gname)]['auc'])} (n = {res['pcbas'][(m, gname)]['n']})" for gname in ("G1", "G2", "G3")]
                for m in (AB, C2, TV3)])
    L += ["", "**¿Único déficit de separabilidad?** AUC receta H1 de todas las clases, AdaSpot-b frente a T-DEED:", ""]
    rows = []
    for (ds, c), v in res["todas"].items():
        rows.append([TITULO_DS[ds], es(c), v[AB]["n"], d3(v[AB]["auc"]), d3(v[C2]["auc"]), sg(v[AB]["auc"] - v[C2]["auc"])])
    L += tabla(["Conjunto", "Clase", "n", "AdaSpot-b", "T-DEED", "Δ"], rows)
    L += ["", "**Sustituto parcial de la prueba con GPU**: AUC de fuera y banda con la rama alta mirando el centro de la "
          "imagen (cachés _ctrroi) frente a la saliencia. No aísla la rama global (la rama alta sigue sumando), solo mide "
          "cuánto pesa lo que ve el recorte.", ""]
    rows = []
    for (ds, m, c), a in res["ctr"].items():
        if m in (AB, AS):
            b = res["ctr"][(ds, ABC if m == AB else ASC, c)]
            rows.append([TITULO_DS[ds], es(c), corto(m), a["n"], d3(a["auc"]), d3(b["auc"]), sg(b["auc"] - a["auc"])])
    L += tabla(["Conjunto", "Clase", "Modelo", "n", "AUC saliencia", "AUC recorte central", "Δ"], rows)
    ok_cpu = all(cumple[k] for k in cumple if n_ok[k])
    # la prueba decisiva (GPU) no se ha hecho: la parte con CPU solo puede descartar la colocación de la RoI
    ver = "refutada" if otras_n30 else "no concluyente"
    resumen = ("Parte con CPU (colocación de la RoI): "
               + "; ".join(f"{TITULO_DS[ds]} {es(c)}: AdaSpot-b " +
                           (f"lejos {d3(res['efl'][(AB, c, 'lejos')]['auc'])} (n = {res['efl'][(AB, c, 'lejos')]['n']}) frente a "
                            f"borde {d3(res['efl'][(AB, c, 'borde')]['auc'])} (n = {res['efl'][(AB, c, 'borde')]['n']}), T-DEED "
                            f"{d3(res['efl'][(C2, c, 'lejos')]['auc'])} / {d3(res['efl'][(C2, c, 'borde')]['auc'])}"
                            if ds == "efl_val" else
                            f"vista {d3(a_v['auc'])} (n = {a_v['n']}) frente a ciega {d3(a_c['auc'])} (n = {a_c['n']}), T-DEED "
                            f"{d3(res['pcbas'][(C2, 'vista')]['auc'])} / {d3(res['pcbas'][(C2, 'ciega')]['auc'])}")
                           + (" → cumple" if cumple[(ds, c)] else (" → no cumple" if n_ok[(ds, c)] else " → n < 15"))
                           for ds, c in cumple)
               + f". Déficit de AdaSpot-b frente a T-DEED (AUC receta H1): fuera {sg(deficit[('efl_val', 'OUT')])} (Middlesbrough), "
               f"banda {sg(deficit[('efl_val', 'THROW IN')])} (Middlesbrough) y {sg(deficit[('pcbas', 'THROW IN')])} (FOOTPASS); "
               f"en FOOTPASS el de banda está en los saques sin caja del ejecutor (G2 + G3: AdaSpot-b "
               f"{d3(res['pcbas'][(AB, 'sin dato')]['auc'])} frente a {d3(res['pcbas'][(C2, 'sin dato')]['auc'])}, n = "
               f"{res['pcbas'][(AB, 'sin dato')]['n']}), sobre todo en repeticiones y primeros planos (G2: "
               f"{d3(res['pcbas'][(AB, 'G2')]['auc'])} frente a {d3(res['pcbas'][(C2, 'G2')]['auc'])}, n = {res['pcbas'][(AB, 'G2')]['n']}); "
               f"con el lanzador en plano (G1) empatan ({d3(res['pcbas'][(AB, 'G1')]['auc'])} frente a "
               f"{d3(res['pcbas'][(C2, 'G1')]['auc'])}, n = {res['pcbas'][(AB, 'G1')]['n']}). Otras clases con Δ ≤ −0,02: "
               + (", ".join(f"{es(c)} ({TITULO_DS[ds]}, {sg(d)}, n = {res['todas'][(ds, c)][AB]['n']})" for (ds, c), d in otras.items())
                  or "ninguna")
               + ". El recorte central no cambia la AUC de fuera ni de banda en AdaSpot-b ("
               + ", ".join(f"{es(c)} {TITULO_DS[ds]} {sg(res['ctr'][(ds, ABC, c)]['auc'] - res['ctr'][(ds, AB, c)]['auc'])}"
                           for (ds, m, c) in res["ctr"] if m == AB)
               + "). La prueba decisiva (cabeza de baja resolución sola) necesita GPU y no se ha hecho.")
    return {"veredicto": ver, "resumen": resumen, "texto": L, "ok_cpu": ok_cpu,
            "datos": {k: {"|".join(map(str, kk)): vv for kk, vv in v.items()} for k, v in res.items()}
            | {"cumple": {"|".join(k): v for k, v in cumple.items()}, "n_ok": {"|".join(k): v for k, v in n_ok.items()},
               "otras_con_deficit": {"|".join(k): v for k, v in otras.items()}}}


def _dif_grupos(cj, m, c, evs_a, evs_b) -> dict:
    P = cj.pred(m)
    pos_a, pos_b, neg = [], [], []
    for gi, g in enumerate(cj.games):
        p = P[gi]
        col = p.classes.index(c)
        neg.append(p.probs[cj.mascara(gi, p), col])
        for j, t in enumerate(g.gt.get(c, [])):
            if (gi, c, j) in evs_a:
                pos_a.append(pos_pm1(p, t, col))
            elif (gi, c, j) in evs_b:
                pos_b.append(pos_pm1(p, t, col))
    return auc_dif_ic(pos_a, pos_b, np.concatenate(neg))


# ----------------------------------------------------------------------------- H3
H3_CLS = ["PASS", "DRIVE", "HEADER", "THROW IN"]


def cobertura_h5() -> dict[str, np.ndarray]:
    """Fotogramas cubiertos por val_tactical_data.h5 (de su primer a su último fotograma en cada parte)."""
    import h5py
    cov = {}
    with h5py.File(V.H5, "r") as f:
        for k in f.keys():
            g = k.rsplit("_", 1)[0]
            fr = f[k][:, 0].astype(np.int64)
            v = cov.get(g, np.zeros(0, bool))
            if len(v) < fr.max() + 1:
                v = np.concatenate([v, np.zeros(fr.max() + 1 - len(v), bool)])
            v[fr.min(): fr.max() + 1] = True
            cov[g] = v
    return cov


def tramos_sin_caja(cov, con_caja) -> list[tuple[str, int, int]]:
    out = []
    for g in sorted(con_caja):
        n = min(len(cov[g]), len(con_caja[g]))
        nb = cov[g][:n] & ~con_caja[g][:n]
        d = np.diff(np.concatenate([[0], nb.astype(np.int8), [0]]))
        out += [(g, int(a), int(b)) for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0])]
    return out


def mosaico(n: int = 20, seed: int = 0) -> None:
    """Fotogramas de 20 tramos sin cajas elegidos al azar (uniforme entre tramos) para revisarlos a ojo (H3)."""
    import cv2
    _, con = V.cargar()
    segs = tramos_sin_caja(cobertura_h5(), con)
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(len(segs), n, replace=False).tolist())
    rows_csv, tiles = [], []
    vids = {g: cv2.VideoCapture(str(R.ROOT / f"datasets/SoccerNet/pcbas-2026/videos/{g}.mp4")) for g in {segs[i][0] for i in pick}}
    for k, i in enumerate(pick, 1):
        g, a, b = segs[i]
        frs = [int(a + q * (b - 1 - a)) for q in (0.1, 0.5, 0.9)]
        for q, f in zip(("ini", "med", "fin"), frs):
            cap = vids[g]
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, im = cap.read()
            im = cv2.resize(im, (400, 225)) if ok else np.zeros((225, 400, 3), np.uint8)
            txt = f"{k} {g} {int(f / 25) // 60}:{int(f / 25) % 60:02d} {q} ({(b - a) / 25:.1f} s)"
            cv2.rectangle(im, (0, 0), (400, 22), (0, 0, 0), -1)
            cv2.putText(im, txt, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(im)
        rows_csv.append({"tramo": k, "partido": g, "fotograma_ini": a, "fotograma_fin": b - 1, "duracion_s": round((b - a) / 25, 2),
                         "t_ini": f"{int(a / 25) // 60}:{int(a / 25) % 60:02d}", "fotogramas_mostrados": " ".join(map(str, frs))})
    for cap in vids.values():
        cap.release()
    OUT.mkdir(parents=True, exist_ok=True)
    per = n // 2
    for part in range(2):
        sel = tiles[part * per * 3:(part + 1) * per * 3]
        filas = [np.hstack(sel[r * 3:(r + 1) * 3]) for r in range(per)]
        cv2.imwrite(str(OUT / f"h3_tramos_sin_cajas_{part + 1}.jpg"), np.vstack(filas), [cv2.IMWRITE_JPEG_QUALITY, 80])
    with open(OUT / "h3_tramos.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_csv[0]))
        w.writeheader()
        w.writerows(rows_csv)
    L = np.array([b - a for _, a, b in segs])
    log.info("tramos sin cajas: %d (mediana %.1f s); mosaico en %s", len(segs), np.median(L) / 25, OUT)


def h3(tv: dict[str, Conj]) -> dict:
    pcb, efl = tv["pcbas"], tv["efl_val"]
    cov = cobertura_h5()
    segs = tramos_sin_caja(cov, pcb.con_caja)
    # filas de la caché de AdaSpot-b: RoI abajo × sin cajas (fotograma 2r), dentro del tramo cubierto por el h5
    filas = Counter()
    for gi, g in enumerate(pcb.games):
        roi = pcb.roi(AB, gi)
        n = len(roi)
        fr = np.arange(n) * 2
        cv = cov[g.name]
        cc = pcb.con_caja[g.name]
        cub = np.zeros(n, bool)
        cub[fr < len(cv)] = cv[fr[fr < len(cv)]]
        caja = np.zeros(n, bool)
        caja[fr < len(cc)] = cc[fr[fr < len(cc)]]
        ok = cub & np.isfinite(roi).all(1)
        abajo = np.zeros(n, bool)
        abajo[ok] = roi[ok, 0] >= ABAJO
        t = np.arange(n) * 2 / 25
        ann = pcb.anot[gi]
        k = np.clip(np.searchsorted(ann, t), 1, len(ann)) - 1
        dist = np.minimum(np.abs(t - ann[k]), np.abs(t - ann[np.minimum(k + 1, len(ann) - 1)]))
        for zona, zm in (("todas", np.ones(n, bool)), ("lejos", dist > FONDO_S), ("cerca", dist <= 1.0)):
            for ab in (True, False):
                for cj_ in (True, False):
                    filas[(zona, ab, cj_)] += int((ok & zm & (abajo == ab) & (caja == cj_)).sum())
    frac = {z: filas[(z, True, False)] / max(filas[(z, True, False)] + filas[(z, True, True)], 1) for z in ("todas", "lejos", "cerca")}
    base = {z: filas[(z, False, False)] / max(filas[(z, False, False)] + filas[(z, False, True)], 1) for z in ("todas", "lejos", "cerca")}
    # eventos: RoI abajo en la fila del evento × visibilidad (G2 = sin cajas; G1 y G3 = con cajas)
    grp = {}
    for gi, c, j, t in pcb.events:
        roi = pcb.roi(AB, gi)
        r = min(int(round(t * 25 / 2)), len(roi) - 1)
        if not np.isfinite(roi[r]).all():
            continue
        v = pcb.vis.get((gi, c, j), "?")
        if v == "?":
            continue
        grp[(gi, c, j)] = (bool(roi[r, 0] >= ABAJO), v != "G2")
    tasas = {}
    for m in (AB, C2, TV3):
        P = pcb.pred(m)
        cnt = Counter()
        for (gi, c, j), (ab, cj_) in grp.items():
            t = pcb.games[gi].gt[c][j]
            p = P[gi]
            b = ev05(p, t, p.classes.index(c)) < CIEGO
            for cls in ("todas", c):
                cnt[(cls, ab, cj_, "n")] += 1
                cnt[(cls, ab, cj_, "b")] += b
        tasas[m] = cnt
    auc_g = {}
    for m in (AB, C2, TV3):
        for c in H3_CLS:
            for ab in (True, False):
                for cj_ in (True, False):
                    evs = {k for k, v in grp.items() if k[1] == c and v == (ab, cj_)}
                    auc_g[(m, c, ab, cj_)] = auc_receta(pcb, m, c, eventos=evs)
    # Middlesbrough: RoI abajo frente al resto
    efl_t = {}
    for m in (AB, C2, TV3):
        P = efl.pred(m)
        cnt = Counter()
        for gi, c, j, t in efl.events:
            if c in R.EXCLUDED:
                continue
            roi = efl.roi(AB, gi)
            r = min(int(round(t * 25 / 2)), len(roi) - 1)
            if not np.isfinite(roi[r]).all():
                continue
            ab = bool(roi[r, 0] >= ABAJO)
            p = P[gi]
            b = ev05(p, t, p.classes.index(c)) < CIEGO
            cnt[(ab, "n")] += 1
            cnt[(ab, "b")] += b
        efl_t[m] = cnt
    # revisión visual
    rev_f = OUT / "h3_revision_visual.json"
    rev = json.loads(rev_f.read_text()) if rev_f.exists() else None
    # criterio
    def razon(cnt, cls, cj_):
        a = cnt[(cls, True, cj_, "b")] / max(cnt[(cls, True, cj_, "n")], 1)
        b = cnt[(cls, False, cj_, "b")] / max(cnt[(cls, False, cj_, "n")], 1)
        return a / b if b else None, a, b
    rz_con = razon(tasas[AB], "todas", True)
    rz_sin = razon(tasas[AB], "todas", False)
    k_ = tasas[AB]
    rr_con = rr_ic(k_[("todas", True, True, "b")], k_[("todas", True, True, "n")], k_[("todas", False, True, "b")],
                   k_[("todas", False, True, "n")])
    rr_cls = {c: rr_ic(k_[(c, True, True, "b")], k_[(c, True, True, "n")], k_[(c, False, True, "b")], k_[(c, False, True, "n")])
              for c in H3_CLS}
    c60 = frac["todas"] >= 0.6
    if c60 and rz_con[0] is not None and rz_con[0] <= 1.2:
        ver = "confirmada"
    elif rz_con[0] is not None and rz_con[0] >= 1.35:
        ver = "refutada"
    elif not c60:
        ver = "refutada"
    else:
        ver = "no concluyente"
    if rev is not None and rev.get("validos", 0) < 0.5 * rev.get("n", 20):
        ver = "no concluyente"
    L = []
    if rev:
        L += [f"**Comprobación previa (a ojo)**: {rev['n']} tramos sin cajas elegidos al azar entre los {len(segs)} tramos "
              f"(mosaicos `h3_tramos_sin_cajas_1.jpg` y `_2.jpg`, lista en `h3_tramos.csv`; tres fotogramas por tramo). "
              f"{rev['resumen']}", ""]
        L += tabla(["Tramo", "Partido", "Inicio", "Duración", "Qué se ve"],
                   [[x["tramo"], x["partido"], x["t_ini"], f"{_num(x['duracion_s'], 1)} s", x["que"]] for x in rev["tramos"]])
        L += [""]
    L += [f"**Filas de la caché de AdaSpot-b** dentro del tramo cubierto por el h5 (fotograma 2r de cada fila). Sin cajas = "
          f"ningún jugador con caja en ese fotograma (no hay fotogramas sin filas: el h5 trae la posición táctica de todos; lo "
          f"que falta es la caja).", ""]
    rows = []
    for z, nombre in (("todas", "Todas"), ("lejos", "A más de 1,5 s de una anotación"), ("cerca", "A ±1 s de una anotación")):
        n_ab = filas[(z, True, False)] + filas[(z, True, True)]
        n_re = filas[(z, False, False)] + filas[(z, False, True)]
        rows.append([nombre, ent(n_ab), pc(frac[z]), ent(n_re), pc(base[z]), pc(n_ab / max(n_ab + n_re, 1))])
    L += tabla(["Filas", "Con la RoI abajo", "…de ellas sin cajas", "Resto", "…de ellas sin cajas", "% de filas con la RoI abajo"], rows)
    L += ["", "**Eventos: % de ciegos** (máximo de su clase a ±0,5 s < 0,05) por grupo, con intervalo de Wilson. Abajo = RoI "
          "de AdaSpot-b en la fila del evento con y ≥ 0,85; con cajas = G1 o G3; sin cajas = G2.", ""]
    rows = []
    for cls in ["todas"] + H3_CLS:
        for m in (AB, C2, TV3):
            cnt = tasas[m]
            cells = [pc_ic(cnt[(cls, ab, cj_, "b")], cnt[(cls, ab, cj_, "n")]) for cj_ in (True, False) for ab in (True, False)]
            rz1, rz2 = razon(cnt, cls, True)[0], razon(cnt, cls, False)[0]
            rows.append([es(cls) if cls != "todas" else "**todas**", corto(m)] + cells + [d2(rz1), d2(rz2)])
    L += tabla(["Clase", "Modelo", "Con cajas, abajo", "Con cajas, resto", "Sin cajas, abajo", "Sin cajas, resto",
                "Razón con cajas", "Razón sin cajas"], rows)
    L += ["", "**AUC receta H1 por grupo** (mismos negativos para los cuatro grupos):", ""]
    rows = []
    for c in H3_CLS:
        for m in (AB, C2, TV3):
            rows.append([es(c), corto(m)] + [f"{d3(auc_g[(m, c, ab, cj_)]['auc'])} ({auc_g[(m, c, ab, cj_)]['n']})"
                                             for cj_ in (True, False) for ab in (True, False)])
    L += tabla(["Clase", "Modelo", "Con cajas, abajo", "Con cajas, resto", "Sin cajas, abajo", "Sin cajas, resto"], rows)
    L += ["", "**Middlesbrough** (sin cajas: solo RoI abajo frente al resto, todas las clases salvo libre directo y gol):", ""]
    rows = [[corto(m), pc_ic(efl_t[m][(True, "b")], efl_t[m][(True, "n")]), pc_ic(efl_t[m][(False, "b")], efl_t[m][(False, "n")]),
             d2(efl_t[m][(True, "b")] / max(efl_t[m][(True, "n")], 1) / max(efl_t[m][(False, "b")] / max(efl_t[m][(False, "n")], 1), 1e-9))]
            for m in (AB, C2, TV3)]
    L += tabla(["Modelo", "Ciegos con la RoI abajo", "Ciegos en el resto", "Razón"], rows)
    resumen = (f"El {pc(frac['todas'])} de las filas con la RoI abajo cae en tramos sin cajas (criterio ≥ 60 %; en el resto de "
               f"filas, {pc(base['todas'])}). Con cajas, AdaSpot-b tiene {pc(rz_con[1])} de ciegos con la RoI abajo frente a "
               f"{pc(rz_con[2])} en el resto (razón {d2(rz_con[0])}, IC {d2(rr_con[1])}-{d2(rr_con[2])}; pase "
               f"{d2(rr_cls['PASS'][0])}, conducción {d2(rr_cls['DRIVE'][0])}; criterio ≤ 1,2 confirma, ≥ 1,35 refuta); sin cajas, "
               f"{pc(rz_sin[1])} frente a {pc(rz_sin[2])} (razón {d2(rz_sin[0])}). T-DEED con cajas: razón "
               f"{d2(razon(tasas[C2], 'todas', True)[0])}; SNB_tv3: {d2(razon(tasas[TV3], 'todas', True)[0])}. Middlesbrough, "
               f"AdaSpot-b: {pc(efl_t[AB][(True, 'b')] / max(efl_t[AB][(True, 'n')], 1))} (n = {efl_t[AB][(True, 'n')]}) frente "
               f"a {pc(efl_t[AB][(False, 'b')] / max(efl_t[AB][(False, 'n')], 1))}.")
    return {"veredicto": ver, "resumen": resumen, "texto": L,
            "datos": {"filas": {"|".join(map(str, k)): v for k, v in filas.items()}, "frac_abajo_sin_cajas": frac,
                      "frac_resto_sin_cajas": base,
                      "tasas": {m: {"|".join(map(str, k)): v for k, v in cnt.items()} for m, cnt in tasas.items()},
                      "razon_con_cajas": rz_con, "razon_sin_cajas": rz_sin, "rr_con_cajas_ic": rr_con, "rr_clases_con_cajas": rr_cls,
                      "auc": {"|".join(map(str, k)): v for k, v in auc_g.items()},
                      "efl": {m: {"|".join(map(str, k)): v for k, v in cnt.items()} for m, cnt in efl_t.items()},
                      "tramos_sin_caja": len(segs), "revision": rev}}


# ----------------------------------------------------------------------------- H4
H4_CLS = ["SHOT", "CROSS", "BALL PLAYER BLOCK"]


def acierto_tipo(cj: Conj, m: str, evs: set) -> tuple[int, int]:
    """(aciertos de clase, eventos con alguna clase ≥ 0,05) entre los eventos `evs`."""
    P = cj.pred(m)
    vocab_m = [c for c in cj.vocab if c in P[0].classes]
    k = n = 0
    for gi, c, j, t in cj.events:
        if (gi, c, j) not in evs:
            continue
        w, v = ganadora(P[gi], t, vocab_m)
        if v >= CIEGO:
            n += 1
            k += w == c
    return k, n


def h4(tv: dict[str, Conj]) -> dict:
    pcb = tv["pcbas"]
    res = {}
    for grp_m in (AB, AB1):
        st = pcb.estados(grp_m)
        for c in pcb.vocab:
            for gname in ("vista", "ciega", "sin dato"):
                evs = {k for k, v in st.items() if k[1] == c and v == gname}
                for m in (grp_m, TV3, C2):
                    res[(grp_m, m, c, gname)] = acierto_tipo(pcb, m, evs)
    dist = {}
    st_ab = pcb.estados(AB)
    for m in (AB, AB1, TV3):
        st_m = pcb.estados(m) if m in (AB, AB1) else st_ab
        P = pcb.pred(m)
        vocab_m = [c for c in pcb.vocab if c in P[0].classes]
        for gname in ("vista", "ciega"):
            cnt = Counter()
            for gi, c, j, t in pcb.events:
                if c == "SHOT" and st_m.get((gi, c, j)) == gname:
                    w, v = ganadora(P[gi], t, vocab_m)
                    cnt[w if v >= CIEGO else "(nada ≥ 0,05)"] += 1
            dist[(m, gname)] = cnt
    L = ["Acierto de clase (clase ganadora a ±0,5 s entre las 8 clases de FOOTPASS, solo eventos con alguna clase ≥ 0,05) "
         "según el ejecutor esté dentro («vista») o fuera («ciega») del recorte de 112×112 del modelo AdaSpot de la fila. "
         "SNB_tv3 y T-DEED se miden en los mismos eventos. Intervalos de Wilson; n = eventos que responden.", ""]
    rows = []
    for c in H4_CLS + ["PASS", "DRIVE", "HEADER", "THROW IN", "PLAYER SUCCESSFUL TACKLE"]:
        for grp_m in (AB, AB1):
            for gname in ("vista", "ciega"):
                rows.append([es(c), f"{corto(grp_m)}: {gname}"] +
                            [pc_ic(*res[(grp_m, m, c, gname)]) for m in (grp_m, TV3, C2)])
    L += tabla(["Clase", "Grupo (RoI de)", "AdaSpot (el de la fila)", "SNB_tv3", "T-DEED"], rows)
    L += ["", "Clase ganadora en los tiros (todos los del grupo, también los que no responden):", ""]
    L += tabla(["Modelo", "Grupo", "Clase ganadora"],
               [[corto(m), gname, ", ".join(f"{es(k)} {v}" for k, v in dist[(m, gname)].most_common())]
                for (m, gname) in dist])
    k_v, n_v = res[(AB, AB, "SHOT", "vista")]
    k_c, n_c = res[(AB, AB, "SHOT", "ciega")]
    kt, nt = res[(AB, TV3, "SHOT", "vista")]
    acc_v = k_v / n_v if n_v else None
    acc_c = k_c / n_c if n_c else None
    acc_t = kt / nt if nt else None
    if min(n_v, n_c) < N_MIN:
        ver = "no concluyente"
    elif acc_v <= 0.5 and acc_t >= 0.75:
        ver = "confirmada"
    elif acc_v >= 0.7 and acc_c < acc_v:
        ver = "refutada"
    else:
        ver = "no concluyente"
    extra = []
    for c in ("CROSS", "BALL PLAYER BLOCK"):
        a, b = res[(AB, AB, c, "vista")], res[(AB, TV3, c, "vista")]
        extra.append(f"{es(c) if extra else es(c).capitalize()} con el ejecutor dentro: AdaSpot-b {pc(a[0] / max(a[1], 1))} "
                     f"(n = {a[1]}) frente a SNB_tv3 {pc(b[0] / max(b[1], 1))}")
    resumen = (f"Tiro con el ejecutor dentro del recorte de AdaSpot-b: {pc(acc_v)} de acierto de clase (n = {n_v}) frente a "
               f"{pc(acc_t)} de SNB_tv3 en los mismos eventos (n = {nt}; el criterio pide 75 %); con el ejecutor fuera: "
               f"{pc(acc_c)} (n = {n_c}). El afinado tv1, con su propia RoI, acierta el tipo del tiro en el "
               f"{pc(res[(AB1, AB1, 'SHOT', 'vista')][0] / max(res[(AB1, AB1, 'SHOT', 'vista')][1], 1))} con el tirador dentro "
               f"(n = {res[(AB1, AB1, 'SHOT', 'vista')][1]}). " + "; ".join(extra) + ".")
    return {"veredicto": ver, "resumen": resumen, "texto": L,
            "datos": {"acierto": {"|".join(k): {"aciertos": v[0], "n": v[1]} for k, v in res.items()},
                      "ganadora_tiro": {f"{m}|{g}": dict(v) for (m, g), v in dist.items()}}}


# ----------------------------------------------------------------------------- H5
H5_CLS = ["PASS", "DRIVE", "HEADER", "THROW IN"]


def stats_dt(x) -> dict:
    x = np.asarray(x, float)
    if not len(x):
        return {"n": 0, "w01": None, "med": None, "p90": None, "media": None}
    a = np.abs(x)
    return {"n": int(len(x)), "w01": float((a <= 0.1 + 1e-9).mean()), "med": float(np.median(a)),
            "p90": float(np.percentile(a, 90)), "media": float(x.mean())}


def h5(tv: dict[str, Conj]) -> dict:
    pcb, efl = tv["pcbas"], tv["efl_val"]
    dts, verif = {}, {}
    for m in (AB, AB1, C2, TV3):
        d = pcb.datos(m)
        vocab_m = d["res"]["classes"]
        em = emparejados(pcb, m, {c: d["thr"] for c in vocab_m}, vocab_m)
        dts[m] = em["dt"]
        for c in vocab_m:   # verificación: mismo desfase que radiografia.analyse
            s = stats_dt([v for k, v in em["dt"].items() if k[1] == c])
            ref = d["res"]["timing"][c]
            verif[(m, c)] = (s["n"] == ref["n"] and (s["n"] == 0 or (abs(s["w01"] - ref["within_0.1"]) < 1e-9
                                                                      and abs(s["med"] - ref["med_abs"]) < 1e-9)))
    st = pcb.estados(AB)
    tabla_g = {}
    for c in H5_CLS + ["todas"]:
        for gname in ("vista", "ciega", "sin dato"):
            evs = {k for k, v in st.items() if (c == "todas" or k[1] == c) and v == gname}
            for m in (AB, C2, TV3):
                tabla_g[(c, gname, m)] = stats_dt([v for k, v in dts[m].items() if k in evs])
            # mismos eventos acertados por los dos (AdaSpot-b y T-DEED)
            both = [k for k in evs if k in dts[AB] and k in dts[C2]]
            tabla_g[(c, gname, "ambos_ab")] = stats_dt([dts[AB][k] for k in both])
            tabla_g[(c, gname, "ambos_c2")] = stats_dt([dts[C2][k] for k in both])
    sesgo = {c: {m: stats_dt([v for k, v in dts[m].items() if k[1] == c])["media"] for m in (AB, AB1)} for c in ("PASS", "DRIVE")}
    dsesgo = {c: sesgo[c][AB1] - sesgo[c][AB] for c in sesgo}
    # Middlesbrough, para la estabilidad entre dominios
    efl_w = {}
    for m in (AB, C2):
        d = efl.datos(m)
        efl_w[m] = d["res"]["timing"]["_all"]["within_0.1"]
    # criterio
    crit = {}
    for c in H5_CLS + ["todas"]:
        v, cg = tabla_g[(c, "vista", AB)], tabla_g[(c, "ciega", AB)]
        v2, cg2 = tabla_g[(c, "vista", C2)], tabla_g[(c, "ciega", C2)]
        if v["n"] and cg["n"] and v2["n"] and cg2["n"]:
            crit[c] = {"ab_v_menos_ab_c": v["w01"] - cg["w01"], "ab_v_menos_c2_v": v["w01"] - v2["w01"],
                       "ab_c_menos_c2_c": cg["w01"] - cg2["w01"], "n_v": v["n"], "n_c": cg["n"]}
    cp = crit["PASS"]
    for c, v in crit.items():
        v["cumple"] = v["ab_v_menos_ab_c"] >= 0.08 and v["ab_v_menos_c2_v"] >= 0.08
        v["misma"] = abs(v["ab_v_menos_c2_v"] - v["ab_c_menos_c2_c"]) <= 0.03 and v["ab_c_menos_c2_c"] > 0
    a1 = crit["todas"]["cumple"] and cp["cumple"]
    a2 = dsesgo["PASS"] >= 0.040 and dsesgo["DRIVE"] < 0.020
    misma = crit["todas"]["misma"]
    ver = "confirmada" if (a1 and a2) else "refutada" if misma else "no concluyente"
    L = ["Desfase de los aciertos al punto de trabajo de cada modelo (pico emparejado − verdad; mismo cálculo que "
         "radiografia.analyse, verificado clase a clase). Grupos por la RoI de AdaSpot-b; T-DEED y SNB_tv3 en los mismos "
         "eventos (sus propios aciertos).", ""]
    rows = []
    for c in H5_CLS + ["todas"]:
        for gname in ("vista", "ciega", "sin dato"):
            cells = []
            for m in (AB, C2, TV3):
                s = tabla_g[(c, gname, m)]
                cells.append(f"{pc(s['w01'])} · {ms(s['med'])} · {ms(s['p90'])} ({s['n']})")
            rows.append([es(c) if c != "todas" else "**todas**", gname] + cells)
    L += tabla(["Clase", "Ejecutor", "AdaSpot-b: ≤ 0,1 s · mediana · p90 (n)", "T-DEED", "SNB_tv3"], rows)
    L += ["", "Mismos eventos acertados por AdaSpot-b y por T-DEED (% a 0,1 s o menos):", ""]
    rows = []
    for c in H5_CLS + ["todas"]:
        for gname in ("vista", "ciega"):
            a, b = tabla_g[(c, gname, "ambos_ab")], tabla_g[(c, gname, "ambos_c2")]
            rows.append([es(c) if c != "todas" else "**todas**", gname, a["n"], pc(a["w01"]), pc(b["w01"])])
    L += tabla(["Clase", "Ejecutor", "n", "AdaSpot-b", "T-DEED"], rows)
    L += ["", "Criterio por clase (pp de aciertos a 0,1 s o menos; cumple = las dos primeras ≥ 8):", ""]
    L += tabla(["Clase", "n vista / ciega", "b vista − b ciega", "b vista − T-DEED vista", "b ciega − T-DEED ciega", "Cumple"],
               [[es(c) if c != "todas" else "**todas**", f"{v['n_v']} / {v['n_c']}", pp(v["ab_v_menos_ab_c"]),
                 pp(v["ab_v_menos_c2_v"]), pp(v["ab_c_menos_c2_c"]), "sí" if v["cumple"] else "no"] for c, v in crit.items()])
    L += ["", f"Sesgo medio (pico − verdad) de los aciertos: pase AdaSpot-b {ms(sesgo['PASS'][AB])}, tv1 {ms(sesgo['PASS'][AB1])} "
          f"(Δ {ms(dsesgo['PASS'])}); conducción {ms(sesgo['DRIVE'][AB])} y {ms(sesgo['DRIVE'][AB1])} (Δ {ms(dsesgo['DRIVE'])}). "
          f"Aciertos a 0,1 s o menos en Middlesbrough (todas las clases comunes): AdaSpot-b {pc(efl_w[AB])}, T-DEED {pc(efl_w[C2])}.",
          "", f"Verificación del desfase frente a radiografia.analyse: {sum(verif.values())} de {len(verif)} pares modelo-clase "
          "coinciden."]
    ct = crit["todas"]
    resumen = (f"Todas las clases: AdaSpot-b acierta a 0,1 s o menos el {pc(tabla_g[('todas', 'vista', AB)]['w01'])} con el "
               f"ejecutor dentro del recorte (n = {ct['n_v']}) y el {pc(tabla_g[('todas', 'ciega', AB)]['w01'])} fuera "
               f"(n = {ct['n_c']}); T-DEED en los mismos grupos {pc(tabla_g[('todas', 'vista', C2)]['w01'])} y "
               f"{pc(tabla_g[('todas', 'ciega', C2)]['w01'])}. En los eventos que aciertan los dos: "
               f"{pc(tabla_g[('todas', 'vista', 'ambos_ab')]['w01'])} frente a {pc(tabla_g[('todas', 'vista', 'ambos_c2')]['w01'])} "
               f"en vista y {pc(tabla_g[('todas', 'ciega', 'ambos_ab')]['w01'])} frente a {pc(tabla_g[('todas', 'ciega', 'ambos_c2')]['w01'])} "
               f"en ciega. Cumplen por clase: " + ", ".join(f"{es(c)} (n = {v['n_v']} / {v['n_c']})" for c, v in crit.items()
                                                           if v["cumple"] and c != "todas")
               + "; no: " + ", ".join(f"{es(c)} (n = {v['n_v']} / {v['n_c']})" for c, v in crit.items() if not v["cumple"] and c != "todas")
               + ". "
               f"Pase: AdaSpot-b acierta a 0,1 s o menos el {pc(tabla_g[('PASS', 'vista', AB)]['w01'])} con el ejecutor dentro "
               f"del recorte (n = {cp['n_v']}) y el {pc(tabla_g[('PASS', 'ciega', AB)]['w01'])} fuera (n = {cp['n_c']}); "
               f"T-DEED en los mismos grupos, {pc(tabla_g[('PASS', 'vista', C2)]['w01'])} y {pc(tabla_g[('PASS', 'ciega', C2)]['w01'])}. "
               f"Ventaja de AdaSpot-b sobre T-DEED: {pp(cp['ab_v_menos_c2_v'])} pp en vista y {pp(cp['ab_c_menos_c2_c'])} pp en "
               f"ciega. Sesgo tv1 − AdaSpot-b: pase {ms(dsesgo['PASS'])}, conducción {ms(dsesgo['DRIVE'])}.")
    return {"veredicto": ver, "resumen": resumen, "texto": L,
            "datos": {"grupos": {"|".join(k): v for k, v in tabla_g.items()}, "sesgo": sesgo, "dif_sesgo": dsesgo,
                      "criterio": crit, "efl_w01": efl_w, "verif_ok": sum(verif.values()), "verif_n": len(verif)}}


# ----------------------------------------------------------------------------- H6
H6_MODELS = [AB, ABA, AS, ASA]
H6_FUERA = {"DRIVE", "CROSS", "OUT", "BALL PLAYER BLOCK", "PLAYER SUCCESSFUL TACKLE", "FREE KICK", "GOAL"}


def h6(am: dict[str, Conj]) -> dict:
    res = {}
    for ds, cj in am.items():
        clases = [c for c in cj.vocab if c not in H6_FUERA]
        for m in H6_MODELS:
            for c in clases:
                a = auc_receta(cj, m, c, sep=FONDO_AMATEUR_S)
                n, b, s = ciegos(cj, m, c)
                res[(ds, c, m)] = {**a, "ciegos": b / max(n, 1), "mudos": s / max(n, 1), "n_ev": n}
    crit = {}
    for ds in am:
        a = {m: res[(ds, "PASS", m)] for m in H6_MODELS}
        crit[ds] = {"dif_auc_s": a[AB]["auc"] - a[AS]["auc"], "dif_auc_adabn": a[AB]["auc"] - a[ABA]["auc"],
                    "razon_ciegos_s": a[AB]["ciegos"] / a[AS]["ciegos"] if a[AS]["ciegos"] else None,
                    "razon_ciegos_adabn": a[AB]["ciegos"] / a[ABA]["ciegos"] if a[ABA]["ciegos"] else None}
        c_ = crit[ds]
        c_["cumple"] = (abs(c_["dif_auc_s"]) <= 0.03 and abs(c_["dif_auc_adabn"]) <= 0.03
                        and (c_["razon_ciegos_s"] or 0) >= 3 and (c_["razon_ciegos_adabn"] or 0) >= 3)
    orig = [ds for ds in am if not ds.endswith("_limpia")]
    ok = [crit[ds]["cumple"] for ds in orig]
    peor = [ds for ds in orig if crit[ds]["dif_auc_s"] < -0.03 or crit[ds]["dif_auc_adabn"] < -0.03]
    ver = "confirmada" if all(ok) else "refutada" if len(peor) == len(orig) else "no concluyente"
    L = ["AUC receta H1 con negativos a más de 3 s de cualquier anotación (incluidas faltas, saques y córneres) y % de ciegos "
         "(< 0,05 a ±0,5 s), dentro del tramo anotado y con el fps real. Fuera DRIVE y las clases que la verdad amateur no "
         "anota. Las filas «verdad limpia» repiten la medida con la verdad auditada (sin las ventanas de dudosos).", ""]
    rows = []
    for (ds, c, m), a in res.items():
        rows.append([TITULO_DS[ds], es(c), corto(m), a["n"], d3(a["auc"]) + ic_txt(a["lo"], a["hi"]), pc(a["ciegos"]), pc(a["mudos"])])
    L += tabla(["Partido", "Clase", "Modelo", "n", "AUC", "Ciegos", "Mudos (< 0,01)"], rows)
    L += ["", "Criterio en pase (|ΔAUC| ≤ 0,03 frente a -s y frente a -b AdaBN, con ciegos al menos el triple):", ""]
    rows = [[TITULO_DS[ds], sg(v["dif_auc_s"]), sg(v["dif_auc_adabn"]), d2(v["razon_ciegos_s"]), d2(v["razon_ciegos_adabn"]),
             "sí" if v["cumple"] else "no"] for ds, v in crit.items()]
    L += tabla(["Partido", "ΔAUC b − s", "ΔAUC b − b AdaBN", "Ciegos b / s", "Ciegos b / b AdaBN", "Cumple"], rows)
    resumen = ("Pase, AUC (AdaSpot-b · -b AdaBN · -s · -s AdaBN) y ciegos de AdaSpot-b: "
               + "; ".join(f"{TITULO_DS[ds]} " + " · ".join(d3(res[(ds, 'PASS', m)]['auc']) for m in H6_MODELS)
                           + f", ciegos {pc(res[(ds, 'PASS', AB)]['ciegos'])} frente a {pc(res[(ds, 'PASS', AS)]['ciegos'])} (-s) y "
                           f"{pc(res[(ds, 'PASS', ABA)]['ciegos'])} (AdaBN)" for ds in am)
               + ". Criterio en pase (|ΔAUC| ≤ 0,03 frente a -s y a -b AdaBN con el triple de ciegos): "
               + "; ".join(f"{TITULO_DS[ds]} ΔAUC {sg(v['dif_auc_s'])} y {sg(v['dif_auc_adabn'])}, ciegos {d2(v['razon_ciegos_s'])} y "
                           f"{d2(v['razon_ciegos_adabn'])} veces" for ds, v in crit.items() if not ds.endswith("_limpia"))
               + ": la separabilidad sí cae, sobre todo en La Roca. La prueba decisiva (cabezas auxiliares en amateur) necesita GPU.")
    return {"veredicto": ver, "resumen": resumen, "texto": L,
            "datos": {"auc": {"|".join(k): v for k, v in res.items()}, "criterio": crit}}


# ----------------------------------------------------------------------------- H7
def h7(tv: dict[str, Conj]) -> dict:
    pcb = tv["pcbas"]
    st = pcb.estados(AB)
    res = {}
    for m in (AB, C2, TV3):
        P = pcb.pred(m)
        vocab_m = [c for c in pcb.vocab if c in P[0].classes]
        cnt = Counter()
        for gi, c, j, t in pcb.events:
            if c not in ("PASS", "DRIVE"):
                continue
            g = st.get((gi, c, j))
            if g not in ("vista", "ciega"):
                continue
            w, v = ganadora(P[gi], t, vocab_m)
            otra = "DRIVE" if c == "PASS" else "PASS"
            cnt[(c, g, "n")] += 1
            cnt[(c, g, "conf")] += (w == otra and v >= CIEGO)
            cnt[(c, g, "resp")] += v >= CIEGO
        res[m] = cnt
    def tasa(cnt, c, g, resp=False):
        n = cnt[(c, g, "resp" if resp else "n")]
        return cnt[(c, g, "conf")] / n if n else None
    rz = {}
    for m in (AB, C2, TV3):
        cnt = res[m]
        for c in ("PASS", "DRIVE", "ambas"):
            if c == "ambas":
                v = sum(cnt[(x, "vista", "conf")] for x in ("PASS", "DRIVE")) / max(sum(cnt[(x, "vista", "n")] for x in ("PASS", "DRIVE")), 1)
                ci = sum(cnt[(x, "ciega", "conf")] for x in ("PASS", "DRIVE")) / max(sum(cnt[(x, "ciega", "n")] for x in ("PASS", "DRIVE")), 1)
            else:
                v, ci = tasa(cnt, c, "vista"), tasa(cnt, c, "ciega")
            rz[(m, c)] = {"vista": v, "ciega": ci, "razon": v / ci if ci else None}
    ic7 = {}
    for m in (AB, C2, TV3):
        cnt = res[m]
        ic7[m] = rr_ic(sum(cnt[(x, "vista", "conf")] for x in ("PASS", "DRIVE")), sum(cnt[(x, "vista", "n")] for x in ("PASS", "DRIVE")),
                       sum(cnt[(x, "ciega", "conf")] for x in ("PASS", "DRIVE")), sum(cnt[(x, "ciega", "n")] for x in ("PASS", "DRIVE")))
    a = rz[(AB, "ambas")]["razon"]
    b = rz[(C2, "ambas")]["razon"]
    ventaja = {g: rz[(C2, "ambas")][g] - rz[(AB, "ambas")][g] for g in ("vista", "ciega")}
    if a is not None and a <= 0.6 and b is not None and 0.8 <= b <= 1.2:
        ver = "confirmada"
    elif a is not None and a >= 0.9:
        ver = "refutada"
    else:
        ver = "no concluyente"
    L = ["Tasa de confusión pase → conducción y conducción → pase (clase ganadora a ±0,5 s ≥ 0,05 entre las 8 clases) sobre "
         "todos los eventos del grupo (con caja del ejecutor), con la RoI de AdaSpot-b; T-DEED y SNB_tv3 en los mismos eventos.", ""]
    rows = []
    for c in ("PASS", "DRIVE"):
        for m in (AB, C2, TV3):
            cnt = res[m]
            rows.append([f"{es(c)} → {es('DRIVE' if c == 'PASS' else 'PASS')}", corto(m),
                         pc_ic(cnt[(c, 'vista', 'conf')], cnt[(c, 'vista', 'n')]), pc_ic(cnt[(c, 'ciega', 'conf')], cnt[(c, 'ciega', 'n')]),
                         d2(rz[(m, c)]["razon"]), f"{pc(tasa(cnt, c, 'vista', True))} / {pc(tasa(cnt, c, 'ciega', True))}"])
    for m in (AB, C2, TV3):
        rows.append(["**las dos**", corto(m), pc(rz[(m, "ambas")]["vista"]), pc(rz[(m, "ambas")]["ciega"]),
                     f"{d2(rz[(m, 'ambas')]['razon'])} [{d2(ic7[m][1])}-{d2(ic7[m][2])}]", ""])
    L += tabla(["Confusión", "Modelo", "Vista", "Ciega", "Razón vista / ciega", "Entre los que responden (vista / ciega)"], rows)
    resumen = (f"Confusión pase ↔ conducción de AdaSpot-b: {pc(rz[(AB, 'ambas')]['vista'])} con el ejecutor dentro del recorte "
               f"y {pc(rz[(AB, 'ambas')]['ciega'])} fuera (razón {d2(a)}, IC {d2(ic7[AB][1])}-{d2(ic7[AB][2])}; criterio ≤ 0,6); "
               f"T-DEED en los mismos eventos {pc(rz[(C2, 'ambas')]['vista'])} y {pc(rz[(C2, 'ambas')]['ciega'])} (razón {d2(b)}; "
               f"control 0,8-1,2). La ventaja de AdaSpot-b sobre T-DEED es de {pp(ventaja['vista'])} pp con el ejecutor dentro "
               f"y de {pp(ventaja['ciega'])} pp fuera: casi toda se mantiene sin la rama de detalle sobre el ejecutor. Por "
               f"dirección: pase → conducción {pc(rz[(AB, 'PASS')]['vista'])} / {pc(rz[(AB, 'PASS')]['ciega'])} (razón "
               f"{d2(rz[(AB, 'PASS')]['razon'])}), conducción → pase {pc(rz[(AB, 'DRIVE')]['vista'])} / "
               f"{pc(rz[(AB, 'DRIVE')]['ciega'])} (razón {d2(rz[(AB, 'DRIVE')]['razon'])}).")
    return {"veredicto": ver, "resumen": resumen, "texto": L,
            "datos": {"razones": {"|".join(k): v for k, v in rz.items()}, "ic_razon": ic7, "ventaja_sobre_tdeed": ventaja,
                      "recuentos": {m: {"|".join(k): v for k, v in cnt.items()} for m, cnt in res.items()}}}


# ----------------------------------------------------------------------------- H8
def h8(tv: dict[str, Conj]) -> dict:
    efl, pcb = tv["efl_val"], tv["pcbas"]
    d1, d2_, dc = efl.datos(AB1), efl.datos(AB2), efl.datos(C2)
    n_by = Counter(c for _, c, _, _ in efl.events)
    clases = [c for c in d1["res"]["classes"] if n_by[c] >= 20]
    filas = []
    for c in clases:
        n, b1, _ = ciegos(efl, AB1, c)
        _, b2, _ = ciegos(efl, AB2, c)
        caida = 1 - b2 / b1 if b1 else None
        filas.append({"c": c, "n": n, "ciegos_tv1": b1 / n, "ciegos_tv2r2": b2 / n, "caida": caida,
                      "p90": dc["res"]["timing"][c]["p90_abs"], "n_aciertos_c2": dc["res"]["timing"][c]["n"],
                      "f1_g_tv1": d1["res"]["per_class"][c]["f1"], "f1_g_tv2r2": d2_["res"]["per_class"][c]["f1"],
                      "f1_o_tv1": d1["res"]["per_class"][c]["f1_own"], "f1_o_tv2r2": d2_["res"]["per_class"][c]["f1_own"]})
    val = [f for f in filas if f["caida"] is not None]
    rho, pv = spearman([f["caida"] for f in val], [f["p90"] for f in val])
    pv1 = pv / 2 if rho > 0 else 1 - pv / 2
    pcb_b = {}
    for c in [c for c in pcb.vocab]:
        n, b1, _ = ciegos(pcb, AB1, c)
        _, b2, _ = ciegos(pcb, AB2, c)
        pcb_b[c] = (n, b1 / max(n, 1), b2 / max(n, 1))
    f_ = {f["c"]: f for f in filas}
    esc = {c: abs(f_[c]["f1_o_tv2r2"] - f_[c]["f1_o_tv1"]) <= 0.02 and f_[c]["f1_g_tv2r2"] > f_[c]["f1_g_tv1"] for c in clases}
    ref_sep = all(f_[c]["f1_o_tv2r2"] - f_[c]["f1_o_tv1"] >= 0.05 for c in ("OUT", "THROW IN"))
    if rho >= 0.6 and esc.get("OUT") and esc.get("THROW IN"):
        ver = "confirmada"
    elif ref_sep or rho < 0.6:
        ver = "refutada"
    else:
        ver = "no concluyente"
    L = [f"Middlesbrough, clases con 20 eventos o más ({len(clases)}). Caída relativa de ciegos de tv1 a tv2r2 "
         f"(1 − ciegos_tv2r2 / ciegos_tv1) frente a la dispersión del ancla (p90 de |Δt| de los aciertos de T-DEED al punto de "
         f"trabajo).", ""]
    rows = [[es(f["c"]), f["n"], pc(f["ciegos_tv1"]), pc(f["ciegos_tv2r2"]), pc(f["caida"]) if f["caida"] is not None else "—",
             ms(f["p90"]), f"{_num(100 * f['f1_g_tv1'], 1)} → {_num(100 * f['f1_g_tv2r2'], 1)}",
             f"{_num(100 * f['f1_o_tv1'], 1)} → {_num(100 * f['f1_o_tv2r2'], 1)}"] for f in filas]
    L += tabla(["Clase", "n", "Ciegos tv1", "Ciegos tv2r2", "Caída relativa", "p90 |Δt| T-DEED", "F1 umbral global tv1 → tv2r2",
                "F1 umbral propio tv1 → tv2r2"], rows)
    L += ["", f"Spearman ρ = {d3(rho)} (n = {len(val)} clases; p unilateral {d3(pv1)}). Umbral global: tv1 {d2(d1['thr'])}, "
          f"tv2r2 {d2(d2_['thr'])}; F1 micro {_num(100 * d1['res']['micro'][2], 1)} → {_num(100 * d2_['res']['micro'][2], 1)}.",
          "", "FOOTPASS (contexto): ciegos tv1 → tv2r2: " + ", ".join(f"{es(c)} {pc(v[1])} → {pc(v[2])} (n = {v[0]})"
                                                                    for c, v in pcb_b.items()) + "."]
    resumen = (f"ρ de Spearman entre la caída de ciegos (tv1 → tv2r2) y el p90 de |Δt| de T-DEED: {d3(rho)} con {len(val)} clases "
               f"(criterio ≥ 0,6): el radio quita ciegos en casi todas las clases (caída del "
               f"{pc(min(f['caida'] for f in val if f['c'] not in ('SHOT', 'BALL PLAYER BLOCK')), 0)} al "
               f"{pc(max(f['caida'] for f in val), 0)} salvo tiro y bloqueo), no más en las de ancla dispersa. Umbral global "
               f"{d2(d1['thr'])} → {d2(d2_['thr'])}. F1 con umbral propio: fuera {_num(100 * f_['OUT']['f1_o_tv1'], 1)} → "
               f"{_num(100 * f_['OUT']['f1_o_tv2r2'], 1)}, banda {_num(100 * f_['THROW IN']['f1_o_tv1'], 1)} → "
               f"{_num(100 * f_['THROW IN']['f1_o_tv2r2'], 1)}; con umbral global, fuera {_num(100 * f_['OUT']['f1_g_tv1'], 1)} → "
               f"{_num(100 * f_['OUT']['f1_g_tv2r2'], 1)} y banda {_num(100 * f_['THROW IN']['f1_g_tv1'], 1)} → "
               f"{_num(100 * f_['THROW IN']['f1_g_tv2r2'], 1)}. Ciegos de fuera {pc(f_['OUT']['ciegos_tv1'])} → "
               f"{pc(f_['OUT']['ciegos_tv2r2'])}, banda {pc(f_['THROW IN']['ciegos_tv1'])} → {pc(f_['THROW IN']['ciegos_tv2r2'])}.")
    return {"veredicto": ver, "resumen": resumen, "texto": L,
            "datos": {"filas": filas, "rho": rho, "p_unilateral": pv1, "escala": esc, "pcbas": pcb_b,
                      "thr": {"tv1": d1["thr"], "tv2r2": d2_["thr"]}}}


# ----------------------------------------------------------------------------- H9
def h9(tv: dict[str, Conj]) -> dict:
    res = {}
    for ds in ("efl_val", "pcbas"):
        cj = tv[ds]
        for m in (AB, AB2, TV3, C2):
            P = cj.pred(m)
            for c in ("BALL PLAYER BLOCK", "PLAYER SUCCESSFUL TACKLE"):
                a1 = auc_receta(cj, m, c)
                pos, neg, pos0, neg0, cerca = [], [], [], [], 0
                vistos = set()
                for gi, g in enumerate(cj.games):
                    p = P[gi]
                    col = p.classes.index(c)
                    otros = sorted((t2, c2, j2) for c2, v in g.gt.items() if c2 != c for j2, t2 in enumerate(v))
                    ot = np.array([x[0] for x in otros])
                    for j, t in enumerate(g.gt.get(c, [])):
                        if not len(ot):
                            continue
                        idx = np.where(np.abs(ot - t) <= 1.0)[0]
                        if not len(idx):
                            continue
                        pos.append(pos_pm1(p, t, col))
                        pos0.append(float(p.probs[min(p.row(t), len(p.probs) - 1), col]))
                        for i in idx:
                            t2, c2, j2 = otros[i]
                            cerca += abs(t2 - t) <= 0.24
                            if (gi, c2, j2) in vistos:
                                continue
                            vistos.add((gi, c2, j2))
                            neg.append(pos_pm1(p, t2, col))
                            neg0.append(float(p.probs[min(p.row(t2), len(p.probs) - 1), col]))
                a2 = auc_ic(pos, neg)
                a20 = auc_ic(pos0, neg0)
                res[(ds, m, c)] = {"fondo": a1, "vecinos": a2, "vecinos_fila": a20, "n_con_vecino": len(pos),
                                   "n_vecinos": len(neg), "pares_a_024": cerca}
    crit = {}
    for ds in ("efl_val", "pcbas"):
        for c in ("BALL PLAYER BLOCK", "PLAYER SUCCESSFUL TACKLE"):
            r, r2 = res[(ds, AB, c)], res[(ds, AB2, c)]
            v, f, v2 = r["vecinos"]["auc"], r["fondo"]["auc"], r2["vecinos"]["auc"]
            crit[(ds, c)] = {"confirma": v <= 0.75 and f >= 0.95 and v2 - v <= 0.05, "refuta": v >= 0.85,
                             "valida": not (ds == "efl_val" and c == "PLAYER SUCCESSFUL TACKLE")}
    for k, v in crit.items():
        v["n_con_vecino"] = res[(k[0], AB, k[1])]["n_con_vecino"]
    valid = [k for k, v in crit.items() if v["valida"] and v["n_con_vecino"] >= 30]
    if any(crit[k]["refuta"] for k in crit if crit[k]["valida"]):
        ver = "refutada"
    elif valid and all(crit[k]["confirma"] for k in valid):
        ver = "confirmada"
    else:
        ver = "no concluyente"
    L = ["(1) AUC receta H1 frente al fondo lejano; (2) AUC de p_c (máximo a ±1 fila) entre cada bloqueo o entrada que tiene "
         "algún evento anotado de otra clase a ±1 s y esos eventos vecinos (cada vecino cuenta una vez). Entre paréntesis, la "
         "(2) con la fila exacta en lugar de ±1 fila. «Pares a ≤ 0,24 s»: vecinos tan cerca que las ventanas de ±1 fila se "
         "solapan.", ""]
    rows = []
    for (ds, m, c), r in res.items():
        rows.append([TITULO_DS[ds], es(c), corto(m), r["fondo"]["n"], d3(r["fondo"]["auc"]) + ic_txt(r["fondo"]["lo"], r["fondo"]["hi"]),
                     f"{r['n_con_vecino']} / {r['n_vecinos']}", d3(r["vecinos"]["auc"]) + ic_txt(r["vecinos"]["lo"], r["vecinos"]["hi"])
                     + f" ({d3(r['vecinos_fila']['auc'])})", r["pares_a_024"]])
    L += tabla(["Conjunto", "Clase", "Modelo", "n", "(1) frente al fondo", "Con vecino / vecinos", "(2) frente a los vecinos",
                "Pares a ≤ 0,24 s"], rows)
    resumen = ("AdaSpot-b, (1) / (2): "
               + "; ".join(f"{es(c)} en {TITULO_DS[ds]} {d3(res[(ds, AB, c)]['fondo']['auc'])} / {d3(res[(ds, AB, c)]['vecinos']['auc'])} "
                           f"(n = {res[(ds, AB, c)]['n_con_vecino']}; tv2r2 {d3(res[(ds, AB2, c)]['vecinos']['auc'])}, "
                           f"SNB_tv3 {d3(res[(ds, TV3, c)]['vecinos']['auc'])})" for ds, c in crit)
               + f". Veredicto con las celdas de 30 o más eventos con vecino ({', '.join(f'{es(c)} en {TITULO_DS[ds]}' for ds, c in valid)}); "
               "las demás (n < 30) se dan como indicio. T-DEED, que ve el fotograma entero a 796×448, tampoco separa el bloqueo "
               f"de sus vecinos en FOOTPASS ({d3(res[('pcbas', C2, 'BALL PLAYER BLOCK')]['vecinos']['auc'])}).")
    return {"veredicto": ver, "resumen": resumen, "texto": L,
            "datos": {"res": {"|".join(k): v for k, v in res.items()}, "criterio": {"|".join(k): v for k, v in crit.items()}}}


# ----------------------------------------------------------------------------- H10
def inestables(roi: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(salto, abajo, válida) por fila: salto = algún centro a ±w filas a más de SALTO (distancia euclídea normalizada)."""
    n = len(roi)
    ok = np.isfinite(roi).all(1)
    salto = np.zeros(n, bool)
    r = np.where(ok[:, None], roi, 0)
    for k in range(1, w + 1):
        d = np.hypot(*(r[k:] - r[:-k]).T)
        both = ok[k:] & ok[:-k]
        big = both & (d > SALTO)
        salto[k:] |= big
        salto[:-k] |= big
    abajo = ok & (r[:, 0] >= ABAJO)
    return salto, abajo, ok


def h10(tv: dict[str, Conj]) -> dict:
    efl = tv["efl_val"]
    d = efl.datos(AB)
    vocab_m = d["res"]["classes"]
    thr_g = d["thr"]
    s_g = sobrantes(efl, AB, {c: thr_g for c in vocab_m})
    ok_ver = all(s_g["fp"][c] == d["res"]["fp"][c] for c in vocab_m)
    thr_o = {c: d["res"]["per_class"][c]["thr_own"] for c in vocab_m}
    s_o = sobrantes(efl, AB, thr_o)
    pd = ("PASS", "DRIVE")
    fp_g = suma_fp(s_g["fp"], pd)
    fant_g = sum(s_g["fp"][c].get("fantasma", 0) for c in pd)
    fp_o = suma_fp(s_o["fp"], pd)
    rec_g = {c: s_g["rec"][c][0] / max(sum(s_g["rec"][c]), 1) for c in vocab_m}
    rec_o = {c: s_o["rec"][c][0] / max(sum(s_o["rec"][c]), 1) for c in vocab_m}
    rec_pd = (sum(s_g["rec"][c][0] for c in pd) / max(sum(sum(s_g["rec"][c]) for c in pd), 1),
              sum(s_o["rec"][c][0] for c in pd) / max(sum(sum(s_o["rec"][c]) for c in pd), 1))
    no_fant = 1 - fant_g / max(fp_g, 1)
    baja = 1 - fp_o / max(fp_g, 1)
    # sobrantes por hora en filas con la RoI inestable (salto o abajo) frente al resto; controles: eventos anotados y T-DEED
    dc = efl.datos(C2)
    s_c2 = sobrantes(efl, C2, {c: dc["thr"] for c in dc["res"]["classes"]})
    inst = {}
    for gi, g in enumerate(efl.games):
        p = efl.pred(AB)[gi]
        roi = efl.roi(AB, gi)
        w = int(round(TOL * p.fps / p.stride))
        salto, abajo, ok = inestables(roi, w)
        t = np.arange(len(roi)) * p.stride / p.fps
        en = ok & (t >= g.span[0]) & (t <= g.span[1])
        inst[gi] = (salto | abajo, en, p)
    tasa = Counter()
    for gi, (un, en, p) in inst.items():
        seg = p.stride / p.fps / 3600
        tasa[("h", True)] += float((un & en).sum() * seg)
        tasa[("h", False)] += float((~un & en).sum() * seg)
        g = efl.games[gi]
        for c, v in g.gt.items():
            if c in R.EXCLUDED:
                continue
            for t in v:
                r = min(p.row(t), len(un) - 1)
                if en[r]:
                    tasa[("gt", bool(un[r]))] += 1
    for nombre, lista in (("ab", s_g["lista"]), ("c2", s_c2["lista"])):
        for gi, t, c, kind, fant in lista:
            un, en, p = inst[gi]
            r = min(p.row(t), len(un) - 1)
            if not en[r]:
                continue
            tasa[(nombre, bool(un[r]))] += 1
            if c in pd:
                tasa[(nombre + "_pd", bool(un[r]))] += 1
    def por_h(k, u):
        return tasa[(k, u)] / tasa[("h", u)] if tasa[("h", u)] else None
    rz = {k: (por_h(k, True) / por_h(k, False)) if por_h(k, False) else None for k in ("ab", "ab_pd", "c2", "c2_pd", "gt")}
    calib = {m: efl.datos(m)["res"]["calib"] for m in (AB, C2)}
    cumple = no_fant >= 0.6 and baja >= 0.4 and (rec_pd[0] - rec_pd[1]) <= 0.03
    ver = "confirmada" if cumple else ("refutada" if no_fant < 0.6 or baja < 0.4 else "no concluyente")
    L = [f"Middlesbrough, AdaSpot-b. Sobrantes por tipo (taxonomía de radiografia.analyse) al umbral global ({d2(thr_g)}) y con "
         f"el umbral propio de cada clase (óptimo de F1 de la radiografía). Verificación: al umbral global los recuentos "
         f"coinciden con radiografia.analyse: {'sí' if ok_ver else 'NO'}.", ""]
    kinds = list(R.FP_KINDS) + ["fantasma"]
    rows = []
    for c in ("PASS", "DRIVE", "HIGH PASS"):
        for nombre, s, th in (("global", s_g, thr_g), ("propio", s_o, thr_o[c])):
            rows.append([es(c), f"{nombre} ({d2(th)})", suma_fp(s["fp"], [c])] + [s["fp"][c].get(k, 0) for k in kinds]
                        + [pc((rec_g if nombre == "global" else rec_o)[c])])
    L += tabla(["Clase", "Umbral", "Sobrantes"] + list(kinds) + ["Recall"], rows)
    L += ["", f"Pase + conducción: {fp_g} sobrantes al umbral global, de ellos {fant_g} fantasmas (a más de 1,5 s de cualquier "
          f"evento): el {pc(no_fant)} no lo son (criterio ≥ 60 %). Con el umbral propio: {fp_o} ({pc(-baja)} de cambio; criterio "
          f"−40 % o más) y recall {pc(rec_pd[0])} → {pc(rec_pd[1])} (criterio: perder 3 pp como mucho).",
          "", f"**RoI inestable** (salto de más de {_num(SALTO, 2)} del fotograma a ±0,5 s, o RoI abajo): sobrantes por hora en esas "
          f"filas frente al resto ({_num(tasa[('h', True)], 2)} h frente a {_num(tasa[('h', False)], 2)} h). Controles: eventos "
          f"anotados por hora y sobrantes de T-DEED (a su propio umbral) en las mismas filas.", ""]
    rows = []
    for k, nombre in (("ab", "Sobrantes de AdaSpot-b"), ("ab_pd", "…de pase y conducción"), ("c2", "Sobrantes de T-DEED"),
                      ("c2_pd", "…de pase y conducción"), ("gt", "Eventos anotados")):
        rows.append([nombre, d2(por_h(k, True)), d2(por_h(k, False)), d2(rz[k])])
    L += tabla(["Por hora", "RoI inestable", "Resto", "Razón"], rows)
    L += ["", "**Calibración** (radiografia.analyse: todos los picos ≥ 0,01 de todas las clases, emparejados 1 a 1; precisión por "
          "tramo de confianza):", ""]
    bins = list(calib[AB])
    L += tabla(["Modelo"] + [b.replace(".", ",") for b in bins], [[corto(m)] + [f"{_num(100 * v['prec'], 0) + ' %' if v['prec'] is not None else '—'} ({v['n']})"
                                              for v in calib[m].values()] for m in (AB, C2)])
    resumen = (f"Pase + conducción: el {pc(no_fant)} de los {fp_g} sobrantes está a 1,5 s o menos de un evento anotado; con el "
               f"umbral propio pasan a {fp_o} ({pc(-baja)}), con recall {pc(rec_pd[0])} → {pc(rec_pd[1])}. Sobrantes por hora con "
               f"la RoI inestable frente al resto: AdaSpot-b {d2(por_h('ab', True))} / {d2(por_h('ab', False))} (razón {d2(rz['ab'])}); "
               f"T-DEED en las mismas filas, razón {d2(rz['c2'])}; eventos anotados, razón {d2(rz['gt'])}. Picos ≥ 0,9: AdaSpot-b "
               f"{calib[AB]['0.90-1.01']['n']}, T-DEED {calib[C2]['0.90-1.01']['n']}; precisión entre 0,3 y 0,7: AdaSpot-b "
               f"{pc(calib[AB]['0.30-0.50']['prec'], 0)} y {pc(calib[AB]['0.50-0.70']['prec'], 0)}, T-DEED "
               f"{pc(calib[C2]['0.30-0.50']['prec'], 0)} y {pc(calib[C2]['0.50-0.70']['prec'], 0)}.")
    return {"veredicto": ver, "resumen": resumen, "texto": L,
            "datos": {"fp_global": s_g["fp"], "fp_propio": s_o["fp"], "thr_global": thr_g, "thr_propio": thr_o,
                      "no_fantasma": no_fant, "baja": baja, "recall_pd": rec_pd, "verificacion": ok_ver,
                      "tasas": {"|".join(map(str, k)): v for k, v in tasa.items()}, "razones": rz, "calibracion": calib}}


# ----------------------------------------------------------------------------- H11
def h11(tv: dict[str, Conj]) -> dict:
    res = {}
    for ds in ("efl_val", "pcbas"):
        cj = tv[ds]
        for base, ctr in ((AB, ABC), (AS, ASC)):
            db, dc = cj.datos(base), cj.datos(ctr)
            for c in ("CROSS", "THROW IN", "HEADER"):
                res[(ds, base, c)] = {"f1_sal": db["res"]["per_class"][c]["f1"], "f1_ctr": dc["res"]["per_class"][c]["f1"],
                                      "f1o_sal": db["res"]["per_class"][c]["f1_own"], "f1o_ctr": dc["res"]["per_class"][c]["f1_own"],
                                      "auc_sal": auc_receta(cj, base, c)["auc"], "auc_ctr": auc_receta(cj, ctr, c)["auc"]}
            res[(ds, base, "micro")] = {"f1_sal": db["micro"][2], "f1_ctr": dc["micro"][2]}
    ref = json.loads(GT_ROI.read_text())
    ap = {}
    for k in ("pcbas/big", "pcbas/small", "efl/big", "efl/small"):
        m = ref.get(k, {}).get("metrics", {})
        if m.get("") and m.get("_ctrroi"):
            ap[k] = {c: (m[""]["per_class"].get(c), m["_ctrroi"]["per_class"].get(c)) for c in ("CROSS", "THROW IN", "HEADER")}
            ap[k]["media"] = (m[""]["at1"], m["_ctrroi"]["at1"])
    L = ["Lo que se puede medir sin GPU: (b) recorte central frente a (c) saliencia, con las cachés _ctrroi. Falta (a), la "
         "rama alta apagada en la fusión, que es la referencia del criterio.", ""]
    rows = []
    for (ds, m, c), r in res.items():
        if c == "micro":
            rows.append([TITULO_DS[ds], corto(m), "**F1 micro**", f"{_num(100 * r['f1_sal'], 1)} → {_num(100 * r['f1_ctr'], 1)}", "", ""])
            continue
        rows.append([TITULO_DS[ds], corto(m), es(c), f"{_num(100 * r['f1_sal'], 1)} → {_num(100 * r['f1_ctr'], 1)}",
                     f"{_num(100 * r['f1o_sal'], 1)} → {_num(100 * r['f1o_ctr'], 1)}", f"{d3(r['auc_sal'])} → {d3(r['auc_ctr'])}"])
    L += tabla(["Conjunto", "Modelo", "Clase", "F1 umbral global (c → b)", "F1 umbral propio (c → b)", "AUC receta H1 (c → b)"], rows)
    if ap:
        L += ["", "AP@0,5 s de §7.14 (`output/benchmark/adaspot_gt_roi/resumen.json`, saliencia → recorte central; en SN-BAS test "
              "y FOOTPASS, no en Middlesbrough):", ""]
        L += tabla(["Conjunto/modelo", "Centro", "Banda", "Cabezazo", "Media (at1)"],
                   [[k] + [f"{_num(v[c][0], 1)} → {_num(v[c][1], 1)}" for c in ("CROSS", "THROW IN", "HEADER")]
                    + [f"{_num(v['media'][0], 2)} → {_num(v['media'][1], 2)}"] for k, v in ap.items()])
    resumen = ("Sin la variante (a) no se puede decidir si el recorte sin acción resta o solo deja de sumar. Lo medible: con el "
               "recorte central, AdaSpot-b pasa de F1 " + ", ".join(
                   f"{_num(100 * res[(ds, AB, 'micro')]['f1_sal'], 1)} a {_num(100 * res[(ds, AB, 'micro')]['f1_ctr'], 1)} "
                   f"({TITULO_DS[ds]})" for ds in ("efl_val", "pcbas"))
               + " y AdaSpot-s de " + ", ".join(
                   f"{_num(100 * res[(ds, AS, 'micro')]['f1_sal'], 1)} a {_num(100 * res[(ds, AS, 'micro')]['f1_ctr'], 1)}"
                   for ds in ("efl_val", "pcbas")) + ".")
    return {"veredicto": "no concluyente", "resumen": resumen, "texto": L,
            "datos": {"res": {"|".join(k): v for k, v in res.items()}, "ap_714": ap}}


# ----------------------------------------------------------------------------- informe
FUNCS = {"H1": h1, "H2": h2, "H3": h3, "H4": h4, "H5": h5, "H6": h6, "H7": h7, "H8": h8, "H9": h9, "H10": h10, "H11": h11}
ADAPTACIONES = {
    "H1": "Receta tal como está escrita (positivos a ±1 fila, negativos fila a fila, sin quitar G2). La condición «|Δ| ≤ 0,01» "
          "se aplica literal (bilateral) y se da también la lectura unilateral (Δ ≥ −0,01), porque una AUC mejor que la de "
          "T-DEED no contradice que la ceguera sea de escala. La recuperación de «bajo el umbral» y la precisión se suman en las "
          "6 clases; el punto de partida es el umbral global óptimo de FOOTPASS (oráculo de la radiografía). Añadido: las AUC y "
          "cajas relativas de cinco_cajas.md, la recuperación con el umbral oráculo por clase de FOOTPASS, la TPR a FPR del 1 % y "
          "del 0,1 % por fila (la AUC no mira la cola alta del fondo, que es donde está el umbral) y la masa Σ p_c de los ciegos.",
    "H2": "Se hace la parte con CPU: grupos por la RoI de cada AdaSpot (T-DEED y SNB_tv3 con los grupos de AdaSpot-b), mismos "
          "negativos para los dos grupos e intervalos por remuestreo. La prueba decisiva (cabeza auxiliar de baja resolución) "
          "necesita GPU y queda pendiente; como sustituto parcial se da el recorte central. Se añade la comprobación de «único "
          "déficit» con la AUC de todas las clases.",
    "H3": "No hay fotogramas sin filas en el h5 (trae la posición táctica de los 22 jugadores en cada fotograma); «sin cajas» "
          "es ningún jugador con caja, que es el mismo criterio de G2 en visibilidad_footpass.py. La revisión a ojo se hace con "
          "tres fotogramas por tramo. Las AUC por grupo usan los mismos negativos (todo el fondo).",
    "H4": "Tal como está escrito, con la RoI propia de cada AdaSpot (-b y tv1) para decidir «vista» o «ciega»; SNB_tv3 y "
          "T-DEED en los mismos eventos.",
    "H5": "Aciertos = eventos emparejados al umbral global de cada modelo (mismo desfase que radiografia.analyse). El grupo "
          "lo marca la RoI de AdaSpot-b; T-DEED se mide en los mismos eventos. «La misma ventaja en ciega» se formaliza como "
          "|ventaja_vista − ventaja_ciega| ≤ 3 pp con ventaja positiva en ciega.",
    "H6": "Parte con CPU tal como está escrita; se añade la verdad limpia de la auditoría como comprobación. La prueba con "
          "cabezas auxiliares necesita GPU y queda pendiente.",
    "H7": "Denominador: todos los eventos del grupo (como en el 311 de 3.059 de la hipótesis); se da también la tasa entre los "
          "que responden (≥ 0,05). Criterio sobre las dos confusiones sumadas; refuta si la razón de AdaSpot-b es 0,9 o más.",
    "H8": "Tal como está escrito. Si una clase no tiene ciegos con tv1, su caída relativa no está definida y queda fuera de la "
          "correlación.",
    "H9": "En (2) los positivos son los bloqueos o entradas con algún vecino de otra clase a ±1 s; cada vecino cuenta una vez. "
          "Se da también la versión con la fila exacta. Se añade T-DEED de referencia.",
    "H10": "Taxonomía de radiografia.analyse reimplementada con umbral por clase (verificada al umbral global). Recall de pase "
           "y conducción sumados. Salto de RoI: distancia euclídea en coordenadas normalizadas entre el centro de la fila y "
           "algún centro a ±0,5 s; filas sin clip fuera.",
    "H11": "Necesita GPU para la variante (a); no se ejecuta. Se dan las cifras medibles de (b) frente a (c).",
}


def lectura(r: dict) -> list[str]:
    """Lectura conjunta: qué dicen las hipótesis sobre los puntos fuertes y débiles de AdaSpot-b (cifras de `datos`)."""
    L = []
    def d(h):
        return r[h]["datos"] if h in r else None
    if d("H1") and d("H2"):
        a, c, u = d("H1")["auc"], d("H1")["ciegos"], d("H1")["umbral"][AB]["total"]
        t2 = d("H2")["todas"]
        L.append(f"- **Detectar que hay acción (TV)**. En FOOTPASS la «ceguera» de AdaSpot-b en pase y conducción es sobre todo de "
                 f"escala: separa evento y fondo como T-DEED (AUC de pase {d3(a['pcbas|PASS|' + AB]['auc'])} frente a "
                 f"{d3(a['pcbas|PASS|' + C2]['auc'])}) y deja más pases por encima del 1 % más alto de su fondo "
                 f"({pc(a['pcbas|PASS|' + AB]['tpr1'], 0)} frente a {pc(a['pcbas|PASS|' + C2]['tpr1'], 0)}). Pero ningún umbral por "
                 f"clase la recupera: los de Middlesbrough rescatan {u['recup']} de {u['bajo']} FN «bajo el umbral» y el oráculo de "
                 f"FOOTPASS {u['recup_o']}; y {u['sin_respuesta']} FN no pasan de 0,01. Es ceguera real en tiro (a FPR 0,1 %: "
                 f"{pc(a['pcbas|SHOT|' + AB]['tpr01'], 0)} frente a {pc(a['pcbas|SHOT|' + C2]['tpr01'], 0)}; el "
                 f"{pc(c['pcbas|SHOT|' + AB][2] / c['pcbas|SHOT|' + AB][0], 0)} de los tiros por debajo de 0,01), en fuera "
                 f"(Middlesbrough: {d3(t2['efl_val|OUT'][AB]['auc'])} frente a {d3(t2['efl_val|OUT'][C2]['auc'])}) y en la banda "
                 f"sin el lanzador en plano (FOOTPASS: {d3(d('H2')['pcbas'][AB + '|sin dato']['auc'])} frente a "
                 f"{d3(d('H2')['pcbas'][C2 + '|sin dato']['auc'])}; en repeticiones y primeros planos, "
                 f"{d3(d('H2')['pcbas'][AB + '|G2']['auc'])} frente a {d3(d('H2')['pcbas'][C2 + '|G2']['auc'])}). En Middlesbrough "
                 f"(ninguno de los dos entrenó con él) T-DEED separa igual o mejor en las 10 clases (Δ AUC de "
                 f"{sg(max(v[AB]['auc'] - v[C2]['auc'] for k, v in t2.items() if k.startswith('efl_val')))} a "
                 f"{sg(min(v[AB]['auc'] - v[C2]['auc'] for k, v in t2.items() if k.startswith('efl_val')))}).")
    if d("H6"):
        a = d("H6")["auc"]
        L.append(f"- **Detectar en amateur**. No es solo escala: la AUC de pase de AdaSpot-b cae en La Roca a "
                 f"{d3(a['la_roca|PASS|' + AB]['auc'])} (AdaSpot-s {d3(a['la_roca|PASS|' + AS]['auc'])}) y AdaBN la devuelve a "
                 f"{d3(a['la_roca|PASS|' + ABA]['auc'])}: las estadísticas de BatchNorm cambian también el orden, no solo la escala.")
    if d("H5"):
        g = d("H5")["grupos"]
        L.append(f"- **Instante (punto fuerte)**. Con el ejecutor dentro del recorte, AdaSpot-b acierta a 0,1 s o menos el "
                 f"{pc(g['todas|vista|' + AB]['w01'])} frente al {pc(g['todas|vista|' + C2]['w01'])} de T-DEED; con el ejecutor "
                 f"fuera, en los eventos que aciertan los dos, {pc(g['todas|ciega|ambos_ab']['w01'])} frente a "
                 f"{pc(g['todas|ciega|ambos_c2']['w01'])}: la precisión temporal la pone la rama de detalle cuando ve al ejecutor. "
                 f"Excepción: la banda.")
    if d("H7") and d("H4"):
        z, ac = d("H7")["razones"], d("H4")["acierto"]
        sv, st1 = ac[f"{AB}|{AB}|SHOT|vista"], ac[f"{AB1}|{AB1}|SHOT|vista"]
        L.append(f"- **Tipo**. Pase frente a conducción: AdaSpot-b confunde menos que T-DEED con el ejecutor dentro "
                 f"({pc(z[AB + '|ambas']['vista'])} frente a {pc(z[C2 + '|ambas']['vista'])}) y también fuera "
                 f"({pc(z[AB + '|ambas']['ciega'])} frente a {pc(z[C2 + '|ambas']['ciega'])}): la ventaja no viene de ver el contacto. "
                 f"Tiro: con el tirador dentro del recorte, el público acierta el tipo en {sv['aciertos']} de {sv['n']} y el afinado "
                 f"tv1 (misma arquitectura, su propia RoI) en {st1['aciertos']} de {st1['n']} (muestras pequeñas): lo arregla el "
                 f"afinado sin tocar la arquitectura, así que el fallo es de datos o de entrenamiento y no de lo que ve el recorte."
                 + (f" Bloqueo: ningún modelo lo separa de sus vecinos en FOOTPASS (T-DEED "
                    f"{d3(d('H9')['res']['pcbas|' + C2 + '|BALL PLAYER BLOCK']['vecinos']['auc'])}, AdaSpot-b "
                    f"{d3(d('H9')['res']['pcbas|' + AB + '|BALL PLAYER BLOCK']['vecinos']['auc'])})." if d("H9") else ""))
    if d("H3") and d("H10"):
        h3d, h10d = d("H3"), d("H10")
        L.append(f"- **RoI**. La RoI clavada abajo no marca repeticiones ({pc(h3d['frac_abajo_sin_cajas']['todas'])} de esas filas "
                 f"sin cajas, frente al {pc(h3d['frac_resto_sin_cajas']['todas'])} del resto), pero en juego vivo coincide con "
                 f"más ciegos de AdaSpot-b (razón {d2(h3d['rr_con_cajas_ic'][0])}) y no de T-DEED. La RoI inestable no produce "
                 f"sobrantes (razón por hora {d2(h10d['razones']['ab'])}, la misma que la de eventos anotados, "
                 f"{d2(h10d['razones']['gt'])}).")
    if d("H8"):
        h8d = d("H8")
        L.append(f"- **Radio de positivos**. Radio 2 quita ciegos en casi todas las clases, no solo en las de instante ambiguo "
                 f"(ρ = {d3(h8d['rho'])}), y sube el umbral global de {d2(h8d['thr']['tv1'])} a {d2(h8d['thr']['tv2r2'])}: corrige "
                 f"la escala; el F1 con umbral propio apenas cambia salvo en fuera.")
    return L


# Qué componente del artículo (índice en components) y qué limitación (índice en limitations) pone a prueba cada hipótesis,
# y la lectura que deja su veredicto (las cifras están en la sección de cada hipótesis).
MAPA = {
    "H1": ([8], [13, 17], "Un solo positivo por evento sí comprime la confianza (silencios), pero en FOOTPASS solo explica la "
                          "ceguera de pase, conducción y centro; en tiro y en Middlesbrough es ceguera real. Ningún umbral por "
                          "clase la arregla: haría falta recalibrar o cambiar la cabeza y la pérdida."),
    "H2": ([0, 5], [14], "Fuera y banda son los mayores déficits; la colocación del recorte no los explica (el recorte central "
                         "no cambia su AUC). En FOOTPASS la banda falla en repeticiones y primeros planos, donde T-DEED sí la ve."),
    "H3": ([1, 3], [3, 16], "La RoI clavada abajo no marca repeticiones; en juego vivo coincide con más ciegos de AdaSpot-b y "
                            "no de T-DEED."),
    "H4": ([5], [2, 14], "El tipo del tiro del modelo público no falla por lo que ve el recorte: el afinado lo corrige con la "
                         "misma arquitectura. Centro y bloqueo fallan igual en SNB_tv3."),
    "H5": ([5], [], "Beneficio confirmado: la precisión temporal viene de la rama de detalle cuando el recorte contiene al "
                    "ejecutor; fuera del recorte, AdaSpot-b iguala a T-DEED."),
    "H6": ([10], [19], "La BatchNorm fuera de dominio cambia el orden (AUC), no solo la escala; AdaBN lo devuelve."),
    "H7": ([5], [], "La ventaja en pase frente a conducción casi no depende de que el recorte vea el contacto."),
    "H8": ([8], [13], "El radio corrige la escala en casi todas las clases, no solo en las de instante ambiguo."),
    "H9": ([], [14], "En FOOTPASS ni AdaSpot ni T-DEED (fotograma entero) separan bien el bloqueo de la acción vecina: es de "
                     "datos y de definición de la etiqueta, no de resolución ni de RoI."),
    "H10": ([12, 1], [], "Los sobrantes de pase y conducción caen junto a acciones reales y no se quitan con un umbral por "
                         "clase; la RoI inestable no los produce."),
    "H11": ([6], [], "Sin GPU no se puede saber si un recorte sin acción resta en la fusión por máximo."),
}


def tabla_mapa(resultados: dict, art: dict) -> list[str]:
    comp, lim = art["components"], art["limitations"]
    rows = []
    for k, v in resultados.items():
        cs, ls, txt = MAPA[k]
        rows.append([k, "; ".join(f"{comp[i]['name']} («{comp[i]['claimed_benefit'].split('.')[0]}»)" for i in cs) or "—",
                     " ".join(lim[i]["text"].split(". ")[0].rstrip(".") + "." for i in ls) or "—",
                     v["veredicto"], txt])
    return tabla(["Hipótesis", "Componente del artículo (beneficio que se le atribuye)", "Limitación que pone a prueba",
                  "Veredicto", "Lectura"], rows)


def informe(resultados: dict, art: dict, verif: dict | None) -> str:
    hyp = {h["id"]: h for h in art["hypotheses"]}
    L = ["# Hipótesis sobre AdaSpot: comprobación con datos", "",
         f"Generado por `scripts/benchmark/hipotesis_adaspot.py` ({time.strftime('%Y-%m-%d %H:%M %Z')}), sin GPU, sobre las "
         "cachés de TV (Middlesbrough y FOOTPASS val: game_18, game_24 y game_47) y amateur (Vandalia y La Roca). Hipótesis y "
         "pruebas: `output/radiografia_clases/articulos/adaspot.json`. Recetas comunes en la cabecera del script. Muestras "
         "pequeñas (n < 30) señaladas en cada tabla por su n.", "",
         "## Resumen", ""]
    L += tabla(["Hipótesis", "Veredicto", "Cifras"], [[k, f"**{v['veredicto']}**", v["resumen"]] for k, v in resultados.items()])
    lc = lectura(resultados)
    if lc:
        L += ["", "## Lectura conjunta", ""] + lc
    L += ["", "## Qué pone a prueba cada hipótesis", "",
          "Componentes y limitaciones de `articulos/adaspot.json`. Datos de `our_setup` en los que se apoyan las pruebas: "
          "recorte fijo de 112×112 sobre 796×448 (τ = 0), centro guardado en la caché = media de los dos clips solapados, tope "
          "del centro en y ≈ 0,857, un solo fotograma positivo por evento, cachés a paso 2 con 25 fps declarados (en amateur se "
          "impone el fps real) y cabezas auxiliares borradas en la inferencia (por eso las pruebas de rama necesitan GPU).", ""]
    L += tabla_mapa(resultados, art)
    if verif:
        L += ["", "## Verificación de la pista del ejecutor", "",
              "Reproducción del «acierto del selector» de §7.14 (`output/benchmark/adaspot_gt_roi/resumen.json`) con la pista "
              "de `adaspot_gt_roi._pcbas` y el centro de saliencia de las cachés públicas:", ""]
        rows = []
        for m, v in verif.items():
            rows.append([corto(m), "todas", v["aqui"]["con_dato"], v["ref"]["con_dato"], _num(v["aqui"]["hit"], 1), _num(v["ref"]["hit"], 1)])
            for c, x in v["aqui"]["per_class"].items():
                r = v["ref"]["per_class"].get(c, {})
                rows.append([corto(m), es(c), x["n"], r.get("n", "—"), _num(x["hit"], 1), _num(r["hit"], 1) if r else "—"])
        L += tabla(["Modelo", "Clase", "Eventos con dato (aquí)", "(§7.14)", "% vista (aquí)", "(§7.14)"], rows)
        L += ["", "Coincide salvo un tiro sin dato aquí y diferencias de 0,1-0,3 pp por clase: §7.14 tomó la saliencia de la caché "
              "_gtroi, que es la misma rama global puntuada en otra pasada."]
    L += ["", "## Verificación independiente", "",
          "`output/radiografia_clases/hipotesis/verif_adaspot.log`: otra implementación (lectura directa de las cachés y de "
          "Labels-ball.json, AUC con `scipy.stats.mannwhitneyu`) reproduce exactamente las AUC de pase por partido, las de pase y "
          "tiro en FOOTPASS, los ciegos, los mudos, la TPR a FPR del 1 % y las AUC de fuera en Middlesbrough (AdaSpot-b, tv1, "
          "tv2r2 y T-DEED), siempre que el tiempo se pase a fila con el fps que declara cada caché, como hace radiografia.Pred. "
          "Aviso sobre ese protocolo: en game_24 las cachés de la familia T-DEED (challenge2, SNB_tv3 y SNB_pano1) declaran "
          "24,99995 fps, mientras que FOOTPASS se anota a 25 exactos; con 25 fps, 501 de los 1.976 eventos de game_24 caen una fila "
          "más tarde (desfase máximo 0,146 filas). Con 25 fps exactos T-DEED pasa de 0,983 a 0,985 en el pase de game_24, de "
          "0,997 a 1,000 en el tiro de FOOTPASS y de 1,4 % a 1,5 % de pases ciegos. Ningún veredicto cambia; las cachés de "
          "AdaSpot declaran 25 fps."]
    for k, v in resultados.items():
        h = hyp[k]
        L += ["", f"## {k}. {h['model']} · {h['stage']}", "", f"**Hipótesis.** {h['hypothesis']}", "",
              f"**Prueba escrita.** {h['test']}", "", f"**Cómo se ha hecho.** {ADAPTACIONES[k]}", ""]
        L += v["texto"]
        L += ["", f"**Veredicto: {v['veredicto']}.** {v['resumen']}"]
    return "\n".join(L) + "\n"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solo", nargs="*", default=list(FUNCS))
    ap.add_argument("--mosaico", action="store_true", help="solo el mosaico de 20 tramos sin cajas (H3)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mosaico:
        mosaico()
        return
    art = json.loads(ART.read_text())
    tv = {ds: Conj(ds) for ds in ("pcbas", "efl_val")}
    am = None
    resultados = {}
    verif = verificar_contencion(tv["pcbas"]) if any(h in args.solo for h in ("H2", "H4", "H5", "H7")) else None
    for k in args.solo:
        t0 = time.time()
        log.info("=== %s", k)
        if k == "H6":
            if am is None:
                am = {ds: Conj(ds) for ds in ("vandalia", "la_roca", "vandalia_limpia", "la_roca_limpia")}
            resultados[k] = FUNCS[k](am)
        else:
            resultados[k] = FUNCS[k](tv)
        log.info("%s: %s (%.0f s)\n  %s", k, resultados[k]["veredicto"], time.time() - t0, resultados[k]["resumen"])
    (OUT / "adaspot.md").write_text(informe(resultados, art, verif))
    js = {"generado": time.strftime("%Y-%m-%d %H:%M"), "verificacion_pista": verif,
          "hipotesis": {k: {"veredicto": v["veredicto"], "resumen": v["resumen"], "adaptacion": ADAPTACIONES[k], "datos": v["datos"]}
                        for k, v in resultados.items()}}
    (OUT / "adaspot.json").write_text(json.dumps(js, ensure_ascii=False, indent=1, default=_json))
    log.info("-> %s", OUT / "adaspot.md")


def _json(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (set, tuple)):
        return list(x)
    raise TypeError(type(x))


if __name__ == "__main__":
    main()
