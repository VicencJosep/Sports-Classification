"""Qué hace cada rama de AdaSpot en TV, evento a evento (§7.38 §3).

AdaSpot ve cada fotograma dos veces (artículo §3.1; `output/radiografia_clases/articulos/adaspot.json`):
  - rama GLOBAL: el fotograma entero reducido a 398×224;
  - rama de DETALLE («alta resolución»): un recorte de 112×112 px del fotograma reducido a 796×448, centrado donde la
    saliencia de la rama global es máxima (en SN-BAS el tamaño es fijo: τ = 0). En un vídeo 1920×1080 son 270×270 px: el
    14 % del ancho, el 25 % del alto y el 3,5 % del área. `get_rois` (models/adaspot/repo/model/model.py) trunca el
    centro a píxel y lo acota a [56, 391] en alto y a [56, 739] en ancho.
Las dos se funden con el máximo canal a canal antes de la GRU. La caché guarda por fila el centro (y, x) normalizado del
recorte usado (`roi_used`, media de los dos clips solapados) y el de la saliencia (`roi_saliency`). Las cachés `*_ctrroi`
son los mismos pesos con el recorte fijo en el centro de la imagen: la rama global y la saliencia no cambian (la
`roi_saliency` de las dos cachés es idéntica; se comprueba), solo cambia lo que ve la rama de detalle.

Qué mide, sin GPU, sobre las cachés y los resultados por evento ya verificados de `radiografia_clases.py`
(`output/radiografia_clases/<conjunto>/_intermedio/<modelo>.json`; si la clave no coincide, se recalculan aquí):
  1. Transición evento a evento saliencia → recorte central, por modelo (-b, -s), conjunto y clase, en las cinco cajas
     absolutas y relativas. El recorte central va a su umbral óptimo y también al de la saliencia (mismo umbral: solo
     cambia lo que ve la rama de detalle). Aciertos que se mantienen, que se pierden (y a qué caja van) y que se ganan;
     sobrantes por hora y por tipo de cada variante; AUC por clase; y la misma transición según cuánto se solapaba el
     recorte de saliencia con el central (si apenas se solapan, la rama de detalle ve otra cosa).
  2. Cobertura en FOOTPASS G1 (ejecutor con caja en el h5 táctico en el fotograma del evento): ¿el recorte contiene los
     pies del ejecutor («dentro»), toca su caja sin los pies («roza») o no la toca («fuera»)? Cinco cajas por estado y
     clase, con T-DEED y SNB_tv3 de control (no tienen recorte: si también fallan más «fuera», la falta de cobertura
     marca eventos difíciles, no la causa). Efecto de la rama de detalle por celdas (¿el recorte de saliencia contiene al
     ejecutor? × ¿el central lo contiene?) al mismo umbral, y sensibilidad con la ventana de ±0,5 s.
  3. ¿Datos o arquitectura?: 2×2 {AdaSpot-b, T-DEED} × {pesos públicos, receta de TV}: AdaSpot_big → AdaSpot_big_tv1 y
     SoccerNetBall_challenge2 → SNB_tv3 (efecto de los datos en cada arquitectura), y AdaSpot_big_tv1 frente a SNB_tv3
     (arquitectura a igualdad de datos), por clase y caja; en FOOTPASS G1, también por cobertura.
El umbral forzado se obtiene llamando a `radiografia_clases.per_model` con `analyse` envuelto para que devuelva ese
umbral (solo durante la llamada; no se toca ningún fichero). Se comprueba de dos maneras: al umbral óptimo reproduce
evento a evento lo guardado, y a cualquier umbral sus TP/FP/FN por clase coinciden con `radiografia.counts_at`.

Uso (contenedor, sin GPU):
    python -m scripts.benchmark.adaspot_ramas [--texto fichero.md | --texto -]
`--texto`: respuesta corta y conclusiones por clase (dos partes separadas por una línea «%%»); se guarda en
<salida>/texto.md y se reutiliza si no se pasa. Salida: output/radiografia_clases/adaspot_ramas/{informe.md,
resumen.json, eventos.csv, _intermedio/}.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import logging
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.benchmark import radiografia as R
from scripts.benchmark import radiografia_clases as RC
from scripts.benchmark import visibilidad_footpass as V

log = logging.getLogger("adaspot_ramas")

OUT = RC.OUT / "adaspot_ramas"
CONJUNTOS = ("pcbas", "efl_val")
NOMBRE = {"pcbas": "FOOTPASS val", "efl_val": "Middlesbrough"}
TAM = {"b": "AdaSpot_big", "s": "AdaSpot_small"}
CTR = "_ctrroi"
T_DEED, TV3, B_TV1 = "SoccerNetBall_challenge2", "SNB_tv3", "AdaSpot_big_tv1"
CORTO = {**RC.SHORT, "AdaSpot_big_ctrroi": "AdaSpot-b ctr", "AdaSpot_small_ctrroi": "AdaSpot-s ctr",
         B_TV1: "AdaSpot-b tv1", "AdaSpot_small_tv1": "AdaSpot-s tv1"}
CAJAS = RC.CAJAS                     # acierto · confianza · tipo · instante · deteccion
FALLOS = CAJAS[1:]
ESCALAS = {"rel": "caja_rel", "abs": "caja"}
ROI = 112                            # lado del recorte (roi_size del config de SN-BAS, τ = 0)
HR_H, HR_W = 448, 796                # fotograma del que se recorta (hr_dim)
CENTRO = (0.5, 0.5)                  # recorte fijo de las cachés *_ctrroi
ESTADOS = ("dentro", "roza", "fuera")
RECORTES = {"b": "AdaSpot_big", "s": "AdaSpot_small", "b_tv1": B_TV1, "s_tv1": "AdaSpot_small_tv1", "ctr": None}
W_EV = int(round(R.TOL * 25 / 2))    # ±0,5 s en filas de la caché (paso 2 a 25 fps): 6
SOLAPE = (("> 50 %", lambda x: x > 0.5), ("1-50 %", lambda x: 0 < x <= 0.5), ("0 %", lambda x: x == 0))
FP_TIPOS = ("otra clase", "a destiempo", "duplicado", "sobre otro evento", "sin evento")
N_MIN = 30


# ----------------------------------------------------------------------------- formato
def pc(a: float, n: float, nd: int = 0) -> str:
    return "—" if not n else f"{100 * a / n:.{nd}f}".replace(".", ",")


def num(x: float | None, nd: int = 1) -> str:
    return "—" if x is None else f"{x:.{nd}f}".replace(".", ",")


def pp(x: float | None) -> str:
    return "—" if x is None else f"{x:+.0f}"


def corto(m: str) -> str:
    return CORTO.get(m, m)


def cls_lbl(c: str, n: int) -> str:
    return f"{RC.es(c)} ({RC.miles(n)}{' †' if n < N_MIN else ''})" if c != "total" else f"**Total ({RC.miles(n)})**"


def cajas_txt(cnt: Counter | dict, n: int, negrita: bool = True) -> str:
    """acierto · confianza · tipo · instante · detección en % de n; en negrita, el fallo mayor."""
    if not n:
        return "—"
    vals = [cnt.get(b, 0) for b in CAJAS]
    txt = [pc(v, n) for v in vals]
    if negrita:
        worst = max(range(1, 5), key=lambda i: vals[i])
        if vals[worst]:
            txt[worst] = f"**{txt[worst]}**"
    return " · ".join(txt)


def fallos_txt(d: dict) -> str:
    """Recuentos confianza · tipo · instante · detección."""
    return " · ".join(str(d.get(b, 0)) for b in FALLOS)


def table(rows, header) -> str:
    return R.table(rows, header)


# ----------------------------------------------------------------------------- datos por conjunto y modelo
class Conjunto:
    def __init__(self, ds: str):
        self.ds = ds
        self.games, self.vocab, self.merge_hp, self.spec = RC.load_set(ds, False)
        self.hours = sum(g.span[1] - g.span[0] for g in self.games) / 3600.0
        self.events = RC.gt_events(self.games, self.vocab)
        self.vis, self.con_caja = RC.visibilidad(ds, self.games, self.events)
        self.t = {(gi, c, j): t for gi, c, j, t in self.events}
        self.n = Counter(c for _, c, _, _ in self.events)

    def orden(self, clases) -> list[str]:
        return sorted(clases, key=lambda c: (-self.n[c], c))


def cache_path(g, m: str) -> Path:
    return g.stem.with_name(f"{g.stem.name}.tdeed.{m}.npz")


def cargar(cj: Conjunto, m: str) -> dict:
    """Resultado por evento de `radiografia_clases.per_model` al umbral óptimo: el guardado si su clave coincide."""
    key = RC.cache_key(m, cj.games, cj.vocab, cj.merge_hp, cj.spec)
    for f in (RC.OUT / cj.ds / "_intermedio" / f"{m}.json", OUT / "_intermedio" / cj.ds / f"{m}.json"):
        if f.exists():
            d = json.loads(f.read_text())
            if d.get("key") == key:
                d["_fuente"] = str(f.relative_to(R.ROOT))
                return d
    log.info("%s · %s: calculando (no hay resultado guardado con esta clave)", cj.ds, m)
    d = RC.per_model(m, cj.games, cj.vocab, cj.merge_hp, cj.hours, cj.spec, cj.vis, cj.con_caja)
    if d is None:
        raise SystemExit(f"faltan cachés de {m} en {cj.ds}")
    d["key"] = key
    f = OUT / "_intermedio" / cj.ds / f"{m}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(d, ensure_ascii=False))
    d["_fuente"] = str(f.relative_to(R.ROOT))
    return d


@contextlib.contextmanager
def umbral_forzado(thr: float):
    """`per_model` toma el umbral de `analyse`: aquí devuelve `thr` solo durante la llamada. Su comprobación contra
    `analyse()` (hecha al umbral óptimo) no vale a otro umbral: se sustituye por `comprobar_umbral`."""
    orig_a, orig_v = RC.analyse, RC.verify

    def analyse_f(*a, **k):
        res = orig_a(*a, **k)
        return None if res is None else {**res, "thr_optimo": res["thr"], "thr": float(thr)}

    RC.analyse = analyse_f
    RC.verify = lambda *a, **k: {"ok": None, "checks": {}, "diffs": [], "totales": {}, "ref": {}}
    try:
        yield
    finally:
        RC.analyse, RC.verify = orig_a, orig_v


def comprobar_umbral(cj: Conjunto, m: str, d: dict) -> dict:
    """TP / FP / FN por clase recontados de los eventos y sobrantes frente a `radiografia.counts_at` al mismo umbral."""
    preds = [R.Pred(g, m, cj.merge_hp) for g in cj.games]
    clases = d["res"]["classes"]
    cnt = R.counts_at(cj.games, preds, clases, d["thr"])
    aqui = {c: [0, 0, 0] for c in clases}
    for _, c, _, e in d["events"]:
        aqui[c][0 if e["cat"] == "acierto" else 2] += 1
    for c in clases:
        aqui[c][1] = sum(v for k, v in d["fp"].get(c, {}).items() if k != "fantasma")
    diffs = [f"{c}: aquí {aqui[c]} · counts_at {list(cnt[c])}" for c in clases if aqui[c] != list(cnt[c])]
    return {"ok": not diffs, "diffs": diffs, "micro": list(R.micro_f1(cnt, d["res"]["common"]))}


def cargar_forzado(cj: Conjunto, m: str, thr: float) -> dict:
    key = RC.cache_key(m, cj.games, cj.vocab, cj.merge_hp, cj.spec) + f"|umbral {thr:.2f}"
    f = OUT / "_intermedio" / cj.ds / f"{m}@{thr:.2f}.json"
    if f.exists():
        d = json.loads(f.read_text())
        if d.get("key") == key:
            return d
    log.info("%s · %s: calculando al umbral %.2f", cj.ds, m, thr)
    with umbral_forzado(thr):
        d = RC.per_model(m, cj.games, cj.vocab, cj.merge_hp, cj.hours, cj.spec, cj.vis, cj.con_caja)
    d["key"] = key
    d["verif"] = comprobar_umbral(cj, m, d)
    d["micro"] = d["verif"]["micro"]
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(d, ensure_ascii=False))
    return d


def evmap(d: dict) -> dict:
    return {(gi, c, j): e for gi, c, j, e in d["events"]}


def identicos(d1: dict, d2: dict) -> dict:
    """¿Mismo resultado evento a evento (categoría y las dos cajas) y mismos sobrantes?"""
    e1, e2 = evmap(d1), evmap(d2)
    dif = [k for k in e1 if k not in e2 or tuple(e1[k][x] for x in ("cat", "caja", "caja_rel"))
           != tuple(e2[k][x] for x in ("cat", "caja", "caja_rel"))]
    return {"ok": not dif and len(e1) == len(e2) and d1["fp"] == d2["fp"], "eventos": len(e1),
            "distintos": len(dif), "sobrantes_iguales": d1["fp"] == d2["fp"]}


# ----------------------------------------------------------------------------- agregados
def trans(eA: dict, eB: dict, keys, escala: str) -> dict:
    """Matriz de transición de cajas entre dos variantes en los eventos `keys`."""
    k = ESCALAS[escala]
    M = Counter((eA[x][k], eB[x][k]) for x in keys)
    out = {"n": len(keys), "acierto_a": sum(v for (a, _), v in M.items() if a == "acierto"),
           "acierto_b": sum(v for (_, b), v in M.items() if b == "acierto"),
           "se_mantienen": M[("acierto", "acierto")],
           "se_pierden_a": {b: M[("acierto", b)] for b in FALLOS},
           "se_ganan_de": {a: M[(a, "acierto")] for a in FALLOS},
           "reparto_a": {b: sum(v for (a, _), v in M.items() if a == b) for b in CAJAS},
           "reparto_b": {b: sum(v for (_, a), v in M.items() if a == b) for b in CAJAS},
           "matriz": {f"{a}→{b}": M[(a, b)] for a in CAJAS for b in CAJAS if M[(a, b)]}}
    out["se_pierden"] = sum(out["se_pierden_a"].values())
    out["se_ganan"] = sum(out["se_ganan_de"].values())
    return out


def sobrantes(d: dict, hours: float, clases) -> dict:
    tot = Counter()
    por_clase = {}
    for c in clases:
        f = d["fp"].get(c, {})
        por_clase[c] = sum(v for k, v in f.items() if k != "fantasma") / hours
        tot.update(f)
    return {"por_tipo_h": {k: tot[k] / hours for k in (*FP_TIPOS, "fantasma")},
            "total_h": sum(tot[k] for k in FP_TIPOS) / hours, "total": sum(tot[k] for k in FP_TIPOS),
            "por_clase_h": por_clase}


def grupos(keys, clases) -> dict[str, list]:
    out = {c: sorted(k for k in keys if k[1] == c) for c in clases}
    out = {c: v for c, v in out.items() if v}
    out["total"] = sorted(k for c in out for k in out[c])
    return out


# ----------------------------------------------------------------------------- geometría del recorte
def recorte(cy: float, cx: float) -> tuple[int, int]:
    """Centro entero (fila, columna) del recorte en el fotograma de 796×448, como `get_rois` (trunca y acota)."""
    ch = min(max(int(cy * HR_H), ROI // 2), HR_H - ROI // 2 - 1)
    cw = min(max(int(cx * HR_W), ROI // 2), HR_W - ROI // 2 - 1)
    return ch, cw


def estado(b: tuple, ch: int, cw: int) -> dict:
    """Caja (x, y, w, h) en píxeles de 796×448 frente al recorte de centro (ch, cw). Mismo criterio de borde que
    `adaspot_roi_report.selector` (|d| ≤ 56)."""
    x, y, w, h = b
    m = ROI / 2
    pies = abs(x + w / 2 - cw) <= m and abs(y + h - ch) <= m
    centro = abs(x + w / 2 - cw) <= m and abs(y + h / 2 - ch) <= m
    toca = min(x + w, cw + m) > max(x, cw - m) and min(y + h, ch + m) > max(y, ch - m)
    entera = x >= cw - m and x + w <= cw + m and y >= ch - m and y + h <= ch + m
    return {"st": "dentro" if pies else "roza" if toca else "fuera", "centro": centro, "entera": entera}


def rois(cj: Conjunto, m: str) -> list[np.ndarray]:
    return [np.load(cache_path(g, m))["roi_used"].astype(np.float64) for g in cj.games]


def solapes(cj: Conjunto, m: str, w_s: float = 0.0) -> dict:
    """Solape con el recorte central del recorte de saliencia de `m`: en la fila del evento (w_s = 0) o medio en las filas
    de ±w_s (None si ninguna fila la cubre un clip)."""
    w = int(round(w_s * 25 / 2))
    sol = []
    ch0, cw0 = recorte(*CENTRO)
    for a in rois(cj, m):                                  # mismo cálculo que solape_centro, por fila
        ch = np.clip((a[:, 0] * HR_H).astype(int), ROI // 2, HR_H - ROI // 2 - 1)
        cw = np.clip((a[:, 1] * HR_W).astype(int), ROI // 2, HR_W - ROI // 2 - 1)
        s = np.maximum(0, ROI - np.abs(ch - ch0)) * np.maximum(0, ROI - np.abs(cw - cw0)) / ROI ** 2
        s[~a.any(1)] = np.nan
        sol.append(s)
    out = {}
    for (gi, c, j), t in cj.t.items():
        r = int(round(t * 25 / 2))
        seg = sol[gi][max(r - w, 0): r + w + 1]
        out[(gi, c, j)] = float(np.nanmean(seg)) if np.isfinite(seg).any() else None
    return out


def tam_video(g) -> tuple[int, int]:
    import cv2
    for ext in (".mp4", ".mkv"):
        p = g.stem.with_name(g.stem.name + ext)
        if p.exists():
            cap = cv2.VideoCapture(str(p))
            w, h = int(cap.get(3)), int(cap.get(4))
            cap.release()
            return w, h
    raise FileNotFoundError(g.stem)


def cargar_h5() -> tuple[dict, dict, int]:
    """(evento del h5 por (partido, fotograma): (jugador, caja x, y, w, h en píxeles o None); cajas del ejecutor de cada
    evento en ±(2·W_EV + 2) fotogramas; fotogramas con más de un evento). Misma lectura que `visibilidad_footpass.cargar`."""
    import h5py
    ev, vent, dup = {}, {}, 0
    with h5py.File(V.H5, "r") as f:
        for k in f.keys():
            a = f[k][:]
            g = k.rsplit("_", 1)[0]
            a = a[np.argsort(a[:, 0], kind="stable")]
            fr = a[:, 0].astype(np.int64)
            box = ~np.isnan(a[:, 9]) & (np.nan_to_num(a[:, 11]) > 0)
            idx = np.where(a[:, 13] > 0)[0]
            dup += int(sum(v > 1 for v in Counter(fr[idx].tolist()).values()))
            lo = np.searchsorted(fr, fr[idx] - 2 * W_EV - 2, "left")
            hi = np.searchsorted(fr, fr[idx] + 2 * W_EV + 2, "right")
            for i, l, h in zip(idx, lo, hi):
                pid = a[i, 1]
                ev[(g, int(fr[i]))] = (int(pid), tuple(float(x) for x in a[i, 9:13]) if box[i] else None)
                sel = (a[l:h, 1] == pid) & box[l:h]
                vent[(g, int(fr[i]))] = {int(f0): tuple(float(x) for x in row)
                                         for f0, row in zip(fr[l:h][sel], a[l:h][sel][:, 9:13])}
    return ev, vent, dup


def ejecutor(ev: dict, partido: str, t_s: str):
    """(fotograma del h5, jugador, caja) del evento del h5 a ±2 fotogramas: el mismo orden que `visibilidad_footpass.grupo`."""
    fr = round(float(t_s) * V.FPS)
    for d in (0, -1, 1, -2, 2):
        if (partido, fr + d) in ev:
            return (fr + d, *ev[(partido, fr + d)])
    return None


def cobertura(cj: Conjunto) -> tuple[dict, dict]:
    """Por evento G1 de pcbas y recorte: estado de la caja del ejecutor en la fila del evento y en las filas de ±0,5 s."""
    ev, vent, dup = cargar_h5()
    tam = [tam_video(g) for g in cj.games]
    arr = {k: rois(cj, m) for k, m in RECORTES.items() if m}
    out, incoh = {}, 0
    for (gi, c, j), t in cj.t.items():
        g = cj.games[gi]
        hit = ejecutor(ev, g.name, f"{t:.2f}")
        g1 = hit is not None and hit[2] is not None
        if g1 != (cj.vis[(gi, c, j)] == "G1"):
            incoh += 1
        if not g1:
            continue
        fr, pid, box = hit
        W, H = tam[gi]
        sx, sy = HR_W / W, HR_H / H
        b = (box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy)
        r = int(round(fr / 2))
        info = {"fr": fr, "alto_caja_px": box[3]}
        for k, m in RECORTES.items():
            a = arr.get(k)
            if a is not None and (r >= len(a[gi]) or not a[gi][r].any()):
                info[k] = None
                continue
            e = estado(b, *recorte(*(CENTRO if a is None else a[gi][r])))
            dentro = nv = 0
            for rr in range(r - W_EV, r + W_EV + 1):
                bx = vent[(g.name, fr)].get(2 * rr)
                if bx is None or (a is not None and (rr < 0 or rr >= len(a[gi]) or not a[gi][rr].any())):
                    continue
                b2 = (bx[0] * sx, bx[1] * sy, bx[2] * sx, bx[3] * sy)
                nv += 1
                dentro += estado(b2, *recorte(*(CENTRO if a is None else a[gi][rr])))["st"] == "dentro"
            e["vent_dentro"], e["vent_n"] = dentro, nv
            info[k] = e
        out[(gi, c, j)] = info
    return out, {"g1": len(out), "incoherentes_con_visibilidad": incoh, "fotogramas_h5_con_varios_eventos": dup,
                 "tam_video": sorted({f"{w}x{h}" for w, h in tam})}


# ----------------------------------------------------------------------------- bloques del análisis
def bloque_transicion(cj: Conjunto, dS: dict, dC: dict, dC2: dict, sol: dict, sol2: dict) -> dict:
    eS, eC, eC2 = evmap(dS), evmap(dC), evmap(dC2)
    clases = cj.orden(dS["res"]["classes"])
    G = grupos(eS.keys(), clases)
    out = {"umbral_sal": dS["thr"], "umbral_ctr": dC["thr"],
           "micro": {"sal": dS["micro"], "ctr": dC["micro"], "ctr_umbral_sal": dC2["micro"]},
           "mismo_umbral": {}, "umbral_propio": {}, "auc": {}, "solape": {}}
    for esc in ESCALAS:
        out["mismo_umbral"][esc] = {c: trans(eS, eC2, ks, esc) for c, ks in G.items()}
        out["umbral_propio"][esc] = {c: trans(eS, eC, ks, esc) for c, ks in G.items()}
    for c in clases:
        out["auc"][c] = {"sal": dS["fondo"]["auc"].get(c), "ctr": dC["fondo"]["auc"].get(c)}
    out["auc"]["accion"] = {"sal": dS["fondo"]["auc_accion_comunes"], "ctr": dC["fondo"]["auc_accion_comunes"]}
    out["sobrantes"] = {"sal": sobrantes(dS, cj.hours, clases), "ctr": sobrantes(dC, cj.hours, clases),
                        "ctr_umbral_sal": sobrantes(dC2, cj.hours, clases)}
    for nombre, f in SOLAPE:
        ks = [k for k in G["total"] if sol.get(k) is not None and f(sol[k])]
        out["solape"][nombre] = {"rel": trans(eS, eC2, ks, "rel"),
                                 "por_clase": {c: trans(eS, eC2, [k for k in ks if k[1] == c], "rel")
                                               for c in clases}}
    out["solape_sin_dato"] = sum(sol.get(k) is None for k in G["total"])
    ks = [k for k in G["total"] if sol2.get(k) is not None]
    q = np.quantile([sol2[k] for k in ks], np.linspace(0, 1, 6))
    out["solape_2s_quintiles"] = []
    for i in range(5):
        kk = [k for k in ks if (q[i] <= sol2[k] <= q[i + 1] if i == 4 else q[i] <= sol2[k] < q[i + 1])]
        out["solape_2s_quintiles"].append({"desde": float(q[i]), "hasta": float(q[i + 1]), "rel": trans(eS, eC2, kk, "rel")})
    return out


def bloque_sintesis(cj: Conjunto, ev: dict[str, dict], tam: str, C2: str, cov: dict | None) -> dict:
    """Por clase, al mismo umbral y en cajas relativas: aciertos con las dos variantes (la rama global basta), solo con la
    saliencia (necesita la rama de detalle donde la pone la saliencia), solo con el recorte central, con ninguna, y de
    estos los que ninguna ve (detección en las dos), con lo que aciertan T-DEED y SNB_tv3 en ellos."""
    S = TAM[tam]
    clases = cj.orden({k[1] for k in ev[S]})
    out = {}
    for c, ks in grupos(ev[S].keys(), clases).items():
        okS = {k for k in ks if ev[S][k]["caja_rel"] == "acierto"}
        okC = {k for k in ks if ev[C2][k]["caja_rel"] == "acierto"}
        nin = [k for k in ks if k not in okS and k not in okC]
        ciego = [k for k in nin if ev[S][k]["caja_rel"] == "deteccion" and ev[C2][k]["caja_rel"] == "deteccion"]
        row = {"n": len(ks), "global_basta": len(okS & okC), "necesita_detalle": len(okS - okC),
               "central_ayuda": len(okC - okS), "ninguna_acierta": len(nin), "ninguna_ve": len(ciego),
               "ninguna_acierta_tdeed": sum(ev[T_DEED][k]["caja_rel"] == "acierto" for k in nin),
               "ninguna_acierta_tv3": sum(ev[TV3][k]["caja_rel"] == "acierto" for k in nin),
               "ninguna_ve_tdeed": sum(ev[T_DEED][k]["caja_rel"] == "acierto" for k in ciego),
               "ninguna_ve_tv3": sum(ev[TV3][k]["caja_rel"] == "acierto" for k in ciego),
               "ninguna_acierta_cajas_sal": {b: sum(ev[S][k]["caja_rel"] == b for k in nin) for b in FALLOS}}
        if cov is not None:
            g1 = {k for k in ks if k in cov and cov[k].get(tam) is not None}
            ab = okS & okC & g1
            row["g1"] = len(g1)
            row["global_basta_g1"] = len(ab)
            row["global_basta_g1_ejecutor_fuera_ctr"] = sum(cov[k]["ctr"]["st"] != "dentro" for k in ab)
            nd = (okS - okC) & g1
            row["necesita_detalle_g1"] = len(nd)
            row["necesita_detalle_g1_sal_dentro"] = sum(cov[k][tam]["st"] == "dentro" for k in nd)
        out[c] = row
    return out


def reparto(ev: dict, keys, esc: str = "rel") -> dict:
    cnt = Counter(ev[k][ESCALAS[esc]] for k in keys)
    return {"n": len(keys), **{b: cnt.get(b, 0) for b in CAJAS}}


def bloque_cobertura(cj: Conjunto, cov: dict, ev: dict[str, dict], tam: str, thr_sal: float) -> dict:
    """FOOTPASS G1: reparto de cobertura del recorte de AdaSpot-`tam`, cinco cajas por estado (con controles) y efecto de
    la rama de detalle por celdas (saliencia × central)."""
    S, C2 = TAM[tam], f"{TAM[tam]}{CTR}@{thr_sal:.2f}"
    modelos = [S, C2, T_DEED, TV3] + ([B_TV1] if tam == "b" else [])
    clases = cj.orden({k[1] for k in cov})
    keys = [k for k in cov if cov[k].get(tam) is not None]
    G = grupos(keys, clases)
    out = {"modelos": modelos, "ctr": C2, "sin_recorte": len(cov) - len(keys), "estado": {}, "cajas": {}, "celdas": {},
           "ciegos": {}, "ventana": {}}
    for c, ks in G.items():
        st = Counter(cov[k][tam]["st"] for k in ks)
        out["estado"][c] = {"n": len(ks), **{s: st[s] for s in ESTADOS},
                            "centro_dentro": sum(cov[k][tam]["centro"] for k in ks),
                            "entera": sum(cov[k][tam]["entera"] for k in ks),
                            "ctr": dict(Counter(cov[k]["ctr"]["st"] for k in ks))}
        out["cajas"][c] = {s: {m: {e: reparto(ev[m], [k for k in ks if cov[k][tam]["st"] == s], e) for e in ESCALAS}
                               for m in modelos} for s in ESTADOS}
        # celdas: ¿el recorte de saliencia contiene los pies? × ¿el central los contiene?
        cel = {}
        for a in (True, False):
            for b in (True, False):
                kk = [k for k in ks if (cov[k][tam]["st"] == "dentro") == a and (cov[k]["ctr"]["st"] == "dentro") == b]
                cel[f"sal {'sí' if a else 'no'} · ctr {'sí' if b else 'no'}"] = {
                    "rel": trans(ev[S], ev[C2], kk, "rel"), "abs": trans(ev[S], ev[C2], kk, "abs")}
        out["celdas"][c] = cel
        ciegos = [k for k in ks if ev[S][k]["caja_rel"] == "deteccion"]
        out["ciegos"][c] = {"n": len(ciegos), **{s: sum(cov[k][tam]["st"] == s for k in ciegos) for s in ESTADOS}}
        vd = [k for k in ks if cov[k][tam]["vent_dentro"] > 0]
        vf = [k for k in ks if cov[k][tam]["vent_n"] > 0 and cov[k][tam]["vent_dentro"] == 0]
        out["ventana"][c] = {m: {"alguna_fila_dentro": reparto(ev[m], vd), "ninguna_fila_dentro": reparto(ev[m], vf)}
                             for m in modelos}
    # control del tamaño: terciles del alto de la caja del ejecutor (px del vídeo) y estado del recorte
    alto = {k: cov[k]["alto_caja_px"] for k in keys}
    out["alto_mediano"] = {s: float(np.median([alto[k] for k in keys if cov[k][tam]["st"] == s])) for s in ESTADOS}
    q = np.quantile(list(alto.values()), [0, 1 / 3, 2 / 3, 1])
    out["alto_terciles"] = []
    for i in range(3):
        kk = [k for k in keys if (q[i] <= alto[k] <= q[i + 1] if i == 2 else q[i] <= alto[k] < q[i + 1])]
        out["alto_terciles"].append({"desde": float(q[i]), "hasta": float(q[i + 1]), **{
            s: {m: reparto(ev[m], [k for k in kk if cov[k][tam]["st"] == s]) for m in (S, C2, T_DEED, TV3)}
            for s in ("dentro", "fuera")}})
    return out


def bloque_datos(cj: Conjunto, ev: dict[str, dict], d: dict[str, dict], cov: dict | None) -> dict:
    """2×2 {AdaSpot-b, T-DEED} × {públicos, receta de TV} en las clases de AdaSpot."""
    modelos = ["AdaSpot_big", B_TV1, T_DEED, TV3]
    clases = cj.orden(d["AdaSpot_big"]["res"]["classes"])
    G = grupos(ev["AdaSpot_big"].keys(), clases)
    out = {"umbral": {m: d[m]["thr"] for m in modelos}, "micro": {m: d[m]["micro"] for m in modelos},
           "cajas": {c: {m: {e: reparto(ev[m], ks, e) for e in ESCALAS} for m in modelos} for c, ks in G.items()},
           "trans": {}}
    for a, b in (("AdaSpot_big", B_TV1), (T_DEED, TV3), (B_TV1, TV3), ("AdaSpot_big", T_DEED)):
        out["trans"][f"{a}→{b}"] = {esc: {c: trans(ev[a], ev[b], ks, esc) for c, ks in G.items()} for esc in ESCALAS}
    if cov is not None:
        kb = [k for k in cov if cov[k].get("b") is not None]
        Gc = grupos(kb, clases)
        out["cobertura_b"] = {c: {s: {m: reparto(ev[m], [k for k in ks if cov[k]["b"]["st"] == s]) for m in modelos}
                                  for s in ESTADOS} for c, ks in Gc.items()}
        kt = [k for k in cov if cov[k].get("b_tv1") is not None]
        Gt = grupos(kt, clases)
        out["cobertura_tv1_propia"] = {c: {s: reparto(ev[B_TV1], [k for k in ks if cov[k]["b_tv1"]["st"] == s])
                                           for s in ESTADOS} for c, ks in Gt.items()}
    return out


# ----------------------------------------------------------------------------- informe
def sec_transicion(cj: Conjunto, tam: str, T: dict) -> list[str]:
    S = TAM[tam]
    L = [f"### {NOMBRE[cj.ds]} · {corto(S)}", ""]
    ts, tc = T["umbral_sal"], T["umbral_ctr"]
    ms, mc, mc2 = T["micro"]["sal"], T["micro"]["ctr"], T["micro"]["ctr_umbral_sal"]
    L.append(f"Saliencia: umbral {num(ts, 2)}, F1 {num(100 * ms[2])} (P {num(100 * ms[0])} / R {num(100 * ms[1])}). "
             f"Recorte central a su óptimo: {num(tc, 2)}, F1 {num(100 * mc[2])}; al umbral de la saliencia: "
             f"F1 {num(100 * mc2[2])} (P {num(100 * mc2[0])} / R {num(100 * mc2[1])})."
             + (" Los dos óptimos coinciden: las dos tablas son la misma." if ts == tc else ""))
    L.append("")
    for clave, titulo in (("mismo_umbral", f"Mismo umbral ({num(ts, 2)}): solo cambia lo que ve la rama de detalle"),
                          ("umbral_propio", f"Cada variante a su umbral óptimo ({num(ts, 2)} y {num(tc, 2)})")):
        if clave == "umbral_propio" and ts == tc:
            continue
        rows = []
        for c, A in T[clave]["rel"].items():
            Aa = T[clave]["abs"][c]
            auc = T["auc"].get(c, {}) if c != "total" else T["auc"]["accion"]
            neto = 100 * (A["acierto_b"] - A["acierto_a"]) / A["n"] if A["n"] else None
            rows.append([cls_lbl(c, A["n"]), pc(A["acierto_a"], A["n"]), pc(A["se_mantienen"], A["n"]),
                         f"{A['se_pierden']} → {fallos_txt(A['se_pierden_a'])} · abs {fallos_txt(Aa['se_pierden_a'])}",
                         f"{A['se_ganan']} ← {fallos_txt(A['se_ganan_de'])}", pc(A["acierto_b"], A["n"]), pp(neto),
                         f"{num(auc.get('sal'), 3)} → {num(auc.get('ctr'), 3)}"])
        L += [f"**{titulo}.**", "", table(rows, ["Clase (n)", "Acierto sal. %", "Se mantienen %",
                                                   "Se pierden → conf · tipo · inst · det (rel; abs)",
                                                   "Se ganan ← conf · tipo · inst · det (rel)", "Acierto ctr %",
                                                   "Neto (pp)", "AUC sal → ctr" + (" (total: «acción»)")]), ""]
    rows = []
    for k, lbl, thr, mi in (("sal", "saliencia", ts, ms), ("ctr", "recorte central, su óptimo", tc, mc),
                            ("ctr_umbral_sal", "recorte central, umbral de la saliencia", ts, mc2)):
        s = T["sobrantes"][k]
        rows.append([lbl, num(thr, 2), f"{num(100 * mi[0])} / {num(100 * mi[1])} / {num(100 * mi[2])}",
                     *[num(s["por_tipo_h"][x], 0) for x in FP_TIPOS], num(s["por_tipo_h"]["fantasma"], 0),
                     f"**{num(s['total_h'], 0)}**"])
    L += ["**Sobrantes por hora y por tipo.**", "",
          table(rows, ["Variante", "Umbral", "P / R / F1", "otra clase", "a destiempo", "duplicado", "sobre otro evento",
                       "sin evento", "(de ellos fantasma)", "Total/h"]), ""]
    rows = []
    for nombre, _ in SOLAPE:
        A = T["solape"][nombre]["rel"]
        rows.append([nombre, RC.miles(A["n"]), pc(A["acierto_a"], A["n"]), pc(A["se_pierden"], A["n"], 1),
                     pc(A["se_ganan"], A["n"], 1), pp(100 * (A["acierto_b"] - A["acierto_a"]) / A["n"] if A["n"] else None)])
    for x in T["solape_2s_quintiles"]:
        A = x["rel"]
        rows.append([f"±2 s: {num(100 * x['desde'], 1)}-{num(100 * x['hasta'], 1)} %", RC.miles(A["n"]),
                     pc(A["acierto_a"], A["n"]), pc(A["se_pierden"], A["n"], 1), pc(A["se_ganan"], A["n"], 1),
                     pp(100 * (A["acierto_b"] - A["acierto_a"]) / A["n"] if A["n"] else None)])
    L += [f"**Según el solape del recorte de saliencia con el central** (mismo umbral): arriba, en la fila del evento "
          f"({T['solape_sin_dato']} eventos sin recorte); abajo, solape medio en ±2 s por quintiles.", "",
          table(rows, ["Solape", "n", "Acierto sal. %", "Se pierden %", "Se ganan %", "Neto (pp)"]), ""]
    return L


def sec_sintesis(cj: Conjunto, tam: str, Y: dict) -> list[str]:
    S = TAM[tam]
    g1 = "g1" in Y["total"]
    rows = []
    for c, r in Y.items():
        n = r["n"]
        cells = [cls_lbl(c, n), pc(r["global_basta"], n), pc(r["necesita_detalle"], n), pc(r["central_ayuda"], n),
                 f"{pc(r['ninguna_acierta'], n)} ({fallos_txt(r['ninguna_acierta_cajas_sal'])})",
                 f"{pc(r['ninguna_acierta_tdeed'], r['ninguna_acierta'])} / {pc(r['ninguna_acierta_tv3'], r['ninguna_acierta'])}",
                 pc(r["ninguna_ve"], n),
                 f"{pc(r['ninguna_ve_tdeed'], r['ninguna_ve'])} / {pc(r['ninguna_ve_tv3'], r['ninguna_ve'])}"]
        if g1:
            cells += [pc(r["global_basta_g1_ejecutor_fuera_ctr"], r["global_basta_g1"]),
                      pc(r["necesita_detalle_g1_sal_dentro"], r["necesita_detalle_g1"])]
        rows.append(cells)
    head = ["Clase (n)", "Global basta %", "Necesita el detalle %", "El central ayuda %",
            "Ninguna acierta % (caja de la saliencia: conf · tipo · inst · det)", "…de esos, aciertan T-DEED / SNB_tv3 %",
            "Ninguna ve nada %", "…de esos, aciertan T-DEED / SNB_tv3 %"]
    if g1:
        head += ["G1: «global basta» con el ejecutor fuera del recorte central %",
                 "G1: «necesita el detalle» con el ejecutor dentro del recorte de saliencia %"]
    return [f"**{NOMBRE[cj.ds]} · {corto(S)}**", "", table(rows, head), ""]


def sec_cobertura(cj: Conjunto, Cb: dict, Cs: dict, cinfo: dict) -> list[str]:
    n_tot = sum(1 for k in cj.t if cj.vis[k] == "G1")
    L = [f"Eventos G1: {RC.miles(cinfo['g1'])} de {RC.miles(len(cj.t))} (visibilidad_footpass: {RC.miles(n_tot)}); "
         f"sin recorte en su fila: {Cb['sin_recorte']} (-b) y {Cs['sin_recorte']} (-s).", ""]
    E = Cb["estado"]
    rows = []
    for c, A in E.items():
        n = A["n"]
        Es = Cs["estado"].get(c, {"n": 0})
        rows.append([cls_lbl(c, n), " · ".join(pc(A[s], n) for s in ESTADOS),
                     " · ".join(pc(Es.get(s, 0), Es["n"]) for s in ESTADOS),
                     " · ".join(pc(A["ctr"].get(s, 0), n) for s in ESTADOS), pc(A["entera"], n), pc(A["centro_dentro"], n)])
    L += ["**Dónde cae el recorte** (% de los eventos G1 de la clase): dentro = contiene los pies del ejecutor · roza = "
          "toca su caja sin los pies · fuera = no la toca.", "",
          table(rows, ["Clase (n G1)", "AdaSpot-b: dentro · roza · fuera", "AdaSpot-s: dentro · roza · fuera",
                       "Recorte central: dentro · roza · fuera", "AdaSpot-b: caja entera dentro", "AdaSpot-b: centro "
                       "de la caja dentro (criterio de §7.14)"]), ""]
    for tam, C, extra in (("b", Cb, [B_TV1]), ("s", Cs, [])):
        S, C2 = TAM[tam], C["ctr"]
        rows = []
        for c, X in C["cajas"].items():
            rows.append([cls_lbl(c, C["estado"][c]["n"])]
                        + [f"{cajas_txt(X[s][S]['rel'], X[s][S]['rel']['n'])} ({X[s][S]['rel']['n']})" for s in ESTADOS])
        L += [f"**{corto(S)}: cinco cajas relativas según su recorte** (acierto · confianza · tipo · instante · "
              "detección, % del estado; entre paréntesis, n).", "",
              table(rows, ["Clase", "dentro", "roza", "fuera"]), ""]
        rows = []
        for c, X in C["cajas"].items():
            cells = [cls_lbl(c, C["estado"][c]["n"])]
            for m in [S, C2, T_DEED, TV3] + extra:
                a, f = X["dentro"][m]["rel"], X["fuera"][m]["rel"]
                cells.append(f"{pc(a['acierto'], a['n'])} / {pc(f['acierto'], f['n'])} · "
                             f"{pc(a['deteccion'], a['n'])} / {pc(f['deteccion'], f['n'])}")
            rows.append(cells)
        L += [f"**Control: acierto dentro / fuera · detección relativa dentro / fuera (%), con el recorte de "
              f"{corto(S)} como estrato.** T-DEED y SNB_tv3 no tienen recorte: si también caen «fuera», "
              "esos eventos son más difíciles para todos.", "",
              table(rows, ["Clase", corto(S), f"{corto(S)} ctr (umbral sal.)", "T-DEED", "SNB_tv3"]
                    + [corto(m) for m in extra]), ""]
        rows = []
        for x in C["alto_terciles"]:
            for s in ("dentro", "fuera"):
                rows.append([f"{num(x['desde'], 0)}-{num(x['hasta'], 0)} px" if s == "dentro" else "", s,
                             RC.miles(x[s][S]["n"])]
                            + [f"{pc(x[s][m]['acierto'], x[s][m]['n'])} · {pc(x[s][m]['deteccion'], x[s][m]['n'])}"
                               for m in (S, C2, T_DEED, TV3)])
        L += [f"**Control por tamaño del ejecutor** (terciles del alto de su caja en el vídeo 1080p; mediana dentro / roza "
              f"/ fuera: {' / '.join(num(C['alto_mediano'][s], 0) for s in ESTADOS)} px): acierto · detección relativa (%).",
              "", table(rows, ["Alto de la caja", "Recorte de " + corto(S), "n", corto(S),
                               f"{corto(S)} ctr (umbral sal.)", "T-DEED", "SNB_tv3"]), ""]
        rows = []
        for c, cel in C["celdas"].items():
            primera = True
            for k, X in cel.items():
                A = X["rel"]
                if not A["n"]:
                    continue
                rows.append([cls_lbl(c, C["estado"][c]["n"]) if primera else "", k,
                             RC.miles(A["n"]), pc(A["acierto_a"], A["n"]), pc(A["acierto_b"], A["n"]),
                             f"{A['se_pierden']} → {fallos_txt(A['se_pierden_a'])}", f"{A['se_ganan']}",
                             pp(100 * (A["acierto_b"] - A["acierto_a"]) / A["n"])])
                primera = False
        L += [f"**{corto(S)}: efecto de la rama de detalle por celdas** (¿el recorte de saliencia contiene los pies del "
              "ejecutor? × ¿el central los contiene?; mismo umbral; pérdidas a conf · tipo · inst · det relativas).", "",
              table(rows, ["Clase", "Celda", "n", "Acierto sal. %", "Acierto ctr %", "Se pierden →", "Se ganan",
                           "Neto (pp)"]), ""]
        Z = C["ciegos"]["total"]
        E0 = C["estado"]["total"]
        L += [f"Ciegos relativos de {corto(S)} en G1: {RC.miles(Z['n'])}; con el ejecutor dentro / roza / fuera de su "
              f"recorte: {' · '.join(pc(Z[s], Z['n']) for s in ESTADOS)} % (todos los G1: "
              f"{' · '.join(pc(E0[s], E0['n']) for s in ESTADOS)} %).", ""]
        rows = []
        for c, X in C["ventana"].items():
            a, f = X[S]["alguna_fila_dentro"], X[S]["ninguna_fila_dentro"]
            at, ft = X[T_DEED]["alguna_fila_dentro"], X[T_DEED]["ninguna_fila_dentro"]
            rows.append([cls_lbl(c, C["estado"][c]["n"]), f"{RC.miles(a['n'])} / {RC.miles(f['n'])}",
                         f"{pc(a['acierto'], a['n'])} / {pc(f['acierto'], f['n'])}",
                         f"{pc(a['deteccion'], a['n'])} / {pc(f['deteccion'], f['n'])}",
                         f"{pc(at['acierto'], at['n'])} / {pc(ft['acierto'], ft['n'])}",
                         f"{pc(at['deteccion'], at['n'])} / {pc(ft['deteccion'], ft['n'])}"])
        L += [f"**Sensibilidad con la ventana ±0,5 s** ({corto(S)}): pies dentro en alguna fila / en ninguna.", "",
              table(rows, ["Clase", "n", f"Acierto {corto(S)} %", f"Detección rel. {corto(S)} %", "Acierto T-DEED %",
                           "Detección rel. T-DEED %"]), ""]
    return L


def sec_datos(cj: Conjunto, D: dict) -> list[str]:
    modelos = ["AdaSpot_big", B_TV1, T_DEED, TV3]
    L = [f"### {NOMBRE[cj.ds]}", ""]
    rows = []
    for c, X in D["cajas"].items():
        n = X["AdaSpot_big"]["rel"]["n"]
        rows.append([cls_lbl(c, n)] + [cajas_txt(X[m]["rel"], n) for m in modelos])
    rows.append(["Umbral · F1"] + [f"{num(D['umbral'][m], 2)} · {num(100 * D['micro'][m][2])}" for m in modelos])
    L += ["**Cinco cajas relativas** (acierto · confianza · tipo · instante · detección, %).", "",
          table(rows, ["Clase (n)"] + [corto(m) for m in modelos]), ""]
    rows = []
    for c, X in D["cajas"].items():
        n = X["AdaSpot_big"]["rel"]["n"]
        ac = {m: 100 * X[m]["rel"]["acierto"] / n for m in modelos}
        de = {m: 100 * X[m]["rel"]["deteccion"] / n for m in modelos}
        rows.append([cls_lbl(c, n), f"{pp(ac[B_TV1] - ac['AdaSpot_big'])} · {pp(de[B_TV1] - de['AdaSpot_big'])}",
                     f"{pp(ac[TV3] - ac[T_DEED])} · {pp(de[TV3] - de[T_DEED])}",
                     f"{pp(ac[T_DEED] - ac['AdaSpot_big'])} · {pp(de[T_DEED] - de['AdaSpot_big'])}",
                     f"{pp(ac[TV3] - ac[B_TV1])} · {pp(de[TV3] - de[B_TV1])}"])
    L += ["**Diferencias en puntos: acierto · detección relativa.**", "",
          table(rows, ["Clase (n)", "Datos en AdaSpot (tv1 − b)", "Datos en T-DEED (SNB_tv3 − T-DEED)",
                       "Arquitectura, públicos (T-DEED − b)", "Arquitectura, misma receta (SNB_tv3 − tv1)"]), ""]
    rows = []
    for c in D["cajas"]:
        A = D["trans"][f"AdaSpot_big→{B_TV1}"]["rel"][c]
        B = D["trans"][f"{B_TV1}→{TV3}"]["rel"][c]
        rows.append([cls_lbl(c, A["n"]), f"{A['se_mantienen']} · −{A['se_pierden']} · +{A['se_ganan']}",
                     fallos_txt(A["se_ganan_de"]),
                     " · ".join(f"{B['se_ganan_de'][b]}/{B['reparto_a'][b]}" for b in FALLOS)])
    L += ["**Evento a evento.** AdaSpot-b → tv1: aciertos que se mantienen · se pierden · se ganan, y de qué caja vienen "
          "los ganados (conf · tipo · inst · det, rel). tv1 → SNB_tv3: fallos de tv1 que SNB_tv3 acierta, por caja de "
          "tv1 (aciertos / fallos en esa caja).", "",
          table(rows, ["Clase (n)", "b → tv1: mantiene · pierde · gana", "ganados ← conf · tipo · inst · det",
                       "tv1 → SNB_tv3: recuperados por caja de tv1 (conf · tipo · inst · det)"]), ""]
    if "cobertura_b" in D:
        rows = []
        for c, X in D["cobertura_b"].items():
            cells = [cls_lbl(c, sum(X[s]["AdaSpot_big"]["n"] for s in ESTADOS))]
            for m in modelos:
                cells.append(" / ".join(pc(X[s][m]["acierto"], X[s][m]["n"]) for s in ("dentro", "fuera")))
            T = D["cobertura_tv1_propia"].get(c)
            cells.append(" / ".join(pc(T[s]["acierto"], T[s]["n"]) for s in ("dentro", "fuera")) if T else "—")
            cells.append(" · ".join(pc(T[s]["n"], sum(T[x]["n"] for x in ESTADOS)) for s in ESTADOS) if T else "—")
            rows.append(cells)
        L += ["**FOOTPASS G1, acierto con el ejecutor dentro / fuera del recorte de AdaSpot-b (%)**; las dos últimas "
              "columnas usan el recorte propio de tv1.", "",
              table(rows, ["Clase (n G1)"] + [corto(m) for m in modelos]
                    + ["tv1 con su recorte: dentro / fuera", "tv1: su recorte dentro · roza · fuera (%)"]), ""]
    return L


def informe(res: dict, texto: tuple[str, str]) -> str:
    L = ["# AdaSpot en TV: qué resuelve cada rama, evento a evento (2026-12-15)", "",
         "Generado por `scripts/benchmark/adaspot_ramas.py` (sin GPU) sobre las cachés `<vídeo>.tdeed.<modelo>.npz` y los "
         "resultados por evento verificados de `scripts/benchmark/radiografia_clases.py` "
         "(`output/radiografia_clases/<conjunto>/_intermedio/`). Datos por evento: `eventos.csv`; todas las cifras: "
         "`resumen.json`. Contexto: borrador §7.38 (`docs/comparativa_benchmark/7.38_radiografia_por_clase_y_modelo.md`) "
         "y `output/radiografia_clases/cinco_cajas.md`.", ""]
    if texto[0]:
        L += ["## 0. Respuesta corta", "", texto[0].strip(), ""]
    L += ["## 1. Método", "", METODO.strip(), ""]
    v = res["verificacion"]
    L += ["**Verificación.**", ""]
    for k, x in v.items():
        L.append(f"- {k}: {x}")
    L.append("- Comprobación independiente (otra lectura del h5, de las cachés y de los `_intermedio`): "
             "`verificacion_independiente.py` → `verificacion.log` en esta carpeta: estado del recorte igual en 5.007 de "
             "5.008 eventos G1 con -b y con -s (el distinto es el evento sin recorte en su fila) y en los 5.008 con el "
             "central; mismas tasas por estado y mismos recuentos de transición en los cuatro pares.")
    L += ["", "## 2. Saliencia frente a recorte central, evento a evento", "", LEER_TRANS.strip(), ""]
    for ds in CONJUNTOS:
        for tam in ("b", "s"):
            L += sec_transicion(res["_cj"][ds], tam, res["transicion"][ds][tam])
    L += ["## 3. Cobertura del recorte en FOOTPASS G1 (ejecutor con caja en su instante)", "", LEER_COB.strip(), ""]
    L += sec_cobertura(res["_cj"]["pcbas"], res["cobertura"]["b"], res["cobertura"]["s"], res["cobertura_info"])
    L += ["## 4. ¿Datos o arquitectura? AdaSpot-b, AdaSpot-b tv1, T-DEED y SNB_tv3", "", LEER_DATOS.strip(), ""]
    for ds in CONJUNTOS:
        L += sec_datos(res["_cj"][ds], res["datos"][ds])
    L += ["## 5. Conclusión por clase y lo que dice el artículo de cada rama", "", LEER_SINTESIS.strip(), ""]
    for ds in CONJUNTOS:
        for tam in ("b", "s"):
            L += sec_sintesis(res["_cj"][ds], tam, res["sintesis"][ds][tam])
    if texto[1]:
        L += [texto[1].strip(), ""]
    L += ["## 6. Salvedades", "", SALVEDADES.strip(), ""]
    return "\n".join(L)


METODO = """
- **Variantes.** `AdaSpot_{big,small}` (recorte por saliencia, pesos públicos) y `AdaSpot_{big,small}_ctrroi`: mismos
  pesos con el recorte fijo en el centro de la imagen. La rama global y la saliencia son las mismas en las dos (la
  `roi_saliency` guardada en las cachés `_ctrroi` es idéntica a la `roi_used` de la saliencia en los cuatro vídeos): solo
  cambia lo que ve la rama de detalle. Si un acierto se mantiene con el recorte central, lo resuelve la rama global con
  una rama de detalle que mira otro sitio; si se pierde, necesitaba lo que la rama de detalle veía donde la ponía la
  saliencia. El recorte central no es «sin rama de detalle»: con la fusión por máximo sus rasgos siguen entrando
  (hipótesis H11 de `articulos/adaspot.json`), así que una pérdida también puede ser daño del recorte central.
- **Geometría** (código: `get_rois` en `models/adaspot/repo/model/model.py`; config de SN-BAS): recorte de 112×112 px
  sobre el fotograma reducido a 796×448; en FOOTPASS (1920×1080) son 270×270 px, el 14 % del ancho y el 25 % del alto.
  El centro guardado (`roi_used`, (y, x) normalizado) es la media de los dos clips solapados; aquí se trunca a píxel y
  se acota como en `get_rois`. El recorte central queda en las filas 168-280 y columnas 342-454 de 796×448.
- **Cajas por evento**: las de `radiografia_clases.py` (§7.38 §1): acierto · CONFIANZA · TIPO · INSTANTE · DETECCIÓN,
  absolutas (corte 0,2) y relativas a la línea de fondo L_c de cada variante (percentil 99 de su clase en el fondo). Al
  cambiar de umbral se recalculan con la misma función; L_c no depende del umbral.
- **Cobertura** (solo FOOTPASS G1: el ejecutor tiene caja en el h5 táctico en el fotograma del evento, buscado a ±2
  fotogramas como en `visibilidad_footpass.grupo`): la caja del ejecutor se lleva a 796×448 y se compara con el recorte
  de la fila más cercana (paso 2). «dentro» = los pies (centro del borde inferior) dentro del recorte; «roza» = el
  recorte toca la caja pero no los pies; «fuera» = no la toca. Borde con |d| ≤ 56 px, como `adaspot_roi_report.selector`.
  Sensibilidad: pies dentro en alguna fila de ±0,5 s (cajas del mismo jugador en el h5).
- **Umbrales**: el óptimo global de cada variante (oráculo, `radiografia.best_thr`) y, para el recorte central, también el
  de la saliencia. El dagger (†) marca n < 30: orienta, no decide.
"""

LEER_TRANS = """
Cómo leer: «Se mantienen» = % de los eventos de la clase acertados por las dos variantes; «Se pierden» = aciertos de la
saliencia que el recorte central falla, con la caja a la que van (relativa; después, la absoluta); «Se ganan» = fallos
de la saliencia que el recorte central acierta, con la caja de la que vienen. Neto = acierto del recorte central menos
el de la saliencia. AUC: máximo de su clase en ±0,5 s, eventos frente a fondo (de `radiografia_clases.py`; no depende
del umbral). La tabla de solape agrupa los eventos por cuánto compartían el recorte de saliencia y el central en la fila
del evento (con solape > 50 % la rama de detalle ve casi lo mismo en las dos variantes en ese instante) y, debajo, por
quintiles del solape medio en ±2 s (la rama de detalle trabaja con la secuencia de recortes, no con uno solo).
"""

LEER_COB = """
Solo eventos G1 (el ejecutor tiene caja en su instante). Primero, dónde cae el recorte; después, las cinco cajas de
cada AdaSpot según si su recorte contenía al ejecutor, con T-DEED y SNB_tv3 en los mismos estratos como control; por
último, el efecto de la rama de detalle por celdas al mismo umbral: si en «sal sí · ctr no» (la saliencia veía al
ejecutor y el central no) se pierde más que en «sal no · ctr no» (ninguno lo veía), la diferencia es lo que aporta ver
al ejecutor en alta resolución.
"""

LEER_DATOS = """
Dos arquitecturas con sus pesos públicos y afinadas con la misma receta de TV (FOOTPASS train + SN-BAS train +
SoccerTrack; §7.25 y §7.27): AdaSpot-b → `AdaSpot_big_tv1`, T-DEED (`challenge2`) → `SNB_tv3`. Si la diferencia entre
arquitecturas se cierra con los datos, el freno eran los datos; si se mantiene, es la arquitectura. Fugas: tv1 y
`SNB_tv3` entrenaron con FOOTPASS train (mismo dominio que FOOTPASS val) y eligieron el checkpoint con FOOTPASS val y
Middlesbrough; los públicos no vieron FOOTPASS nunca.
"""

LEER_SINTESIS = """
Síntesis por clase al mismo umbral (el de la saliencia) y en cajas relativas. «Global basta» = acierta con la
saliencia y con el recorte central; «necesita el detalle» = acierta solo con la saliencia; «el central ayuda» = acierta
solo con el recorte central; «ninguna acierta» = falla con las dos (entre paréntesis, su caja con la saliencia: conf ·
tipo · inst · det, en recuentos); «ninguna ve nada» = detección relativa con las dos, es decir, ninguna clase sobre su
línea de fondo ni con la rama de detalle en la acción ni con ella en el centro. Las dos columnas de T-DEED / SNB_tv3 dicen
si esos eventos son visibles para un modelo de fotograma entero. En FOOTPASS G1, dos refinamientos: qué parte de «global
basta» tenía al ejecutor fuera del recorte central (la rama de detalle no lo veía: lo resolvió la global) y qué parte de
«necesita el detalle» tenía al ejecutor dentro del recorte de saliencia.
"""

SALVEDADES = """
- Una sola semilla de pesos públicos y un solo afinado por arquitectura; el umbral es un oráculo por variante.
- El recorte de cada fila es la media de los dos clips solapados (`adaspot_scores.py`): donde los dos clips eligieron
  sitios distintos, el recorte real de cada clip no coincide con el guardado y la cobertura es aproximada.
- La caja del h5 es la del ejecutor anotado; el balón no está anotado en FOOTPASS. «Pies dentro» es un sustituto del
  punto de contacto (en el cabezazo el contacto está en la cabeza).
- Middlesbrough no tiene cajas: allí solo hay transiciones y solape con el centro, sin cobertura del ejecutor.
- El recorte central no apaga la rama de detalle (fusión por máximo): «se pierde» mezcla «necesitaba el detalle» con
  «el recorte central estorba». La celda «sal no · ctr no» de §3 mide la segunda parte.
- tv1 hereda el entrenador de AdaSpot con calentamiento y coseno encadenados (ChainedScheduler), elección por pérdida
  de validación y sin mixup (`articulos/adaspot.json`, limitaciones): «misma receta de datos» no es «mismo
  entrenamiento óptimo».
"""


# ----------------------------------------------------------------------------- salida
def json_ok(x):
    if isinstance(x, dict):
        return {(("|".join(map(str, k))) if isinstance(k, tuple) else k): json_ok(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_ok(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def escribir_csv(path: Path, cjs: dict, evs: dict, cov: dict, sols: dict) -> None:
    cols_m = ["AdaSpot_big", "AdaSpot_big_ctrroi", "AdaSpot_big_ctrroi@sal", "AdaSpot_small", "AdaSpot_small_ctrroi",
              "AdaSpot_small_ctrroi@sal", B_TV1, "AdaSpot_small_tv1", T_DEED, TV3]
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["conjunto", "partido", "clase", "t_s", "visibilidad", "solape_ctr_b", "solape_ctr_s"]
                   + [f"{k}:{x}" for k in RECORTES for x in ("estado", "ventana_dentro", "ventana_filas")]
                   + [f"{m}:{x}" for m in cols_m for x in ("caja_rel", "caja_abs")])
        for ds, cj in cjs.items():
            for gi, c, j, t in cj.events:
                k = (gi, c, j)
                if k not in evs[ds]["AdaSpot_big"]:
                    continue
                cv = cov.get(k) if ds == "pcbas" else None
                row = [ds, cj.games[gi].name, c, f"{t:.2f}", cj.vis[k] if cj.vis else "",
                       "" if sols[ds]["b"].get(k) is None else f"{sols[ds]['b'][k]:.3f}",
                       "" if sols[ds]["s"].get(k) is None else f"{sols[ds]['s'][k]:.3f}"]
                for r in RECORTES:
                    e = cv.get(r) if cv else None
                    row += ["", "", ""] if e is None else [e["st"], e["vent_dentro"], e["vent_n"]]
                for m in cols_m:
                    e = evs[ds].get(m, {}).get(k)
                    row += ["", ""] if e is None else [e["caja_rel"], e["caja"]]
                w.writerow(row)


def leer_texto(arg: str | None) -> tuple[str, str]:
    f = OUT / "texto.md"
    if arg:
        txt = sys.stdin.read() if arg == "-" else Path(arg).read_text()
        f.write_text(txt)
    elif f.exists():
        txt = f.read_text()
    else:
        return "", ""
    a, _, b = txt.partition("\n%%\n")
    return a, b


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--texto", help="respuesta corta y conclusiones (separadas por una línea «%%»); «-» = entrada estándar")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    OUT.mkdir(parents=True, exist_ok=True)
    texto = leer_texto(args.texto)
    res = {"_cj": {}, "transicion": {}, "datos": {}, "sintesis": {}, "verificacion": {}, "modelos": {}}
    evs, sols = {}, {}
    cov = cinfo = None
    for ds in CONJUNTOS:
        cj = Conjunto(ds)
        res["_cj"][ds] = cj
        d = {m: cargar(cj, m) for m in ["AdaSpot_big", "AdaSpot_big_ctrroi", "AdaSpot_small", "AdaSpot_small_ctrroi",
                                         B_TV1, "AdaSpot_small_tv1", T_DEED, TV3]}
        res["modelos"][ds] = {m: {"umbral": x["thr"], "micro": x["micro"], "fuente": x["_fuente"]} for m, x in d.items()}
        ev = {m: evmap(x) for m, x in d.items()}
        res["transicion"][ds] = {}
        sols[ds] = {}
        for tam, S in TAM.items():
            Cm = S + CTR
            dS, dC = d[S], d[Cm]
            dC2 = cargar_forzado(cj, Cm, dS["thr"])
            chk = identicos(cargar_forzado(cj, Cm, dC["thr"]), dC)
            res["verificacion"][f"{ds} · {Cm}: umbral forzado al óptimo ({num(dC['thr'], 2)}) = guardado"] = (
                f"{'sí' if chk['ok'] else 'NO'} ({RC.miles(chk['eventos'])} eventos, {chk['distintos']} distintos; sobrantes "
                f"{'iguales' if chk['sobrantes_iguales'] else 'DISTINTOS'})")
            res["verificacion"][f"{ds} · {Cm} al umbral {num(dS['thr'], 2)}: TP/FP/FN por clase = counts_at"] = (
                "sí" if dC2["verif"]["ok"] else f"NO {dC2['verif']['diffs'][:5]}")
            sal_c = [np.load(cache_path(g, Cm))["roi_saliency"].astype(np.float64) for g in cj.games]
            used_s = rois(cj, S)
            dif = max(float(np.abs(a[: min(len(a), len(b))] - b[: min(len(a), len(b))]).max()) for a, b in zip(sal_c, used_s))
            res["verificacion"][f"{ds} · saliencia de {Cm} = recorte de {S}"] = f"diferencia máxima {dif:.2g}"
            ev[f"{Cm}@{dS['thr']:.2f}"] = evmap(dC2)
            ev[f"{Cm}@sal"] = ev[f"{Cm}@{dS['thr']:.2f}"]
            sols[ds][tam] = solapes(cj, S)
            res["transicion"][ds][tam] = bloque_transicion(cj, dS, dC, dC2, sols[ds][tam], solapes(cj, S, 2.0))
        if ds == "pcbas":
            cov, cinfo = cobertura(cj)
            res["cobertura_info"] = cinfo
            res["verificacion"]["pcbas · eventos G1 con ejecutor del h5 (incoherentes con visibilidad_footpass)"] = (
                f"{RC.miles(cinfo['g1'])} ({cinfo['incoherentes_con_visibilidad']}); fotogramas del h5 con varios eventos: "
                f"{cinfo['fotogramas_h5_con_varios_eventos']}; vídeos {', '.join(cinfo['tam_video'])}")
            res["cobertura"] = {tam: bloque_cobertura(cj, cov, ev, tam, d[S]["thr"]) for tam, S in TAM.items()}
        res["datos"][ds] = bloque_datos(cj, ev, d, cov if ds == "pcbas" else None)
        res["sintesis"][ds] = {tam: bloque_sintesis(cj, ev, tam, f"{S}{CTR}@sal", cov if ds == "pcbas" else None)
                               for tam, S in TAM.items()}
        evs[ds] = ev
    escribir_csv(OUT / "eventos.csv", res["_cj"], evs, cov or {}, sols)
    (OUT / "informe.md").write_text(informe(res, texto))
    out = {k: v for k, v in res.items() if k != "_cj"}
    out["conjuntos"] = {ds: {"horas": cj.hours, "eventos_por_clase": dict(cj.n), "partidos": [g.name for g in cj.games]}
                        for ds, cj in res["_cj"].items()}
    (OUT / "resumen.json").write_text(json.dumps(json_ok(out), indent=1, ensure_ascii=False))
    for k, x in res["verificacion"].items():
        print(f"[verificación] {k}: {x}", flush=True)
    log.info("-> %s", OUT / "informe.md")


if __name__ == "__main__":
    main()
