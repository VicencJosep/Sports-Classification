"""Vara de medir única para las iteraciones del afinado de T-DEED (CPU, sobre las cachés `<vídeo>.tdeed.<modelo>.npz`).

Una fila por modelo y, con `--grupo`, dos filas por grupo de semillas (media y diferencia máx − mín). Todo con el protocolo
de `radiografia.py` (candidatos ≥ 0,01, NMS suave de 12 filas, 1 a 1 a ±0,5 s), reutilizando sus funciones sin tocarlas:

  Middlesbrough (EFL val): F1 micro y macro-F1 al umbral global óptimo (clases comunes, sin libre directo ni gol; oráculo,
      como `radiografia.analyse`) y mAP@1 y tight (media de las 10 clases comunes) con el evaluador oficial de `eval_bas`.
  FOOTPASS val (3 partidos, pase alto fundido en pase), umbral global óptimo del conjunto completo:
      · F1 micro de todos los eventos;
      · «sin G2» (`hipotesis_pave.h1`, §7.38 §0.4): no cuentan los eventos G2 (fotograma sin cajas: repeticiones,
        primeros planos) ni los sobrantes de fotogramas sin cajas o fuera del h5; mismo umbral (SNB_tv3 82,3 → 85,8);
      · «con cajas» (escepticismo A3, anexo §5): verdad y picos solo en fotogramas con alguna caja, emparejados después
        de filtrar; mismo umbral (SNB_tv3 82,3 → 85,4);
      · umbral por clase elegido en los otros dos partidos (`eval_prf --cv-games`: rejilla 0,05-0,95, desempate por el
        umbral menor): macro-F1 de las 8 clases y de las 6 comparables con PAVE (sin bloqueo ni entrada), y F1 de las
        clases raras (centro, cabezazo, tiro, bloqueo, entrada, banda); además el F1 micro con el umbral global cruzado;
      · cinco cajas de los eventos G1 (ejecutor en plano), relativas al fondo de cada modelo (`radiografia_clases.per_model`;
        las absolutas van al JSON): acierto · confianza · tipo · instante · detección, en % de los G1.
  Amateur, verdad limpia y protocolo (v) (`auditoria_gt_limpia.evaluate`; conducción solo en recall, dudosos ignorados,
      centro = pase alto): F1 y tiros acertados/total en Vandalia y La Roca con el umbral óptimo del partido (oráculo) y con
      el umbral óptimo del OTRO partido (cifra honesta). En el JSON va también la variante neutra (v_n): las acciones que
      añadió la auditoría no cuentan, la cifra justa para modelos que no entraron en la auditoría.

Ningún umbral sale de la verdad de otro dominio: el de Middlesbrough y el global de FOOTPASS son oráculo (como §7.38);
el honesto es el cruzado (FOOTPASS por partidos; amateur, el del otro partido).

Los modelos sin alguna caché se saltan en ese bloque con un aviso (celda «—»). Los resultados de cada modelo se guardan en
`output/spotter_tv/iteraciones/_cache/<modelo>.json` y se reutilizan mientras no cambien sus cachés, este script ni
`radiografia.py` (`--rehacer` los recalcula). Las cinco cajas reutilizan además el intermedio de `radiografia_clases` si
existe con la misma clave (solo lectura).

Uso (contenedor, sin GPU):
    python -m scripts.spotter_tv.evaluar_iteracion SNB_tv3 SoccerNetBall_challenge2 \\
        --grupo r23=SNB_r23_s0,SNB_r23_s1 --grupo base=SNB_tv3s,SNB_tv3s_s1 [--titulo "Ronda 1"] [--rehacer]
Salida: tabla añadida a output/spotter_tv/iteraciones.md (con fecha) y output/spotter_tv/iteraciones/<fecha>.json.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import hashlib
import json
import logging
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from core.ball_spotting import read_scores
from scripts.benchmark import radiografia as R
from scripts.benchmark import radiografia_clases as RC
from scripts.benchmark import visibilidad_footpass as V
from scripts.benchmark.auditoria_gt_limpia import OUT as AUD
from scripts.benchmark.auditoria_gt_limpia import evaluate, fold_cross, sin_añadidas
from scripts.benchmark.eval_bas import LABELS_ROOT, TDEED_DIR, _tdeed_eval, candidates, tdeed_eval_classes
from scripts.benchmark.eval_gt_prf import soft_nms
from scripts.benchmark.eval_prf import prf

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("evaluar_iteracion")
VERSION = 2                      # subir si cambia el cálculo (invalida la caché de resultados)
OUT = R.ROOT / "output/spotter_tv"
DIR = OUT / "iteraciones"
CACHE = DIR / "_cache"
GRID_CV = [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)]   # rejilla de eval_prf (--cv-games)
PAVE6 = ["PASS", "DRIVE", "CROSS", "THROW IN", "SHOT", "HEADER"]
RARAS = ["CROSS", "HEADER", "SHOT", "BALL PLAYER BLOCK", "PLAYER SUCCESSFUL TACKLE", "THROW IN"]
CAJAS = RC.CAJAS
AMATEUR = ("vandalia", "la_roca")


# ----------------------------------------------------------------------------- utilidades
def cache_paths(model: str) -> list[Path]:
    """Cachés que usa la vara de medir (existan o no)."""
    stems = [g.stem for g in R.load_dataset("efl_val")[0]] + [g.stem for g in R.load_dataset("pcbas")[0]]
    stems += [(R.ROOT / R.AMATEUR[a][0]).with_suffix("") for a in AMATEUR]
    return [s.with_name(f"{s.name}.tdeed.{model}.npz") for s in stems]


def clave(model: str) -> str:
    h = hashlib.sha1(f"v{VERSION}|{model}".encode())
    for f in (Path(R.__file__), Path(RC.__file__)):
        h.update(f.read_bytes())
    for p in cache_paths(model):
        st = p.stat() if p.exists() else None
        h.update(f"{p}|{st.st_mtime_ns if st else 0}|{st.st_size if st else 0}".encode())
    return h.hexdigest()


def preds_de(games, model: str, mhp: bool):
    ps = [R.Pred(g, model, mhp) for g in games]
    falta = [g.name for g, p in zip(games, ps) if not p.ok]
    return ps, falta


def clases(p, vocab):
    vm = [c for c in vocab if c in p.classes]
    return vm, [c for c in vm if c not in R.EXCLUDED]


# ----------------------------------------------------------------------------- Middlesbrough
def bloque_mbro(model: str) -> dict | None:
    games, vocab, mhp = R.load_dataset("efl_val")
    preds, falta = preds_de(games, model, mhp)
    if falta:
        log.warning("%s: sin caché de Middlesbrough, se salta el bloque", model)
        return None
    vm, common = clases(preds[0], vocab)
    thr = R.best_thr(games, preds, common)
    cnt = R.counts_at(games, preds, vm, thr)
    p, r, f = R.micro_f1(cnt, common)
    gt = {c: sum(len(g.gt.get(c, [])) for g in games) for c in vm}
    macro = float(np.mean([prf(*cnt[c])[2] for c in common if gt[c]]))
    # mAP oficial (evaluador de T-DEED, como eval_bas) con el NMS suave rápido de eval_gt_prf (misma salida que el de
    # T-DEED, que tarda 4-10 min por modelo); las predicciones van a nuestra carpeta, no a output/benchmark
    te = _tdeed_eval()
    names = [x["video"] for x in json.loads((TDEED_DIR / "data/soccernetball/val.json").read_text())]  # orden de load_dataset
    out = CACHE / "bas" / model / "efl_val"
    res = {}
    for name, g in zip(names, games):
        sc = read_scores(g.stem.with_name(f"{g.stem.name}.tdeed.{model}.npz"))
        w = max(1, round(te.WINDOWS_SNB[1] * 2 / sc.stride))
        te.store_json_snb(str(out / "pred"), [{"video": name, "events": soft_nms(candidates(sc.probs, sc.classes), w, 0.01)}],
                          stride=sc.stride)
    for metric in ("at1", "tight"):
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            r = te.aux_evaluate(str(LABELS_ROOT), str(out / "preds"), list_games=names, prediction_file="results_spotting.json",
                                version=2, metric=metric, num_classes=12, label_files="Labels-ball.json", dataset="Ball",
                                framerate=25)
        pc = dict(zip(tdeed_eval_classes(), (100 * float(v) for v in r["a_mAP_per_class"])))
        res[metric] = {"mAP": 100 * float(r["a_mAP"]), "mAP_10cls": float(np.mean([v for c, v in pc.items() if c not in R.EXCLUDED]))}
    at1, tight = res["at1"], res["tight"]
    return {"thr": thr, "p": p, "r": r, "f1": f, "macro": macro, "map_at1": at1["mAP_10cls"], "map_tight": tight["mAP_10cls"],
            "map_at1_12": at1["mAP"], "map_tight_12": tight["mAP"],
            "f1_clase": {c: prf(*cnt[c])[2] for c in vm}}


# ----------------------------------------------------------------------------- FOOTPASS
class Footpass:
    """Partidos, h5 táctico (grupo de cada evento y fotogramas con caja) y lo necesario para las cinco cajas."""

    def __init__(self):
        self.games, self.vocab, self.mhp, self.spec = RC.load_set("pcbas", False)
        self.hours = sum(g.span[1] - g.span[0] for g in self.games) / 3600.0
        self.ev_map, self.con_caja = V.cargar()
        self.events = RC.gt_events(self.games, self.vocab)
        self.vis = {(gi, c, j): V.grupo(self.ev_map, self.games[gi].name, f"{t:.2f}") for gi, c, j, t in self.events}
        # grupo de cada evento por (partido, clase): vector alineado con g.gt[c]
        self.grupo = {(g.name, c): [V.grupo(self.ev_map, g.name, f"{t:.2f}") for t in g.gt.get(c, [])]
                      for g in self.games for c in self.vocab}

    def visible(self, name: str, t: float) -> bool:
        cc = self.con_caja[name]
        f = int(round(t * V.FPS))
        return bool(0 <= f < len(cc) and cc[f])


def f1_sin_g2(fp: Footpass, preds, vm, common, thr) -> tuple:
    """`hipotesis_pave.h1`, variante «sin G2»: emparejar con todo y no contar G2 ni los sobrantes de fotogramas sin cajas."""
    tp = fpn = fn = 0
    for g, p in zip(fp.games, preds):
        for c in common:
            gts = g.gt.get(c, np.zeros(0))
            pk = [x for x in p.peaks.get(c, []) if x[1] >= thr]
            gm, pm = R.match(gts, pk)
            ig = [x == "G2" for x in fp.grupo[(g.name, c)]]
            tp += sum(1 for j in range(len(gts)) if gm[j] >= 0 and not ig[j])
            fn += sum(1 for j in range(len(gts)) if gm[j] < 0 and not ig[j])
            fpn += sum(1 for i, (t, _) in enumerate(pk) if pm[i] < 0 and fp.visible(g.name, t))
    return prf(tp, fpn, fn)


def f1_con_cajas(fp: Footpass, preds, common, thr) -> tuple:
    """Escepticismo A3: verdad y picos filtrados a fotogramas con alguna caja antes de emparejar."""
    class _G:  # noqa: N801 (objeto mínimo para R.counts_at)
        pass
    gv, pv = [], []
    for g, p in zip(fp.games, preds):
        a, b = _G(), _G()
        a.gt = {c: np.array([t for t in v if fp.visible(g.name, t)]) for c, v in g.gt.items()}
        b.peaks = {c: [y for y in v if fp.visible(g.name, y[0])] for c, v in p.peaks.items()}
        gv.append(a)
        pv.append(b)
    return R.micro_f1(R.counts_at(gv, pv, common, thr), common)


def cv_partidos(fp: Footpass, preds, vm, common) -> dict:
    """`eval_prf --cv-games` sobre los picos de radiografia: umbral global y por clase elegidos en los otros partidos."""
    n = len(fp.games)
    cnt = [{t: R.counts_at([g], [p], vm, t) for t in GRID_CV} for g, p in zip(fp.games, preds)]
    tot_g = {c: [0, 0, 0] for c in vm}
    tot_c = {c: [0, 0, 0] for c in vm}
    umbrales = []
    for k in range(n):
        rest = [i for i in range(n) if i != k]
        def suma(t, cs):
            return {c: [sum(cnt[i][t][c][q] for i in rest) for q in range(3)] for c in cs}
        tg = max(GRID_CV, key=lambda t: R.micro_f1(suma(t, common), common)[2])
        tc = {c: max(GRID_CV, key=lambda t: (prf(*suma(t, [c])[c])[2], -t)) for c in vm}
        umbrales.append({"global": tg, "clase": tc})
        for c in vm:
            tot_g[c] = [x + y for x, y in zip(tot_g[c], cnt[k][tg][c])]
            tot_c[c] = [x + y for x, y in zip(tot_c[c], cnt[k][tc[c]][c])]
    gt = {c: sum(len(g.gt.get(c, [])) for g in fp.games) for c in vm}
    f1c = {c: prf(*tot_c[c])[2] for c in vm}
    return {"micro_global": R.micro_f1(tot_g, common)[2],
            "macro8": float(np.mean([f1c[c] for c in common if gt[c]])),
            "macro6": float(np.mean([f1c[c] for c in PAVE6 if c in f1c])),
            "f1_clase": f1c, "umbrales": umbrales}


def cinco_cajas_g1(fp: Footpass, model: str) -> dict:
    """Cinco cajas de los G1 con `radiografia_clases.per_model`; reutiliza su intermedio si la clave coincide."""
    key = RC.cache_key(model, fp.games, fp.vocab, fp.mhp, fp.spec)
    d = None
    for f in (RC.OUT / "pcbas/_intermedio" / f"{model}.json", CACHE / "pcbas_intermedio" / f"{model}.json"):
        if f.exists():
            x = json.loads(f.read_text())
            if x.get("key") == key:
                d = x
                log.info("%s: cinco cajas desde %s", model, f.relative_to(R.ROOT))
                break
    if d is None:
        d = RC.per_model(model, fp.games, fp.vocab, fp.mhp, fp.hours, fp.spec, fp.vis, fp.con_caja)
        d["key"] = key
        f = CACHE / "pcbas_intermedio" / f"{model}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(d, ensure_ascii=False))
    rel, ab = Counter(), Counter()
    for gi, c, j, e in d["events"]:
        if fp.vis.get((gi, c, j)) == "G1":
            rel[e["caja_rel"]] += 1
            ab[e["caja"]] += 1
    n = sum(rel.values())
    return {"n_g1": n, "rel": {k: rel[k] / n for k in CAJAS}, "abs": {k: ab[k] / n for k in CAJAS}, "thr_radiografia": d["thr"]}


def bloque_footpass(model: str, fp: Footpass) -> dict | None:
    preds, falta = preds_de(fp.games, model, fp.mhp)
    if falta:
        log.warning("%s: sin caché de FOOTPASS val (%s), se salta el bloque", model, ", ".join(falta))
        return None
    vm, common = clases(preds[0], fp.vocab)
    thr = R.best_thr(fp.games, preds, common)
    cnt = R.counts_at(fp.games, preds, vm, thr)
    out = {"thr": thr, "f1": R.micro_f1(cnt, common)[2], "f1_sin_g2": f1_sin_g2(fp, preds, vm, common, thr)[2],
           "f1_con_cajas": f1_con_cajas(fp, preds, common, thr)[2],
           "macro_oraculo": float(np.mean([prf(*cnt[c])[2] for c in common if sum(cnt[c][q] for q in (0, 2))]))}
    out["cv"] = cv_partidos(fp, preds, vm, common)
    out["cajas_g1"] = cinco_cajas_g1(fp, model)
    if abs(out["cajas_g1"]["thr_radiografia"] - thr) > 1e-9:
        log.warning("%s: umbral de las cajas %.2f distinto del global %.2f", model, out["cajas_g1"]["thr_radiografia"], thr)
    return out


# ----------------------------------------------------------------------------- amateur
def añadidas(base: str) -> dict:
    rows = list(csv.DictReader(open(AUD / base / "cambios.csv", encoding="utf-8")))
    return {"cambios": [{"accion": r["accion"], "clase": r["clase"], "t_nuevo": r["t_nuevo"]} for r in rows if r["accion"] == "añadir"]}


def bloque_amateur(model: str) -> dict | None:
    datos = {}
    for base in AMATEUR:
        games, vocab, _, spec = RC.load_set(base + RC.LIMPIA, False)
        g = games[0]
        p = R.Pred(g, model, False)
        if not p.ok:
            log.warning("%s: sin caché de %s, se salta el bloque amateur", model, base)
            return None
        vm, common = clases(p, vocab)
        pk = fold_cross(p, g.span)
        wins = spec["wins"][0]
        gn, wins_add = sin_añadidas(g, añadidas(base))
        datos[base] = (g, gn, pk, vm, common, wins, wins_add)

    def una(base, thr=None, neutra=False):
        g, gn, pk, vm, common, wins, wins_add = datos[base]
        r = evaluate(gn if neutra else g, pk, vm, common, ("DRIVE",), wins, thr_fijo=thr, wins_fp=wins_add if neutra else ())
        s = r["per_class"].get("SHOT", {"tp": 0, "fn": 0, "fp": 0})
        return {"thr": r["thr"], "f1": r["micro"]["f1"], "p": r["micro"]["p"], "r": r["micro"]["r"],
                "tiros": [s["tp"], s["tp"] + s["fn"]], "tiros_fp": s["fp"]}

    out = {}
    for base in AMATEUR:
        otro = AMATEUR[1 - AMATEUR.index(base)]
        o_thr = una(otro)["thr"]
        on_thr = una(otro, neutra=True)["thr"]
        out[base] = {"v": una(base), "v_otro": una(base, o_thr), "v_n": una(base, neutra=True),
                     "v_n_otro": una(base, on_thr, neutra=True)}
    return out


# ----------------------------------------------------------------------------- por modelo
def evaluar(model: str, fp: Footpass | None, rehacer: bool) -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{model}.json"
    k = clave(model)
    if f.exists() and not rehacer:
        d = json.loads(f.read_text())
        if d.get("key") == k:
            log.info("%s: reutilizo %s", model, f.relative_to(R.ROOT))
            d["reutilizado"] = True
            return d
    d = {"model": model, "key": k, "segundos": {}}
    for nombre, fn in (("mbro", lambda: bloque_mbro(model)), ("footpass", lambda: bloque_footpass(model, fp)),
                       ("amateur", lambda: bloque_amateur(model))):
        t0 = time.time()
        d[nombre] = fn()
        d["segundos"][nombre] = round(time.time() - t0, 1)
        log.info("%s · %s: %.0f s", model, nombre, d["segundos"][nombre])
    f.write_text(json.dumps(d, ensure_ascii=False, indent=1))
    return d


# ----------------------------------------------------------------------------- tabla
def plano(d: dict) -> dict[str, float | None]:
    """Cifras de una fila en %, con None donde falta el bloque."""
    x: dict[str, float | None] = {}
    m, f, a = d.get("mbro"), d.get("footpass"), d.get("amateur")
    for k in ("f1", "macro", "map_at1", "map_tight"):
        x[f"mb_{k}"] = None if m is None else (m[k] if k.startswith("map") else 100 * m[k])
    for k in ("f1", "f1_sin_g2", "f1_con_cajas"):
        x[f"fp_{k}"] = None if f is None else 100 * f[k]
    for k in ("macro8", "macro6", "micro_global"):
        x[f"fp_cv_{k}"] = None if f is None else 100 * f["cv"][k]
    for c in RARAS:
        x[f"fp_rara_{c}"] = None if f is None else 100 * f["cv"]["f1_clase"].get(c, 0.0)
    for k in CAJAS:
        x[f"g1_{k}"] = None if f is None else 100 * f["cajas_g1"]["rel"][k]
    for base in AMATEUR:
        for v in ("v", "v_otro", "v_n", "v_n_otro"):
            r = None if a is None else a[base][v]
            x[f"{base}_{v}_f1"] = None if r is None else 100 * r["f1"]
            x[f"{base}_{v}_tiros"] = None if r is None else r["tiros"][0]
            x[f"{base}_{v}_tiros_n"] = None if r is None else r["tiros"][1]
    return x


def n1(v) -> str:
    return "—" if v is None else f"{v:.1f}".replace(".", ",")


def n0(v) -> str:
    return "—" if v is None else f"{v:.0f}"


def celdas(x: dict, delta: bool = False) -> list[str]:
    s = n1
    tiros = (lambda b, v: "—" if x[f"{b}_{v}_tiros"] is None else
             (n1(x[f"{b}_{v}_tiros"]) if delta else f"{n1(x[f'{b}_{v}_tiros']).replace(',0', '')}/{n0(x[f'{b}_{v}_tiros_n'])}"))
    am = []
    for b in AMATEUR:
        am += [f"{s(x[f'{b}_v_f1'])} · {s(x[f'{b}_v_otro_f1'])}", f"{tiros(b, 'v')} · {tiros(b, 'v_otro')}"]
    return ([s(x["mb_f1"]), s(x["mb_macro"]), s(x["mb_map_at1"]), s(x["mb_map_tight"]),
             f"{s(x['fp_f1'])} · {s(x['fp_f1_sin_g2'])} · {s(x['fp_f1_con_cajas'])}",
             f"{s(x['fp_cv_macro8'])} · {s(x['fp_cv_macro6'])}",
             " · ".join(n0(x[f"fp_rara_{c}"]) for c in RARAS)] + am +
            [" · ".join(n0(x[f"g1_{k}"]) for k in CAJAS)])


CABECERA = ["Modelo", "Mbro F1", "Mbro macro", "Mbro mAP@1", "Mbro tight",
            "FOOTPASS F1: todo · sin G2 · con cajas", "FOOTPASS macro cruzado: 8 · 6",
            "FOOTPASS raras: centro · cabezazo · tiro · bloqueo · entrada · banda",
            "Vandalia F1 (v): oráculo · otro", "Vandalia tiros: oráculo · otro",
            "La Roca F1 (v): oráculo · otro", "La Roca tiros: oráculo · otro",
            "G1 cajas: acierto · confianza · tipo · instante · detección"]


def media_grupo(xs: list[dict]) -> tuple[dict, dict]:
    med, dif = {}, {}
    for k in xs[0]:
        v = [x[k] for x in xs]
        completo = all(y is not None for y in v)                 # sin la cifra de alguna semilla, «—»
        med[k] = float(np.mean(v)) if completo else None
        dif[k] = float(max(v) - min(v)) if completo and len(v) >= 2 else None
    for b in AMATEUR:  # el total de tiros es el de la verdad, no una diferencia
        for v in ("v", "v_otro", "v_n", "v_n_otro"):
            dif[f"{b}_{v}_tiros_n"] = med[f"{b}_{v}_tiros_n"]
    return med, dif


def tabla(res: dict[str, dict], grupos: dict[str, list[str]]) -> str:
    rows = ["| " + " | ".join(CABECERA) + " |", "|" + "---|" * len(CABECERA)]
    pl = {m: plano(d) for m, d in res.items()}
    for m in res:
        rows.append(f"| `{m}` | " + " | ".join(celdas(pl[m])) + " |")
    for gname, ms in grupos.items():
        ms = [m for m in ms if m in pl]
        if not ms:
            continue
        med, dif = media_grupo([pl[m] for m in ms])
        rows.append(f"| **{gname}** (media de {len(ms)}) | " + " | ".join(celdas(med)) + " |")
        rows.append(f"| {gname}: Δ semillas (máx − mín) | " + " | ".join(celdas(dif, delta=True)) + " |")
    return "\n".join(rows)


LEYENDA = """Protocolo de `radiografia.py` (picos ≥ 0,01, NMS suave de 12 filas, 1 a 1 a ±0,5 s). Mbro = Middlesbrough (EFL val):
F1 micro y macro al umbral global óptimo (oráculo), mAP@1 y tight = media de las 10 clases comunes (`eval_bas`). FOOTPASS
val: F1 micro al umbral global óptimo con todos los eventos, sin los G2 (repeticiones y primeros planos; sobrantes en
fotogramas sin cajas fuera) y solo en fotogramas con cajas; macro con el umbral de cada clase elegido en los otros dos
partidos (8 clases y las 6 comparables con PAVE) y F1 de las clases raras con ese mismo umbral. Amateur: verdad limpia y
protocolo (v), umbral óptimo del partido (oráculo) y el del otro partido; tiros = acertados/total. G1: cinco cajas
relativas al fondo de cada modelo en los eventos con el ejecutor en plano (% de 5.008). Grupos: media de las semillas y
diferencia máx − mín (en los tiros, de aciertos). Detalle (absolutas, (v_n) neutra, umbrales) en el JSON."""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*", help="modelos sueltos (los de los grupos se añaden solos)")
    ap.add_argument("--grupo", action="append", default=[], help="nombre=modelo1,modelo2,... (semillas de una receta)")
    ap.add_argument("--titulo", default="", help="texto del encabezado en iteraciones.md")
    ap.add_argument("--rehacer", action="store_true", help="recalcula aunque haya resultados guardados")
    ap.add_argument("--sin-md", action="store_true", help="no añade la tabla a iteraciones.md (solo JSON y pantalla)")
    a = ap.parse_args()
    grupos = {}
    for gtxt in a.grupo:
        nombre, _, lista = gtxt.partition("=")
        grupos[nombre] = [m for m in lista.split(",") if m]
    models = list(dict.fromkeys(a.models + [m for ms in grupos.values() for m in ms]))
    if not models:
        raise SystemExit("ningún modelo")
    fp = Footpass()
    res = {}
    for m in models:
        if not any(p.exists() for p in cache_paths(m)):
            log.warning("%s: ninguna caché, se salta", m)
            continue
        res[m] = evaluar(m, fp, a.rehacer)
    if not res:
        raise SystemExit("ningún modelo con cachés")
    ahora = datetime.now()
    t = tabla(res, grupos)
    seg = " · ".join(f"`{m}` {sum(d['segundos'].values()):.0f} s{' (guardado)' if d.get('reutilizado') else ''}"
                     for m, d in res.items())
    md = (f"\n## {ahora:%Y-%m-%d %H:%M}{' · ' + a.titulo if a.titulo else ''}\n\n{t}\n\n{LEYENDA}\n\n"
          f"Tiempo de cálculo en CPU («guardado»: el de la primera vez): {seg}.\n")
    DIR.mkdir(parents=True, exist_ok=True)
    jf = DIR / f"{ahora:%Y-%m-%d_%H%M}.json"
    jf.write_text(json.dumps({"fecha": f"{ahora:%Y-%m-%d %H:%M}", "titulo": a.titulo, "grupos": grupos,
                              "modelos": res, "plano": {m: plano(d) for m, d in res.items()}}, indent=1, ensure_ascii=False))
    if not a.sin_md:
        f = OUT / "iteraciones.md"
        if not f.exists():
            f.write_text("# Iteraciones del afinado de T-DEED: vara de medir única\n\n"
                         "Generado por `scripts/spotter_tv/evaluar_iteracion.py` (uso en `docs/uso/spotter_tv.md`).\n")
        with open(f, "a", encoding="utf-8") as h:
            h.write(md)
    print(md)
    log.info("-> %s%s", jf.relative_to(R.ROOT), "" if a.sin_md else " y output/spotter_tv/iteraciones.md")


if __name__ == "__main__":
    main()
