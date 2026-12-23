"""Qué le hace la segunda etapa («estado del juego») a las curvas de probabilidad de la primera (``SNB_tv3``), en
FOOTPASS val (game_18/24/47), sin GPU.

Lee las cachés ``datasets/SoccerNet/pcbas-2026/videos/<partido>.tdeed.<modelo>.npz`` (probs (T, 13), paso = 2
fotogramas = 0,08 s) y las etiquetas oficiales del arnés (``output/benchmark/bas_pcbas/labels/<partido>/Labels-ball.json``,
posición en ms = fotograma × 40; ``estado_juego/<partido>.npz`` trae lo mismo como ``ev_step`` = fotograma // 2).

Picos = los del arnés oficial (``eval_bas.py --dataset pcbas --merge-high-pass``): HIGH PASS fundido en PASS por máximo,
candidatos ≥ 0,01 y NMS suave de T-DEED a ±12 pasos (``nms_suave`` es una copia vectorizada de
``util.eval.soft_non_maximum_supression``; se comprueba contra las predicciones guardadas del arnés cuando existen).
Emparejamiento = el de ``eval_f1_pcbas.match`` (1 a 1, voraz por confianza, ±12 fotogramas = ±480 ms = ±6 pasos); como
es voraz por confianza, el acierto de un pico no depende del umbral y un solo emparejamiento sirve para todos.

Primero reproduce la cifra oficial (Macro-F1@0,15, 8 clases) y la compara con la del arnés y la de la documentación.
Después, por clase y en total, frente al modelo base:
  1. calibración: fracción de picos que aciertan, por tramos de nota (0,15-0,3, 0,3-0,5, 0,5-0,7, ≥ 0,7);
  2. picos ≥ 0,15 frente a eventos reales; aciertos; falsas alarmas por tipo (duplicado: hay un evento de su clase a
     ±6 pasos ya cogido; otra clase: solo hay eventos de otra clase a ±6; nada, partido en eco = hay un evento de su
     clase a ≤ 1 s, y resto) y eventos perdidos;
  3. altura (nota tras el NMS) de aciertos y falsas alarmas (medianas), AUC acierto/falsa alarma con todos los picos
     ≥ 0,01 y altura de la curva de su clase en los eventos reales (máximo a ±6 pasos);
  4. cambios de la clase ganadora (máximo a ±6 pasos del evento real, 8 clases) del base al modelo;
  5. forma: anchura a media altura de los picos ≥ 0,15, máximos locales ≥ 0,15 por minuto, fondo lejos (> 1 s) de
     cualquier evento real;
  6. momento: |pico − evento| en pasos de los aciertos;
  7. F1 al umbral 0,15 y al mejor umbral por clase (cuánto es calibración).

Uso (contenedor, raíz del proyecto, solo CPU, ~1 min):
  python scripts/estado_juego/efecto_curvas.py
  python scripts/estado_juego/efecto_curvas.py --base SNB_tv3 --modelos EJ_solo_spot EJ_solo_spot_s1 --pares EJ_solo_spot:EJ_solo_spot_s1
Salida: output/estado_juego/efecto_curvas/efecto_curvas.json y efecto_curvas.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.benchmark.eval_bas import OUT_ROOT_PCBAS, PCBAS_ROOT, merge_high_pass  # noqa: E402
from scripts.benchmark.eval_f1_pcbas import TOL_MS  # noqa: E402
from scripts.estado_juego.preparar import BAS_DE, CLASES  # noqa: E402

PARTIDOS = ["game_18", "game_24", "game_47"]
OUT = ROOT / "output" / "estado_juego" / "efecto_curvas"
UMBRAL = 0.15
TRAMOS = [(0.15, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.01)]
UMBRALES = [round(x, 2) for x in np.arange(0.05, 0.951, 0.05)]
VENTANA_NMS = 12            # pasos (WINDOWS_SNB[1] de T-DEED con stride 2)
TOL_FOT = 12                # ±12 fotogramas = ±6 pasos
LEJOS_FOT = 25              # > 1 s de cualquier evento real
PASOS_MIN = 12.5 * 60       # pasos por minuto
# Cifras oficiales documentadas (§7.41, §7.42 §6, §7.44 §3) para la comprobación.
DOC = {"SNB_tv3": 54.7, "EJ_solo_spot": 61.9, "EJ_solo_spot_s1": 60.6, "EJ_ambas": 67.2, "EJ_ambas_s1": 66.2,
       "EJ_f_reimputar": 62.3, "EJ_f_reimputar_s1": 63.6, "EJ_base_t_plano_sinrol": 61.9, "EJ_base_solo_spot": 61.9}
MODELOS = ["EJ_solo_spot", "EJ_solo_spot_s1", "EJ_ambas", "EJ_ambas_s1", "EJ_f_reimputar", "EJ_f_reimputar_s1",
           "EJ_base_t_plano_sinrol", "EJ_base_solo_spot"]
PARES = ["EJ_solo_spot:EJ_solo_spot_s1", "EJ_ambas:EJ_ambas_s1", "EJ_f_reimputar:EJ_f_reimputar_s1"]
ETIQUETAS = {"SNB_tv3": "etapa 1 (producción)", "EJ_solo_spot": "etapa 2 solo curvas, semilla 0",
             "EJ_solo_spot_s1": "etapa 2 solo curvas, semilla 1", "EJ_ambas": "curvas + posiciones FOOTPASS (fuga)",
             "EJ_ambas_s1": "ídem, semilla 1", "EJ_f_reimputar": "curvas + posiciones sin fuga (reimputar)",
             "EJ_f_reimputar_s1": "ídem, semilla 1", "EJ_base_t_plano_sinrol": "curvas + nuestro tracking", "EJ_base_solo_spot": "control de la anterior (solo curvas)"}


# ---------------------------------------------------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------------------------------------------------
def curvas(modelo: str, partido: str) -> np.ndarray:
    """(T, 8) en el orden de ``CLASES``, con HIGH PASS fundido en PASS como el arnés (float32)."""
    z = np.load(PCBAS_ROOT / "videos" / f"{partido}.tdeed.{modelo}.npz")
    clases = tuple(str(c) for c in z["classes"])
    assert int(z["stride"]) == 2, "se asume stride 2"
    p = merge_high_pass(z["probs"], clases)
    return p[:, [clases.index(BAS_DE[c]) for c in CLASES]]


def verdad(partido: str) -> tuple[np.ndarray, np.ndarray]:
    """(posición en ms, clase 0-7) de las etiquetas oficiales del arnés, comprobadas contra ``estado_juego/<p>.npz``."""
    f = OUT_ROOT_PCBAS / "labels" / partido / "Labels-ball.json"
    if not f.exists():
        from scripts.benchmark.eval_bas import pcbas_games
        pcbas_games("val")
    inv = {BAS_DE[c]: k for k, c in enumerate(CLASES)}
    ann = json.loads(f.read_text())["annotations"]
    pos = np.array([float(a["position"]) for a in ann])
    cls = np.array([inv[a["label"]] for a in ann])
    e = np.load(PCBAS_ROOT / "estado_juego" / f"{partido}.npz")
    paso = (pos // 40).astype(int) // 2
    o1, o2 = np.lexsort((cls, paso)), np.lexsort((e["ev_cls"], e["ev_step"]))
    assert len(pos) == len(e["ev_step"]) and np.array_equal(cls[o1], e["ev_cls"][o2]) \
        and np.array_equal(paso[o1], e["ev_step"][o2]), f"etiquetas distintas en {partido}"
    return pos, cls


def nms_suave(p: np.ndarray, umbral: float = 0.01, w: int = VENTANA_NMS) -> tuple[np.ndarray, np.ndarray]:
    """Copia exacta (mismas operaciones en float64, mismo desempate) de ``soft_non_maximum_supression`` de T-DEED para
    una clase: candidatos ≥ umbral, se toma el máximo, se guarda con su nota actual y se rebaja a los de ±w pasos por
    (d/w)²; hasta que el máximo baja del umbral. Devuelve (paso, nota) ordenados por paso."""
    fr = np.nonzero(p >= umbral)[0]
    s = p[fr].astype(np.float64)
    vivo = np.ones(len(fr), bool)
    sel_f, sel_s = [], []
    while vivo.any():
        i = int(np.argmax(np.where(vivo, s, -np.inf)))
        if s[i] < umbral:
            break
        sel_f.append(int(fr[i])); sel_s.append(float(s[i]))
        a, b = np.searchsorted(fr, fr[i] - w, "left"), np.searchsorted(fr, fr[i] + w, "right")
        d = np.abs(fr[i] - fr[a:b])
        s[a:b] = s[a:b] * d ** 2 / (w ** 2)
        vivo[i] = False
    o = np.argsort(sel_f, kind="stable")
    return np.array(sel_f, int)[o], np.array(sel_s)[o]


def posicion_ms(paso: np.ndarray) -> np.ndarray:
    """Como ``store_json_snb`` de T-DEED: int(frame / 25 * 1000 * stride)."""
    return np.array([int(int(f) / 25 * 1000 * 2) for f in paso], float)


def emparejar(gt_ms: np.ndarray, pr_ms: np.ndarray, conf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``eval_f1_pcbas.match`` con detalle: devuelve (índice del evento emparejado o −1 por pico, usado por evento)."""
    g = np.sort(gt_ms)
    usado = np.zeros(len(g), bool)
    emp = np.full(len(pr_ms), -1)
    for k in sorted(range(len(pr_ms)), key=lambda j: -conf[j]):
        if not len(g):
            break
        d = np.abs(g - pr_ms[k])
        d[usado] = np.inf
        i = int(np.argmin(d))
        if d[i] <= TOL_MS:
            usado[i] = True
            emp[k] = i
    return emp, usado


# ---------------------------------------------------------------------------------------------------------------------
# Medidas
# ---------------------------------------------------------------------------------------------------------------------
def f1(tp: int, fp: int, fn: int) -> float:
    return 200 * tp / (2 * tp + fp + fn) if tp else 0.0


def auc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    """Probabilidad de que un acierto tenga más nota que una falsa alarma (Mann-Whitney)."""
    if not len(pos) or not len(neg):
        return None
    todo = np.concatenate([pos, neg])
    r = np.empty(len(todo)); o = np.argsort(todo, kind="mergesort"); r[o] = np.arange(1, len(todo) + 1)
    for v in np.unique(todo):           # rangos medios en empates
        m = todo == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def anchura(p: np.ndarray, t: int) -> int:
    """Pasos contiguos alrededor de ``t`` con la curva ≥ la mitad de su valor en ``t``."""
    h = p[t] / 2
    a = t
    while a > 0 and p[a - 1] >= h:
        a -= 1
    b = t
    while b < len(p) - 1 and p[b + 1] >= h:
        b += 1
    return b - a + 1


def picos_modelo(modelo: str, gts: dict) -> dict:
    """Picos de cada partido y clase con su emparejamiento, más las curvas (para la forma y los cambios de clase)."""
    out = {}
    for g in PARTIDOS:
        P = curvas(modelo, g)
        pos, cls = gts[g]
        out[g] = {"P": P, "clases": {}}
        for c in range(len(CLASES)):
            paso, nota = nms_suave(P[:, c])
            ms = posicion_ms(paso)
            gt_c = np.sort(pos[cls == c])
            emp, usado = emparejar(gt_c, ms, nota)
            # tipo de falsa alarma: duplicado (evento de su clase a ±tol ya cogido), otra clase, nada
            cerca_mismo = np.array([np.any(np.abs(gt_c - x) <= TOL_MS) for x in ms], bool)
            otros = pos[cls != c]
            cerca_otro = np.array([np.any(np.abs(otros - x) <= TOL_MS) for x in ms], bool)
            eco = np.array([np.any(np.abs(gt_c - x) <= LEJOS_FOT * 40) for x in ms], bool)   # su clase a ≤ 1 s
            dt = np.where(emp >= 0, (ms - gt_c[np.maximum(emp, 0)]) / 80.0, np.nan)   # en pasos
            out[g]["clases"][c] = {"paso": paso, "nota": nota, "acierto": emp >= 0, "cerca_mismo": cerca_mismo,
                                   "cerca_otro": cerca_otro, "eco": eco, "dt": dt, "n_gt": len(gt_c)}
    return out


def verificar_nms(modelo: str, pk: dict) -> dict | None:
    """Compara los picos con las predicciones guardadas del arnés (si existen)."""
    base = OUT_ROOT_PCBAS / modelo / "val_merged"
    dirs = sorted(base.glob("snms*/preds"))
    if not dirs:
        return None
    n, iguales, dif_max = 0, 0, 0.0
    for g in PARTIDOS:
        pr = json.loads((dirs[0] / g / "results_spotting.json").read_text())["predictions"]
        for c, nombre in enumerate(CLASES):
            arn = sorted((float(a["position"]), float(a["confidence"])) for a in pr if a["label"] == BAS_DE[nombre])
            mio = sorted(zip(posicion_ms(pk[g]["clases"][c]["paso"]).tolist(), pk[g]["clases"][c]["nota"].tolist()))
            n += 1
            if len(arn) == len(mio) and all(a[0] == b[0] for a, b in zip(arn, mio)):
                iguales += 1
                dif_max = max(dif_max, max((abs(a[1] - b[1]) for a, b in zip(arn, mio)), default=0.0))
    return {"listas_iguales": f"{iguales}/{n}", "dif_max_nota": dif_max}


def medir(modelo: str, pk: dict, gts: dict) -> dict:
    """Medidas 1, 2, 3, 5, 6 y 7 por clase y en total."""
    res = {}
    acum = {k: [] for k in ("nota", "acierto", "cerca_mismo", "cerca_otro", "eco", "dt", "ancho", "altura_ev")}
    acum_n = {"n_gt": 0, "max_loc": 0, "pasos": 0, "fondo": [], "fondo_15": 0, "lejos": 0}
    for c, nombre in enumerate(CLASES):
        nota = np.concatenate([pk[g]["clases"][c]["nota"] for g in PARTIDOS])
        ac = np.concatenate([pk[g]["clases"][c]["acierto"] for g in PARTIDOS])
        cm = np.concatenate([pk[g]["clases"][c]["cerca_mismo"] for g in PARTIDOS])
        co = np.concatenate([pk[g]["clases"][c]["cerca_otro"] for g in PARTIDOS])
        ec = np.concatenate([pk[g]["clases"][c]["eco"] for g in PARTIDOS])
        dt = np.concatenate([pk[g]["clases"][c]["dt"] for g in PARTIDOS])
        n_gt = sum(pk[g]["clases"][c]["n_gt"] for g in PARTIDOS)
        ancho, altura_ev, max_loc, pasos, fondo = [], [], 0, 0, []
        for g in PARTIDOS:
            P = pk[g]["P"][:, c]
            pos, cls = gts[g]
            fr_ev = pos / 40.0
            d = pk[g]["clases"][c]
            ancho += [anchura(P, int(t)) for t, s in zip(d["paso"], d["nota"]) if s >= UMBRAL]
            pasos2 = np.arange(len(P)) * 2
            for f in fr_ev[cls == c]:            # altura de la curva en los eventos reales de su clase
                a, b = int(np.ceil((f - TOL_FOT) / 2)), int(np.floor((f + TOL_FOT) / 2))
                altura_ev.append(float(P[max(a, 0): b + 1].max()))
            loc = (P[1:-1] >= P[:-2]) & (P[1:-1] > P[2:]) & (P[1:-1] >= UMBRAL)
            max_loc += int(loc.sum()); pasos += len(P)
            dist = np.full(len(P), np.inf)
            fe = np.sort(fr_ev)
            j = np.clip(np.searchsorted(fe, pasos2), 1, len(fe) - 1)
            dist = np.minimum(np.abs(pasos2 - fe[j - 1]), np.abs(pasos2 - fe[j]))
            lejos = dist > LEJOS_FOT
            fondo.append(P[lejos])
        fondo = np.concatenate(fondo)
        m = nota >= UMBRAL
        tp, fp = int((ac & m).sum()), int((~ac & m).sum())
        fn = n_gt - tp
        fp_dup = int((~ac & m & cm).sum()); fp_otra = int((~ac & m & ~cm & co).sum()); fp_nada = fp - fp_dup - fp_otra
        fp_eco = int((~ac & m & ~cm & ~co & ec).sum())
        tramos = {}
        for lo, hi in TRAMOS:
            t = (nota >= lo) & (nota < hi)
            tramos[f"{lo:.2f}-{min(hi, 1):.2f}"] = {"n": int(t.sum()), "aciertos": int((t & ac).sum()),
                                                    "precision": round(100 * (t & ac).sum() / t.sum(), 1) if t.sum() else None}
        por_umbral = {}
        for u in UMBRALES:
            mu = nota >= u
            por_umbral[u] = round(f1(int((ac & mu).sum()), int((~ac & mu).sum()), n_gt - int((ac & mu).sum())), 1)
        mejor = max(UMBRALES, key=lambda u: por_umbral[u])
        res[nombre] = {
            "n_gt": n_gt, "picos_015": int(m.sum()), "picos_por_evento": round(m.sum() / n_gt, 2),
            "aciertos": tp, "falsas": fp, "falsas_duplicado": fp_dup, "falsas_otra_clase": fp_otra, "falsas_nada": fp_nada,
            "falsas_nada_a_1s": fp_eco, "falsas_nada_lejos": fp_nada - fp_eco, "perdidos": fn, "recall": round(100 * tp / n_gt, 1), "precision": round(100 * tp / max(tp + fp, 1), 1),
            "f1_015": round(f1(tp, fp, fn), 1), "f1_015_exacto": f1(tp, fp, fn), "f1_mejor": por_umbral[mejor], "mejor_umbral": mejor,
            "calibracion": tramos,
            "mediana_nota_aciertos": round(float(np.median(nota[ac & m])), 3) if tp else None,
            "mediana_nota_falsas": round(float(np.median(nota[~ac & m])), 3) if fp else None,
            "auc_acierto_falsa": round(auc(nota[ac], nota[~ac]), 3) if ac.any() and (~ac).any() else None,
            "mediana_altura_en_eventos": round(float(np.median(altura_ev)), 3),
            "eventos_con_altura_015": round(100 * float(np.mean(np.array(altura_ev) >= UMBRAL)), 1),
            "mediana_anchura_pasos": float(np.median(ancho)) if ancho else None,
            "max_locales_015_por_min": round(max_loc / (pasos / PASOS_MIN), 2),
            "eventos_por_min": round(n_gt / (pasos / PASOS_MIN), 2),
            "fondo_media": round(float(fondo.mean()), 4), "fondo_p99": round(float(np.quantile(fondo, 0.99)), 3),
            "fondo_frac_015": round(100 * float((fondo >= UMBRAL).mean()), 2),
            "mediana_abs_dt_pasos": round(float(np.nanmedian(np.abs(dt[ac & m]))), 2) if tp else None,
            "media_abs_dt_pasos": round(float(np.nanmean(np.abs(dt[ac & m]))), 2) if tp else None,
            "mediana_dt_pasos": round(float(np.nanmedian(dt[ac & m])), 2) if tp else None,
        }
        for k, v in (("nota", nota), ("acierto", ac), ("cerca_mismo", cm), ("cerca_otro", co), ("eco", ec), ("dt", dt),
                     ("ancho", np.array(ancho)), ("altura_ev", np.array(altura_ev))):
            acum[k].append(v)
        acum_n["n_gt"] += n_gt; acum_n["max_loc"] += max_loc; acum_n["pasos"] += pasos
        acum_n["fondo"].append(fondo); acum_n["fondo_15"] += int((fondo >= UMBRAL).sum()); acum_n["lejos"] += len(fondo)
    # total (micro sobre las 8 clases; las F1 en macro)
    nota, ac, cm, co, ec, dt = (np.concatenate(acum[k]) for k in ("nota", "acierto", "cerca_mismo", "cerca_otro", "eco", "dt"))
    m = nota >= UMBRAL
    tp, fp = int((ac & m).sum()), int((~ac & m).sum())
    tramos = {}
    for lo, hi in TRAMOS:
        t = (nota >= lo) & (nota < hi)
        tramos[f"{lo:.2f}-{min(hi, 1):.2f}"] = {"n": int(t.sum()), "aciertos": int((t & ac).sum()),
                                                "precision": round(100 * (t & ac).sum() / t.sum(), 1) if t.sum() else None}
    fondo = np.concatenate(acum_n["fondo"])
    res["total"] = {
        "n_gt": acum_n["n_gt"], "picos_015": int(m.sum()), "picos_por_evento": round(m.sum() / acum_n["n_gt"], 2),
        "aciertos": tp, "falsas": fp, "falsas_duplicado": int((~ac & m & cm).sum()),
        "falsas_otra_clase": int((~ac & m & ~cm & co).sum()), "falsas_nada": int((~ac & m & ~cm & ~co).sum()),
        "falsas_nada_a_1s": int((~ac & m & ~cm & ~co & ec).sum()), "falsas_nada_lejos": int((~ac & m & ~cm & ~co & ~ec).sum()),
        "perdidos": acum_n["n_gt"] - tp, "recall": round(100 * tp / acum_n["n_gt"], 1),
        "precision": round(100 * tp / max(tp + fp, 1), 1),
        "f1_015": round(float(np.mean([res[c]["f1_015_exacto"] for c in CLASES])), 2),
        "f1_mejor": round(float(np.mean([res[c]["f1_mejor"] for c in CLASES])), 2), "mejor_umbral": None,
        "micro_f1_015": round(f1(tp, fp, acum_n["n_gt"] - tp), 1), "calibracion": tramos,
        "mediana_nota_aciertos": round(float(np.median(nota[ac & m])), 3),
        "mediana_nota_falsas": round(float(np.median(nota[~ac & m])), 3),
        "auc_acierto_falsa": round(auc(nota[ac], nota[~ac]), 3),
        "mediana_altura_en_eventos": round(float(np.median(np.concatenate(acum["altura_ev"]))), 3),
        "eventos_con_altura_015": round(100 * float(np.mean(np.concatenate(acum["altura_ev"]) >= UMBRAL)), 1),
        "mediana_anchura_pasos": float(np.median(np.concatenate(acum["ancho"]))),
        "max_locales_015_por_min": round(acum_n["max_loc"] / (acum_n["pasos"] / 8 / PASOS_MIN), 2),
        "eventos_por_min": round(acum_n["n_gt"] / (acum_n["pasos"] / 8 / PASOS_MIN), 2),
        "fondo_media": round(float(fondo.mean()), 4), "fondo_p99": round(float(np.quantile(fondo, 0.99)), 3),
        "fondo_frac_015": round(100 * acum_n["fondo_15"] / acum_n["lejos"], 2),
        "mediana_abs_dt_pasos": round(float(np.nanmedian(np.abs(dt[ac & m]))), 2),
        "media_abs_dt_pasos": round(float(np.nanmean(np.abs(dt[ac & m]))), 2),
        "mediana_dt_pasos": round(float(np.nanmedian(dt[ac & m])), 2),
    }
    return res


def ganadoras(pk: dict, gts: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(clase real, clase ganadora, altura de la ganadora) de cada evento real: máximo a ±6 pasos sobre las 8 clases."""
    real, gana, alt = [], [], []
    for g in PARTIDOS:
        P = pk[g]["P"]
        pos, cls = gts[g]
        for ms, c in zip(pos, cls):
            f = ms / 40.0
            a, b = max(int(np.ceil((f - TOL_FOT) / 2)), 0), int(np.floor((f + TOL_FOT) / 2))
            mx = P[a: b + 1].max(0)
            real.append(int(c)); gana.append(int(mx.argmax())); alt.append(float(mx.max()))
    return np.array(real), np.array(gana), np.array(alt)


def cambios(base: tuple, mod: tuple) -> dict:
    """Medida 4: cuántas veces cambia la clase ganadora y si es para acertar o para fallar."""
    real, g0, _ = base
    _, g1, a1 = mod
    out = {"total": {}, "por_clase": {}, "principales": []}
    for nombre, sel in [("total", np.ones(len(real), bool))] + [(c, real == k) for k, c in enumerate(CLASES)]:
        ok0, ok1 = g0[sel] == real[sel], g1[sel] == real[sel]
        d = {"n": int(sel.sum()), "acierta_antes": int(ok0.sum()), "acierta_despues": int(ok1.sum()),
             "cambia": int((g0[sel] != g1[sel]).sum()), "fallo_a_acierto": int((~ok0 & ok1).sum()),
             "acierto_a_fallo": int((ok0 & ~ok1).sum()), "fallo_a_otro_fallo": int((~ok0 & ~ok1 & (g0[sel] != g1[sel])).sum())}
        if nombre == "total":
            out["total"] = d
        else:
            out["por_clase"][nombre] = d
    trans = {}
    for r, a, b in zip(real, g0, g1):
        if a != b:
            trans[(r, a, b)] = trans.get((r, a, b), 0) + 1
    out["principales"] = [{"real": CLASES[r], "antes": CLASES[a], "despues": CLASES[b], "n": n,
                           "tipo": "arregla" if b == r else ("estropea" if a == r else "otro fallo")}
                          for (r, a, b), n in sorted(trans.items(), key=lambda x: -x[1])[:12]]
    out["ganadora_bajo_015_despues"] = int((a1 < UMBRAL).sum())
    return out


def acuerdo_semillas(base: tuple, m0: tuple, m1: tuple) -> dict:
    """De los cambios de ganadora de una semilla, cuántos hace igual la otra (lo que se repite frente a ruido)."""
    real, g0, _ = base
    a, b = m0[1], m1[1]
    c0, c1 = a != g0, b != g0
    return {"cambios_s0": int(c0.sum()), "cambios_s1": int(c1.sum()), "iguales_en_ambas": int((c0 & c1 & (a == b)).sum()),
            "arreglos_s0": int((c0 & (a == real)).sum()), "arreglos_s1": int((c1 & (b == real)).sum()),
            "arreglos_en_ambas": int((c0 & c1 & (a == real) & (b == real)).sum()),
            "estropeos_s0": int((c0 & (g0 == real)).sum()), "estropeos_s1": int((c1 & (g0 == real)).sum()),
            "estropeos_en_ambas": int((c0 & c1 & (g0 == real)).sum())}


# ---------------------------------------------------------------------------------------------------------------------
# Informe
# ---------------------------------------------------------------------------------------------------------------------
def fmt(v, nd=1) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}".replace(".", ",")
    return f"{v:,}".replace(",", ".") if isinstance(v, int) else str(v)


def informe(r: dict, base: str, principales: list[str]) -> str:
    L = []
    cols = CLASES + ["total"]
    L.append("# Efecto de la segunda etapa en las curvas (FOOTPASS val, game_18/24/47)\n")
    L.append(f"Generado por `scripts/estado_juego/efecto_curvas.py`. Base = `{base}`. Picos = NMS suave del arnés; "
             "acierto = emparejamiento oficial (1 a 1, voraz por confianza, ±6 pasos). «total» = micro sobre las 8 "
             "clases salvo las F1 (macro).\n")
    L.append("## 0. Comprobación de la cifra oficial (Macro-F1@0,15)\n")
    L.append("| Modelo | Qué es | Este script | Arnés (`footpass_f1`) | Documentado | NMS igual que el arnés |")
    L.append("|---|---|---|---|---|---|")
    for m, c in r["comprobacion"].items():
        v = r["verificacion_nms"].get(m)
        nms = f"{v['listas_iguales']} listas, Δnota máx. {v['dif_max_nota']:.0e}" if v else "—"
        L.append(f"| `{m}` | {ETIQUETAS.get(m, '')} | {fmt(c['este_script'], 2)} | {fmt(c['arnes'], 2)} | "
                 f"{fmt(c['documentado'])} | {nms} |")
    L.append("\nPor clase (este script):\n")
    L.append("| Modelo | " + " | ".join(CLASES) + " |")
    L.append("|---" * (len(CLASES) + 1) + "|")
    for m in r["comprobacion"]:
        L.append(f"| `{m}` | " + " | ".join(fmt(r["medidas"][m][c]["f1_015"]) for c in CLASES) + " |")

    def tabla(titulo, campos, modelos, nd=1):
        L.append(f"\n## {titulo}\n")
        L.append("| Medida | Modelo | " + " | ".join(cols) + " |")
        L.append("|---" * (len(cols) + 2) + "|")
        for etiqueta, campo in campos:
            for m in modelos:
                L.append(f"| {etiqueta} | `{m}` | " + " | ".join(fmt(r['medidas'][m][c][campo], nd) for c in cols) + " |")

    mods = [base] + principales
    # 1. calibración
    L.append("\n## 1. Calibración: % de picos que aciertan por tramo de nota (n picos entre paréntesis)\n")
    L.append("| Tramo | Modelo | " + " | ".join(cols) + " |")
    L.append("|---" * (len(cols) + 2) + "|")
    for tramo in [f"{lo:.2f}-{min(hi, 1):.2f}" for lo, hi in TRAMOS]:
        for m in mods:
            celdas = []
            for c in cols:
                t = r["medidas"][m][c]["calibracion"][tramo]
                celdas.append(f"{fmt(t['precision'], 0)} ({t['n']})")
            L.append(f"| {tramo.replace('.', ',')} | `{m}` | " + " | ".join(celdas) + " |")
    tabla("2. Recuentos a 0,15", [("eventos reales", "n_gt"), ("picos ≥ 0,15", "picos_015"),
                                  ("picos por evento", "picos_por_evento"), ("aciertos", "aciertos"),
                                  ("falsas: duplicado", "falsas_duplicado"), ("falsas: otra clase", "falsas_otra_clase"),
                                  ("falsas: nada", "falsas_nada"), ("· de ellas, a ≤ 1 s de un evento de su clase (eco)", "falsas_nada_a_1s"),
                                  ("· de ellas, sin evento de su clase a 1 s", "falsas_nada_lejos"), ("perdidos", "perdidos"), ("recall %", "recall"),
                                  ("precisión %", "precision")], mods, 2)
    tabla("3. Altura", [("mediana nota aciertos", "mediana_nota_aciertos"), ("mediana nota falsas", "mediana_nota_falsas"),
                        ("AUC acierto/falsa (picos ≥ 0,01)", "auc_acierto_falsa"),
                        ("mediana altura en eventos reales", "mediana_altura_en_eventos"),
                        ("% eventos con su clase ≥ 0,15", "eventos_con_altura_015")], mods, 2)
    # 4. cambios de clase
    L.append("\n## 4. Cambios de la clase ganadora en los eventos reales (máximo a ±6 pasos, 8 clases)\n")
    L.append("| Modelo | Clase | eventos | acierta antes | acierta después | cambia | fallo → acierto | acierto → fallo | fallo → otro fallo |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for m in principales + [x for x in r["cambios"] if x not in principales]:
        cc = r["cambios"][m]
        for c in ["total"] + CLASES:
            d = cc["total"] if c == "total" else cc["por_clase"][c]
            if c != "total" and m not in principales:
                continue
            L.append(f"| `{m}` | {c} | {d['n']} | {d['acierta_antes']} | {d['acierta_despues']} | {d['cambia']} | "
                     f"{d['fallo_a_acierto']} | {d['acierto_a_fallo']} | {d['fallo_a_otro_fallo']} |")
    for m in principales:
        L.append(f"\nCambios principales `{m}` (clase real: antes → después):\n")
        L.append("| real | antes | después | n | tipo |")
        L.append("|---|---|---|---|---|")
        for t in r["cambios"][m]["principales"][:10]:
            L.append(f"| {t['real']} | {t['antes']} | {t['despues']} | {t['n']} | {t['tipo']} |")
    if r["semillas"]:
        L.append("\nAcuerdo entre semillas en los cambios de ganadora:\n")
        L.append("| Par | cambios s0 · s1 · iguales en ambas | arreglos s0 · s1 · en ambas | estropeos s0 · s1 · en ambas |")
        L.append("|---|---|---|---|")
        for par, a in r["semillas"].items():
            L.append(f"| {par} | {a['cambios_s0']} · {a['cambios_s1']} · {a['iguales_en_ambas']} | {a['arreglos_s0']} · "
                     f"{a['arreglos_s1']} · {a['arreglos_en_ambas']} | {a['estropeos_s0']} · {a['estropeos_s1']} · "
                     f"{a['estropeos_en_ambas']} |")
    tabla("5. Forma", [("anchura a media altura (pasos)", "mediana_anchura_pasos"),
                       ("máximos locales ≥ 0,15 por minuto", "max_locales_015_por_min"),
                       ("eventos reales por minuto", "eventos_por_min"), ("fondo lejos: media", "fondo_media"),
                       ("fondo lejos: p99", "fondo_p99"), ("fondo lejos: % pasos ≥ 0,15", "fondo_frac_015")], mods, 3)
    tabla("6. Momento de los aciertos (pasos de 0,08 s)", [("mediana |pico − evento|", "mediana_abs_dt_pasos"),
                                                           ("media |pico − evento|", "media_abs_dt_pasos"),
                                                           ("mediana pico − evento", "mediana_dt_pasos")], mods, 2)
    tabla("7. F1 a 0,15 y al mejor umbral por clase", [("F1@0,15", "f1_015"), ("F1 mejor umbral", "f1_mejor"),
                                                       ("mejor umbral", "mejor_umbral")], mods, 2)
    # secundarios
    resto = [m for m in r["medidas"] if m not in mods]
    if resto:
        campos = [("F1@0,15", "f1_015"), ("F1 mejor umbral", "f1_mejor"), ("picos ≥ 0,15", "picos_015"),
                  ("aciertos", "aciertos"), ("falsas duplicado", "falsas_duplicado"), ("falsas otra clase", "falsas_otra_clase"),
                  ("falsas nada", "falsas_nada"), ("falsas nada a ≤ 1 s de su clase", "falsas_nada_a_1s"), ("mediana nota aciertos", "mediana_nota_aciertos"),
                  ("mediana nota falsas", "mediana_nota_falsas"), ("AUC", "auc_acierto_falsa"),
                  ("anchura", "mediana_anchura_pasos"), ("máx. locales/min", "max_locales_015_por_min"),
                  ("fondo media", "fondo_media"), ("mediana |Δt|", "mediana_abs_dt_pasos")]
        L.append("\n## 8. Resto de variantes (total)\n")
        L.append("| Medida | " + " | ".join(f"`{m}`" for m in mods + resto) + " |")
        L.append("|---" * (len(mods + resto) + 1) + "|")
        for et, ca in campos:
            L.append(f"| {et} | " + " | ".join(fmt(r["medidas"][m]["total"][ca], 3 if ca == "fondo_media" else 2)
                                              for m in mods + resto) + " |")
        L.append("\nCalibración (total, % aciertan por tramo):\n")
        L.append("| Tramo | " + " | ".join(f"`{m}`" for m in mods + resto) + " |")
        L.append("|---" * (len(mods + resto) + 1) + "|")
        for tramo in [f"{lo:.2f}-{min(hi, 1):.2f}" for lo, hi in TRAMOS]:
            L.append(f"| {tramo.replace('.', ',')} | " + " | ".join(
                fmt(r["medidas"][m]["total"]["calibracion"][tramo]["precision"], 0) for m in mods + resto) + " |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="SNB_tv3")
    ap.add_argument("--modelos", nargs="+", default=MODELOS)
    ap.add_argument("--principales", nargs="+", default=["EJ_solo_spot", "EJ_solo_spot_s1"],
                    help="los que salen con detalle por clase en el informe")
    ap.add_argument("--pares", nargs="*", default=PARES, help="semilla0:semilla1 para medir el acuerdo")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    from scripts.benchmark.comparacion_oficial import footpass_f1

    gts = {g: verdad(g) for g in PARTIDOS}
    r = {"base": args.base, "partidos": PARTIDOS, "comprobacion": {}, "verificacion_nms": {}, "medidas": {},
         "cambios": {}, "semillas": {}}
    win = {}
    for m in [args.base] + args.modelos:
        pk = picos_modelo(m, gts)
        r["verificacion_nms"][m] = verificar_nms(m, pk)
        r["medidas"][m] = medir(m, pk, gts)
        arn = footpass_f1(m)
        r["comprobacion"][m] = {"este_script": r["medidas"][m]["total"]["f1_015"],
                                "arnes": round(arn["oficial_0.15"]["macro"], 2) if arn else None,
                                "documentado": DOC.get(m)}
        win[m] = ganadoras(pk, gts)
        print(f"{m}: macro {r['medidas'][m]['total']['f1_015']:.2f} (arnés {r['comprobacion'][m]['arnes']}, "
              f"doc {DOC.get(m)}); NMS {r['verificacion_nms'][m]}", flush=True)
    for m in args.modelos:
        r["cambios"][m] = cambios(win[args.base], win[m])
    for par in args.pares:
        a, b = par.split(":")
        if a in win and b in win:
            r["semillas"][par] = acuerdo_semillas(win[args.base], win[a], win[b])
    (OUT / "efecto_curvas.json").write_text(json.dumps(r, indent=1, ensure_ascii=False, default=float))
    (OUT / "efecto_curvas.md").write_text(informe(r, args.base, [m for m in args.principales if m in r["medidas"]]))
    print(f"escrito {OUT / 'efecto_curvas.json'} y {OUT / 'efecto_curvas.md'}")


if __name__ == "__main__":
    main()
