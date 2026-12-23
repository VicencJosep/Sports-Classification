"""Auditoría de las verdades amateur, fase 3: verdad limpia y efecto en las métricas (sin GPU).

La fase 1 (``auditoria_gt.py``) buscó candidatos a error de anotación en Vandalia (2.ª parte) y La Roca (1.ª parte) y
sacó una muestra con hojas de contacto. En la fase 2, dos revisores visuales independientes (A, descriptivo; B, escéptico
a favor de la verdad) dieron un veredicto por hoja: ``output/auditoria_gt/veredictos.json``. Este script:

  1. Aplica la regla: solo se toca la verdad cuando A y B coinciden y al menos uno tiene confianza media o alta.
     - sin_puntuar / clase_discutida (evento anotado que ningún modelo puntúa):
       · los dos dicen que en t no hay evento -> se quita, salvo que los dos vean la MISMA acción (la clase anotada)
         desplazada > 0,3 s con el mismo signo (desfases a ≤ 0,5 s entre sí) -> se mueve a la media;
       · los dos dan la etiqueta por mala y ven la misma otra clase -> se reetiqueta;
       · los dos la dan por buena y ven el mismo desfase (> 0,3 s, mismo signo) -> se mueve a la media.
       GOAL: el ancla de BAS es el cruce de la línea + 0,7 s (el GOAL de BAS va ~0,7 s después del de SoccerNet-v2, que
       es el cruce; y en SN-BAS el gol cae una mediana de 1,28 s tras el tiro). Se mueve solo si se separa > 0,3 s.
     - sin_anotar (grupo de ≥ 3 modelos sin nada anotado a ±1 s): los dos dicen que falta y ven la misma clase -> se
       añade en t + desfase medio.
     - Cambios que piden las NOTAS de los dos revisores y que los campos no recogen (MOVER_VECINO, FORZAR, EXTRA): si la
       acción ya está anotada con el ancla desplazada, se mueve esa fila en vez de añadir otra. Cada uno cita las notas.
     - Lo demás (desacuerdos, «dudoso», confianza baja en los dos) no se toca y va a dudosos.csv con su ventana.
  2. Escribe, sin tocar el CSV del usuario, output/auditoria_gt/<partido>/{verdad_limpia.csv, cambios.csv, dudosos.csv}.
     verdad_limpia.csv tiene el formato del original (tiempo mm:ss.xx o h:mm:ss.xx, etiqueta, dorsal, equipo):
     ``eval_gt_prf.load_gt`` y ``radiografia`` la leen tal cual. Aviso: la regla «gol ⊂ tiro» de load_gt vuelve a
     derivar un SHOT en el gol de cabeza de Vandalia (no hay «shot» a ±1,5 s); los dos revisores piden quitarlo y este
     script lo quita al cargar (``load_limpia``).
  3. Estima con la muestra aleatoria de cada estrato de sin_anotar cuántos eventos faltan (Wilson al 95 %).
  4. Reevalúa los modelos con el protocolo de radiografia (picos ≥ 0,01, NMS suave de 12 filas, 1 a 1 a ±0,5 s, umbral
     global óptimo del partido sobre las clases comunes, sin FREE KICK ni GOAL) en siete variantes:
       (i) verdad original · (ii) verdad limpia · (iii) limpia y las DRIVE predichas sin pareja no cuentan como sobrantes
       · (iv) limpia e ignorando las ventanas de los dudosos (ni verdad ni picos dentro cuentan)
       · (v) propuesta: (iii) + (iv) + el CROSS predicho cuenta como HIGH PASS (el usuario anota los centros así)
       · (ii_n) y (v_n), neutras: como (ii) y (v), pero las acciones añadidas no cuentan ni como acierto ni como falso
         (salen de la verdad y los picos sin pareja a ±0,5 s de ellas no son sobrantes). Las añadidas salen de grupos en
         los que disparaban ≥ 3 de los 5 modelos que luego se comparan (3 de ellos de la familia T-DEED): (ii) y (v)
         premian a quien disparó allí. Para comparar modelos que no entraron en la auditoría, usar las neutras.

Uso (contenedor):
    python -m scripts.benchmark.auditoria_gt_limpia
    python -m scripts.benchmark.auditoria_gt_limpia --matches vandalia --models SNB_tv3
Salida: output/auditoria_gt/<partido>/{verdad_limpia.csv, cambios.csv, dudosos.csv},
        output/auditoria_gt/{metricas_limpias.json, tablas_fase3.md}
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.annotation_csv import read_annotation_csv
from scripts.benchmark.eval_gt_prf import csv_label_class, load_gt, peaks
from scripts.benchmark.eval_prf import prf
from scripts.benchmark.radiografia import AMATEUR, BAS, EXCLUDED, GRID, ROOT, TOL, Game, Pred, load_dataset, match

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("auditoria_gt_limpia")
logging.getLogger("eval_gt_prf").setLevel(logging.ERROR)  # AdaSpot guarda 25 fps en la caché: se fuerza el real
OUT = ROOT / "output/auditoria_gt"
MODELS = ["SoccerNetBall_challenge2", "AdaSpot_big", "AdaSpot_small", "SNB_tv3", "SNB_pano1", "SNB_tv3L"]
SHORT = {"SoccerNetBall_challenge2": "T-DEED", "AdaSpot_big": "AdaSpot-b", "AdaSpot_small": "AdaSpot-s"}
LABEL = {"PASS": "pass", "DRIVE": "drive", "HIGH PASS": "high pass", "HEADER": "header", "THROW IN": "throw in",
         "SHOT": "shot", "GOAL": "goal", "FREE KICK": "free kick"}
OBS_NONE = ("ninguna", "control", "disputa", "ball player block", "player successful tackle", "foul")
MIN_OFF = 0.3        # desfase mínimo para mover una fila
COINC = 0.5          # dos desfases «coinciden» si difieren ≤ 0,5 s (la tolerancia del emparejamiento)
GOAL_BAS = 0.7       # GOAL de BAS = cruce de la línea + 0,7 s
MARGEN = 0.5         # ventana de un dudoso: [min(tiempos) − 0,5, max(tiempos) + 0,5]
TIME_TOL = 0.02      # para encontrar una fila de la verdad por su tiempo

# --- decisiones que salen de las notas (los campos estructurados no las recogen); cada una cita a los dos revisores
# id: (clase, t de la fila de la verdad que ya recoge esa acción, motivo). Destino = t del candidato + desfase medio.
MOVER_VECINO = {
    "vandalia-sa-004": ("DRIVE", 2810.91, "A: la verdad tiene esta conducción con el ancla 2,3 s tarde, «conviene mover "
                        "esa fila, no añadir otra»; B: «o bien el usuario ancló tarde la única conducción de esa posesión»"),
    "vandalia-sa-049": ("DRIVE", 3489.86, "A y B: es la misma conducción anclada 2,8 s tarde; «mover ese ancla a "
                        "≈3487,05 s, no añadir otra conducción»"),
    "vandalia-sa-082": ("DRIVE", 3996.43, "A y B: la drive de +1,64 s es esta misma conducción anclada ~1,8 s tarde "
                        "(en el acelerón); no falta, está desplazada"),
    "vandalia-sa-084": ("DRIVE", 4136.30, "A y B: la drive de +1,04 s es esta misma conducción anclada a mitad (A: 0,5 s "
                        "tras su primer toque; B: 1,1 s tras la recepción)"),
    "vandalia-sa-128": ("DRIVE", 5098.90, "A y B: la drive de +1,3 s es esta misma conducción anclada 1,3 s tarde; "
                        "«mover ese drive de ≈5098,9 a ≈5097,6»"),
    "vandalia-sa-130": ("DRIVE", 5118.65, "A y B: la drive de +1,3 s es esta misma conducción anclada en el segundo "
                        "toque; adelantarla ~1,4 s"),
    "la_roca-sa-026": ("DRIVE", 1002.83, "A y B: la drive de +2,1 s es esta misma conducción anclada ~2 s tarde"),
    "la_roca-sa-027": ("THROW IN", 1031.77, "A y B: el throw in de −1,16 s es este mismo saque anotado durante la "
                       "carrerilla; la suelta es a +0,05 s"),
    "la_roca-sa-107": ("DRIVE", 2558.97, "A y B: la drive de +3,4 s es esta misma conducción; «hay que adelantar ese "
                       "drive a 2555,5 s, no añadir uno nuevo»"),
    "la_roca-sa-148": ("DRIVE", 2971.83, "A y B: la drive de +1,4 s es esta misma conducción anotada 1,5 s tarde; "
                       "«hay que moverlo y no añadir otro»"),
    "la_roca-sa-151": ("DRIVE", 3030.13, "A y B: la drive de +1,5 s es esta misma conducción anotada en un toque "
                       "posterior; «hay que moverla y no añadir otra»"),
    "la_roca-sa-163": ("DRIVE", 3120.70, "A y B: la drive de +1,4 s es esta misma conducción anclada en un toque "
                       "intermedio; adelantarla a ≈3119,2 s"),
}
# id: (acción, clase, t destino o None = t + desfase medio, motivo)
FORZAR = {
    "vandalia-sp-017": ("mover", "DRIVE", 3504.04, "A: el toque que inicia la conducción está a −3,4 s (los modelos "
                        "dan DRIVE ahí); B: «habría que mover la anotación a unos 3504,0 s»"),
    "vandalia-sa-001": ("añadir", "PASS", None, "A: pass; B: falta sacada en corto como pase raso. En BAS un libre "
                        "indirecto es pase o pase alto (reconocimiento del 17-11), y los dos lo dan por equivalente"),
    "la_roca-sp-048": ("mover", "GOAL", 1818.125, "A y B sitúan el cruce de la línea en ≈1817,43 s; ancla BAS = cruce "
                       "+ 0,7 s. Así el «shot» anotado (1816,90) queda a < 1,5 s y load_gt deja de derivar un SHOT duplicado"),
    "vandalia-sa-037": ("dudoso", "ancla de la conducción", [3273.44], "A: la drive anotada a +1,14 s va 0,6 s tarde "
                        "respecto al primer toque (+0,55 s); B: la conducción arranca a +0,7 s y la verdad está bien"),
    "la_roca-sa-008": ("dudoso", "ancla de la conducción", [], "los dos ven una conducción sin anotar, pero A la ancla "
                       "a −2,2 s y B a −0,6 s"),
}
# Cambios en los que A y B coinciden fuera del instante del candidato: (partido, id, acción, clase, t_orig, t_nuevo, motivo)
EXTRA = [
    ("vandalia", "vandalia-sa-010", "añadir", "PASS", None, 2966.78, "A: «ese pase sale hacia −1,0 s, tampoco está "
     "anotado (sa-009)»; B: «ese golpeo, hacia −1,1 s, tampoco está anotado»"),
    ("la_roca", "la_roca-sa-042", "mover", "PASS", 1414.87, 1414.29, "A y B: el pass de +1,47 s es el golpeo del "
     "portero a ≈+0,9 s (1414,28-1414,30), anotado ~0,6 s tarde"),
    ("la_roca", "la_roca-sa-045", "añadir", "PASS", None, 1663.43, "A y B: el n.º 9 naranja da a −0,77 s (1663,43 s) "
     "un pase raso corto que no está anotado"),
    ("la_roca", "la_roca-sa-146", "añadir", "PASS", None, 2870.10, "A y B: falta el pase corto del portero al n.º 3 "
     "a ≈2870,1 s"),
]
# Tiempos de la verdad que intervienen en un dudoso (para la ventana a ignorar)
REF_DUDOSO = {"vandalia-sa-142": [5413.08], "la_roca-sa-140": [2820.70], "la_roca-sp-022": [705.43]}
TIPO_DUDOSO = {
    "vandalia-sa-007": "definición de conducción (control sin avanzar)", "vandalia-sa-098": "definición de conducción (control sin avanzar)",
    "la_roca-sa-001": "definición de conducción (control sin avanzar)", "la_roca-sa-042": "definición de conducción (control sin avanzar)",
    "la_roca-sa-109": "definición de conducción (control sin avanzar)", "la_roca-sa-138": "definición de conducción (control sin avanzar)",
    "vandalia-sa-045": "juego parado", "vandalia-sa-091": "juego parado",
    "vandalia-sa-142": "añadir o mover (¿la drive anotada es de otro jugador?)", "la_roca-sa-140": "ancla de la conducción",
    "vandalia-sp-043": "ancla de la conducción", "vandalia-sp-009": "¿tiro o centro?", "vandalia-sp-007": "¿quién toca? (tiro taponado)",
    "vandalia-sp-035": "¿pase o toque largo de la conducción?", "la_roca-sp-022": "¿conducción o nada? (el pase ya está anotado)",
    "la_roca-sp-053": "¿hay pase? (tapado por público)", "la_roca-sa-045": "¿conducción o bloqueo?",
    "vandalia-sa-018": "¿cabezazo de roce en un duelo?", "vandalia-sa-041": "¿volea fallida o pase?",
    "vandalia-sa-060": "¿saque de banda o peinada? (balón fuera de plano)", "vandalia-sa-117": "¿despeje o entrada?",
    "vandalia-sa-118": "¿prolongación (pase) o control con el cuerpo?", "la_roca-sa-084": "¿control disputado o la falta anotada?",
    "la_roca-sa-085": "¿control de pecho? (ni pase ni cabezazo)", "la_roca-sa-088": "¿control fallido o conducción?",
    "la_roca-sa-111": "¿pase corto o rebote?", "la_roca-sa-160": "¿control sin avanzar o bloqueo?",
}
PROTOCOLOS = {  # nombre: (descripción, verdad, clases sin sobrantes, ignorar dudosos, CROSS -> HIGH PASS, añadidas neutras)
    "i": ("verdad original", "orig", (), False, False, False),
    "ii": ("verdad limpia", "limpia", (), False, False, False),
    "iii": ("limpia, DRIVE sin sobrantes", "limpia", ("DRIVE",), False, False, False),
    "iv": ("limpia, dudosos ignorados", "limpia", (), True, False, False),
    "v": ("propuesta: iii + iv + centro = pase alto", "limpia", ("DRIVE",), True, True, False),
    "ii_n": ("limpia neutra: añadidas sin acierto ni falso", "limpia", (), False, False, True),
    "v_n": ("propuesta neutra: v + añadidas sin acierto ni falso", "limpia", ("DRIVE",), True, True, True),
}


# ----------------------------------------------------------------------------- utilidades
def mmss(t: float) -> str:
    """Mismo formato que las verdades del usuario: mm:ss.xx (o h:mm:ss.xx a partir de una hora)."""
    cs = int(round(t * 100))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s = rem / 100
    return f"{h}:{m:02d}:{s:05.2f}" if h else f"{m:02d}:{s:05.2f}"


def short(m: str) -> str:
    return SHORT.get(m, m)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if not n:
        return 0.0, 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def norm_obs(text: str) -> str | None:
    """Clase BAS de lo que vio el revisor (None = ninguna acción del vocabulario del usuario)."""
    s = (text or "").strip().lower()
    if s.startswith(OBS_NONE):
        return None
    for lab in ("high pass", "free kick", "throw in", "pass", "drive", "header", "shot", "goal"):
        if s.startswith(lab):
            return {v: k for k, v in LABEL.items()}[lab]
    return None


def parse_gt(text: str) -> tuple[str, bool]:
    """«SHOT (derivado de «goal»)» -> ("SHOT", True); «HIGH PASS («high pass»)» -> ("HIGH PASS", False)."""
    return text.split(" (")[0].strip(), "derivado" in text


def same_shift(fa, fb) -> bool:
    return (fa is not None and fb is not None and np.sign(fa) == np.sign(fb) and abs(fa) > MIN_OFF
            and abs(fb) > MIN_OFF and abs(fa - fb) <= COINC)


def resumen_rev(v: dict) -> str:
    off = "—" if v["offset_s"] is None else f"{v['offset_s']:+.2f} s"
    return (f"evento {v['event_present']}, ve «{v['observed']}», etiqueta ok {v['gt_label_ok']}, falta {v['missing_in_gt']}, "
            f"desfase {off}, confianza {v['confidence']}")


# ----------------------------------------------------------------------------- regla
def decide(x: dict) -> dict:
    """Decisión para un candidato: accion ∈ {quitar, mover, reetiquetar, añadir, mover_vecino, correcto, nada, dudoso}."""
    A, B, t, cid = x["A"], x["B"], float(x["time_s"]), x["id"]
    gt_cls, derived = parse_gt(x["gt_class"])
    fa, fb = A["offset_s"], B["offset_s"]
    oa, ob = norm_obs(A["observed"]), norm_obs(B["observed"])
    offs = [f for f in (fa, fb) if f is not None]
    mean_off = float(np.mean(offs)) if offs else 0.0
    d = {"id": cid, "t": t, "kind": x["kind"], "gt_cls": gt_cls, "derived": derived, "sheet": x["sheet"],
         "A": resumen_rev(A), "B": resumen_rev(B), "refs": list(REF_DUDOSO.get(cid, []))}

    def dud(tipo: str) -> dict:
        times = [t] + [t + f for f in offs if abs(f) <= 3.5] + d["refs"]
        return {**d, "accion": "dudoso", "tipo": TIPO_DUDOSO.get(cid, tipo),
                "ventana": (round(min(times) - MARGEN, 2), round(max(times) + MARGEN, 2))}

    if cid in FORZAR:
        acc, cls, tgt, why = FORZAR[cid]
        if acc == "dudoso":
            d["refs"] += tgt
            return {**dud(cls), "motivo": why}
        if acc == "mover":
            return {**d, "accion": "mover", "cls": cls, "t_orig": t, "t_new": tgt, "motivo": why}
        return {**d, "accion": "añadir", "cls": cls, "t_new": round(t + mean_off, 3), "motivo": why}
    if cid in MOVER_VECINO:
        cls, t_src, why = MOVER_VECINO[cid]
        return {**d, "accion": "mover_vecino", "cls": cls, "t_orig": t_src, "t_new": round(t + mean_off, 3), "motivo": why}
    if A["confidence"] == "baja" and B["confidence"] == "baja":
        return dud("confianza baja en los dos")
    if x["kind"] in ("sin_puntuar", "clase_discutida"):
        if A["event_present"] == "no" == B["event_present"]:
            if same_shift(fa, fb) and gt_cls in (oa, ob) and {oa, ob} <= {gt_cls, None}:
                tgt = t + mean_off + (GOAL_BAS if gt_cls == "GOAL" else 0.0)
                why = ("A y B: no hay evento en t; la misma acción está a " + f"{mean_off:+.2f} s"
                       + (" (cruce de la línea; ancla BAS = cruce + 0,7 s)" if gt_cls == "GOAL" else ""))
                return {**d, "accion": "mover", "cls": gt_cls, "t_orig": t, "t_new": round(tgt, 3), "motivo": why}
            why = "A y B: no hay ninguna acción en t" + (" (SHOT derivado del gol que duplica el tiro o cabezazo "
                                                          "ya anotado)" if derived else "")
            return {**d, "accion": "quitar", "cls": gt_cls, "t_orig": t, "motivo": why}
        if (A["event_present"] == "sí" == B["event_present"] and A["gt_label_ok"] == "no" == B["gt_label_ok"]
                and oa == ob and oa not in (None, gt_cls)):
            return {**d, "accion": "reetiquetar", "cls": gt_cls, "cls_new": oa, "t_orig": t,
                    "motivo": f"A y B ven {oa}, no {gt_cls}"}
        if A["event_present"] == "sí" == B["event_present"] and A["gt_label_ok"] == "sí" == B["gt_label_ok"]:
            if gt_cls == "GOAL" and fa is not None and fb is not None:
                tgt = t + mean_off + GOAL_BAS
                if abs(tgt - t) > MIN_OFF:
                    return {**d, "accion": "mover", "cls": gt_cls, "t_orig": t, "t_new": round(tgt, 3),
                            "motivo": "cruce de la línea según A y B + 0,7 s (ancla BAS)"}
                return {**d, "accion": "correcto", "motivo": f"gol a {tgt - t:+.2f} s del ancla BAS (cruce + 0,7 s)"}
            if same_shift(fa, fb):
                return {**d, "accion": "mover", "cls": gt_cls, "t_orig": t, "t_new": round(t + mean_off, 3),
                        "motivo": f"A y B: etiqueta correcta con el ancla a {mean_off:+.2f} s"}
            if max((abs(f) for f in offs), default=0.0) > TOL:
                return dud("ancla discutida")
            return {**d, "accion": "correcto", "motivo": "A y B: etiqueta e instante correctos (fallo del modelo)"}
        return dud("desacuerdo sobre la etiqueta")
    # sin_anotar
    if A["missing_in_gt"] == "sí" == B["missing_in_gt"]:
        if oa == ob and oa is not None:
            return {**d, "accion": "añadir", "cls": oa, "t_new": round(t + mean_off, 3),
                    "motivo": f"A y B: falta un {LABEL[oa]} en {mean_off:+.2f} s"}
        return dud(f"clase {LABEL.get(oa, oa)} / {LABEL.get(ob, ob)}" if {oa, ob} <= {"PASS", "HIGH PASS"} and oa != ob
                   else "desacuerdo de clase")
    if A["missing_in_gt"] == "no" == B["missing_in_gt"]:
        return {**d, "accion": "nada", "motivo": "A y B: no falta nada (los modelos se equivocan)"}
    return dud("¿falta o no?")


# ----------------------------------------------------------------------------- verdad limpia
def build_clean(match_name: str, verdicts: list[dict]) -> dict:
    video, gt_path, span, fps = AMATEUR[match_name]
    src = ROOT / gt_path
    parsed, _ = read_annotation_csv(src)
    with open(src, newline="", encoding="utf-8-sig") as f:
        raw = list(csv.reader(f))
    rows = []  # [t, celdas, línea, clase]
    for r in parsed:
        cells = (raw[r["line"] - 1] + ["", "", "", ""])[:4]
        rows.append({"t": r["t_s"], "cells": cells, "cls": csv_label_class(r["ball_action_label"], r["event_label"]),
                     "line": r["line"], "estado": ""})
    decs = [decide(x) for x in verdicts]
    cambios, dudosos, derivados_t = [], [], []

    def find(cls: str, t: float) -> dict:
        cand = [r for r in rows if r["cls"] == cls and abs(r["t"] - t) <= TIME_TOL and r["estado"] != "quitada"]
        if len(cand) != 1:
            raise SystemExit(f"{match_name}: no encuentro una única fila {cls} en {t:.2f} s ({len(cand)})")
        return cand[0]

    def apunta(acc, cls, t0, t1, cls1, motivo, cid, sheet, A="", B=""):
        cambios.append({"partido": match_name, "id": cid, "accion": acc, "clase": cls, "clase_nueva": cls1 or "",
                        "t_orig": "" if t0 is None else f"{t0:.2f}", "mm:ss_orig": "" if t0 is None else mmss(t0),
                        "t_nuevo": "" if t1 is None else f"{t1:.2f}", "mm:ss_nuevo": "" if t1 is None else mmss(t1),
                        "motivo": motivo, "revisor_A": A, "revisor_B": B, "hoja": sheet})

    goal_moves = {}
    for d in decs:
        acc = d["accion"]
        if acc == "dudoso":
            dudosos.append(d)
        elif acc in ("mover", "mover_vecino"):
            r = find(d["cls"], d["t_orig"])
            r["t"], r["cells"][0], r["estado"] = d["t_new"], mmss(d["t_new"]), "movida"
            if d["cls"] == "GOAL":
                goal_moves[round(d["t_orig"], 2)] = d["t_new"]
            apunta("mover", d["cls"], d["t_orig"], d["t_new"], None, d["motivo"], d["id"], d["sheet"], d["A"], d["B"])
        elif acc == "reetiquetar":
            r = find(d["cls"], d["t_orig"])
            r["cls"], r["cells"][1], r["estado"] = d["cls_new"], LABEL[d["cls_new"]], "reetiquetada"
            apunta("reetiquetar", d["cls"], d["t_orig"], d["t_orig"], d["cls_new"], d["motivo"], d["id"], d["sheet"], d["A"], d["B"])
        elif acc == "quitar":
            if d["derived"]:
                derivados_t.append(round(d["t_orig"], 2))  # no tiene fila: lo crea load_gt a partir del gol
            else:
                find(d["cls"], d["t_orig"])["estado"] = "quitada"
            apunta("quitar", d["cls"] + (" (derivado del gol)" if d["derived"] else ""), d["t_orig"], None, None,
                   d["motivo"], d["id"], d["sheet"], d["A"], d["B"])
        elif acc == "añadir":
            rows.append({"t": d["t_new"], "cells": [mmss(d["t_new"]), LABEL[d["cls"]], "", ""], "cls": d["cls"],
                         "line": None, "estado": "añadida"})
            apunta("añadir", d["cls"], None, d["t_new"], None, d["motivo"], d["id"], d["sheet"], d["A"], d["B"])
    sheets = {x["id"]: x["sheet"] for x in verdicts}
    for m, cid, acc, cls, t0, t1, why in EXTRA:
        if m != match_name:
            continue
        if acc == "mover":
            r = find(cls, t0)
            r["t"], r["cells"][0], r["estado"] = t1, mmss(t1), "movida"
        else:
            rows.append({"t": t1, "cells": [mmss(t1), LABEL[cls], "", ""], "cls": cls, "line": None, "estado": "añadida"})
        apunta(acc, cls, t0, t1, None, why + " (fuera del instante del candidato)", cid, sheets.get(cid, ""))
    # SHOT derivados quitados: el gol se movió (o no) -> tiempo del gol en la verdad limpia
    derivados_t = [goal_moves.get(t, t) for t in derivados_t]
    out = OUT / match_name
    keep = sorted((r for r in rows if r["estado"] != "quitada"), key=lambda r: r["t"])
    with open(out / "verdad_limpia.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["tiempo", "etiqueta", "dorsal", "equipo"])
        for r in keep:
            w.writerow(r["cells"])
    cambios.sort(key=lambda c: float(c["t_orig"] or c["t_nuevo"]))
    with open(out / "cambios.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cambios[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(cambios)
    dudosos.sort(key=lambda d: d["t"])
    with open(out / "dudosos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "t_s", "mm:ss", "tipo", "clase_verdad", "ventana_ignorada_s", "revisor_A", "revisor_B", "motivo", "hoja"])
        for d in dudosos:
            w.writerow([d["id"], f"{d['t']:.2f}", mmss(d["t"]), d["tipo"], d["gt_cls"] if d["kind"] != "sin_anotar" else "—",
                        f"{d['ventana'][0]:.2f}-{d['ventana'][1]:.2f}", d["A"], d["B"], d.get("motivo", ""), d["sheet"]])
    (out / "limpieza.json").write_text(json.dumps({"derivados_quitados_t": derivados_t,
                                                   "ventanas_dudosos": [d["ventana"] for d in dudosos]}, indent=1))
    log.info("%s: %d cambios, %d dudosos -> %s", match_name, len(cambios), len(dudosos), out / "verdad_limpia.csv")
    return {"decisiones": decs, "cambios": cambios, "dudosos": dudosos, "derivados_t": derivados_t}


def load_limpia(match_name: str, derivados_t: list[float]) -> tuple[list[Game], list[str]]:
    """Como radiografia.load_dataset, pero con verdad_limpia.csv y sin los SHOT derivados que A y B quitaron."""
    video, _, span, fps = AMATEUR[match_name]
    rows, span = load_gt(OUT / match_name / "verdad_limpia.csv", span)
    rows = [r for r in rows if not (r["cls"] == "SHOT" and r["raw"].endswith("(gol)")
                                    and any(abs(r["t"] - t) < TIME_TOL for t in derivados_t))]
    g = Game(match_name, (ROOT / video).with_suffix(""), [(r["t"], r["cls"]) for r in rows if r["cls"] in BAS], span, fps)
    return [g], [c for c in BAS if c in g.gt]


# ----------------------------------------------------------------------------- extrapolación
def extrapolate(match_name: str, decs: list[dict]) -> dict:
    """Por estrato de sin_anotar (clase propuesta): faltan (añadir), mal anclada (mover), nada, dudoso -> × N."""
    cands = list(csv.DictReader(open(OUT / match_name / "candidatos.csv", encoding="utf-8")))
    N = Counter(c["clase_propuesta"] for c in cands if c["tipo"] == "sin_anotar")
    prop = {c["id"]: c["clase_propuesta"] for c in cands}
    res = {}
    for s, n_tot in N.items():
        ds = [d for d in decs if d["kind"] == "sin_anotar" and prop.get(d["id"]) == s]
        n = len(ds)
        k = Counter("añadir" if d["accion"] == "añadir" else "mover" if d["accion"] == "mover_vecino" else d["accion"] for d in ds)
        k_same = sum(d["accion"] == "añadir" and d["cls"] == s for d in ds)
        p, lo, hi = wilson(k["añadir"], n)
        pm, lom, him = wilson(k["mover"], n)
        ps, los, his = wilson(k_same, n)
        res[s] = {"N": n_tot, "n": n, "faltan": k["añadir"], "faltan_misma_clase": k_same, "mal_anclada": k["mover"],
                  "nada": k["nada"], "dudoso": k["dudoso"], "p_faltan": [p, lo, hi], "est_faltan": [p * n_tot, lo * n_tot, hi * n_tot],
                  "p_misma_clase": [ps, los, his], "est_misma_clase": [ps * n_tot, los * n_tot, his * n_tot],
                  "p_mal_anclada": [pm, lom, him], "est_mal_anclada": [pm * n_tot, lom * n_tot, him * n_tot],
                  "clases_añadidas": dict(Counter(d["cls"] for d in ds if d["accion"] == "añadir"))}
    return res


def huecos(match_name: str, decs: list[dict], min_gap: float = 10.0) -> dict:
    """Tramos de ≥ 10 s sin ninguna anotación (paradas o juego sin anotar) y qué hay en ellos según la muestra."""
    _, gt_path, span, _ = AMATEUR[match_name]
    rows, span = load_gt(ROOT / gt_path, span)
    ts = sorted({r["t"] for r in rows} | {float(span[0]), float(span[1])})
    gaps = [(a, b) for a, b in zip(ts, ts[1:]) if b - a >= min_gap]
    cands = [c for c in csv.DictReader(open(OUT / match_name / "candidatos.csv", encoding="utf-8")) if c["tipo"] == "sin_anotar"]
    en = lambda t: any(a < t < b for a, b in gaps)
    sa = [d for d in decs if d["kind"] == "sin_anotar"]
    n_in = sum(en(float(c["t_s"])) for c in cands)
    con_grupos = [(a, b, sum(a < float(c["t_s"]) < b for c in cands)) for a, b in gaps]
    return {"min_gap_s": min_gap, "n_huecos": len(gaps), "segundos": round(sum(b - a for a, b in gaps), 1),
            "fraccion_del_tramo": round(sum(b - a for a, b in gaps) / (span[1] - span[0]), 3),
            "grupos_sin_anotar": len(cands), "grupos_en_huecos": n_in,
            "muestra_en_huecos": dict(Counter(d["accion"] for d in sa if en(d["t"]))),
            "muestra_fuera": dict(Counter(d["accion"] for d in sa if not en(d["t"]))),
            "huecos_con_3+_grupos": [(round(a, 2), round(b, 2), mmss(a), mmss(b), n) for a, b, n in con_grupos if n >= 3]}


# ----------------------------------------------------------------------------- evaluación
def inside(t: float, wins) -> bool:
    return any(lo <= t <= hi for lo, hi in wins)


def fold_cross(p: Pred, span) -> dict:
    """Picos con HIGH PASS := max(HIGH PASS, CROSS) y CROSS := 0 (el usuario anota los centros como «high pass»)."""
    if "CROSS" not in p.classes or "HIGH PASS" not in p.classes:
        return p.peaks
    probs = p.probs.copy()
    i, j = p.classes.index("HIGH PASS"), p.classes.index("CROSS")
    probs[:, i] = np.maximum(probs[:, i], probs[:, j])
    probs[:, j] = 0
    return peaks(probs, p.classes, p.stride, p.fps, span)


def evaluate(g: Game, pk_all: dict, vocab_m: list[str], common: list[str], no_fp, wins, thr_fijo: float | None = None,
             wins_fp=()) -> dict:
    """wins: ventanas en las que no cuentan ni la verdad ni los picos (dudosos). wins_fp: ventanas en las que un pico sin
    pareja no cuenta como sobrante; la verdad de dentro sí cuenta (variantes neutras: ventanas de las añadidas)."""
    cache = {}
    for c in vocab_m:
        gt = g.gt.get(c, np.zeros(0))
        cache[c] = (gt, [inside(t, wins) for t in gt], pk_all.get(c, []))

    def counts(thr: float) -> dict:
        out = {}
        for c in vocab_m:
            gt, ig, allp = cache[c]
            pk = [x for x in allp if x[1] >= thr]
            gm, pm = match(gt, pk)
            tp = sum(1 for j in range(len(gt)) if not ig[j] and gm[j] >= 0)
            fn = sum(1 for j in range(len(gt)) if not ig[j] and gm[j] < 0)
            fp = 0 if c in no_fp else sum(1 for i, (t, _) in enumerate(pk)
                                          if pm[i] < 0 and not inside(t, wins) and not inside(t, wins_fp))
            out[c] = (tp, fp, fn)
        return out

    def micro(cnt):
        tp, fp, fn = (sum(cnt[c][i] for c in common) for i in range(3))
        return (tp, fp, fn), prf(tp, fp, fn)

    thr = thr_fijo if thr_fijo is not None else float(max(GRID, key=lambda th: micro(counts(th))[1][2]))  # desempate de best_thr
    cnt = counts(thr)
    (tp, fp, fn), (p, r, f) = micro(cnt)
    per = {c: dict(zip(("tp", "fp", "fn", "p", "r", "f1"), (*cnt[c], *prf(*cnt[c])))) for c in vocab_m}
    fp_t = {}
    for c in vocab_m:  # sobrantes al umbral elegido (para estimar cuántos son eventos sin anotar)
        gt, _, allp = cache[c]
        pk = [x for x in allp if x[1] >= thr]
        _, pm = match(gt, pk)
        fp_t[c] = [round(t, 2) for i, (t, _) in enumerate(pk) if pm[i] < 0 and not inside(t, wins) and not inside(t, wins_fp)]
    return {"thr": thr, "micro": {"tp": tp, "fp": fp, "fn": fn, "p": p, "r": r, "f1": f}, "per_class": per, "fp_t": fp_t,
            "gt": {c: int(sum(1 for x in cache[c][1] if not x)) for c in vocab_m},
            "ignorados": {c: int(sum(cache[c][1])) for c in vocab_m}}


def sin_añadidas(g: Game, clean: dict) -> tuple[Game, list[tuple[float, float]]]:
    """Variantes neutras: la verdad limpia sin las acciones añadidas y una ventana de ±TOL alrededor de cada una (los
    picos sin pareja de dentro no cuentan como sobrantes)."""
    add = [(c["clase"], float(c["t_nuevo"])) for c in clean["cambios"] if c["accion"] == "añadir"]
    gt = {c: v.copy() for c, v in g.gt.items()}
    for c, t in add:
        if c not in gt:
            continue
        k = np.where(np.abs(gt[c] - t) <= TIME_TOL)[0]
        if len(k) != 1:
            raise SystemExit(f"{g.name}: no encuentro una única fila añadida {c} en {t:.2f} s ({len(k)})")
        gt[c] = np.delete(gt[c], k[0])
    gn = Game(g.name, g.stem, [(t, c) for c, v in gt.items() for t in v], g.span, g.fps)
    return gn, [(t - TOL, t + TOL) for _, t in add]


def run_eval(match_name: str, clean: dict, models: list[str]) -> dict:
    games_o, vocab_o, _ = load_dataset(match_name)
    games_c, vocab_c = load_limpia(match_name, clean["derivados_t"])
    wins = [d["ventana"] for d in clean["dudosos"]]
    g_n, wins_add = sin_añadidas(games_c[0], clean)
    res = {"gt": {"orig": {c: len(games_o[0].gt.get(c, [])) for c in vocab_o},
                  "limpia": {c: len(games_c[0].gt.get(c, [])) for c in vocab_c}}, "protocolos": {}}
    preds = {}
    for m in models:
        p = Pred(games_c[0], m, False)  # mismo vídeo, tramo y fps en las dos verdades
        if not p.ok:
            log.warning("%s: sin caché de %s", match_name, m)
            continue
        preds[m] = (p, fold_cross(p, games_c[0].span))
    for key, (desc, gtk, no_fp, ign, cross, neutra) in PROTOCOLOS.items():
        g, vocab = (games_o[0], vocab_o) if gtk == "orig" else (g_n if neutra else games_c[0], vocab_c)
        wfp = wins_add if neutra else []
        res["protocolos"][key] = {"descripcion": desc, "modelos": {}, "umbral_de_i": {}}
        for m, (p, pk_cross) in preds.items():
            vocab_m = [c for c in vocab if c in p.classes]
            common = [c for c in vocab_m if c not in EXCLUDED]
            args = (g, pk_cross if cross else p.peaks, vocab_m, common, no_fp, wins if ign else [])
            res["protocolos"][key]["modelos"][m] = evaluate(*args, wins_fp=wfp)
            # mismo umbral que en (i): separa el efecto de la verdad del cambio de punto de trabajo
            res["protocolos"][key]["umbral_de_i"][m] = evaluate(*args, thr_fijo=res["protocolos"]["i"]["modelos"][m]["thr"],
                                                                wins_fp=wfp)
        log.info("%s · (%s) %s: %s", match_name, key, desc, " · ".join(
            f"{short(m)} {r['micro']['f1']:.3f}@{r['thr']:.2f}" for m, r in res["protocolos"][key]["modelos"].items()))
    return res


def precision_corregida(match_name: str, ev: dict, extrap: dict, sampled: set[str], prot: str = "ii") -> dict:
    """Sesgo que queda en la verdad limpia: sobrantes de cada modelo que caen (±0,5 s) en un grupo sin anotar de su
    misma clase que NO se revisó; cada uno vale p = fracción de ese estrato que resultó ser un evento de esa clase."""
    cands = [c for c in csv.DictReader(open(OUT / match_name / "candidatos.csv", encoding="utf-8"))
             if c["tipo"] == "sin_anotar" and c["id"] not in sampled]
    out = {}
    for m, r in ev["protocolos"][prot]["modelos"].items():
        out[m] = {}
        for c in ("PASS", "DRIVE", "HEADER", "HIGH PASS"):
            if c not in r["per_class"] or c not in extrap:
                continue
            p_c = extrap[c]["p_misma_clase"][0]
            groups = [float(g["t_s"]) for g in cands if g["clase_propuesta"] == c]
            used, hits = set(), 0
            for t in r["fp_t"][c]:
                j = next((k for k, tg in enumerate(groups) if k not in used and abs(tg - t) <= TOL), None)
                if j is not None:
                    used.add(j)
                    hits += 1
            pc = r["per_class"][c]
            extra = hits * p_c
            out[m][c] = {"tp": pc["tp"], "fp": pc["fp"], "fp_en_grupos_sin_revisar": hits, "p_estrato": p_c,
                         "reales_esperados": extra, "p": pc["p"],
                         "p_corregida": (pc["tp"] + extra) / max(pc["tp"] + pc["fp"], 1)}
    return out


# ----------------------------------------------------------------------------- tablas
def dec2(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def tables(per_match: dict, models: list[str]) -> str:
    L = ["# Auditoría de las verdades amateur, fase 3: tablas", "",
         "Generado por `scripts/benchmark/auditoria_gt_limpia.py`. Protocolo de radiografia: picos ≥ 0,01, NMS suave, "
         "1 a 1 a ±0,5 s, umbral global óptimo del partido (F1 micro sin FREE KICK ni GOAL).", ""]
    for mname, pm in per_match.items():
        L += [f"## {mname}", ""]
        acc = Counter((c["accion"], c["clase"]) for c in pm["clean"]["cambios"])
        L += ["### Cambios aplicados", "", "| Acción | Clase | N |", "|---|---|---|"]
        L += [f"| {a} | {c} | {n} |" for (a, c), n in sorted(acc.items())]
        L += ["", f"Dudosos (no se tocan; ventana ignorada en iv, v y v_n): {len(pm['clean']['dudosos'])}", ""]
        # muestra sin_puntuar por clase
        sp = defaultdict(Counter)
        for d in pm["clean"]["decisiones"]:
            if d["kind"] != "sin_anotar":
                sp[d["gt_cls"] + (" (derivado)" if d["derived"] else "")][d["accion"]] += 1
        L += ["### Eventos anotados que ningún modelo puntúa (muestra revisada)", "",
              "| Clase | Revisados | Correctos (fallo del modelo) | Quitar | Mover | Reetiquetar | Dudosos |", "|---|---|---|---|---|---|---|"]
        for c, k in sorted(sp.items()):
            L.append(f"| {c} | {sum(k.values())} | {k['correcto']} | {k['quitar']} | {k['mover']} | {k['reetiquetar']} | {k['dudoso']} |")
        L += ["", "### Grupos de ≥ 3 modelos sin nada anotado (muestra aleatoria por estrato) y extrapolación", "",
              "| Clase propuesta | Grupos | Revisados | Faltan | Mal anclada | Nada | Dudoso | Faltan estimados (IC 95 %) |",
              "|---|---|---|---|---|---|---|---|"]
        tot = np.zeros(3)
        for s, e in sorted(pm["extrap"].items(), key=lambda kv: -kv[1]["N"]):
            tot += np.array(e["est_faltan"])
            L.append(f"| {s} | {e['N']} | {e['n']} | {e['faltan']} | {e['mal_anclada']} | {e['nada']} | {e['dudoso']} | "
                     f"{dec2(e['est_faltan'][0], 0)} ({dec2(e['est_faltan'][1], 0)}-{dec2(e['est_faltan'][2], 0)}) |")
        L += [f"| total | | | | | | | {dec2(tot[0], 0)} ({dec2(tot[1], 0)}-{dec2(tot[2], 0)}) |", ""]
        ev = pm["eval"]
        L += ["### F1 micro (umbral)", "", "| Modelo | " + " | ".join(f"({k}) {v[0]}" for k, v in PROTOCOLOS.items()) + " |",
              "|---|" + "---|" * len(PROTOCOLOS)]
        for m in models:
            if m not in ev["protocolos"]["i"]["modelos"]:
                continue
            cells = []
            for k in PROTOCOLOS:
                r = ev["protocolos"][k]["modelos"][m]
                cells.append(f"{dec2(r['micro']['f1'], 3)} ({dec2(r['thr'])})")
            L.append(f"| {short(m)} | " + " | ".join(cells) + " |")
        L += ["", "### F1 micro al umbral de (i) (solo cambia la verdad o el protocolo)", "",
              "| Modelo | " + " | ".join(f"({k})" for k in PROTOCOLOS) + " |", "|---|" + "---|" * len(PROTOCOLOS)]
        for m in models:
            if m not in ev["protocolos"]["i"]["modelos"]:
                continue
            L.append(f"| {short(m)} | " + " | ".join(dec2(ev["protocolos"][k]["umbral_de_i"][m]["micro"]["f1"], 3)
                                                     for k in PROTOCOLOS) + " |")
        L += ["", "### Precisión en (ii) y estimada si se anotaran los grupos sin anotar que no se revisaron", "",
              "| Modelo | " + " | ".join(f"{c}: P → P corregida (sobrantes en grupos sin revisar)" for c in ("PASS", "DRIVE", "HEADER", "HIGH PASS")) + " |",
              "|---|---|---|---|---|"]
        for m, pc in pm["pcorr"].items():
            L.append(f"| {short(m)} | " + " | ".join(
                "—" if c not in pc else f"{dec2(pc[c]['p'])} → {dec2(pc[c]['p_corregida'])} ({pc[c]['fp_en_grupos_sin_revisar']})"
                for c in ("PASS", "DRIVE", "HEADER", "HIGH PASS")) + " |")
        h = pm["huecos"]
        L += ["", f"Tramos de ≥ {dec2(h['min_gap_s'], 0)} s sin ninguna anotación: {h['n_huecos']} ({dec2(h['segundos'], 0)} s, "
              f"{dec2(100 * h['fraccion_del_tramo'], 0)} % del tramo); contienen {h['grupos_en_huecos']} de los "
              f"{h['grupos_sin_anotar']} grupos sin anotar. Muestra dentro: {h['muestra_en_huecos']}; fuera: {h['muestra_fuera']}.", ""]
        for c in ("SHOT", "PASS", "HIGH PASS", "DRIVE", "HEADER", "THROW IN"):
            L += [f"### {c}: P / R / F1 (tp-fp-fn)", "", "| Modelo | " + " | ".join(f"({k})" for k in PROTOCOLOS) + " |",
                  "|---|" + "---|" * len(PROTOCOLOS)]
            for m in models:
                if m not in ev["protocolos"]["i"]["modelos"]:
                    continue
                cells = []
                for k in PROTOCOLOS:
                    r = ev["protocolos"][k]["modelos"][m]["per_class"].get(c)
                    cells.append("—" if r is None else f"{dec2(r['p'])} / {dec2(r['r'])} / {dec2(r['f1'])} ({r['tp']}-{r['fp']}-{r['fn']})")
                L.append(f"| {short(m)} | " + " | ".join(cells) + " |")
            L.append("")
        L += ["### Verdad por clase", "", "| Clase | Original | Limpia | Ignorados en (iv) |", "|---|---|---|---|"]
        ign = ev["protocolos"]["iv"]["modelos"][next(iter(ev["protocolos"]["iv"]["modelos"]))]["ignorados"]
        for c in ev["gt"]["limpia"]:
            L.append(f"| {c} | {ev['gt']['orig'].get(c, 0)} | {ev['gt']['limpia'][c]} | {ign.get(c, '—')} |")
        L.append("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matches", nargs="+", default=["vandalia", "la_roca"])
    ap.add_argument("--models", nargs="+", default=MODELS)
    a = ap.parse_args()
    verdicts = json.loads((OUT / "veredictos.json").read_text())
    per_match, metrics = {}, {}
    for m in a.matches:
        clean = build_clean(m, [x for x in verdicts if x["match"] == m])
        extrap = extrapolate(m, clean["decisiones"])
        ev = run_eval(m, clean, a.models)
        hu = huecos(m, clean["decisiones"])
        pcorr = precision_corregida(m, ev, extrap, {x["id"] for x in verdicts if x["match"] == m})
        per_match[m] = {"clean": clean, "extrap": extrap, "eval": ev, "huecos": hu, "pcorr": pcorr}
        metrics[m] = {"extrapolacion": extrap, "evaluacion": ev, "huecos": hu, "precision_corregida_ii": pcorr,
                      "derivados_quitados_t": clean["derivados_t"],
                      "cambios": Counter(f"{c['accion']} {c['clase']}" for c in clean["cambios"]),
                      "dudosos": [{"id": d["id"], "t": d["t"], "mm:ss": mmss(d["t"]), "tipo": d["tipo"], "ventana": d["ventana"]}
                                  for d in clean["dudosos"]],
                      "decisiones": Counter(d["accion"] for d in clean["decisiones"])}
    (OUT / "metricas_limpias.json").write_text(json.dumps(metrics, indent=1, ensure_ascii=False))
    (OUT / "tablas_fase3.md").write_text(tables(per_match, a.models))
    log.info("-> %s", OUT / "tablas_fase3.md")


if __name__ == "__main__":
    main()
