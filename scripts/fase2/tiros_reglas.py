"""Capa de reglas «reinterpretación de la última acción»: recuperar tiros en amateur sin GPU y sin reentrenar.

En los dos partidos amateur anotados a ciegas los spotters son ciegos al tiro (SNB_tv3 da SHOT < 0,05 en 9/12 tiros de
Vandalia), pero (1) sí emiten alguna acción (pase, conducción, centro…) en el instante del tiro en la mayoría de casos,
(2) el tracking con posesión detecta la «parada junto a la portería» que sigue a casi todos los tiros
(``scripts/fase2/paradas.py``: 11/12 y 10/11 con la ventana laxa −3…+8 s) y (3) la cercanía del portero al balón en la
imagen separa tiros de otras acciones. La regla junta las tres piezas:

1. Para cada parada candidata (``candidatos.csv`` de paradas.py con puntuación ≥ ``puntuación mínima``) se toman las
   acciones del spotter (picos ≥ umbral de acción, de cualquier clase, tras el NMS suave del evaluador) en
   [t_parada − 8 s, t_parada + 3 s] y se elige la más cercana anterior o igual a la parada (más una tolerancia ``lead``,
   porque la parada se dispara en el primer frame en que la cámara pierde el balón, a veces una décima antes del pico
   de la acción); si no hay ninguna, la más cercana posterior (≤ 3 s).
2. Esa acción se declara TIRO si pasa la puerta del portero: distancia mínima, en [t − 0,5 s, t + ``gate_after``] de la
   acción, entre un portero y el balón (o el poseedor cuando el balón no se detecta) < X de la anchura de la imagen
   (píxeles, sin homografía). En la variante «débil» también se declara si la probabilidad de SHOT del spotter en ±0,5 s
   es ≥ 0,05 aunque no pase la puerta.

Dos versiones de la regla: **estricta** (la del enunciado: lead 0, puerta ±0,5 s, acciones ≥ 0,2) y **ajustada** (lead
0,5 s, acciones ≥ 0,1, misma puerta), nacida del diagnóstico por tiro en Vandalia; la puerta ancha (+1,5 s) se mide en la
ablación y no ayuda. Para cada una, rejilla
completa de variantes: X ∈ {0,15, 0,20, 0,30}; puntuación mínima de la parada ∈ {1, 2}; acciones de cualquier clase o
solo de «golpeo» (PASS, HIGH PASS, CROSS, HEADER, SHOT; fuera DRIVE y THROW IN); con o sin la condición débil de SHOT.
Spotters: SNB_tv3 (fase 1) y SoccerNetBall_challenge2 (producción).

Medidas por partido, spotter, regla y variante: tiros de la verdad recuperados a ±1 s y a ±0,5 s (y a ±1 s con los goles
en −3…+1 s, porque la verdad anota el gol cuando entra el balón, ~2 s después del remate), tiros declarados, aciertos,
falsos, falsos por hora, precisión y F1 (±1 s); de los falsos, la clase de la acción reinterpretada y si la verdad tiene
otro evento a ±1 s o nada. Se compara con la línea base (picos de SHOT del spotter ≥ umbral trasladado), con el oráculo
(mejor umbral de SHOT en el propio partido) y con la unión línea base + regla ajustada; y se hace la ablación de los
ajustes. La variante se elige en el partido de ajuste (Vandalia: mejor F1 a ±1 s; empate → más tiros a ±0,5 s → menos
declarados) y se aplica tal cual al de evaluación (La Roca), como manda el protocolo del proyecto.

Uso (contenedor)::

    python scripts/fase2/tiros_reglas.py                        # los dos partidos, Vandalia como ajuste
    python scripts/fase2/tiros_reglas.py --match la_roca        # un partido (elige la variante en él mismo)
    python scripts/fase2/tiros_reglas.py --name otro --video V.mp4 --possession V.possession.jsonl --gt verdad.csv \
        --paradas candidatos.csv --span A B --fps F

Salida en ``--out``: ``resumen.md``; ``variantes_<partido>.csv`` (todas las reglas, variantes y spotters);
``tiros_<partido>.csv`` (tiros declarados con la variante elegida por spotter y regla: tiempo, acción original, clase,
p_SHOT, distancia al portero, parada, acierto); y ``tracking_<partido>.npz``, caché de la distancia portero–balón por
frame para no releer el JSONL de 500 MB en cada ejecución (se borra para recalcular).
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from scripts.benchmark.eval_gt_prf import ES, GRID, NAMES, load_cache, load_gt, peaks

logger = logging.getLogger("tiros_reglas")

MATCHES = {
    "vandalia": dict(name="Vandalia (ajuste)", video="backend/storage/videos/44ce7cc16ec49134/source.mp4",
                     possession="backend/storage/videos/44ce7cc16ec49134/source.possession.jsonl",
                     gt="backend/storage/outputs/3905c2d4ba0500a8/full/review/ground_truth_00m00-91m23.csv",
                     paradas="output/eventos_amateur/paradas/vandalia/candidatos.csv",
                     span=(2762.0, 5484.0), fps=29.97002997, width=1920),
    "la_roca": dict(name="La Roca (evaluación)", video="backend/storage/videos/95cc859503cca46f/source.mp4",
                    possession="backend/storage/videos/95cc859503cca46f/source.possession.jsonl",
                    gt="backend/storage/outputs/1282a31e4856133b/full/review/ground_truth_00m00-107m26.csv",
                    paradas="output/eventos_amateur/paradas/la_roca/candidatos.csv",
                    span=(194.0, 3193.0), fps=30.0, width=1920),
}
SPOTTERS = {"SNB_tv3": 0.35, "SoccerNetBall_challenge2": 0.30}   # umbral trasladado de SHOT (línea base)
RULES = {"estricta": dict(lead=0.0, gate_after=0.5, action_thr=0.2),
         "ajustada": dict(lead=0.5, gate_after=0.5, action_thr=0.1)}
ABLATION = (("ajustada completa", {}), ("sin tolerancia de la parada (lead 0)", dict(lead=0.0)),
            ("acciones ≥ 0,2", dict(action_thr=0.2)), ("puerta hasta +1,5 s", dict(gate_after=1.5)))
GOLPEO = ("PASS", "HIGH PASS", "CROSS", "HEADER", "SHOT")
X_GRID = (0.15, 0.20, 0.30)
SCORE_MIN = (1, 2)
VARIANTS = list(product(X_GRID, SCORE_MIN, (False, True), (False, True)))   # (X, p≥, golpeo, débil)
BEFORE_S, AFTER_S = 8.0, 3.0      # ventana de acciones alrededor de la parada
HALF_S = 0.5                      # media ventana de p_SHOT y lado «antes» de la puerta
WEAK_SHOT = 0.05
TOL, TOL_FINE = 1.0, 0.5
GOAL_WIN = (-3.0, 1.0)            # un gol de la verdad se da por recuperado con un tiro declarado en t_gol − 3 … t_gol + 1
FRAME_RE = re.compile(r'\{"frame_idx": (\d+)')
LECTURA = [
    "- Regla del enunciado (estricta): 3-4/12 tiros en Vandalia con 18-25 % de precisión. Los fallos son mecánicos, no de "
    "idea: la parada se dispara una décima antes del pico de la acción (en 5309 la regla saltaba al pase previo) y 3/12 "
    "tiros no tienen ninguna acción ≥ 0,2 pero sí una ≥ 0,1 a −0,3 s. Con esos dos ajustes (tolerancia 0,5 s y acciones "
    "≥ 0,1) la regla da 6/12 (SNB_tv3) y 7/12 (producción) a ±1 s, 9/12 y 10/12 contando los goles a −3…+1 s, con 33-42 % "
    "de precisión y 15-16 falsos/h; la línea base da 1/12 y 0/12 y el oráculo 2/12 y 0/12. En Vandalia (ceguera) la regla "
    "es lo único que ve los tiros.",
    "- Ablación: el umbral 0,1 es lo que más pesa (sin él, 3/12 con los dos spotters); la tolerancia de la parada vale +2 con "
    "SNB_tv3 y +1 con producción; la puerta ancha hasta +1,5 s no suma ningún tiro y cuesta 3-7 falsos/h.",
    "- Variante: la puerta más estrecha (X < 0,15) y las paradas con ≥ 2 señales ganan con los dos spotters; la condición "
    "débil de SHOT no aporta en la regla ajustada (en la estricta, +2 tiros con SNB_tv3); «golpeo» solo ayuda a producción "
    "(quita las conducciones del portero). Entre variantes la diferencia es de 1-3 tiros: con 12 tiros es ruido.",
    "- La Roca no transfiere: 3/11 con 13-14 % y 22-24 falsos/h, frente a la línea base 2/11 al 67-100 % y el oráculo 6/11 "
    "al 67-75 % con 2-4 falsos/h: allí el spotter sí ve los tiros (tenues) y la regla es peor que bajar el umbral de SHOT. "
    "La unión línea base + regla da 5/11 al 20-21 % (F1 0,28-0,29 frente a 0,60-0,63 del oráculo). Causas por tiro: la "
    "parada llega 2-7 s después (la cámara no pierde el balón) y la «última acción» es una intermedia (recogida del portero, "
    "pase; 1817), dos tiros sin portero reconocido junto al balón (1560, 2433), uno sin parada (2092), uno sin acción del "
    "spotter (1316) y uno con la parada 2 s antes del tiro anotado (1767).",
    "- Falsos: pases y pases altos cerca del portero (saques de puerta, despejes recogidos, pases atrás) y «Fuera» con "
    "SNB_tv3; en la mitad la verdad no tiene nada a ±1 s (acción espuria del spotter o portero moviéndose sin balón) y en "
    "el resto es un pase alto o cabezazo real reinterpretado. Más del 80 % de las paradas no vienen de un tiro (paradas.py: "
    "4/58 y 7/108), así que el techo de precisión lo pone la parada, no la puerta del portero.",
    "- Conclusión: la capa de reglas vale como red de seguridad cuando el spotter es ciego (Vandalia): multiplica por 6-7 el "
    "recall con un falso cada 4 min, revisable con miniaturas; donde el spotter ve los tiros (La Roca) empeora y añade 20+ "
    "falsos/h. No se puede activar a ciegas por partido: hace falta una señal de ceguera (p. ej. picos de SHOT ≥ 0,2 por "
    "hora frente a los esperados) o, mejor, pasar parada, distancia al portero y p_SHOT como características al decisor de "
    "la fase 2 en lugar de una regla dura.",
    "- Salvedades: 12 y 11 tiros (uno mueve 8-9 puntos); 2 de los 12 de Vandalia y 1 de los 11 de La Roca son entradas de "
    "gol anotadas ~2 s después de un tiro ya anotado, así que el techo a ±1 s de un detector del remate es 10/12 y 10/11; "
    "sin verdad de «fuera» ni «saque de puerta» la parada en sí no se puede medir; los parámetros de paradas.py y los dos "
    "ajustes de la regla se han fijado mirando estos mismos partidos (Vandalia manda, pero las paradas también se afinaron "
    "con La Roca); distancia en píxeles sin homografía; rol «portero» ruidoso en La Roca.",
]


# ----------------------------------------------------------------------------- tracking
def gate_distances(path: Path, span: tuple[float, float], fps: float, width: int, margin_s: float = 12.0) -> dict:
    """Por frame del tramo (con margen), distancia mínima portero–referencia sobre la anchura; la referencia es el
    centro del balón o, si no se detecta, la posición del poseedor. nan si falta el portero o la referencia."""
    lo, hi = max(0, int((span[0] - margin_s) * fps)), int((span[1] + margin_s) * fps)
    d = np.full(hi - lo + 1, np.nan, np.float32)
    with open(path) as fh:
        for line in fh:
            m = FRAME_RE.match(line)
            if not m:
                continue
            f = int(m.group(1))
            if f < lo:
                continue
            if f > hi:
                break
            rec = json.loads(line)
            b, pid = rec.get("ball"), rec.get("possessor_tracker_id")
            ref, poss, gks = (b["center_xy"] if b else None), None, []
            for t in rec.get("tracks", []):
                if t.get("role") == "goalkeeper":
                    gks.append(t["anchor_xy"])
                if pid is not None and t["tracker_id"] == pid:
                    poss = t["anchor_xy"]
            ref = ref or poss
            if ref and gks:
                d[f - lo] = min(math.hypot(ref[0] - g[0], ref[1] - g[1]) for g in gks) / width
    return dict(lo=lo, d=d, fps=fps)


def load_tracking(m: dict, cache: Path) -> dict:
    if cache.exists():
        z = np.load(cache)
        return dict(lo=int(z["lo"]), d=z["d"], fps=float(z["fps"]))
    logger.info("leyendo %s", m["possession"])
    tr = gate_distances(Path(m["possession"]), m["span"], m["fps"], m["width"])
    np.savez(cache, lo=tr["lo"], d=tr["d"], fps=tr["fps"])
    return tr


def gate_distance(tr: dict, t: float, before: float, after: float) -> float:
    """Mínimo de la distancia portero–referencia en [t − before, t + after] (inf si no está definida en ningún frame)."""
    f0 = int(round(t * tr["fps"])) - tr["lo"]
    a, b = max(0, f0 - int(round(before * tr["fps"]))), max(0, f0 + int(round(after * tr["fps"])) + 1)
    w = tr["d"][a:b]
    return float(np.nanmin(w)) if len(w) and np.isfinite(w).any() else math.inf


# ----------------------------------------------------------------------------- spotter
def window_max(c, t: float, half_s: float) -> np.ndarray:
    r = t * c.fps / c.stride
    lo = max(0, int(np.floor(r - half_s * c.fps / c.stride)))
    hi = min(len(c.probs), int(np.ceil(r + half_s * c.fps / c.stride)) + 1)
    return c.probs[lo:hi].max(0)


def actions_from(pk: dict[str, list], c, thr: float, tr: dict, gate_after: float) -> list[dict]:
    """Acciones = picos ≥ thr de cualquier clase, con p_SHOT en ±0,5 s y distancia al portero de la puerta."""
    acts = [dict(t=t, cls=k, score=s) for k, lst in pk.items() for t, s in lst if s >= thr]
    ishot = c.classes.index("SHOT")
    for a in acts:
        a["p_shot"] = float(window_max(c, a["t"], HALF_S)[ishot])
        a["d"] = gate_distance(tr, a["t"], HALF_S, gate_after)
    acts.sort(key=lambda a: a["t"])
    return acts


# ----------------------------------------------------------------------------- regla
def apply_rule(cands: list[dict], acts: list[dict], x: float, score_min: int, golpeo: bool, weak: bool,
               lead: float) -> list[dict]:
    """Tiros declarados (una entrada por acción, aunque la elijan varias paradas)."""
    pool = [a for a in acts if not golpeo or a["cls"] in GOLPEO]
    ts = np.array([a["t"] for a in pool])
    out: dict[int, dict] = {}
    for c in cands:
        if c["score"] < score_min or not len(ts):
            continue
        tc = c["t"]
        idx = np.flatnonzero((ts >= tc - BEFORE_S) & (ts <= tc + lead))
        if len(idx):
            i = int(idx[-1])
        else:
            idx = np.flatnonzero((ts > tc + lead) & (ts <= tc + AFTER_S))
            if not len(idx):
                continue
            i = int(idx[0])
        a = pool[i]
        gate, weak_ok = a["d"] < x, weak and a["p_shot"] >= WEAK_SHOT
        if (gate or weak_ok) and i not in out:
            out[i] = dict(a, parada=tc, parada_score=c["score"], via="puerta" if gate else "p_SHOT")
    return [out[i] for i in sorted(out)]


# ----------------------------------------------------------------------------- medidas
def hit_goal_aware(ts: np.ndarray, s: dict) -> bool:
    """¿Algún tiro declarado recupera el tiro de la verdad s? Goles: ventana −3…+1 s; resto: ±TOL."""
    if not len(ts):
        return False
    lo, hi = (GOAL_WIN if "(gol)" in s["raw"] else (-TOL, TOL))
    return bool(((ts - s["t"] >= lo) & (ts - s["t"] <= hi)).any())


def measure(decl: list[dict], shot_rows: list[dict], others: list[dict], hours: float) -> dict:
    shots = np.array([s["t"] for s in shot_rows])
    ts = np.array([d["t"] for d in decl])
    rec = {tol: int(sum(len(ts) and np.abs(ts - s).min() <= tol for s in shots)) for tol in (TOL, TOL_FINE)}
    r1g = sum(hit_goal_aware(ts, s) for s in shot_rows)
    for d in decl:
        d["acierto"] = bool(len(shots) and np.abs(shots - d["t"]).min() <= TOL)
        near = [o for o in others if abs(o["t"] - d["t"]) <= TOL]
        d["verdad_cercana"] = ES.get(min(near, key=lambda o: abs(o["t"] - d["t"]))["cls"], "?") if near else "nada"
    false = [d for d in decl if not d["acierto"]]
    n, h = len(decl), len(decl) - len(false)
    p = h / n if n else 0.0
    r = rec[TOL] / len(shots) if len(shots) else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return dict(n=n, hits=h, false=len(false), fph=len(false) / hours, p=p, r1=rec[TOL], r05=rec[TOL_FINE], r1g=r1g,
                f1=f1, false_cls=Counter(ES.get(d["cls"], d["cls"]) for d in false),
                false_gt=Counter(d["verdad_cercana"] for d in false))


def baseline(shot_peaks: list[tuple[float, float]], thr: float) -> list[dict]:
    return [dict(t=t, cls="SHOT", score=s, p_shot=s, d=math.nan, parada=math.nan, parada_score="", via="SHOT")
            for t, s in shot_peaks if s >= thr]


def union(base: list[dict], rule: list[dict]) -> list[dict]:
    bt = np.array([b["t"] for b in base])
    extra = [dict(r) for r in rule if not (len(bt) and np.abs(bt - r["t"]).min() <= TOL)]
    return sorted([dict(b) for b in base] + extra, key=lambda d: d["t"])


def variant_key(v: tuple) -> str:
    x, smin, golpeo, weak = v
    return f"X<{x:.2f}, p≥{smin}, {'golpeo' if golpeo else 'cualquier'}, {'+débil' if weak else 'sin débil'}"


def rank_key(r: dict) -> tuple:
    return (round(r["f1"], 4), r["r05"], -r["n"])


# ----------------------------------------------------------------------------- partido
def analyse(key: str, m: dict, spotters: dict[str, float], out: Path) -> dict:
    rows, span = load_gt(Path(m["gt"]), m["span"])
    shot_rows = [r for r in rows if r["cls"] == "SHOT"]
    others = [r for r in rows if r["cls"] != "SHOT"]
    hours = (span[1] - span[0]) / 3600
    tr = load_tracking(m, out / f"tracking_{key}.npz")
    with open(m["paradas"]) as fh:
        cands = [dict(t=float(r["tiempo_s"]), score=int(r["puntuación"])) for r in csv.DictReader(fh)]
    res = dict(key=key, name=m["name"], hours=hours, n_shots=len(shot_rows), n_cands=len(cands), span=span,
               shot_rows=shot_rows, others=others, cands=cands, spotters={})
    for sp, thr in spotters.items():
        path = Path(m["video"]).with_name(f"source.tdeed.{sp}.npz")
        if not path.exists():
            logger.warning("%s: falta %s", key, path)
            continue
        c = load_cache(path, fps_override=m["fps"])
        pk = peaks(c.probs, c.classes, c.stride, c.fps, span)
        shot_pk = pk.get("SHOT", [])
        r = dict(cache=c, pk=pk, tr=tr, rules={}, base_thr=thr, base_decl=baseline(shot_pk, thr))
        r["base"] = measure(r["base_decl"], shot_rows, others, hours)
        r["oracle_thr"], r["oracle"] = max(((t, measure(baseline(shot_pk, t), shot_rows, others, hours)) for t in GRID),
                                           key=lambda it: rank_key(it[1]))
        for rule, cfg in RULES.items():
            acts = actions_from(pk, c, cfg["action_thr"], tr, cfg["gate_after"])
            variants = {}
            for v in VARIANTS:
                decl = apply_rule(cands, acts, *v, lead=cfg["lead"])
                variants[v] = dict(measure(decl, shot_rows, others, hours), decl=decl)
            r["rules"][rule] = dict(n_actions=len(acts), variants=variants)
        res["spotters"][sp] = r
    return res


def ablation(res: dict, sp: str, v: tuple) -> list[tuple[str, dict]]:
    """Regla ajustada con la variante v, cambiando un ajuste a la vez (``ABLATION``)."""
    r = res["spotters"][sp]
    out = []
    for label, override in ABLATION:
        cfg = dict(RULES["ajustada"], **override)
        acts = actions_from(r["pk"], r["cache"], cfg["action_thr"], r["tr"], cfg["gate_after"])
        decl = apply_rule(res["cands"], acts, *v, lead=cfg["lead"])
        out.append((label, measure(decl, res["shot_rows"], res["others"], res["hours"])))
    return out


# ----------------------------------------------------------------------------- CSV
def write_variants_csv(path: Path, res: dict) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["spotter", "regla", "X", "puntuación_min", "clases", "débil", "rec_1s", "rec_05s", "rec_1s_goles_-3_+1",
                    "n_tiros", "declarados", "aciertos", "falsos", "falsos_h", "precisión", "f1"])
        for sp, r in res["spotters"].items():
            for rule, rr in r["rules"].items():
                for v, mm in rr["variants"].items():
                    w.writerow([sp, rule, v[0], v[1], "golpeo" if v[2] else "cualquier", int(v[3]), mm["r1"], mm["r05"],
                                mm["r1g"], res["n_shots"], mm["n"], mm["hits"], mm["false"], f"{mm['fph']:.1f}",
                                f"{mm['p']:.3f}", f"{mm['f1']:.3f}"])


def mmss(t: float) -> str:
    return f"{int(t // 60):02d}:{t - 60 * int(t // 60):05.2f}"


def write_shots_csv(path: Path, res: dict, chosen: dict[str, dict[str, tuple]]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["spotter", "regla", "variante", "tiempo_s", "mm:ss", "clase_original", "p_clase", "p_SHOT",
                    "dist_portero", "parada_s", "parada_puntuación", "vía", "acierto", "verdad_a_1s"])
        for sp, by_rule in chosen.items():
            r = res["spotters"].get(sp)
            if not r:
                continue
            for rule, v in by_rule.items():
                for d in r["rules"][rule]["variants"][v]["decl"]:
                    w.writerow([sp, rule, variant_key(v), f"{d['t']:.2f}", mmss(d["t"]), d["cls"], f"{d['score']:.3f}",
                                f"{d['p_shot']:.3f}", "" if not math.isfinite(d["d"]) else f"{d['d']:.3f}",
                                f"{d['parada']:.2f}", d["parada_score"], d["via"], int(d["acierto"]),
                                "tiro" if d["acierto"] else d["verdad_cercana"]])


# ----------------------------------------------------------------------------- informe
def fmt_counter(c: Counter, k: int = 4) -> str:
    return ", ".join(f"{a} {n}" for a, n in c.most_common(k)) or "—"


def cell(mm: dict, n: int, mark: bool) -> str:
    b = "**" if mark else ""
    return f"{b}{mm['r1']}/{n} · {100 * mm['p']:.0f} % · {mm['fph']:.0f}/h{b}"


def md_variants(res: dict, chosen: dict[str, dict[str, tuple]]) -> list[str]:
    cols = [(sp, rule) for sp in res["spotters"] for rule in RULES]
    md = ["| X | p≥ | clases | débil |" + "".join(f" {NAMES.get(sp, sp)}, {rule} |" for sp, rule in cols),
          "|" + "---|" * (4 + len(cols))]
    for v in VARIANTS:
        cells = [f"{v[0]:.2f}", str(v[1]), "golpeo" if v[2] else "cualquier", "sí" if v[3] else "no"]
        cells += [cell(res["spotters"][sp]["rules"][rule]["variants"][v], res["n_shots"],
                       chosen.get(sp, {}).get(rule) == v) for sp, rule in cols]
        md.append("| " + " | ".join(cells) + " |")
    return md


def md_compare(res: dict, chosen: dict[str, dict[str, tuple]]) -> list[str]:
    n = res["n_shots"]
    md = ["| Spotter | Sistema | R±1 s | R±0,5 s | R±1 s (goles −3…+1) | decl. | aciertos | falsos | falsos/h | P | F1 "
          "| falsos: clase de la acción | falsos: verdad a ±1 s |", "|" + "---|" * 13]
    for sp, r in res["spotters"].items():
        systems = [(f"línea base SHOT ≥ {r['base_thr']:.2f}", r["base"]), (f"oráculo SHOT ≥ {r['oracle_thr']:.2f}", r["oracle"])]
        for rule in RULES:
            v = chosen[sp][rule]
            systems.append((f"regla {rule} ({variant_key(v)})", r["rules"][rule]["variants"][v]))
        v = chosen[sp]["ajustada"]
        systems.append(("línea base + regla ajustada",
                        measure(union(r["base_decl"], r["rules"]["ajustada"]["variants"][v]["decl"]), res["shot_rows"],
                                res["others"], res["hours"])))
        for label, mm in systems:
            md.append(f"| {NAMES.get(sp, sp)} | {label} | {mm['r1']}/{n} | {mm['r05']}/{n} | {mm['r1g']}/{n} | {mm['n']} | "
                      f"{mm['hits']} | {mm['false']} | {mm['fph']:.0f} | {100 * mm['p']:.0f} % | {mm['f1']:.2f} | "
                      f"{fmt_counter(mm['false_cls'])} | {fmt_counter(mm['false_gt'])} |")
    return md


def md_ablation(results: list[dict], chosen: dict[str, dict[str, tuple]]) -> list[str]:
    cols = [(sp, res) for sp in chosen for res in results if sp in res["spotters"]]
    abl = {(sp, res["key"]): ablation(res, sp, chosen[sp]["ajustada"]) for sp, res in cols}
    md = ["| Ajuste cambiado |" + "".join(f" {NAMES.get(sp, sp)}, {res['name']} |" for sp, res in cols),
          "|" + "---|" * (1 + len(cols))]
    for i, (label, _) in enumerate(ABLATION):
        md.append(f"| {label} |" + "".join(f" {cell(abl[sp, res['key']][i][1], res['n_shots'], False)} |" for sp, res in cols))
    return md


def write_report(results: list[dict], chosen: dict[str, dict[str, tuple]], ajuste: dict, out: Path) -> None:
    e, a = RULES["estricta"], RULES["ajustada"]
    md = ["# Tiros en amateur por reglas: «la última acción antes de una parada junto a la portería es un tiro»", "",
          f"Script: `scripts/fase2/tiros_reglas.py`. Paradas = `candidatos.csv` de `paradas.py`; acción = pico de cualquier "
          f"clase tras el NMS suave del evaluador, la más reciente en [t_parada − {BEFORE_S:.0f} s, t_parada + lead] (si no "
          f"hay, la primera posterior ≤ {AFTER_S:.0f} s); se declara tiro si un portero está a < X de la anchura del balón "
          f"(o del poseedor) en [t − {HALF_S} s, t + gate] de la acción, o (variante «débil») si p_SHOT en ±{HALF_S} s ≥ "
          f"{WEAK_SHOT}. Regla **estricta** (enunciado): lead {e['lead']} s, puerta +{e['gate_after']} s, acciones ≥ "
          f"{e['action_thr']}; regla **ajustada** (del diagnóstico por tiro en Vandalia): lead {a['lead']} s, puerta "
          f"+{a['gate_after']} s, acciones ≥ {a['action_thr']}; la puerta hasta +1,5 s va en la ablación. Acierto = tiro de la verdad (goles incluidos) a ±1 s; "
          f"R = tiros de la verdad recuperados; «goles −3…+1» da por recuperado un gol con un tiro declarado hasta 3 s "
          f"antes (la verdad anota el gol al entrar el balón). Celda de las tablas de variantes: R±1 s · precisión · "
          f"falsos/h. Variante elegida en **{ajuste['name']}** por F1 a ±1 s (empate: R±0,5 s, menos declarados) y "
          f"aplicada sin tocar al otro partido; en negrita.", ""]
    for res in results:
        md += [f"## {res['name']}", "",
               f"Tramo {res['span'][0]:.0f}-{res['span'][1]:.0f} s ({res['hours']:.2f} h); tiros de la verdad: {res['n_shots']}; "
               f"paradas candidatas: {res['n_cands']}; acciones del spotter (≥ {e['action_thr']} / ≥ {a['action_thr']}): "
               + ", ".join(f"{NAMES.get(sp, sp)} {r['rules']['estricta']['n_actions']} / {r['rules']['ajustada']['n_actions']}"
                           for sp, r in res["spotters"].items()) + ".", "", "### Variantes", ""]
        md += md_variants(res, chosen) + ["", "### Comparación con la línea base y el oráculo", ""]
        md += md_compare(res, chosen) + [""]
    md += ["## Ablación de los ajustes (variante ajustada elegida)", ""] + md_ablation(results, chosen) + [""]
    if LECTURA:
        md += ["## Lectura", ""] + LECTURA + [""]
    (out / "resumen.md").write_text("\n".join(md))


# ----------------------------------------------------------------------------- CLI
def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--match", nargs="*", default=list(MATCHES), choices=list(MATCHES), help="partidos predefinidos")
    p.add_argument("--ajuste", default="vandalia", help="partido en el que se elige la variante")
    p.add_argument("--spotters", nargs="*", default=list(SPOTTERS), help="nombres de caché source.tdeed.<nombre>.npz")
    p.add_argument("--out", type=Path, default=Path("output/eventos_amateur/tiros_reglas"))
    g = p.add_argument_group("partido a mano (sustituye a --match)")
    g.add_argument("--name"); g.add_argument("--video"); g.add_argument("--possession"); g.add_argument("--gt")
    g.add_argument("--paradas"); g.add_argument("--span", nargs=2, type=float); g.add_argument("--fps", type=float)
    g.add_argument("--width", type=int, default=1920)
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    a = parse()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.video:
        matches = {a.name or "partido": dict(name=a.name or "partido", video=a.video, possession=a.possession, gt=a.gt,
                                               paradas=a.paradas, span=tuple(a.span), fps=a.fps, width=a.width)}
    else:
        matches = {k: MATCHES[k] for k in a.match}
    spotters = {sp: SPOTTERS.get(sp, 0.30) for sp in a.spotters}
    results = [analyse(k, m, spotters, a.out) for k, m in matches.items()]
    ajuste = next((r for r in results if r["key"] == a.ajuste), results[0])
    chosen = {sp: {rule: max(rr["variants"], key=lambda v: rank_key(rr["variants"][v])) for rule, rr in r["rules"].items()}
              for sp, r in ajuste["spotters"].items()}
    for res in results:
        write_variants_csv(a.out / f"variantes_{res['key']}.csv", res)
        write_shots_csv(a.out / f"tiros_{res['key']}.csv", res, chosen)
    write_report(results, chosen, ajuste, a.out)
    for sp, by_rule in chosen.items():
        for rule, v in by_rule.items():
            print(f"{NAMES.get(sp, sp)}, regla {rule}: variante elegida en {ajuste['name']} = {variant_key(v)}")
            for res in results:
                r = res["spotters"].get(sp)
                if not r:
                    continue
                mm, b, o = r["rules"][rule]["variants"][v], r["base"], r["oracle"]
                print(f"  {res['name']}: regla R {mm['r1']}/{res['n_shots']} (goles laxos {mm['r1g']}) P {100 * mm['p']:.0f} % "
                      f"({mm['fph']:.0f} falsos/h) | base R {b['r1']} P {100 * b['p']:.0f} % | "
                      f"oráculo@{r['oracle_thr']:.2f} R {o['r1']} P {100 * o['p']:.0f} %")


if __name__ == "__main__":
    main()
