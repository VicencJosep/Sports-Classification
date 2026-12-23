"""Pseudoetiquetas amateur por consenso de spotters, para autoentrenar la fase 1 (sin GPU: solo lee cachés).

Idea (§7.38 §7 y output/auditoria_gt/informe.md): cuando varios modelos coinciden en una acción, suele ser real (más de
la mitad de los grupos de ≥ 3 de 5 sin anotar lo eran). Aquí se mide qué regla da pseudoetiquetas con precisión
≥ ~0,85 y se escriben en el formato de `build_labels.py` para partidos amateur SIN anotar.

Regla, por grupo de clases (GRUPOS):
  1. picos de cada modelo (protocolo de radiografía: candidatos ≥ 0,01 y NMS suave de 12 filas) de las clases del grupo
     con confianza ≥ `suelo`;
  2. agrupación voraz: el pico más alto que queda es el ancla; cada modelo aporta su pico más alto a ±0,5 s del ancla
     (un voto por modelo); sus picos del grupo a ±0,5 s quedan consumidos;
  3. el grupo es pseudoetiqueta si tiene ≥ `k` votos y la media de las confianzas (los modelos sin voto cuentan 0) es
     ≥ `s`; instante = media de los picos de los votos; objetivos = clases votadas dentro del grupo (el «alto» lleva
     siempre {HIGH PASS, CROSS}: el usuario anota los centros como pase alto y BAS los separa).
  4. un pase y un pase alto aceptados a ±0,5 s se funden en una etiqueta con objetivos {PASS, HIGH PASS}.
Clases sin pseudoetiqueta: las que el usuario no anota (fuera, bloqueo, entrada, libre directo) no se pueden medir, y
el gol se deja al audio y al marcador.

Medida (`medir`): en Vandalia (ajuste) y La Roca (evaluación) con la verdad limpia (`output/auditoria_gt/<partido>/
verdad_limpia.csv`) y el protocolo (v): ventanas de los dudosos ignoradas, centro = pase alto, emparejamiento 1 a 1 a
±0,5 s. Dos precisiones:
  - P_baja: todo lo que no empareja es falso (cota inferior: la verdad limpia sigue sin tener muchas acciones);
  - P_est: los falsos «libres» (sin ninguna anotación a ±1 s y lejos de los candidatos que se revisaron en la auditoría)
    cuentan como reales con la fracción ρ_c medida en la muestra revisada (`metricas_limpias.json`, «faltan de la misma
    clase» / revisados, Vandalia + La Roca). Los que caen a ±1 s de un candidato revisado ya están decididos por la
    auditoría (si era real, está en la verdad limpia).
  Cobertura = aciertos / eventos de la verdad del grupo (fuera de los dudosos). La regla se ELIGE solo en Vandalia
  (máxima cobertura con P_est ≥ --p-min) y La Roca se da como comprobación. La conducción tiene convención distinta
  (§7.38 §7.3): su precisión no es fiable. Circularidad: las acciones añadidas a la verdad limpia salieron de grupos de
  ≥ 3 de 5 de estos modelos, así que P_baja está algo inflada en las añadidas y desinflada en lo no revisado.
  Negativos: tramos «en silencio» (todos los modelos con todas sus clases por debajo de b a ±0,5 s durante ≥ L s, con
  1 s de margen): qué parte del partido cubren y cuántos eventos de la verdad caen dentro (serían negativos falsos).

Generación (`generar`): para los partidos de PARTIDOS (nunca Vandalia, La Roca, Mallorca ni Espanyol: se comprueba),
escribe `datasets/spotter_tv/labels_pl/amateur/<partido>.json` (formato de build_labels: source «amateur», split
«train», dos vídeos = dos partes, `complete` = [] salvo --negativos, events [{t, half, label, targets, weight}],
`ignore`) y `output/pseudo_etiquetas/resumen.md`. Con --negativos b, las clases medidas pasan a completas y todo lo
que no es tramo en silencio va a `ignore` (así solo esos tramos enseñan «aquí no hay acción»).

Para entrenar con ellas: «amateur» tiene que estar en `fase1_data.SOURCES` (el muestreador guarda su índice) y la
carpeta de etiquetas tiene que tener también las fuentes de TV: `labels_pl/{snbas,footpass,soccertrack}` son enlaces a
la receta elegida (`ln -sfn ../labels_r23/footpass datasets/spotter_tv/labels_pl/footpass`, ...) y se entrena con
SPOTTER_TV_LABELS=/app/datasets/spotter_tv/labels_pl --sources snbas footpass soccertrack amateur (cola_pl_puntuar.sh).

Uso (contenedor, CPU):
    python -m scripts.spotter_tv.pseudo_etiquetas medir --modelos SoccerNetBall_challenge2 SNB_tv3 SNB_pano1
    python -m scripts.spotter_tv.pseudo_etiquetas medir --conjuntos       # compara varios conjuntos de modelos
    python -m scripts.spotter_tv.pseudo_etiquetas generar --regla output/pseudo_etiquetas/regla_<conjunto>.json
Salida: output/pseudo_etiquetas/{consenso.md, medida_<conjunto>.json, regla_<conjunto>.json, resumen.md}
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.benchmark.auditoria_gt_limpia import OUT as AUD, load_limpia
from scripts.benchmark.radiografia import AMATEUR, ROOT, TOL, Game, Pred

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("pseudo_etiquetas")
logging.getLogger("eval_gt_prf").setLevel(logging.ERROR)  # AdaSpot guarda 25 fps en la caché: se fuerza el del vídeo
OUT = ROOT / "output/pseudo_etiquetas"
LABELS_PL = ROOT / "datasets/spotter_tv/labels_pl/amateur"
VIDEOS = ROOT / "backend/storage/videos"

# grupo -> (clases del modelo que votan, clases de la verdad que lo emparejan, objetivos fijos o None = las votadas)
GRUPOS = {
    "PASS": (("PASS",), ("PASS",), None),
    "HIGH PASS": (("HIGH PASS", "CROSS"), ("HIGH PASS",), ["HIGH PASS", "CROSS"]),
    "DRIVE": (("DRIVE",), ("DRIVE",), None),
    "HEADER": (("HEADER",), ("HEADER",), None),
    "THROW IN": (("THROW IN",), ("THROW IN",), None),
    "SHOT": (("SHOT",), ("SHOT", "GOAL"), ["SHOT"]),
}
# ρ por grupo = acciones reales de la misma clase / grupos sin anotar revisados (metricas_limpias.json, los dos partidos)
RHO_CLASE = {"HIGH PASS": "HIGH PASS", "PASS": "PASS", "DRIVE": "DRIVE", "HEADER": "HEADER", "THROW IN": "THROW IN",
             "SHOT": "SHOT"}
RHO_PRIOR = 10
CONJUNTOS = {  # nombre: modelos (los tres primeros ya están puntuados en los partidos nuevos)
    "t3": ["SoccerNetBall_challenge2", "SNB_tv3", "SNB_pano1"],
    "t3_as": ["SoccerNetBall_challenge2", "SNB_tv3", "SNB_pano1", "AdaSpot_small_adabn"],
    "t3_as_ab": ["SoccerNetBall_challenge2", "SNB_tv3", "SNB_pano1", "AdaSpot_small_adabn", "AdaSpot_big_tv1"],
    "t3_ab": ["SoccerNetBall_challenge2", "SNB_tv3", "SNB_pano1", "AdaSpot_big_tv1"],
    "t2_as_ab": ["SoccerNetBall_challenge2", "SNB_tv3", "AdaSpot_small_adabn", "AdaSpot_big_tv1"],
}
SUELOS = (0.1, 0.2, 0.3)
S_GRID = tuple(np.round(np.arange(0.05, 0.951, 0.05), 2))
WIN_LIBRE = 1.0          # un falso es «libre» si no hay ninguna anotación a ±1 s
WIN_REVISADO = 1.0       # ... ni ningún candidato revisado en la auditoría a ±1 s

# Partidos amateur sin anotar (backend/storage/videos/<id>): partes en orden. Recortes de los directos de YouTube de
# input/ (temp/youtube/cortes*.sh): las dos partes de cada partido no se solapan.
PARTIDOS = {
    "marianao_santjust": ["0eb2d506c8d406d4", "b28844580f477fb0"],
    "santboia_coopera": ["d80b919247c2a305", "b8ce677ada73f0bf"],
    "getafe_atletico_juv": ["1c72cdcd3a4853ba", "7468cf0bc6ea15a5"],
}
# Los cuatro partidos de evaluación no pueden entrar NUNCA (ni la parte sin anotar).
PROHIBIDOS_ID = {"44ce7cc16ec49134", "95cc859503cca46f", "8e759934bde2156e", "f0926c19277b28db"}
PROHIBIDOS_NOMBRE = ("vandalia", "colomera", "roca", "montmelo", "mallorca", "espanyol", "damm")


# ----------------------------------------------------------------------------- consenso
def cargar(stem: Path, fps: float, span, modelos: list[str]) -> dict[str, Pred]:
    g = Game("x", stem, [], span, fps)
    out = {}
    for m in modelos:
        p = Pred(g, m, False)
        if not p.ok:
            raise FileNotFoundError(f"falta la caché {stem.name}.tdeed.{m}.npz")
        out[m] = p
    return out


def grupos_de_picos(preds: dict[str, Pred], clases: tuple[str, ...], suelo: float) -> list[dict]:
    """Agrupación voraz por confianza. Devuelve [{t, votos: {modelo: (t, s, clase)}}]."""
    modelos = list(preds)
    P = sorted((t, mi, s, c) for mi, m in enumerate(modelos) for c in clases
               for t, s in preds[m].peaks.get(c, []) if s >= suelo)
    T = [x[0] for x in P]
    usado = [False] * len(P)
    out = []
    for i in sorted(range(len(P)), key=lambda i: -P[i][2]):
        if usado[i]:
            continue
        t0 = P[i][0]
        lo, hi = bisect.bisect_left(T, t0 - TOL - 1e-9), bisect.bisect_right(T, t0 + TOL + 1e-9)
        mejor = {}
        for k in range(lo, hi):
            if not usado[k] and (P[k][1] not in mejor or P[k][2] > P[mejor[P[k][1]]][2]):
                mejor[P[k][1]] = k
        for k in range(lo, hi):          # un voto por modelo: el resto de sus picos del grupo aquí quedan consumidos
            if not usado[k] and P[k][1] in mejor:
                usado[k] = True
        votos = {modelos[mi]: (P[k][0], P[k][2], P[k][3]) for mi, k in mejor.items()}
        out.append({"t": float(np.mean([v[0] for v in votos.values()])), "votos": votos,
                    "media": float(sum(v[1] for v in votos.values()) / len(modelos))})
    out.sort(key=lambda g: g["t"])
    return out


def aceptar(grupos: dict[str, list[dict]], regla: dict) -> list[dict]:
    """Pseudoetiquetas [{t, grupo, targets, media, votos}] con la regla {grupo: {suelo, k, s}} ya aplicada a los grupos
    de picos (calculados con el suelo de cada grupo). Funde pase y pase alto a ±0,5 s."""
    pl = []
    for g, lst in grupos.items():
        r = regla.get(g)
        if not r:
            continue
        for x in lst:
            if len(x["votos"]) >= r["k"] and x["media"] >= r["s"]:
                tg = GRUPOS[g][2] or sorted({v[2] for v in x["votos"].values()})
                pl.append({"t": x["t"], "grupo": g, "targets": list(tg), "media": x["media"], "votos": len(x["votos"])})
    pl.sort(key=lambda x: x["t"])
    # pase y pase alto en el mismo instante: una sola etiqueta con los dos objetivos
    fuera = set()
    for i, a in enumerate(pl):
        if a["grupo"] != "PASS" or i in fuera:
            continue
        for j in range(i - 3, i + 4):
            if 0 <= j < len(pl) and j != i and j not in fuera and pl[j]["grupo"] == "HIGH PASS" and abs(pl[j]["t"] - a["t"]) <= TOL:
                b = pl[j]
                a["targets"] = sorted(set(a["targets"]) | {"HIGH PASS"})
                a["t"] = (a["t"] + b["t"]) / 2
                a["grupo"] = "PASS+HIGH PASS"
                fuera.add(j)
                break
    return [x for i, x in enumerate(pl) if i not in fuera]


# ----------------------------------------------------------------------------- medida
class Verdad:
    """Verdad limpia de un partido amateur con lo necesario para medir (protocolo (v))."""

    def __init__(self, nombre: str):
        lim = json.loads((AUD / nombre / "limpieza.json").read_text())
        g = load_limpia(nombre, lim["derivados_quitados_t"])[0][0]
        self.nombre, self.span, self.fps, self.stem = nombre, g.span, g.fps, g.stem
        self.dudosos = [tuple(w) for w in lim["ventanas_dudosos"]]
        self.ev = sorted((float(t), c) for c, v in g.gt.items() for t in v if not self.dudoso(t))
        self.ev_t = np.array([t for t, _ in self.ev])
        # todas las filas de la hoja (también córner, falta, saque de centro...) para decidir si un falso es «libre»
        from scripts.benchmark.eval_gt_prf import load_gt
        filas, _ = load_gt(AUD / nombre / "verdad_limpia.csv", self.span)
        self.todas_t = np.array(sorted(r["t"] for r in filas))
        mu = list(csv.DictReader(open(AUD / nombre / "muestra.csv", encoding="utf-8")))
        self.revisados_t = np.array(sorted(float(r["t_s"]) for r in mu if r["tipo"].startswith("sin_anotar")))
        self.horas = (self.span[1] - self.span[0]) / 3600

    def dudoso(self, t: float) -> bool:
        return any(lo <= t <= hi for lo, hi in self.dudosos)

    def cerca(self, arr: np.ndarray, t: float, w: float) -> bool:
        if not len(arr):
            return False
        i = np.searchsorted(arr, t)
        return any(0 <= j < len(arr) and abs(arr[j] - t) <= w for j in (i - 1, i))


def rho() -> dict[str, float]:
    m = json.loads((AUD / "metricas_limpias.json").read_text())
    k, n = Counter(), Counter()
    for p in ("vandalia", "la_roca"):
        for c, x in m[p]["extrapolacion"].items():
            k[c] += x["faltan_misma_clase"]
            n[c] += x["n"]
    # con pocos revisados (pase alto 5 de 5, tiro 0 de 3) se encoge hacia la tasa conjunta con RHO_PRIOR revisados ficticios
    todo = sum(k.values()) / sum(n.values())
    return {g: (k[c] + RHO_PRIOR * todo) / (n[c] + RHO_PRIOR) for g, c in RHO_CLASE.items()}


def evaluar(pl: list[dict], v: Verdad, rh: dict[str, float]) -> dict:
    """Empareja 1 a 1 (por confianza, ±0,5 s) cada pseudoetiqueta con un evento de la verdad de alguno de sus objetivos
    (para el «alto», la verdad HIGH PASS; para el tiro, SHOT o GOAL). Cuenta por grupo."""
    clases_verdad = {g: set(x[1]) for g, x in GRUPOS.items()}
    usado = np.zeros(len(v.ev), bool)
    res = defaultdict(lambda: Counter())
    dts = defaultdict(list)
    for x in sorted(pl, key=lambda x: -x["media"]):
        if v.dudoso(x["t"]):
            continue
        g = x["grupo"]
        ok_cls = set(x["targets"]) | (clases_verdad.get(g, set()))
        if g == "PASS+HIGH PASS":
            ok_cls = {"PASS", "HIGH PASS"}
        lo, hi = np.searchsorted(v.ev_t, x["t"] - TOL - 1e-9), np.searchsorted(v.ev_t, x["t"] + TOL + 1e-9)
        cand = [j for j in range(lo, hi) if not usado[j] and v.ev[j][1] in ok_cls]
        gk = "PASS" if g == "PASS+HIGH PASS" else g
        res[gk]["pl"] += 1
        if cand:
            j = min(cand, key=lambda j: abs(v.ev_t[j] - x["t"]))
            usado[j] = True
            res[gk]["tp"] += 1
            dts[gk].append(x["t"] - v.ev_t[j])
        elif v.cerca(v.todas_t, x["t"], WIN_LIBRE):
            res[gk]["fp_anotado"] += 1           # hay algo anotado cerca: otra clase o a destiempo
        elif v.cerca(v.revisados_t, x["t"], WIN_REVISADO):
            res[gk]["fp_revisado"] += 1          # la auditoría lo miró y no era esa acción
        else:
            res[gk]["fp_libre"] += 1             # sin anotar y sin revisar: real con probabilidad ρ
    out = {}
    for g in GRUPOS:
        r = res[g]
        n_v = sum(1 for _, c in v.ev if c in GRUPOS[g][1])
        tp, n = r["tp"], r["pl"]
        out[g] = {"pl": n, "tp": tp, "fp_anotado": r["fp_anotado"], "fp_revisado": r["fp_revisado"], "fp_libre": r["fp_libre"],
                  "p_baja": tp / n if n else None, "p_est": (tp + rh[g] * r["fp_libre"]) / n if n else None,
                  "verdad": n_v, "cobertura": tp / n_v if n_v else None, "pl_h": n / v.horas,
                  "dt_mediana": float(np.median(dts[g])) if dts[g] else None}
    return out


def medir_conjunto(nombre: str, modelos: list[str], verdades: dict[str, Verdad], p_min: float, rh) -> dict:
    """Barre suelo × k × s por grupo en cada partido; elige en Vandalia y comprueba en La Roca."""
    grupos = {}  # (partido, suelo, grupo) -> grupos de picos
    for p, v in verdades.items():
        preds = cargar(v.stem, v.fps, v.span, modelos)
        for f in SUELOS:
            for g, (clases, _, _) in GRUPOS.items():
                grupos[(p, f, g)] = grupos_de_picos(preds, clases, f)
    barrido = defaultdict(dict)  # grupo -> (f, k, s) -> partido -> métricas
    for g in GRUPOS:
        for f in SUELOS:
            for k in range(1, len(modelos) + 1):
                for s in S_GRID:
                    regla = {g: {"suelo": f, "k": k, "s": float(s)}}
                    fila = {}
                    for p, v in verdades.items():
                        pl = aceptar({g: grupos[(p, f, g)]}, regla)
                        fila[p] = evaluar(pl, v, rh)[g]
                    barrido[g][(f, k, float(s))] = fila
    eleccion = {}
    for g, filas in barrido.items():
        ok = [(key, r) for key, r in filas.items() if r["vandalia"]["pl"] >= 5 and r["vandalia"]["p_est"] is not None
              and r["vandalia"]["p_est"] >= p_min]
        if not ok:
            eleccion[g] = None
            continue
        key, r = max(ok, key=lambda kr: (kr[1]["vandalia"]["tp"], kr[1]["vandalia"]["p_est"], kr[0][1], kr[0][2]))
        eleccion[g] = {"suelo": key[0], "k": key[1], "s": key[2], "vandalia": r["vandalia"], "la_roca": r["la_roca"]}
    # la regla completa (todos los grupos a la vez, con la fusión pase / pase alto) en los dos partidos
    regla = {g: {k: e[k] for k in ("suelo", "k", "s")} for g, e in eleccion.items() if e}
    total = {}
    for p, v in verdades.items():
        pl = aceptar({g: grupos[(p, r["suelo"], g)] for g, r in regla.items()}, regla)
        ev = evaluar(pl, v, rh)
        tp = sum(x["tp"] for x in ev.values())
        n = sum(x["pl"] for x in ev.values())
        libre = sum(rh[g] * ev[g]["fp_libre"] for g in ev)
        total[p] = {"pl": n, "tp": tp, "p_baja": tp / n if n else None, "p_est": (tp + libre) / n if n else None,
                    "pl_h": n / v.horas, "por_grupo": ev}
    return {"modelos": modelos, "p_min": p_min, "eleccion": eleccion, "regla": regla, "total": total,
            "barrido": {g: {f"{k[0]}|{k[1]}|{k[2]}": r for k, r in filas.items()} for g, filas in barrido.items()}}


def silencio(preds: dict[str, Pred], span, b: float, min_len: float, margen: float = 1.0, paso: float = 0.1):
    """Tramos en los que TODOS los modelos tienen TODAS sus clases < b (máximo a ±0,5 s) durante ≥ min_len s, recortados
    `margen` s por cada lado. Devuelve [(ini, fin)]."""
    ts = np.arange(span[0], span[1], paso)
    quieto = np.ones(len(ts), bool)
    for p in preds.values():
        m = p.probs[:, 1:].max(1)
        w = int(round(TOL * p.fps / p.stride))
        from scipy.ndimage import maximum_filter1d
        mw = maximum_filter1d(m, 2 * w + 1)
        rows = np.clip(np.round(ts * p.fps / p.stride).astype(int), 0, len(mw) - 1)
        quieto &= mw[rows] < b
    out, i = [], 0
    while i < len(ts):
        if not quieto[i]:
            i += 1
            continue
        j = i
        while j < len(ts) and quieto[j]:
            j += 1
        a, z = ts[i] + margen, ts[j - 1] - margen
        if z - a >= min_len - 2 * margen and ts[j - 1] - ts[i] >= min_len:
            out.append((float(a), float(z)))
        i = j
    return out


def medir_negativos(modelos: list[str], verdades: dict[str, Verdad]) -> list[dict]:
    filas = []
    for p, v in verdades.items():
        preds = cargar(v.stem, v.fps, v.span, modelos)
        dur = v.span[1] - v.span[0]
        for b in (0.02, 0.05, 0.1, 0.2):
            for L in (3.0, 6.0):
                tr = silencio(preds, v.span, b, L)
                cub = sum(z - a for a, z in tr)
                dentro = Counter(c for t, c in v.ev if any(a <= t <= z for a, z in tr))
                filas.append({"partido": p, "b": b, "L": L, "cobertura": cub / dur, "tramos": len(tr),
                              "eventos_dentro": sum(dentro.values()), "eventos": len(v.ev),
                              "frac_eventos_dentro": sum(dentro.values()) / len(v.ev), "por_clase": dict(dentro)})
    return filas


# ----------------------------------------------------------------------------- informe
def pct(x, nd=0):
    return "—" if x is None else f"{100 * x:.{nd}f}".replace(".", ",")


def informe(medidas: dict[str, dict], negativos: list[dict] | None, rh: dict[str, float], p_min: float) -> str:
    L = ["# Pseudoetiquetas amateur: precisión y cobertura del consenso (scripts/spotter_tv/pseudo_etiquetas.py)", "",
         f"Regla elegida SOLO en Vandalia (máxima cobertura con P_est ≥ {pct(p_min)} % y ≥ 5 pseudoetiquetas); La Roca es "
         "la comprobación. Verdad limpia, protocolo (v). P_baja = aciertos / pseudoetiquetas; P_est = además los falsos "
         "libres (nada anotado ni revisado a ±1 s) cuentan como reales con ρ de la auditoría: "
         + ", ".join(f"{g} {pct(r)} %" for g, r in rh.items()) + ". Cobertura = aciertos / eventos de la verdad. "
         "suelo = confianza mínima de un pico para votar; k = votos mínimos; s = media mínima de confianzas (sin voto = 0).",
         ""]
    for nombre, m in medidas.items():
        L += [f"## Conjunto `{nombre}`: {', '.join(m['modelos'])}", "",
              "| Grupo | suelo · k · s | V: PL/h | V: P_baja | V: P_est | V: cobertura | LR: PL/h | LR: P_baja | LR: P_est | "
              "LR: cobertura | LR: verdad | Δt mediano LR (s) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for g, e in m["eleccion"].items():
            if not e:
                L.append(f"| {g} | ninguna llega | | | | | | | | | | |")
                continue
            V, R = e["vandalia"], e["la_roca"]
            dt = "—" if R["dt_mediana"] is None else f"{R['dt_mediana']:+.2f}".replace(".", ",")
            L.append(f"| {g} | {e['suelo']} · {e['k']} · {e['s']} | {V['pl_h']:.0f} | {pct(V['p_baja'])} | {pct(V['p_est'])} | "
                     f"{pct(V['cobertura'])} | {R['pl_h']:.0f} | {pct(R['p_baja'])} | {pct(R['p_est'])} | {pct(R['cobertura'])} | "
                     f"{R['verdad']} | {dt} |")
        t = m["total"]
        L += ["", "Regla completa (con la fusión pase / pase alto): " + " · ".join(
            f"{p}: {x['pl']} PL ({x['pl_h']:.0f}/h), P_baja {pct(x['p_baja'])} %, P_est {pct(x['p_est'])} %"
            for p, x in t.items()) + ".", ""]
    if negativos:
        L += ["## Negativos: tramos en silencio", "",
              "Todos los modelos con todas sus clases < b a ±0,5 s durante ≥ L s (1 s de margen a cada lado). Un evento de la "
              "verdad dentro sería un negativo falso.", "",
              "| Partido | b | L (s) | % del partido | tramos | eventos dentro / total | % eventos dentro | clases dentro |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
        for f in negativos:
            L.append(f"| {f['partido']} | {f['b']} | {f['L']:.0f} | {pct(f['cobertura'])} | {f['tramos']} | {f['eventos_dentro']} / "
                     f"{f['eventos']} | {pct(f['frac_eventos_dentro'], 1)} | "
                     + ", ".join(f"{c} {n}" for c, n in sorted(f["por_clase"].items(), key=lambda x: -x[1])) + " |")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- generación
def partes(partido: str) -> list[dict]:
    out = []
    for vid in PARTIDOS[partido]:
        assert vid not in PROHIBIDOS_ID, f"{partido}: {vid} es un partido de evaluación"
        meta = json.loads((VIDEOS / vid / "video.json").read_text())
        nombre = meta["original_filename"].lower()
        assert not any(x in nombre for x in PROHIBIDOS_NOMBRE), f"{partido}: {nombre} parece un partido de evaluación"
        out.append({"id": vid, "video": f"backend/storage/videos/{vid}/source.mp4", "fps": float(meta["fps"]),
                    "dur": float(meta["duration_s"]), "nombre": meta["original_filename"]})
    return out


def generar(regla_path: Path, peso: float, negativos: float | None, neg_len: float) -> None:
    R = json.loads(regla_path.read_text())
    modelos, regla = R["modelos"], R["regla"]
    LABELS_PL.mkdir(parents=True, exist_ok=True)
    filas = []
    for partido in PARTIDOS:
        ps = partes(partido)
        evs, ign, falta = [], [], []
        for h, p in enumerate(ps, 1):
            stem = (ROOT / p["video"]).with_suffix("")
            span = (0.0, p["dur"])
            try:
                preds = cargar(stem, p["fps"], span, modelos)
            except FileNotFoundError as e:
                falta.append(str(e))
                continue
            suelos = {r["suelo"] for r in regla.values()}
            gp = {f: {g: grupos_de_picos(preds, GRUPOS[g][0], f) for g in regla} for f in suelos}
            pl = aceptar({g: gp[r["suelo"]][g] for g, r in regla.items()}, regla)
            for x in pl:
                evs.append({"half": h, "t": round(x["t"], 3), "label": x["grupo"], "source_label": "pseudo " + x["grupo"],
                            "targets": x["targets"], "weight": peso, "consenso": round(x["media"], 3), "votos": x["votos"]})
            if negativos is not None:
                tr = silencio(preds, span, negativos, neg_len)
                # todo lo que NO es tramo en silencio va a «ignorar» (los eventos de dentro conservan su peso: clip_targets
                # aplica las ventanas de ignorar antes que los eventos)
                a = 0.0
                for lo, hi in tr + [(p["dur"], p["dur"])]:
                    if lo - a > 0.05:
                        ign.append({"half": h, "t": round((a + lo) / 2, 3), "radius_s": round((lo - a) / 2, 3)})
                    a = hi
            filas.append((partido, h, p, Counter(x["grupo"] for x in pl), len(pl)))
        if falta:
            log.warning("%s: sin generar (%s)", partido, "; ".join(falta))
            continue
        lab = {"source": "amateur", "split": "train", "match": partido, "fps": ps[0]["fps"],
               "video": {str(h): p["video"] for h, p in enumerate(ps, 1)}, "single_video": False,
               "complete": sorted({c for g in regla for c in GRUPOS[g][0]}) if negativos is not None else [],
               "events": evs, "ignore": ign, "pseudo": {"modelos": modelos, "regla": regla, "peso": peso,
                                                         "negativos_b": negativos, "regla_de": str(regla_path.relative_to(ROOT))}}
        (LABELS_PL / f"{partido}.json").write_text(json.dumps(lab, ensure_ascii=False))
        log.info("%s: %d pseudoetiquetas", partido, len(evs))
    grupos = list(GRUPOS) + ["PASS+HIGH PASS"]
    L = ["# Pseudoetiquetas amateur generadas", "", f"Modelos: {', '.join(modelos)}. Regla: `{regla_path.relative_to(ROOT)}` "
         f"(" + "; ".join(f"{g} suelo {r['suelo']} · k {r['k']} · s {r['s']}" for g, r in regla.items()) + f"). Peso {peso}. "
         + ("Sin negativos (`complete` vacío)." if negativos is None else f"Negativos: tramos en silencio a b = {negativos}."), "",
         "| Partido | Parte | Vídeo | min | PL | PL/h | " + " | ".join(grupos) + " |", "|---|---:|---|---:|---:|---:|" + "---:|" * len(grupos)]
    for partido, h, p, cnt, n in filas:
        L.append(f"| {partido} | {h} | {p['nombre']} | {p['dur'] / 60:.0f} | {n} | {n / p['dur'] * 3600:.0f} | "
                 + " | ".join(str(cnt.get(g, 0)) for g in grupos) + " |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "resumen.md").write_text("\n".join(L) + "\n")
    log.info("resumen: %s", OUT / "resumen.md")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("medir")
    m.add_argument("--modelos", nargs="+", default=None, help="un conjunto suelto (si no, --conjuntos o t3)")
    m.add_argument("--conjuntos", nargs="*", default=None, help=f"de {list(CONJUNTOS)} (vacío = todos)")
    m.add_argument("--p-min", type=float, default=0.85)
    m.add_argument("--sin-negativos", action="store_true")
    g = sub.add_parser("generar")
    g.add_argument("--regla", required=True)
    g.add_argument("--peso", type=float, default=1.0)
    g.add_argument("--negativos", type=float, default=None, help="b de los tramos en silencio (por defecto, sin negativos)")
    g.add_argument("--neg-len", type=float, default=6.0)
    a = ap.parse_args()
    if a.cmd == "generar":
        generar(ROOT / a.regla if not Path(a.regla).is_absolute() else Path(a.regla), a.peso, a.negativos, a.neg_len)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    rh = rho()
    verdades = {p: Verdad(p) for p in ("vandalia", "la_roca")}
    assert set(verdades) <= set(AMATEUR)
    if a.modelos:
        sets = {"propio": a.modelos}
    elif a.conjuntos is not None:
        sets = {k: CONJUNTOS[k] for k in (a.conjuntos or CONJUNTOS)}
    else:
        sets = {"t3": CONJUNTOS["t3"]}
    medidas = {}
    for nombre, mods in sets.items():
        log.info("conjunto %s: %s", nombre, mods)
        r = medir_conjunto(nombre, mods, verdades, a.p_min, rh)
        (OUT / f"medida_{nombre}.json").write_text(json.dumps(r, ensure_ascii=False))
        (OUT / f"regla_{nombre}.json").write_text(json.dumps({"modelos": mods, "regla": r["regla"], "p_min": a.p_min},
                                                             ensure_ascii=False, indent=1))
        medidas[nombre] = r
    neg = None if a.sin_negativos else medir_negativos(next(iter(sets.values())), verdades)
    (OUT / "consenso.md").write_text(informe(medidas, neg, rh, a.p_min))
    log.info("informe: %s", OUT / "consenso.md")


if __name__ == "__main__":
    main()
