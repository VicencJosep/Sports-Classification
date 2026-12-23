"""Embudo de fallos por clase y modelo: ¿el spotter no ve la acción, la ve a destiempo o la ve con otra clase?

Sobre las cachés ya puntuadas y sin GPU. Importa el protocolo de `radiografia.py` sin modificarlo: candidatos ≥ 0,01 + NMS
suave de 12 filas (`eval_gt_prf.peaks`), emparejamiento 1 a 1 greedy por confianza a ±0,5 s (`radiografia.match`) y umbral
global óptimo por modelo (F1 micro en las clases comunes, oráculo; `radiografia.best_thr` vía `radiografia.analyse`).

Por cada EVENTO de la verdad y modelo:
  - categoría al punto de trabajo, la misma que cuenta `radiografia.analyse` (líneas 283-294): acierto · otra clase · fundido ·
    a destiempo · bajo el umbral · sin respuesta; en «otra clase», la clase del pico sobrante que se lo queda (el de más confianza);
  - evidencia cruda: máximo de su clase en ±0,5 s (ciego < 0,05 · tenue 0,05-0,2 · visto ≥ 0,2; líneas 270-272);
    «acción» = máximo de TODAS las clases de balón del modelo en ±0,5 s, con la clase ganadora; «otra acción» = lo mismo sin su clase;
  - desfase con signo (predicción − verdad) del máximo de su clase en ±1,5 s, y el valor de ese máximo;
  - curva «cualquier acción» de la radiografía (líneas 141-153 y 306-328) a su umbral óptimo: si la detecta y en qué puesto
    queda su clase en el pico (mismas filas que usa la radiografía para la clase ganadora);
  - densidad: eventos de la verdad a ±1 s (todas las clases anotadas);
  - CINCO CAJAS ABSOLUTAS (§7.38 §1): acierto · INSTANTE (a destiempo + fundido) · TIPO («otra clase», o bajo el umbral /
    sin respuesta con su clase < 0,2 y otra clase ≥ 0,2) · CONFIANZA (bajo el umbral / sin respuesta con su clase ≥ 0,2) ·
    DETECCIÓN (bajo el umbral / sin respuesta sin ninguna clase ≥ 0,2);
  - CINCO CAJAS RELATIVAS AL FONDO, que no dependen de la escala de cada modelo: línea de fondo L_c = percentil 99 del máximo
    de la clase c en ±0,5 s centrado en cada fila de fondo (filas a más de 1,5 s de cualquier anotación; en pcbas, además,
    ventanas con todos sus fotogramas cubiertos por el h5 táctico y con alguna caja de jugador, para dejar fuera las
    repeticiones G2; en las verdades limpias, además, a más de 1,5 s de las ventanas de los dudosos). CONFIANZA = bajo el
    umbral / sin respuesta con su clase > L_c; TIPO = «otra clase» o (bajo el umbral / sin respuesta, su clase ≤ L_c y alguna
    otra clase c' > L_c'); DETECCIÓN = ninguna clase por encima de su línea;
  - AUC por clase (separabilidad sin umbral): máximo de su clase en ±0,5 s en los eventos de la clase frente al mismo máximo
    en las filas de fondo; «AUC acción» = lo mismo con el máximo de todas las clases de balón del modelo.
Agrega por clase y modelo:
  A) embudo al punto de trabajo: acierto · INSTANTE (a destiempo; fundido aparte) · TIPO (otra clase) · DETECCIÓN (bajo el
     umbral + sin respuesta) partida por evidencia visto / tenue / ciego, y cuántos de ellos ven otra acción ≥ 0,2; y las
     cinco cajas absolutas y relativas;
  B) capacidad sin umbral: ¿hay acción? (acción ≥ 0,05 / 0,2 / 0,5; recall de la curva «cualquier acción»), ¿qué tipo? (su clase
     top-1 / top-2 en el pico de esa curva) y ¿cuándo? (desfase del máximo de su clase cuando es ≥ 0,2 a ±1,5 s);
  C) sobrantes al punto de trabajo (líneas 252-267): otra clase · a destiempo · duplicado · sobre otro evento · sin evento · fantasma;
  D) el embudo según la densidad local;
  E) en pcbas, las cinco cajas según la visibilidad del ejecutor (G1 con caja · G2 fotograma sin cajas · G3 ejecutor sin caja;
     lógica de `visibilidad_footpass.py`) y por clase solo en G1.
Comprueba que los recuentos por clase y categoría coinciden con `radiografia.analyse()` e imprime la comparación.

Amateur:
  - `--centro-como-pase-alto`: el CROSS predicho cuenta como HIGH PASS (la verdad amateur no tiene centro; HIGH PASS :=
    max(HIGH PASS, CROSS) y CROSS := 0, los picos de `auditoria_gt_limpia.fold_cross`). La salida va a `<conjunto>_cph`.
  - `vandalia_limpia` y `la_roca_limpia`: verdad limpia (`output/auditoria_gt/<partido>/verdad_limpia.csv`, mismo tramo y fps,
    sin los tiros derivados que se quitaron: `limpieza.json`) con el protocolo (v) de `auditoria_gt_limpia.py`: DRIVE solo en
    recall (sus sobrantes no cuentan), ventanas de `dudosos.csv` ignoradas (ni verdad ni sobrantes dentro) y CROSS = HIGH PASS.
    El umbral es el óptimo de (v) (`auditoria_gt_limpia.evaluate`) y la verificación compara TP/FP/FN con `evaluate` y el F1 y
    el umbral con `output/auditoria_gt/metricas_limpias.json`.
  `radiografia.analyse` crea sus predicciones con el nombre global `radiografia.Pred`: con el CROSS contado como HIGH PASS se
  sustituye ese nombre solo mientras dura la llamada (el fichero no se toca).

Uso (contenedor, sin GPU):
    python -m scripts.benchmark.radiografia_clases --datasets efl_val pcbas --models SoccerNetBall_challenge2 AdaSpot_big SNB_tv3
    python -m scripts.benchmark.radiografia_clases --datasets vandalia la_roca vandalia_limpia la_roca_limpia
    python -m scripts.benchmark.radiografia_clases --informe-global [--cifras fichero.md | --cifras -]
Salida: output/radiografia_clases/<conjunto>/{eventos.csv, resumen.json, <conjunto>.md}; con --informe-global,
output/radiografia_clases/cinco_cajas.md (todas las tablas de cinco cajas y AUC de los conjuntos ya calculados). Lo intermedio
de cada modelo queda en _intermedio/<modelo>.json y se reutiliza mientras no cambien su caché, la verdad, radiografia.py ni
VERSION: añadir un modelo es volver a ejecutar con la lista completa.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import logging
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.benchmark import radiografia as R
from scripts.benchmark import visibilidad_footpass as V
from scripts.benchmark.auditoria_gt_limpia import OUT as AUD
from scripts.benchmark.auditoria_gt_limpia import evaluate, fold_cross, inside, load_limpia
from scripts.benchmark.eval_gt_prf import ES, load_gt
from scripts.benchmark.eval_prf import prf
from scripts.benchmark.radiografia import FN_KINDS, FP_KINDS, TOL, analyse, load_dataset, match

log = logging.getLogger("radiografia_clases")
OUT = R.ROOT / "output/radiografia_clases"
VERSION = 2                      # subir si cambia el cálculo por evento (invalida lo intermedio)
MODELS = ["SoccerNetBall_challenge2", "AdaSpot_big", "AdaSpot_small", "SNB_tv3", "SNB_pano1"]
SHORT = {"SoccerNetBall_challenge2": "T-DEED", "AdaSpot_big": "AdaSpot-b", "AdaSpot_small": "AdaSpot-s",
         "AdaSpot_big_ctrroi": "AdaSpot-b ctr", "AdaSpot_small_ctrroi": "AdaSpot-s ctr",
         "AdaSpot_big_tv1": "AdaSpot-b tv1", "AdaSpot_small_tv1": "AdaSpot-s tv1",
         "AdaSpot_big_adabn": "AdaSpot-b AdaBN", "AdaSpot_small_adabn": "AdaSpot-s AdaBN"}
SEEN = 0.2                       # «visto» de la radiografía (línea 272) y corte de las cajas absolutas
DETS = ("visto", "tenue", "ciego")
DET_KINDS = ("bajo el umbral", "sin respuesta")
ACC_LEVELS = (0.05, 0.2, 0.5)
TOLS = (0.1, 0.2, 0.5, 1.0)
DT_WIN = 1.5                     # ventana del desfase (s)
DENS_S = 1.0                     # ventana de la densidad (s)
CAJAS = ("acierto", "confianza", "tipo", "instante", "deteccion")
FONDO_S = 1.5                    # fila de fondo: ninguna anotación a ≤ 1,5 s
FONDO_PCT = 99.0                 # línea de fondo L_c = percentil 99 del máximo de la clase en ±0,5 s en las filas de fondo
LIMPIA = "_limpia"
CPH = "_cph"
GRUPOS = ("G1", "G2", "G3")
GRUPO_TXT = {"G1": "G1 ejecutor en plano", "G2": "G2 sin cajas: repetición o primer plano", "G3": "G3 ejecutor fuera de plano"}
ORDEN_GLOBAL = ("pcbas", "efl_val", "vandalia", "la_roca", "vandalia_limpia", "la_roca_limpia", "vandalia_cph", "la_roca_cph")
TITULO = {"pcbas": "FOOTPASS val (TV 1080p; game_18, game_24 y game_47; pase alto fundido en pase)",
          "efl_val": "Middlesbrough (EFL val, TV 720p)",
          "vandalia": "Vandalia (amateur, 2.ª parte; verdad del usuario)", "la_roca": "La Roca (amateur, 1.ª parte; verdad del usuario)",
          "vandalia_limpia": "Vandalia con la verdad limpia y el protocolo (v)",
          "la_roca_limpia": "La Roca con la verdad limpia y el protocolo (v)",
          "vandalia_cph": "Anexo: Vandalia (verdad del usuario) con el centro predicho contado como pase alto",
          "la_roca_cph": "Anexo: La Roca (verdad del usuario) con el centro predicho contado como pase alto"}

FUGAS_MODELOS = """| Modelo | Entrenó con | Middlesbrough (EFL val) | FOOTPASS val |
|---|---|---|---|
| T-DEED `SoccerNetBall_challenge2` | 6 partidos EFL (`train_challenge.json`: los 4 de train + Stoke y Reading) y preentreno con SoccerNet-v2 | **eligió el checkpoint** (`val_challenge.json` = Middlesbrough; `docs/particion_datasets.md` §2, §7.25) | nunca: FOOTPASS es de 2023/24 y no estaba en su entrenamiento |
| AdaSpot-b / AdaSpot-s (pesos públicos) | 4 partidos EFL de train (protocolo del artículo, Supp. A.2; §7.11) | **parada temprana** («one-game validation» = Middlesbrough) | nunca |
| `SNB_tv3` | `challenge2` + FOOTPASS train (48) + SN-BAS train (4 EFL) + SoccerTrack train; 2 épocas, sin SoccerNet-v2 | dentro de la **pérdida de validación** que elige `checkpoint_best` (clips de FOOTPASS val + Middlesbrough + SoccerTrack valid; ganó la época 1, la última) y de la **regla que lo eligió ganador** (§7.25: F1 en FOOTPASS val con Middlesbrough ≥ 85,5); hereda además lo de `challenge2` | igual que Middlesbrough (pérdida de validación y regla del ganador); **dominio propio**: entrenó con 48 partidos de las mismas ligas y retransmisión |
| `SNB_pano1` | `challenge2` + `tdeed_pano` (5 partidos SoccerTrack, cámara virtual) | heredado de `challenge2`; su checkpoint se eligió por mAP en SoccerTrack val (117093, 132877) | nunca |

Ningún modelo entrenó (gradiente) con Middlesbrough ni con FOOTPASS val. Además, aquí el umbral global es el óptimo del propio
conjunto (oráculo) para todos: las cifras absolutas son optimistas y la comparación entre modelos es justa en ese sentido."""
FUGAS = {
    "efl_val": "Middlesbrough es **validación para los cinco**: todos lo usaron (o lo heredan) para elegir checkpoint. Comparable entre "
               "modelos, optimista en absoluto.",
    "pcbas": "FOOTPASS val está **en el dominio de `SNB_tv3`** (entrenó con FOOTPASS train y eligió checkpoint y receta mirando FOOTPASS val); "
             "`challenge2`, AdaSpot y `SNB_pano1` nunca vieron FOOTPASS: para ellos es un dominio nuevo. La ventaja de `SNB_tv3` aquí "
             "mezcla capacidad y dominio.",
    "vandalia": "Ningún modelo vio Vandalia al entrenar (no hay afinado amateur, decisión del 04-12). Es el partido de **ajuste** del "
                "proyecto: en estudios anteriores se eligieron umbrales y combinaciones aquí, no estos pesos.",
    "la_roca": "Ningún modelo vio La Roca: es el partido de **evaluación** amateur (nada se ajusta con él).",
}
NOTA_AMATEUR = ("Verdad amateur anotada a mano: **no** anota centro, fuera, bloqueo ni entrada (sus predicciones no cuentan como "
                "sobrantes ni como «otra clase»; sí cuentan en «acción» / «otra acción», que miran todas las clases del modelo) y "
                "dejó **sin anotar muchas conducciones**: parte de los sobrantes de conducción «sin evento» son conducciones reales. "
                "AdaSpot-b trabaja a umbrales de 0,02-0,03 en amateur: los cortes absolutos de evidencia (0,05 / 0,2) lo dejan casi "
                "todo en «ciego» aunque ordene bien; para él mira el recall de la curva «acción» a su umbral.")
NOTA_LIMPIA = ("Verdad limpia de la auditoría (`output/auditoria_gt/<partido>/verdad_limpia.csv`) con el protocolo (v) de "
               "`auditoria_gt_limpia.py`: DRIVE solo en recall, ventanas de `dudosos.csv` ignoradas (sus eventos no entran en "
               "las tablas) y el CROSS predicho contado como HIGH PASS. El umbral es el óptimo de (v).")
NOTA_FONDO_AMATEUR = ("En amateur la línea de fondo es conservadora: la verdad deja sin anotar muchas acciones reales (unas 74 en "
                      "Vandalia y 95 en La Roca según la auditoría, `output/auditoria_gt/informe.md`), que caen en las filas de fondo "
                      "y suben el percentil 99.")


def short(m: str) -> str:
    return SHORT.get(m, m)


def es(c: str) -> str:
    return ES.get(c, c)


# ----------------------------------------------------------------------------- conjuntos y predicciones
class PredCentroPA(R.Pred):
    """Pred con el CROSS predicho contado como HIGH PASS: picos de `auditoria_gt_limpia.fold_cross` y probabilidades con
    HIGH PASS := max(HIGH PASS, CROSS) y CROSS := 0 (para la evidencia, «acción» y el fondo)."""

    def __init__(self, game, model, merge_hp):
        super().__init__(game, model, merge_hp)
        if self.ok and "CROSS" in self.classes and "HIGH PASS" in self.classes:
            self.peaks = fold_cross(self, game.span)
            i, j = self.classes.index("HIGH PASS"), self.classes.index("CROSS")
            probs = self.probs.copy()
            probs[:, i] = np.maximum(probs[:, i], probs[:, j])
            probs[:, j] = 0
            self.probs = probs


@contextlib.contextmanager
def pred_class(cls):
    """`radiografia.analyse` crea sus Pred con el nombre global del módulo: se sustituye solo durante la llamada."""
    orig = R.Pred
    R.Pred = cls
    try:
        yield
    finally:
        R.Pred = orig


def anotadas(games, gt_csv: Path | None) -> dict[int, np.ndarray]:
    """Instantes de todas las anotaciones de cada partido (en amateur, también falta, saque inicial y córner)."""
    out = {gi: [float(t) for v in g.gt.values() for t in v] for gi, g in enumerate(games)}
    if gt_csv is not None:
        rows, _ = load_gt(gt_csv, games[0].span)
        out[0] += [float(r["t"]) for r in rows]
    return {gi: np.array(sorted(set(v))) for gi, v in out.items()}


def load_set(ds: str, centro_pa: bool):
    """(partidos, vocabulario, fundir pase alto, especificación del protocolo)."""
    if ds.endswith(LIMPIA) and ds[: -len(LIMPIA)] in R.AMATEUR:
        base = ds[: -len(LIMPIA)]
        lz = json.loads((AUD / base / "limpieza.json").read_text())
        games, vocab = load_limpia(base, lz["derivados_quitados_t"])
        spec = {"base": base, "limpia": True, "centro_pa": True, "no_fp": ["DRIVE"],
                "wins": {0: [[float(a), float(b)] for a, b in lz["ventanas_dudosos"]]}}
        spec["anotadas"] = anotadas(games, AUD / base / "verdad_limpia.csv")
        return games, vocab, False, spec
    games, vocab, merge_hp = load_dataset(ds)
    amateur = ds in R.AMATEUR
    spec = {"base": ds, "limpia": False, "centro_pa": bool(centro_pa and amateur), "no_fp": [], "wins": {}}
    spec["anotadas"] = anotadas(games, R.ROOT / R.AMATEUR[ds][1] if amateur else None)
    return games, vocab, merge_hp, spec


def out_name(ds: str, spec: dict) -> str:
    return ds + (CPH if spec["centro_pa"] and not spec["limpia"] else "")


# ----------------------------------------------------------------------------- eventos de la verdad
def gt_events(games, vocab) -> list[tuple[int, str, int, float]]:
    """Lista canónica (partido, clase, índice en g.gt[clase], t) ordenada por partido y tiempo."""
    ev = [(gi, c, j, float(t)) for gi, g in enumerate(games) for c in vocab for j, t in enumerate(g.gt.get(c, []))]
    return sorted(ev, key=lambda e: (e[0], e[3], e[1], e[2]))


def density(games, events) -> dict[tuple[int, str, int], tuple[int, int]]:
    """Otros eventos anotados (cualquier clase) a ±DENS_S y a ±DT_WIN (aislado = 0 en la ventana del desfase)."""
    all_t = {gi: np.array(sorted(t for v in g.gt.values() for t in v)) for gi, g in enumerate(games)}
    return {(gi, c, j): tuple(int((np.abs(all_t[gi] - t) <= w + 1e-9).sum()) - 1 for w in (DENS_S, DT_WIN))
            for gi, c, j, t in events}


def dens_bucket(n: int) -> str:
    return "0" if n == 0 else "1" if n == 1 else "2+"


def visibilidad(ds: str, games, events):
    """pcbas: grupo G1/G2/G3 de cada evento (t con 2 decimales, como en eventos.csv) y fotogramas con caja por partido."""
    if ds != "pcbas":
        return None, None
    ev_map, con_caja = V.cargar()
    vis = {(gi, c, j): V.grupo(ev_map, games[gi].name, f"{t:.2f}") for gi, c, j, t in events}
    return vis, con_caja


def cache_key(model, games, vocab, merge_hp, spec) -> str:
    h = hashlib.sha1(f"v{VERSION}|{model}|{merge_hp}|{','.join(vocab)}".encode())
    h.update(json.dumps({k: v for k, v in spec.items() if k != "anotadas"}, sort_keys=True).encode())
    h.update(np.concatenate([v for v in spec["anotadas"].values()] or [np.zeros(0)]).astype(np.float64).tobytes())
    h.update(Path(R.__file__).read_bytes())
    for g in games:
        path = g.stem.with_name(f"{g.stem.name}.tdeed.{model}.npz")
        st = path.stat() if path.exists() else None
        h.update(f"{path}|{st.st_mtime_ns if st else 0}|{st.st_size if st else 0}|{g.span}|{g.fps}".encode())
        for c in sorted(g.gt):
            h.update(c.encode() + np.asarray(g.gt[c], np.float64).tobytes())
    return h.hexdigest()


# ----------------------------------------------------------------------------- fondo, cajas y AUC
def sliding_max(x: np.ndarray, w: int) -> np.ndarray:
    """Máximo por columna en las filas [r − w, r + w] recortadas al vector (= `Pred.window_max` en cada fila)."""
    out = x.copy()
    for k in range(1, w + 1):
        np.maximum(out[k:], x[:-k], out=out[k:])
        np.maximum(out[:-k], x[k:], out=out[:-k])
    return out


def ventana_visible(t: np.ndarray, con_caja: np.ndarray) -> np.ndarray:
    """True si todos los fotogramas de [t − 0,5 s, t + 0,5 s] están cubiertos por el h5 y tienen alguna caja."""
    lo = np.round((t - TOL) * V.FPS).astype(np.int64)
    hi = np.round((t + TOL) * V.FPS).astype(np.int64)
    bad = np.concatenate([[0], np.cumsum(~con_caja)])
    dentro = (lo >= 0) & (hi < len(con_caja))
    lo_c, hi_c = np.clip(lo, 0, len(con_caja)), np.clip(hi + 1, 0, len(con_caja))
    return dentro & (bad[hi_c] - bad[lo_c] == 0)


def fondo(preds, games, spec, con_caja) -> tuple[dict[str, np.ndarray], np.ndarray, dict]:
    """Máximo en ±0,5 s de cada clase de balón (y de todas a la vez) en las filas de fondo de todos los partidos."""
    ball = [k for k in preds[0].classes if k != "background"]
    cols = [preds[0].classes.index(k) for k in ball]
    neg, neg_any = defaultdict(list), []
    info = Counter()
    for gi, (g, p) in enumerate(zip(games, preds)):
        n = len(p.probs)
        t = np.arange(n) * p.stride / p.fps
        wm = sliding_max(p.probs[:, cols], int(round(TOL * p.fps / p.stride)))
        m = (t >= g.span[0]) & (t <= g.span[1])
        info["filas_tramo"] += int(m.sum())
        ann = spec["anotadas"][gi]
        if len(ann):
            k = np.clip(np.searchsorted(ann, t), 1, len(ann)) - 1
            d = np.minimum(np.abs(t - ann[k]), np.abs(t - ann[np.minimum(k + 1, len(ann) - 1)]))
            m &= d > FONDO_S
        for lo, hi in spec["wins"].get(gi, spec["wins"].get(str(gi), [])):
            m &= ~((t >= lo - FONDO_S) & (t <= hi + FONDO_S))
        info["filas_lejos"] += int(m.sum())
        if con_caja is not None:
            m &= ventana_visible(t, con_caja[g.name])
        info["filas_fondo"] += int(m.sum())
        info["seg_fondo"] += float(m.sum() * p.stride / p.fps)
        info["seg_tramo"] += float((g.span[1] - g.span[0]))
        for i, c in enumerate(ball):
            neg[c].append(wm[m, i])
        neg_any.append(wm[m].max(1) if len(ball) else np.zeros(0))
    return {c: np.concatenate(v) for c, v in neg.items()}, np.concatenate(neg_any), dict(info)


def auc(pos, neg: np.ndarray) -> float | None:
    """P(evento > fondo) + ½ P(empate) (Mann-Whitney)."""
    pos = np.asarray(pos, np.float64)
    if not len(pos) or not len(neg):
        return None
    s = np.sort(neg)
    lo, hi = np.searchsorted(s, pos, "left"), np.searchsorted(s, pos, "right")
    return float((lo + 0.5 * (hi - lo)).sum() / (len(pos) * len(s)))


def caja_abs(cat: str, ev: float, otra: float) -> str:
    if cat == "acierto":
        return "acierto"
    if cat in ("a destiempo", "fundido"):
        return "instante"
    if cat == "otra clase":
        return "tipo"
    return "confianza" if ev >= SEEN else "tipo" if otra >= SEEN else "deteccion"


def caja_rel(cat: str, c: str, wm_ball: dict[str, float], L: dict[str, float]) -> tuple[str, str]:
    """(caja, clase de la otra acción sobre su línea de fondo cuando la caja es TIPO por evidencia)."""
    if cat == "acierto":
        return "acierto", ""
    if cat in ("a destiempo", "fundido"):
        return "instante", ""
    if cat == "otra clase":
        return "tipo", ""
    if wm_ball[c] > L[c]:
        return "confianza", ""
    above = [(v, k) for k, v in wm_ball.items() if k != c and v > L[k]]
    return ("tipo", max(above)[1]) if above else ("deteccion", "")


# ----------------------------------------------------------------------------- cálculo por modelo
def per_model(model, games, vocab, merge_hp, hours, spec, vis=None, con_caja=None) -> dict | None:
    PredC = PredCentroPA if spec["centro_pa"] else R.Pred
    with pred_class(PredC):
        res = analyse(model, games, vocab, merge_hp, hours)
    if res is None:
        return None
    preds = [PredC(g, model, merge_hp) for g in games]
    thr_any, vocab_m, common = res["any"]["thr"], res["classes"], res["common"]
    prot = None
    if spec["limpia"]:
        prot = evaluate(games[0], preds[0].peaks, vocab_m, common, tuple(spec["no_fp"]), spec["wins"].get(0, []))
        thr = prot["thr"]
    else:
        thr = res["thr"]
    ball_cls = [k for k in preds[0].classes if k != "background"]
    neg, neg_any, finfo = fondo(preds, games, spec, con_caja)
    L = {k: float(np.percentile(neg[k], FONDO_PCT)) for k in ball_cls}
    rec: dict[tuple[int, str, int], dict] = {}
    fp = {c: Counter() for c in vocab_m}
    fp_on = {c: Counter() for c in vocab_m}      # sobrantes «otra clase»: clase de la verdad sobre la que caen (la más cercana)
    cnt_v = {c: [0, 0, 0] for c in vocab_m}      # TP / FP / FN con las reglas del protocolo (ignorados, clases sin sobrantes)
    any_tot = Counter()
    for gi, (g, p) in enumerate(zip(games, preds)):
        wins = spec["wins"].get(gi, [])
        cols = {c: p.classes.index(c) for c in vocab_m}
        colb = {k: p.classes.index(k) for k in ball_cls}
        ball = np.array([i for i, k in enumerate(p.classes) if k != "background"])
        all_gt = np.array(sorted(t for c in vocab_m for t in g.gt.get(c, [])))
        mg, mp = {}, {}
        for c in vocab_m:                                      # emparejamiento al umbral global (líneas 232-235)
            pk = [x for x in p.peaks.get(c, []) if x[1] >= thr]
            gm, pm = match(g.gt.get(c, np.zeros(0)), pk)
            mg[c], mp[c] = (gm, pk), pm
        w_dt = int(round(DT_WIN * p.fps / p.stride))
        for c in vocab_m:
            gm, pk = mg[c]
            pm = mp[c]
            gts = g.gt.get(c, np.zeros(0))
            for i, (t, s) in enumerate(pk):                    # sobrantes (líneas 252-267)
                if pm[i] >= 0 or c in spec["no_fp"] or (wins and inside(t, wins)):
                    continue
                cnt_v[c][1] += 1
                others = [(abs(t2 - t), c2) for c2 in vocab_m if c2 != c for j2, t2 in enumerate(g.gt.get(c2, []))
                          if mg[c2][0][j2] < 0 and abs(t2 - t) <= TOL]
                if others:
                    kind = "otra clase"
                    fp_on[c][min(others)[1]] += 1
                elif any(gm[j] < 0 and TOL < abs(t2 - t) <= 1.5 for j, t2 in enumerate(gts)):
                    kind = "a destiempo"
                elif any(gm[j] >= 0 and abs(t2 - t) <= TOL for j, t2 in enumerate(gts)):
                    kind = "duplicado"
                elif any(mg[c2][0][j2] >= 0 and abs(t2 - t) <= TOL for c2 in vocab_m if c2 != c
                         for j2, t2 in enumerate(g.gt.get(c2, []))):
                    kind = "sobre otro evento"
                else:
                    kind = "sin evento"
                fp[c][kind] += 1
                if kind == "sin evento" and (not len(all_gt) or np.abs(all_gt - t).min() > 1.5):
                    fp[c]["fantasma"] += 1
            for j, t in enumerate(gts):                        # eventos (líneas 269-294)
                wm = p.window_max(t)
                ev = float(wm[cols[c]])
                a_i = int(ball[int(wm[ball].argmax())])
                oth = ball[ball != cols[c]]
                o_i = int(oth[int(wm[oth].argmax())])
                r = p.row(t)
                lo, hi = max(r - w_dt, 0), min(r + w_dt + 1, len(p.probs))
                seg = p.probs[lo:hi, cols[c]]
                k = int(seg.argmax())
                ign = bool(wins) and inside(t, wins)
                e = {"ev": ev, "evb": "ciego" if ev < 0.05 else "tenue" if ev < 0.2 else "visto",
                     "acc": float(wm[a_i]), "acc_cls": p.classes[a_i], "otra": float(wm[o_i]), "otra_cls": p.classes[o_i],
                     "dt": round((lo + k) * p.stride / p.fps - t, 4), "dt_max": float(seg[k]), "tipo_cls": "",
                     "any": None, "any_rank": None, "ign": ign}
                if gm[j] >= 0:
                    e["cat"] = "acierto"
                else:
                    tipo = [(s2, c2) for c2 in vocab_m if c2 != c for i2, (t2, s2) in enumerate(mg[c2][1])
                            if mp[c2][i2] < 0 and abs(t2 - t) <= TOL]
                    if tipo:
                        e["cat"], e["tipo_cls"] = "otra clase", max(tipo)[1]
                    elif any(gm[j2] >= 0 and abs(gts[j2] - t) <= 2 * TOL and abs(pk[gm[j2]][0] - t) <= TOL
                             for j2 in range(len(gts)) if j2 != j):
                        e["cat"] = "fundido"
                    elif any(pm[i2] < 0 and TOL < abs(t2 - t) <= 1.5 for i2, (t2, s2) in enumerate(pk)):
                        e["cat"] = "a destiempo"
                    elif any(0.01 <= s2 < thr and abs(t2 - t) <= TOL for t2, s2 in p.peaks.get(c, [])):
                        e["cat"] = "bajo el umbral"
                    else:
                        e["cat"] = "sin respuesta"
                if not ign:
                    cnt_v[c][0 if e["cat"] == "acierto" else 2] += 1
                e["caja"] = caja_abs(e["cat"], ev, e["otra"])
                e["caja_rel"], e["rel_cls"] = caja_rel(e["cat"], c, {k2: float(wm[i2]) for k2, i2 in colb.items()}, L)
                rec[(gi, c, j)] = e
        # curva «cualquier acción» a su umbral óptimo (líneas 306-328): ¿detectado? y puesto de su clase en el pico
        ccols = [p.classes.index(c) for c in common]
        order = sorted(((float(t), c, j) for c in common for j, t in enumerate(g.gt.get(c, []))), key=lambda x: (x[0], x[1]))
        ap = [x for x in p.any_peaks(common, g.span) if x[1] >= thr_any]
        gm, pm = match(np.array([x[0] for x in order]), [(t, s) for t, s, _ in ap])
        any_tot["tp"] += int((gm >= 0).sum()); any_tot["fp"] += int((pm < 0).sum()); any_tot["fn"] += int((gm < 0).sum())
        for idx, (t, c, j) in enumerate(order):
            e = rec[(gi, c, j)]
            e["any"] = bool(gm[idx] >= 0)
            if gm[idx] >= 0:
                tpk, _, win = ap[gm[idx]]
                r = p.row(tpk)
                lo, hi = max(r - 1, 0), min(r + 2, len(p.probs))
                score = p.probs[lo:hi][:, ccols].max(0)
                rank = np.argsort(-score, kind="stable")
                e["any_rank"] = int(np.nonzero(rank == common.index(c))[0][0]) + 1
                any_tot["top1"] += e["any_rank"] == 1
                any_tot["ganadora_distinta"] += common[int(score.argmax())] != win
    # AUC por clase: máximo de su clase (y de todas: «acción») en los eventos frente a las filas de fondo
    fo = {"L": L, "L_accion": float(np.percentile(neg_any, FONDO_PCT)), **finfo,
          "auc": {}, "auc_accion": {}, "n_pos": {}, "auc_g1": {}, "auc_accion_g1": {}, "n_pos_g1": {}}
    for c in vocab_m:
        evs = [(e, vis.get((gi, c2, j)) if vis else None) for (gi, c2, j), e in rec.items() if c2 == c and not e["ign"]]
        fo["n_pos"][c] = len(evs)
        fo["auc"][c] = auc([e["ev"] for e, _ in evs], neg[c])
        fo["auc_accion"][c] = auc([e["acc"] for e, _ in evs], neg_any)
        if vis:
            g1 = [e for e, v in evs if v == "G1"]
            fo["n_pos_g1"][c] = len(g1)
            fo["auc_g1"][c] = auc([e["ev"] for e in g1], neg[c])
            fo["auc_accion_g1"][c] = auc([e["acc"] for e in g1], neg_any)
    com = [(e, vis.get(k) if vis else None) for k, e in rec.items() if k[1] in common and not e["ign"]]
    fo["auc_accion_comunes"] = auc([e["acc"] for e, _ in com], neg_any)
    if vis:
        fo["auc_accion_comunes_g1"] = auc([e["acc"] for e, v in com if v == "G1"], neg_any)
    if prot is None:
        verif = verify(res, rec, fp, any_tot, vocab_m)
        micro = res["micro"]
    else:
        verif = verify_v(model, spec["base"], prot, cnt_v, common, any_tot, res)
        micro = [prot["micro"][k] for k in ("p", "r", "f1")]
    return {"model": model, "res": {k: v for k, v in res.items() if k != "_flags"}, "thr": thr, "micro": micro,
            "events": [[gi, c, j, e] for (gi, c, j), e in rec.items()],
            "fp": {c: dict(v) for c, v in fp.items()}, "fp_on": {c: dict(v) for c, v in fp_on.items()},
            "any": dict(any_tot), "verif": verif, "fondo": fo}


def verify(res, rec, fp, any_tot, vocab_m) -> dict:
    """Recuentos por clase y categoría recalculados aquí frente a los de `radiografia.analyse()`."""
    tp = Counter(); fn = defaultdict(Counter); evid = defaultdict(Counter); evid_fn = defaultdict(Counter)
    for (gi, c, j), e in rec.items():
        evid[c][e["evb"]] += 1
        if e["cat"] == "acierto":
            tp[c] += 1
        else:
            fn[c][e["cat"]] += 1
            evid_fn[c][e["evb"]] += 1
    checks = {
        "TP": all(tp[c] == res["per_class"][c]["tp"] for c in vocab_m),
        "FN (5 categorías)": all(dict(fn[c]) == res["fn"][c] for c in vocab_m),
        "FP (5 + fantasma)": all(dict(fp[c]) == res["fp"][c] for c in vocab_m),
        "evidencia": all(dict(evid[c]) == res["evidence"][c] and dict(evid_fn[c]) == res["evidence_fn"][c] for c in vocab_m),
        "«acción» TP/FP/FN": all(any_tot[k] == res["any"][k] for k in ("tp", "fp", "fn")),
        "«acción» clase bien": abs(any_tot["top1"] / max(any_tot["tp"], 1) - res["any"]["class_acc"]) < 1e-9
                               and any_tot["ganadora_distinta"] == 0,
    }
    diffs = []
    for c in vocab_m:
        mine = {"TP": tp[c], **{k: fn[c].get(k, 0) for k in FN_KINDS}, **{f"FP {k}": fp[c].get(k, 0) for k in FP_KINDS + ("fantasma",)}}
        ref = {"TP": res["per_class"][c]["tp"], **{k: res["fn"][c].get(k, 0) for k in FN_KINDS},
               **{f"FP {k}": res["fp"][c].get(k, 0) for k in FP_KINDS + ("fantasma",)}}
        diffs += [f"{c} {k}: {mine[k]} frente a {ref[k]}" for k in mine if mine[k] != ref[k]]
    return {"ok": all(checks.values()), "checks": checks, "diffs": diffs,
            "totales": {"TP": sum(tp.values()), "FN": {k: sum(fn[c].get(k, 0) for c in vocab_m) for k in FN_KINDS},
                        "FP": {k: sum(fp[c].get(k, 0) for c in vocab_m) for k in FP_KINDS + ("fantasma",)},
                        "accion": {k: any_tot.get(k, 0) for k in ("tp", "fp", "fn", "top1")}},
            "ref": {"TP": sum(res["per_class"][c]["tp"] for c in vocab_m),
                    "FN": {k: sum(res["fn"][c].get(k, 0) for c in vocab_m) for k in FN_KINDS},
                    "FP": {k: sum(res["fp"][c].get(k, 0) for c in vocab_m) for k in FP_KINDS + ("fantasma",)},
                    "accion": {**{k: res["any"][k] for k in ("tp", "fp", "fn")}, "clase_bien": res["any"]["class_acc"]}}}


def verify_v(model, base, prot, cnt_v, common, any_tot, res) -> dict:
    """Protocolo (v): TP/FP/FN por clase frente a `auditoria_gt_limpia.evaluate` y F1 / umbral frente a su informe."""
    pc = prot["per_class"]
    diffs = [f"{c}: {tuple(v)} frente a {(pc[c]['tp'], pc[c]['fp'], pc[c]['fn'])}" for c, v in cnt_v.items()
             if tuple(v) != (pc[c]["tp"], pc[c]["fp"], pc[c]["fn"])]
    tp, fp, fn = (sum(cnt_v[c][i] for c in common) for i in range(3))
    f1 = prf(tp, fp, fn)[2]
    checks = {"TP/FP/FN por clase = evaluate (v)": not diffs, "F1 = evaluate (v)": abs(f1 - prot["micro"]["f1"]) < 1e-12}
    ref = None
    try:
        met = json.loads((AUD / "metricas_limpias.json").read_text())
        ref = met[base]["evaluacion"]["protocolos"]["v"]["modelos"].get(model)
    except (OSError, KeyError, ValueError):
        pass
    if ref is not None:
        checks["F1 y umbral = metricas_limpias.json (v)"] = abs(ref["micro"]["f1"] - f1) < 1e-12 and abs(ref["thr"] - prot["thr"]) < 1e-9
    checks["«acción» TP/FP/FN = analyse"] = all(any_tot[k] == res["any"][k] for k in ("tp", "fp", "fn"))
    return {"ok": all(checks.values()), "checks": checks, "diffs": diffs,
            "totales": {"TP": tp, "FP": fp, "FN": fn, "F1": f1, "umbral": prot["thr"]},
            "ref": {"evaluate": {k: prot["micro"][k] for k in ("tp", "fp", "fn", "f1")},
                    "informe": None if ref is None else {"f1": ref["micro"]["f1"], "umbral": ref["thr"]}}}


# ----------------------------------------------------------------------------- agregados
def median(x) -> float | None:
    return float(np.median(x)) if len(x) else None


def block(items: list[tuple[dict, int, int]], fp: dict, fp_on: dict, hours: float) -> dict:
    """Bloques A (embudo y cinco cajas), B (capacidad sin umbral) y C (sobrantes) de un grupo de eventos."""
    E = [e for e, *_ in items]
    cat = Counter(e["cat"] for e in E)
    det = [e for e in E if e["cat"] in DET_KINDS]
    A = {"n": len(E), "acierto": cat["acierto"], "a destiempo": cat["a destiempo"], "fundido": cat["fundido"],
         "otra clase": cat["otra clase"], "otra_quien": Counter(e["tipo_cls"] for e in E if e["cat"] == "otra clase").most_common(2),
         "deteccion": len(det), "bajo el umbral": cat["bajo el umbral"], "sin respuesta": cat["sin respuesta"],
         "det_ev": {b: sum(e["evb"] == b for e in det) for b in DETS},
         "det_otra": sum(e["otra"] >= SEEN for e in det),
         "det_otra_ev": {b: sum(e["otra"] >= SEEN and e["evb"] == b for e in det) for b in DETS},
         "det_otra_quien": Counter(e["otra_cls"] for e in det if e["otra"] >= SEEN).most_common(2),
         "cajas": {b: sum(e["caja"] == b for e in E) for b in CAJAS},
         "cajas_rel": {b: sum(e["caja_rel"] == b for e in E) for b in CAJAS},
         "rel_quien": Counter(e["rel_cls"] for e in E if e["rel_cls"]).most_common(2)}
    anyE = [e for e in E if e["any"] is not None]
    hit = [e for e in anyE if e["any"]]
    dts = [(e["dt"], n15) for e, _, n15 in items if e["dt_max"] >= SEEN]
    dt = np.array([x for x, _ in dts])
    iso = np.array([x for x, n in dts if n == 0])
    B = {"accion_ge": {str(x): sum(e["acc"] >= x for e in E) for x in ACC_LEVELS},
         "su_clase_ge": sum(e["ev"] >= SEEN for e in E),
         "accion_n": len(anyE), "accion_det": len(hit),
         "top1": sum(e["any_rank"] == 1 for e in hit), "top2": sum(e["any_rank"] <= 2 for e in hit),
         "dt_n": len(dt), "dt_med": median(dt), "dt_abs_med": median(np.abs(dt)),
         "dt_abs_p90": float(np.percentile(np.abs(dt), 90)) if len(dt) else None,
         "dt_tol": {str(x): int((np.abs(dt) <= x + 1e-6).sum()) for x in TOLS},
         "dt_iso_n": len(iso), "dt_iso_abs_med": median(np.abs(iso)),
         "dt_iso_abs_p90": float(np.percentile(np.abs(iso), 90)) if len(iso) else None}
    nfp = sum(v for k, v in fp.items() if k != "fantasma")
    C = {"fp": nfp, "fp_h": nfp / hours, **{k: fp.get(k, 0) for k in FP_KINDS}, "fantasma": fp.get("fantasma", 0),
         "sobre": Counter(fp_on).most_common(2)}
    return {"A": A, "B": B, "C": C}


def summarize(d: dict, events, dens, classes, hours, vis=None) -> dict:
    res = d["res"]
    rec = {(gi, c, j): e for gi, c, j, e in d["events"]}
    by_cls = defaultdict(list)
    for gi, c, j, t in events:
        if (gi, c, j) in rec and not rec[(gi, c, j)].get("ign"):
            by_cls[c].append((rec[(gi, c, j)], *dens[(gi, c, j)]))
    out = {"modelo": d["model"], "umbral": d["thr"], "micro_prf": d["micro"], "macro_f1": res["macro"],
           "accion": {k: res["any"][k] for k in ("thr", "p", "r", "f1", "class_acc")}, "verificacion": d["verif"],
           "clases": {c: block(by_cls[c], d["fp"].get(c, {}), d["fp_on"].get(c, {}), hours) for c in classes if c in by_cls},
           "fondo": d["fondo"]}
    common = res["common"]
    fp_all, fp_on_all = Counter(), Counter()
    for c in common:
        fp_all.update(d["fp"].get(c, {})); fp_on_all.update(d["fp_on"].get(c, {}))
    out["global"] = block([x for c in common for x in by_cls.get(c, [])], fp_all, fp_on_all, hours)
    out["densidad"] = {b: block([x for c in common for x in by_cls.get(c, []) if dens_bucket(x[1]) == b], {}, {}, hours)["A"]
                       for b in ("0", "1", "2+")}
    if vis:
        key = {id(e): vis[(gi, c, j)] for gi, c, j, e in d["events"]}
        out["visibilidad"] = {G: block([x for c in common for x in by_cls.get(c, []) if key[id(x[0])] == G], {}, {}, hours)["A"]
                              for G in GRUPOS}
        out["clases_g1"] = {c: block([x for x in by_cls[c] if key[id(x[0])] == "G1"], {}, {}, hours)["A"] for c in classes if c in by_cls}
    return out


# ----------------------------------------------------------------------------- informe
def P(a, n, nd=0) -> str:
    return "—" if not n else f"{100 * a / n:.{nd}f}"


def dec(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def miles(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def ms(x) -> str:
    return "—" if x is None else f"{1000 * x:+.0f}"


def ms_abs(x) -> str:
    return "—" if x is None else f"{1000 * x:.0f}"


def who(lst) -> str:
    return ", ".join(f"{es(c)} {n}" for c, n in lst) if lst else ""


def table(rows, header) -> str:
    return R.table(rows, header)


def verdict_cell(A: dict) -> str:
    n = A["n"]
    parts = {"det": A["deteccion"], "tipo": A["otra clase"], "inst": A["a destiempo"] + A["fundido"]}
    top = max(parts, key=parts.get) if n - A["acierto"] else None
    txt = {"det": f"det {P(parts['det'], n)}", "tipo": f"tipo {P(parts['tipo'], n)}",
           "inst": f"inst {P(A['a destiempo'], n)}+{P(A['fundido'], n)}"}
    return f"{P(A['acierto'], n)} · " + " · ".join(f"**{v}**" if k == top and parts[k] else v for k, v in txt.items())


def caja_cell(A: dict | None, key: str) -> str:
    """acierto · confianza · tipo · instante · detección (% de n); en negrita, el fallo mayor."""
    if not A or not A["n"]:
        return "—"
    n, k = A["n"], A[key]
    vals = [k.get(b, 0) for b in CAJAS]
    txt = [f"{100 * v / n:.0f}" for v in vals]
    worst = max(range(1, 5), key=lambda i: vals[i])
    if vals[worst]:
        txt[worst] = f"**{txt[worst]}**"
    return " · ".join(txt)


def model_groups(models: list[str]) -> list[list[str]]:
    a = [m for m in models if m in MODELS]
    b = [m for m in models if m not in MODELS]
    return [x for x in (a, b) if x]


def punto_trabajo(s: dict) -> str:
    p, r, f = s["micro_prf"]
    return f"{dec(s['umbral'])} · {100 * p:.0f} / {100 * r:.0f} / {dec(100 * f, 1)} · {s['global']['C']['fp_h']:.0f}"


def tabla_cajas(summ: dict, models: list[str], cls_order: list[str], n_by_cls: Counter, key: str) -> list[str]:
    out = []
    for grp in model_groups(models):
        rows = [[f"{es(c)} ({miles(n_by_cls[c])})"] + [caja_cell(summ[m]["clases"].get(c, {}).get("A"), key) for m in grp]
                for c in cls_order]
        n_tot = summ[grp[0]]["global"]["A"]["n"]
        rows.append([f"**Total comunes ({miles(n_tot)})**"] + [caja_cell(summ[m]["global"]["A"], key) for m in grp])
        rows.append(["Umbral · P / R / F1 · falsos/h"] + [punto_trabajo(summ[m]) for m in grp])
        out += [table(rows, ["Clase (n)"] + [f"`{short(m)}`" for m in grp]), ""]
    return out


def tabla_grupos(summ: dict, models: list[str], key: str) -> list[str]:
    out = []
    for grp in model_groups(models):
        rows = []
        for G in GRUPOS:
            n = summ[grp[0]]["visibilidad"][G]["n"]
            rows.append([f"{GRUPO_TXT[G]} ({miles(n)})"] + [caja_cell(summ[m]["visibilidad"][G], key) for m in grp])
        out += [table(rows, ["Grupo (n)"] + [f"`{short(m)}`" for m in grp]), ""]
    return out


def tabla_g1(summ: dict, models: list[str], key: str) -> list[str]:
    ref = summ[models[0]]["clases_g1"]
    order = sorted(ref, key=lambda c: -ref[c]["n"])
    out = []
    for grp in model_groups(models):
        rows = [[f"{es(c)} ({miles(ref[c]['n'])})"] + [caja_cell(summ[m]["clases_g1"].get(c), key) for m in grp] for c in order]
        out += [table(rows, ["Clase (n en plano)"] + [f"`{short(m)}`" for m in grp]), ""]
    return out


def fmt_auc(x) -> str:
    return "—" if x is None else dec(x, 3)


def tabla_auc(summ: dict, models: list[str], cls_order: list[str], n_by_cls: Counter, g1: bool = False) -> list[str]:
    ka, kc = ("auc_g1", "auc_accion_g1") if g1 else ("auc", "auc_accion")
    rows = []
    for c in cls_order:
        n = summ[models[0]]["fondo"]["n_pos_g1" if g1 else "n_pos"].get(c, n_by_cls[c])
        rows.append([f"{es(c)} ({miles(n)})"] + [f"{fmt_auc(summ[m]['fondo'][ka].get(c))} · {fmt_auc(summ[m]['fondo'][kc].get(c))}"
                                                 for m in models])
    kg = "auc_accion_comunes_g1" if g1 else "auc_accion_comunes"
    rows.append(["**«acción», clases comunes**"] + [f"— · {fmt_auc(summ[m]['fondo'].get(kg))}" for m in models])
    return [table(rows, ["Clase (n)"] + [f"`{short(m)}`" for m in models]), ""]


def tabla_fondo(summ: dict, models: list[str], cls_order: list[str]) -> list[str]:
    rows = [[es(c)] + [dec(summ[m]["fondo"]["L"][c], 3) if c in summ[m]["fondo"]["L"] else "—" for m in models] for c in cls_order]
    rows.append(["**«acción»** (máximo de todas)"] + [dec(summ[m]["fondo"]["L_accion"], 3) for m in models])
    rows.append(["umbral de trabajo"] + [dec(summ[m]["umbral"]) for m in models])
    f = summ[models[0]]["fondo"]
    rows.append(["filas de fondo (min)"] + [f"{miles(summ[m]['fondo']['filas_fondo'])} ({summ[m]['fondo']['seg_fondo'] / 60:.0f})"
                                            for m in models])
    return [table(rows, ["Clase: L_c (p99 del fondo)"] + [f"`{short(m)}`" for m in models]), "",
            f"Filas en el tramo evaluado: {miles(f['filas_tramo'])}; a más de {dec(FONDO_S, 1)} s de cualquier anotación: "
            f"{miles(f['filas_lejos'])}; de fondo al final: {miles(f['filas_fondo'])} ({f['seg_fondo'] / 60:.0f} min de "
            f"{f['seg_tramo'] / 60:.0f}; `{short(models[0])}`, el resto de modelos van a la misma cadencia salvo que la fila de arriba diga otra cosa).", ""]


def secciones_cajas(ds: str, summ: dict, vocab: list[str], n_by_cls: Counter, h: str = "##") -> list[str]:
    """Todas las tablas de cinco cajas, fondo y AUC de un conjunto."""
    models = list(summ)
    cls_order = sorted([c for c in vocab if n_by_cls[c]], key=lambda c: -n_by_cls[c])
    L = [f"{h} Cinco cajas absolutas (corte 0,2)", "",
         "Celda = acierto · confianza · tipo · instante · detección, en % de los eventos de la clase; en negrita, el fallo mayor. "
         "CONFIANZA = bajo el umbral o sin respuesta con su clase ≥ 0,2; TIPO = pico sobrante de otra clase, o su clase < 0,2 y "
         "otra ≥ 0,2; DETECCIÓN = ninguna clase ≥ 0,2. Con n < 30, orientan.", ""]
    L += tabla_cajas(summ, models, cls_order, n_by_cls, "cajas")
    L += [f"{h} Cinco cajas relativas a la línea de fondo de cada modelo", "",
          "Igual, pero el corte de cada clase es su línea de fondo L_c (tabla de abajo): CONFIANZA = su clase > L_c; TIPO = pico "
          "sobrante de otra clase, o su clase ≤ L_c y otra clase c' > L_c'; DETECCIÓN = ninguna clase sobre su línea.", ""]
    L += tabla_cajas(summ, models, cls_order, n_by_cls, "cajas_rel")
    L += [f"{h} Separabilidad sin umbral: AUC evento frente a fondo", "",
          "Celda = AUC de su clase · AUC «acción» (máximo de todas las clases de balón del modelo). Positivos: máximo en ±0,5 s "
          "en cada evento de la clase; negativos: el mismo máximo en cada fila de fondo. 0,5 = azar; 1 = separa siempre.", ""]
    L += tabla_auc(summ, models, cls_order, n_by_cls)
    L += [f"{h} Líneas de fondo L_c", ""]
    L += tabla_fondo(summ, models, cls_order)
    if "visibilidad" in summ[models[0]]:
        L += [f"{h} FOOTPASS según la visibilidad del ejecutor", "",
              "G1 = el ejecutor tiene caja en el h5 táctico; G2 = el fotograma no tiene ninguna caja (repetición o primer plano); "
              "G3 = el ejecutor no tiene caja pero hay otros jugadores (lógica de `visibilidad_footpass.py`). Cajas absolutas:", ""]
        L += tabla_grupos(summ, models, "cajas")
        L += ["Cajas relativas al fondo:", ""]
        L += tabla_grupos(summ, models, "cajas_rel")
        L += ["Solo G1, por clase, cajas absolutas:", ""]
        L += tabla_g1(summ, models, "cajas")
        L += ["Solo G1, por clase, cajas relativas al fondo:", ""]
        L += tabla_g1(summ, models, "cajas_rel")
        L += ["AUC solo con los eventos G1 (mismo fondo):", ""]
        L += tabla_auc(summ, models, cls_order, n_by_cls, g1=True)
    return L


def report(ds, games, vocab, hours, summ: dict[str, dict], n_by_cls: Counter, spec: dict) -> str:
    models = list(summ)
    L = [f"# Embudo de fallos por clase y modelo: `{ds}` ({len(games)} partido(s), {hours:.2f} h, {sum(n_by_cls.values())} eventos)", ""]
    L.append("Protocolo de `radiografia.py` (importado, sin tocar): candidatos ≥ 0,01 + NMS suave de 12 filas, emparejamiento 1 a 1 "
             "greedy por confianza a ±0,5 s y umbral global óptimo de cada modelo (F1 micro, clases comunes, oráculo). Porcentajes "
             "sobre los eventos anotados de la clase; con n < 30 orientan, no deciden. Generado por "
             "`scripts/benchmark/radiografia_clases.py`; una fila por evento en `eventos.csv`.")
    L.append("")
    L.append("Eventos anotados: " + ", ".join(f"{es(c)} {n_by_cls[c]}" for c in vocab if n_by_cls[c]) + ".")
    L.append("")
    if spec["base"] in R.AMATEUR:
        L += [NOTA_AMATEUR, "", NOTA_FONDO_AMATEUR, ""]
    if spec["limpia"]:
        L += [NOTA_LIMPIA, ""]
    elif spec["centro_pa"]:
        L += ["El CROSS predicho cuenta como HIGH PASS (`--centro-como-pase-alto`).", ""]
    # 1 resumen por modelo
    L += ["## 1. Resumen por modelo (clases comunes: sin libre directo ni gol)", "",
          "**Embudo** de cada evento al punto de trabajo: **acierto**; **INSTANTE** = «a destiempo» (pico sobrante de su clase a "
          "0,5-1,5 s) y, aparte, «fundido» (un acierto vecino de su clase se llevó el pico); **TIPO** = «otra clase» (pico sobrante "
          "de otra clase a ±0,5 s); **DETECCIÓN** = «bajo el umbral» + «sin respuesta», partida por la evidencia cruda de su clase "
          "en ±0,5 s: visto ≥ 0,2 · tenue 0,05-0,2 · ciego < 0,05.", ""]
    rows = []
    for m, s in summ.items():
        A = s["global"]["A"]; n = A["n"]; p, r, f = s["micro_prf"]
        rows.append([f"`{short(m)}`", dec(s["umbral"]), f"{100 * p:.0f} / {100 * r:.0f} / {dec(100 * f, 1)}", dec(s["accion"]["thr"]),
                     n, P(A["acierto"], n), f"{P(A['a destiempo'], n)} (+{P(A['fundido'], n)})", P(A["otra clase"], n),
                     " / ".join(P(A["det_ev"][b], n) for b in DETS), f"{A['det_otra']} de {A['deteccion']}"])
    L.append(table(rows, ["Modelo", "Umbral", "P / R / F1 micro", "Umbral «acción»", "n", "Acierto %", "INSTANTE % (+fundido)",
                          "TIPO %", "DETECCIÓN % visto / tenue / ciego", "DET que ve otra acción ≥ 0,2"]))
    L.append("")
    L += secciones_cajas(ds, summ, vocab, n_by_cls, h="## 1 ·")
    # 2 veredicto
    L += ["## 2. Dónde falla: clase × modelo", "",
          "Celda = acierto % · det % · tipo % · inst % (a destiempo + fundido), en % de los eventos de la clase; en negrita, el "
          "fallo mayor.", ""]
    rows = []
    for c in vocab:
        if not n_by_cls[c]:
            continue
        rows.append([f"{es(c)} ({n_by_cls[c]})"] + [verdict_cell(s["clases"][c]["A"]) if c in s["clases"] else "—" for s in summ.values()])
    L.append(table(rows, ["Clase (n)"] + [f"`{short(m)}`" for m in models]))
    L.append("")
    # 3 A
    L += ["## 3. A) Embudo al punto de trabajo (en % de los eventos de la clase)", "",
          "«quién» = clase del pico sobrante que se queda el evento (el de más confianza a ±0,5 s; recuentos). «DET que ve otra acción» "
          "= de los fallos de DETECCIÓN, cuántos tienen alguna otra clase de balón del modelo ≥ 0,2 en ±0,5 s (ve algo, pero no esa "
          "acción), y cuáles.", ""]
    rows = []
    for c in vocab:
        for m, s in summ.items():
            if c not in s["clases"]:
                continue
            A = s["clases"][c]["A"]; n = A["n"]
            rows.append([f"{es(c)} ({n})", f"`{short(m)}`", P(A["acierto"], n), P(A["a destiempo"], n), P(A["fundido"], n),
                         f"{P(A['otra clase'], n)}" + (f" ({who(A['otra_quien'])})" if A["otra_quien"] else ""),
                         P(A["det_ev"]["visto"], n), P(A["det_ev"]["tenue"], n), P(A["det_ev"]["ciego"], n),
                         f"{A['det_otra']} de {A['deteccion']}" + (f" ({who(A['det_otra_quien'])})" if A["det_otra_quien"] else "")])
    L.append(table(rows, ["Clase (n)", "Modelo", "Acierto", "INSTANTE: a destiempo", "fundido", "TIPO: otra clase (quién)",
                          "DET: visto ≥ 0,2", "DET: tenue", "DET: ciego", "DET que ve otra acción ≥ 0,2 (cuál)"]))
    L.append("")
    # 4 B
    L += ["## 4. B) Capacidad sin umbral", "",
          "**¿Hay acción?** «acción» = máximo de todas las clases de balón del modelo en ±0,5 s (% de la clase ≥ 0,05 / 0,2 / 0,5) "
          "frente a «su clase ≥ 0,2»; R «acción» = recall de la curva «cualquier acción» de la radiografía a su umbral óptimo de "
          "detección (sin libre directo ni gol). **¿Qué tipo?** De los detectados por esa curva, % con su clase primera / entre las "
          "dos primeras en el pico. **¿Cuándo?** Eventos con el máximo de su clase ≥ 0,2 a ±1,5 s: desfase con signo (predicción − "
          "verdad; + = tarde), |Δt| mediano y p90, % a ±0,1 / 0,2 / 0,5 / 1 s, y lo mismo para los aislados (sin otro evento anotado a ±1,5 s, la misma ventana: separa el error de instante del vecino que se cuela en ella). "
          "Resolución: 2 fotogramas por fila (80 ms a 25 fps, 67 ms a 30 fps).", ""]
    rows = []
    for c in vocab:
        for m, s in summ.items():
            if c not in s["clases"]:
                continue
            A, B = s["clases"][c]["A"], s["clases"][c]["B"]; n = A["n"]
            rows.append([f"{es(c)} ({n})", f"`{short(m)}`", " / ".join(P(B["accion_ge"][str(x)], n) for x in ACC_LEVELS),
                         P(B["su_clase_ge"], n), P(B["accion_det"], B["accion_n"]) if B["accion_n"] else "—",
                         f"{P(B['top1'], B['accion_det'])} / {P(B['top2'], B['accion_det'])}" if B["accion_det"] else "—",
                         P(B["dt_n"], n), ms(B["dt_med"]), f"{ms_abs(B['dt_abs_med'])} / {ms_abs(B['dt_abs_p90'])}",
                         " / ".join(P(B["dt_tol"][str(x)], B["dt_n"]) for x in TOLS),
                         f"{ms_abs(B['dt_iso_abs_med'])} / {ms_abs(B['dt_iso_abs_p90'])} ({B['dt_iso_n']})"])
    L.append(table(rows, ["Clase (n)", "Modelo", "acción ≥ 0,05 / 0,2 / 0,5", "su clase ≥ 0,2", "R «acción»", "su clase top-1 / top-2",
                          "máx. ≥ 0,2 a ±1,5 s (%)", "Δt mediano (ms)", "\\|Δt\\| mediano / p90 (ms)", "a ±0,1 / 0,2 / 0,5 / 1 s (%)",
                          "aislados: \\|Δt\\| mediano / p90 (n)"]))
    L.append("")
    # 5 C
    L += ["## 5. C) Sobrantes por clase al punto de trabajo", "",
          "**otra clase** = cae sobre un evento no detectado de otra clase a ±0,5 s (entre paréntesis, sobre qué clase de la verdad); "
          "**a destiempo** = evento no detectado de su clase a 0,5-1,5 s; **duplicado** = segundo pico sobre un acierto de su clase; "
          "**sobre otro evento** = sobre un acierto de otra clase; **sin evento** = nada anotado a ±0,5 s, y de ellos **fantasma** = "
          "nada a ±1,5 s.", ""]
    rows = []
    for c in vocab:
        for m, s in summ.items():
            if c not in s["clases"]:
                continue
            C = s["clases"][c]["C"]
            if not C["fp"] and not n_by_cls[c]:
                continue
            rows.append([es(c), f"`{short(m)}`", C["fp"], dec(C["fp_h"], 1),
                         f"{C['otra clase']}" + (f" ({who(C['sobre'])})" if C["sobre"] else ""),
                         C["a destiempo"], C["duplicado"], C["sobre otro evento"], C["sin evento"], C["fantasma"]])
    for m, s in summ.items():
        C = s["global"]["C"]
        rows.append(["**total comunes**", f"`{short(m)}`", C["fp"], f"{C['fp_h']:.0f}", C["otra clase"], C["a destiempo"], C["duplicado"],
                     C["sobre otro evento"], C["sin evento"], C["fantasma"]])
    L.append(table(rows, ["Clase", "Modelo", "FP", "FP/h", "otra clase (sobre qué)", "a destiempo", "duplicado", "sobre otro evento",
                          "sin evento", "fantasma"]))
    L.append("")
    # 6 D
    L += ["## 6. D) Embudo según la densidad local (otros eventos anotados a ±1 s; clases comunes)", ""]
    rows = []
    for m, s in summ.items():
        for b in ("0", "1", "2+"):
            A = s["densidad"][b]; n = A["n"]
            rows.append([f"`{short(m)}`", b, n, P(A["acierto"], n), P(A["a destiempo"], n), P(A["fundido"], n), P(A["otra clase"], n),
                         " / ".join(P(A["det_ev"][k], n) for k in DETS)])
    L.append(table(rows, ["Modelo", "Vecinos", "n", "Acierto", "a destiempo", "fundido", "otra clase", "DET visto / tenue / ciego"]))
    L.append("")
    # 7 verificación
    L += ["## 7. Verificación", "",
          "Recuentos por clase recalculados aquí evento a evento frente a los agregados de la radiografía (mismas cachés y umbral)"
          + ("; con la verdad limpia, frente a `auditoria_gt_limpia.evaluate` (protocolo v) y su informe." if spec["limpia"] else "."), ""]
    rows = []
    for m, s in summ.items():
        v = s["verificacion"]
        tot = v["totales"]
        resumen = (f"TP {tot['TP']} · FN {sum(tot['FN'].values())} · FP {sum(x for k, x in tot['FP'].items() if k != 'fantasma')}"
                   if isinstance(tot["FN"], dict) else f"TP {tot['TP']} · FP {tot['FP']} · FN {tot['FN']} · F1 {dec(100 * tot['F1'], 1)}")
        rows.append([f"`{short(m)}`"] + [f"{k}: {'sí' if ok else '**NO**'}" for k, ok in v["checks"].items()] + [resumen])
    width = max(len(r) for r in rows)
    rows = [r[:-1] + [""] * (width - len(r)) + r[-1:] for r in rows]
    L.append(table(rows, ["Modelo"] + [f"comprobación {i + 1}" for i in range(width - 2)] + ["Totales"]))
    L.append("")
    # 8 fugas
    L += ["## 8. Fugas: qué modelos vieron este conjunto al entrenar o al elegir checkpoint", "", FUGAS.get(spec["base"], ""), "",
          FUGAS_MODELOS, ""]
    return "\n".join(L)


def write_csv(path: Path, games, events, dens, data: dict[str, dict], vis=None, ign=None) -> None:
    recs = {m: {(gi, c, j): e for gi, c, j, e in d["events"]} for m, d in data.items()}
    fields = ("cat", "ev", "acc", "acc_cls", "otra", "otra_cls", "dt", "dt_max", "tipo_cls", "any", "any_rank", "caja", "caja_rel",
              "rel_cls")
    names = ("categoria", "su_clase", "accion", "accion_cls", "otra_accion", "otra_cls", "dt_s", "dt_max", "tipo_quien",
             "accion_detecta", "accion_puesto", "caja", "caja_rel", "rel_quien")
    extra = (["visibilidad"] if vis else []) + (["ignorado"] if ign else [])
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["partido", "t_s", "mm:ss", "clase", "vecinos_1s", "vecinos_1,5s"] + extra + [f"{m}:{n}" for m in data for n in names])
        for gi, c, j, t in events:
            row = [games[gi].name, f"{t:.2f}", f"{int(t // 60)}:{t % 60:05.2f}", c, *dens[(gi, c, j)]]
            row += ([vis[(gi, c, j)]] if vis else []) + ([int(ign[(gi, c, j)])] if ign else [])
            for m in data:
                e = recs[m].get((gi, c, j))
                if e is None:
                    row += [""] * len(fields)
                    continue
                for k in fields:
                    v = e[k]
                    row.append("" if v is None else f"{v:.3f}" if isinstance(v, float) else int(v) if isinstance(v, bool) else v)
            w.writerow(row)


# ----------------------------------------------------------------------------- principal
def print_verif(ds: str, m: str, v: dict) -> None:
    t, r = v["totales"], v["ref"]
    lines = [f"[verificación] {ds} · {m}: {'COINCIDE' if v['ok'] else 'NO COINCIDE'}  "
             + " · ".join(f"{k} {'ok' if ok else 'MAL'}" for k, ok in v["checks"].items())]
    if isinstance(t.get("FN"), dict):
        lines += [f"    aquí:      TP {t['TP']}  FN {t['FN']}  FP {t['FP']}  «acción» {t['accion']}",
                  f"    analyse(): TP {r['TP']}  FN {r['FN']}  FP {r['FP']}  «acción» {r['accion']}"]
    else:
        lines += [f"    aquí:      TP {t['TP']}  FP {t['FP']}  FN {t['FN']}  F1 {t['F1']:.4f}  umbral {t['umbral']:.2f}",
                  f"    evaluate(): {r['evaluate']}   informe (v): {r['informe']}"]
    lines += [f"    DIFERENCIA {d}" for d in v["diffs"][:20]]
    print("\n".join(lines), flush=True)


def run_dataset(ds: str, models: list[str], rehacer: bool, out_root: Path, centro_pa: bool = False) -> None:
    games, vocab, merge_hp, spec = load_set(ds, centro_pa)
    name = out_name(ds, spec)
    hours = sum(g.span[1] - g.span[0] for g in games) / 3600.0
    out = out_root / name
    (out / "_intermedio").mkdir(parents=True, exist_ok=True)
    events = gt_events(games, vocab)
    dens = density(games, events)
    ign = {(gi, c, j): bool(spec["wins"].get(gi)) and inside(t, spec["wins"][gi]) for gi, c, j, t in events} if spec["limpia"] else None
    vis, con_caja = visibilidad(ds, games, events)
    n_by_cls = Counter(c for gi, c, j, _ in events if not (ign and ign[(gi, c, j)]))
    data = {}
    for m in models:
        key = cache_key(m, games, vocab, merge_hp, spec)
        f = out / "_intermedio" / f"{m}.json"
        d = None
        if f.exists() and not rehacer:
            d = json.loads(f.read_text())
            if d.get("key") != key:
                d = None
            else:
                log.info("%s · %s: reutilizo %s", name, m, f.name)
        if d is None:
            t0 = time.time()
            log.info("%s · %s: calculando ...", name, m)
            d = per_model(m, games, vocab, merge_hp, hours, spec, vis, con_caja)
            if d is None:
                log.warning("%s · %s: sin cachés, se omite", name, m)
                continue
            d["key"] = key
            f.write_text(json.dumps(d, ensure_ascii=False))
            log.info("%s · %s: %.0f s", name, m, time.time() - t0)
        print_verif(name, m, d["verif"])
        data[m] = d
    if not data:
        log.warning("%s: ningún modelo con cachés", name)
        return
    summ = {m: summarize(d, events, dens, vocab, hours, vis) for m, d in data.items()}
    write_csv(out / "eventos.csv", games, events, dens, data, vis, ign)
    (out / "resumen.json").write_text(json.dumps(
        {"conjunto": name, "partidos": [g.name for g in games], "horas": hours, "eventos": dict(n_by_cls),
         "vocabulario": vocab, "protocolo": {k: v for k, v in spec.items() if k != "anotadas"},
         "visibilidad_eventos": dict(Counter(vis.values())) if vis else None,
         "ignorados": sum(ign.values()) if ign else 0, "fugas": FUGAS.get(spec["base"], ""), "modelos": summ},
        indent=1, ensure_ascii=False))
    (out / f"{name}.md").write_text(report(name, games, vocab, hours, summ, n_by_cls, spec))
    log.info("-> %s", out / f"{name}.md")


def informe_global(out_root: Path, cifras: str) -> Path:
    """cinco_cajas.md: todas las tablas de cinco cajas, fondo y AUC de los conjuntos con resumen.json."""
    L = ["# Cinco cajas por clase y modelo: TV y amateur (2026-12-15)", ""]
    if cifras:
        L += [cifras.rstrip(), ""]
    L += ["## Método", "",
          "Generado por `scripts/benchmark/radiografia_clases.py --informe-global` a partir de "
          "`output/radiografia_clases/<conjunto>/resumen.json` (una fila por evento en `eventos.csv`). Protocolo de "
          "`radiografia.py`: candidatos ≥ 0,01, NMS suave de 12 filas, emparejamiento 1 a 1 a ±0,5 s y umbral global óptimo de "
          "cada modelo en cada conjunto (oráculo). Cada evento de la verdad cae en una sola caja:", "",
          "| Caja | Absoluta (corte 0,2, §7.38 §1) | Relativa al fondo del modelo |",
          "|---|---|---|",
          "| acierto | emparejado con un pico de su clase sobre el umbral | igual |",
          "| CONFIANZA | bajo el umbral / sin respuesta, con su clase ≥ 0,2 en ±0,5 s | bajo el umbral / sin respuesta, con su clase > L_c |",
          "| TIPO | pico sobrante de otra clase a ±0,5 s, o su clase < 0,2 y otra ≥ 0,2 | pico sobrante de otra clase, o su clase ≤ L_c y otra c' > L_c' |",
          "| INSTANTE | pico de su clase a 0,5-1,5 s (a destiempo) o absorbido por un vecino (fundido) | igual |",
          "| DETECCIÓN | ninguna clase de balón ≥ 0,2 | ninguna clase sobre su línea de fondo |", "",
          f"**Línea de fondo** L_c: percentil {FONDO_PCT:.0f} del máximo de la clase c en ±0,5 s centrado en cada fila de fondo. "
          f"Fila de fondo = fila de la caché dentro del tramo evaluado y a más de {dec(FONDO_S, 1)} s de cualquier anotación "
          "(todas las clases; en amateur también faltas, saques iniciales y córneres). En FOOTPASS se exigen además todos los "
          "fotogramas de su ventana cubiertos por el h5 táctico y con alguna caja de jugador: fuera quedan las repeticiones y "
          "primeros planos (G2), donde se ven acciones que no se vuelven a anotar, y lo que el h5 no cubre. En las verdades "
          "limpias, además, a más de 1,5 s de las ventanas de los dudosos. Las filas que quedan van en la tabla «Líneas de fondo» "
          "de cada conjunto. **AUC**: máximo de su clase en ±0,5 s en los eventos de la clase frente al mismo máximo en las filas "
          "de fondo (Mann-Whitney, empates a ½); «AUC acción», con el máximo de todas las clases de balón del modelo. AdaSpot "
          "no tiene libre directo ni gol: en sus columnas esas filas van con «—».", "",
          "Cómo leer las dos escalas: la caja relativa de CONFIANZA solo se llena donde el umbral de trabajo queda por encima de "
          "L_c; si L_c supera al umbral (p. ej. pase y conducción de `SNB_tv3`), un evento con su clase sobre la línea casi "
          "siempre acaba en acierto o en otra caja. INSTANTE y la parte de TIPO que viene de un pico sobrante son las mismas "
          "en las dos escalas.", "",
          "Middlesbrough no tiene h5 de cajas: su fondo no puede quitar las repeticiones de la retransmisión, así que su "
          "línea de fondo puede quedar alta si en ellas el modelo ve acciones sin anotar. " + NOTA_FONDO_AMATEUR + " Los anexos `_cph` repiten la verdad "
          "del usuario con el CROSS predicho contado como HIGH PASS (`--centro-como-pase-alto`), para separar ese cambio de la "
          "limpieza.", ""]
    for ds in ORDEN_GLOBAL:
        f = out_root / ds / "resumen.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        summ = r["modelos"]
        n_by_cls = Counter(r["eventos"])
        vocab = r.get("vocabulario") or list(n_by_cls)
        L += [f"## {TITULO.get(ds, ds)} — `{ds}`", "",
              f"{len(r['partidos'])} partido(s), {dec(r['horas'])} h, {miles(sum(n_by_cls.values()))} eventos"
              + (f" (ignorados por dudosos: {r['ignorados']})" if r.get("ignorados") else "")
              + ("; visibilidad: " + " · ".join(f"{G} {miles(r['visibilidad_eventos'].get(G, 0))}" for G in GRUPOS)
                 if r.get("visibilidad_eventos") else "") + ".", ""]
        if r.get("protocolo", {}).get("limpia"):
            L += [NOTA_LIMPIA, ""]
        bad = [m for m, s in summ.items() if not s["verificacion"]["ok"]]
        L += [("Verificación: coincide para todos los modelos" if not bad else f"Verificación: **NO coincide** para {bad}")
              + f" (detalle en `output/radiografia_clases/{ds}/{ds}.md` §7).", ""]
        L += secciones_cajas(ds, summ, vocab, n_by_cls, h="###")
    path = out_root / "cinco_cajas.md"
    path.write_text("\n".join(L))
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["efl_val", "pcbas", "vandalia", "la_roca"],
                    help="también vandalia_limpia y la_roca_limpia (verdad limpia, protocolo v)")
    ap.add_argument("--models", nargs="+", default=MODELS, help="los que no tengan caché en el conjunto se omiten")
    ap.add_argument("--rehacer", action="store_true", help="ignora lo intermedio en disco")
    ap.add_argument("--centro-como-pase-alto", action="store_true",
                    help="amateur: el CROSS predicho cuenta como HIGH PASS (salida en <conjunto>_cph)")
    ap.add_argument("--informe-global", action="store_true", help="escribe cinco_cajas.md con los resumen.json existentes")
    ap.add_argument("--cifras", default="", help="fichero Markdown (o - para la entrada estándar) que encabeza cinco_cajas.md")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.informe_global:
        cifras = sys.stdin.read() if a.cifras == "-" else Path(a.cifras).read_text() if a.cifras else ""
        log.info("-> %s", informe_global(a.out, cifras))
        return
    for ds in a.datasets:
        run_dataset(ds, a.models, a.rehacer, a.out, a.centro_como_pase_alto)


if __name__ == "__main__":
    main()
