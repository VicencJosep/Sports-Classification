"""Auditoría de las verdades amateur, fase 1: candidatos a error de anotación y hojas de contacto (sin GPU).

El usuario anotó a mano Vandalia (2.ª parte) y La Roca (1.ª parte) y avisa de que dejó sin anotar muchas conducciones.
Con las cachés de cinco spotters (T-DEED de producción, AdaSpot-b, AdaSpot-s, SNB_tv3 y SNB_pano1) se buscan los sitios
donde la verdad y los modelos discrepan de forma sistemática, para revisarlos a ojo antes de fiarse de las cifras amateur:

  (a) sin_puntuar: evento de la verdad cuya clase no llega a 0,2 (probabilidad cruda) a ±1 s en ninguno de los cinco
      modelos (AdaSpot no tiene FREE KICK ni GOAL: ahí deciden los tres T-DEED). Se cuenta cuántos están además por
      debajo de 0,05 en todos («ciegos») y qué modelos de apoyo (las demás cachés junto al vídeo, sin los ensembles,
      que solo combinan otras cachés) sí llegan a 0,2.
  (b) clase_discutida: evento de la verdad donde ≥ 3 de los 5 modelos tienen un pico de OTRA clase ≥ su umbral de
      trabajo a ±0,5 s y su clase está < 0,2 en todos a ±1 s (es decir, un subconjunto de (a)). No cuentan como otra
      clase las equivalencias razonables (EQUIV: pase / pase alto / centro / libre directo, tiro / gol) ni los picos que
      ya explica otro evento anotado de esa clase (o equivalente) a ±0,5 s del pico.
  (c) sin_anotar: grupos de picos (tras el NMS del protocolo, ≥ umbral de trabajo, cualquier clase) de ≥ 3 de los 5
      modelos a ±0,5 s de un pico ancla, sin ningún evento de la verdad (cualquier etiqueta, también córner, falta y
      saque de centro) a ±1 s del grupo; clase propuesta = la más votada (un voto por modelo: su pico más alto).
      Centro, fuera, bloqueo y entrada no se proponen (el usuario no los anota): se cuentan aparte.
Umbral de trabajo = umbral global óptimo del modelo en ese partido (``radiografia.best_thr`` sobre las clases comunes,
como §7.30); la verdad, el tramo y los fps son los de ``radiografia.AMATEUR`` y ``radiografia.load_dataset``.

Muestra a revisar por partido (semilla 0; lo que queda fuera se apunta en resumen.json): sin_puntuar de tiro, pase y
pase alto hasta 40 (todos los tiros primero), del resto hasta 15; clase_discutida hasta 20; sin_anotar que no sea
conducción hasta 30; y 25 conducciones sin anotar al azar para estimar cuántas faltan.

Hoja por candidato muestreado (``hojas/<id>.jpg``): 12 fotogramas de t−1,1 a t+1,1 s cada 0,2 s en rejilla 4×3 (celdas
de 600 px), tiempo relativo en cada celda (las dos centrales, −0,1 y +0,1 s, con borde amarillo) y cabecera con id,
tiempo absoluto, clase de la verdad, clase propuesta y evidencia por modelo. Búsqueda exacta por pts con PyAV: el
fotograma pedido es n = round(t · fps real) (Vandalia a 30000/1001). Si junto al vídeo está ``source.tracks.jsonl``,
``hojas/<id>_zoom.jpg`` repite los instantes con recortes 2× (medio fotograma) centrados en el balón de la pista.

Uso (contenedor):
    python -m scripts.benchmark.auditoria_gt --matches vandalia la_roca
    python -m scripts.benchmark.auditoria_gt --matches vandalia --no-sheets     # solo candidatos y recuentos
    python -m scripts.benchmark.auditoria_gt --matches vandalia --check "kick off" "throw in"   # comprobar el tiempo
Salida: output/auditoria_gt/<partido>/{candidatos.csv, muestra.csv, resumen.json, balon.npz, hojas/}
"""
from __future__ import annotations

import argparse
import csv
import heapq
import json
import logging
import re
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.benchmark.eval_gt_prf import load_cache, load_gt
from scripts.benchmark.radiografia import AMATEUR, BAS, EXCLUDED, ROOT, TOL, Pred, best_thr, load_dataset, match

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("auditoria_gt")
logging.getLogger("eval_gt_prf").setLevel(logging.ERROR)  # AdaSpot guarda 25 fps en la caché: se fuerza el real
OUT = ROOT / "output/auditoria_gt"
HOST_ROOT = "/media/dd1/Projects/Vicenç/Sports-Classification"

MAIN = ["SoccerNetBall_challenge2", "AdaSpot_big", "AdaSpot_small", "SNB_tv3", "SNB_pano1"]
SHORT = {"SoccerNetBall_challenge2": "T-DEED", "AdaSpot_big": "AdaSpot-b", "AdaSpot_small": "AdaSpot-s",
         "SNB_tv3": "SNB_tv3", "SNB_pano1": "SNB_pano1"}
ENSEMBLE = re.compile(r"^(ENS|MAX)|\+")          # combinaciones de otras cachés: no son evidencia independiente
NOT_ANNOTATED = ("CROSS", "OUT", "BALL PLAYER BLOCK", "PLAYER SUCCESSFUL TACKLE")
SEEN, BLIND = 0.2, 0.05                           # «puntúa» / «ciego»
WIN_A = 1.0                                       # ventana de la clase propia en (a) y (b)
WIN_GT_C = 1.0                                    # (c): ninguna anotación a ±1 s
WIN_OWN_FAR = 2.0                                 # pico de la clase propia algo desplazado (¿desfase de la verdad?)
MIN_MODELS = 3
SAME_MOMENT = 0.25                                # picos de otra clase del mismo modelo que se consumen con su voto
# Equivalencias razonables: sobre un evento anotado con la clave, un pico de estas clases no es «otra clase», y un
# evento anotado con la clave explica los picos de estas clases (también los eventos SoccerNet-v2 de la hoja).
EQUIV = {
    "PASS": {"HIGH PASS", "CROSS", "FREE KICK"},
    "HIGH PASS": {"PASS", "CROSS", "FREE KICK"},
    "SHOT": {"GOAL", "FREE KICK"},
    "GOAL": {"SHOT"},
    "FREE KICK": {"PASS", "HIGH PASS", "CROSS", "SHOT", "GOAL"},
    "Kick-off": {"PASS", "HIGH PASS"},
    "Corner": {"PASS", "HIGH PASS", "CROSS"},
    "Foul": {"PLAYER SUCCESSFUL TACKLE", "BALL PLAYER BLOCK"},
    "Penalty": {"SHOT", "GOAL"},
}
CAP_SP_MAIN, CAP_SP_REST, CAP_CD, CAP_SA, N_DRIVE = 40, 15, 20, 30, 25
BALL_MIN_CONF, BALL_MAX_SPEED = 0.3, 40.0           # pista de balón: confianza mínima; salto máximo para interpolar (px/fot.)
SP_MAIN = ("SHOT", "PASS", "HIGH PASS")
OFFSETS = [round(-1.1 + 0.2 * k, 1) for k in range(12)]
CELL_W, CELL_H, GAP = 600, 338, 4
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


# ----------------------------------------------------------------------------- formato
def fmt(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def rel(dt: float) -> str:
    """Desfase con signo y coma decimal: «−0,4 s», «+0,1 s»."""
    return ("−" if dt < -0.05 else "+") + fmt(abs(dt), 1) + " s"


def mmss(t: float) -> str:
    m = int(t // 60)
    return f"{m:02d}:{t - 60 * m:05.2f}"


def host(p: Path) -> str:
    return str(p).replace(str(ROOT), HOST_ROOT, 1)


# ----------------------------------------------------------------------------- modelos
def light_pred(game, model: str) -> Pred:
    """Solo probabilidades crudas (para los modelos de apoyo no hacen falta los picos)."""
    c = load_cache(game.stem.with_name(f"{game.stem.name}.tdeed.{model}.npz"), game.fps)
    q = Pred.__new__(Pred)
    q.ok, q.classes, q.stride, q.fps, q.probs, q.peaks = True, c.classes, c.stride, c.fps, c.probs, None
    return q


class Model:
    """Un modelo principal en un partido: picos del protocolo, umbral de trabajo y aciertos a ese umbral."""

    def __init__(self, game, name: str, vocab: list[str]):
        self.name, self.short = name, SHORT[name]
        self.p = Pred(game, name, False)
        if not self.p.ok:
            raise SystemExit(f"{game.name}: falta la caché de {name}")
        self.vocab = [c for c in vocab if c in self.p.classes]
        self.thr = best_thr([game], [self.p], [c for c in self.vocab if c not in EXCLUDED])
        pk = sorted((t, c, s) for c, lst in self.p.peaks.items() for t, s in lst if s >= self.thr)
        self.pk, self.pk_t = pk, np.array([x[0] for x in pk])
        self.det = {}                                  # (clase, índice en game.gt[clase]) -> emparejado a su umbral
        for c in self.vocab:
            gm, _ = match(game.gt.get(c, np.zeros(0)), [x for x in self.p.peaks.get(c, []) if x[1] >= self.thr])
            for j, i in enumerate(gm):
                self.det[(c, j)] = bool(i >= 0)

    def own(self, cls: str, t: float, half: float = WIN_A) -> float | None:
        if cls not in self.p.classes:
            return None
        return float(self.p.window_max(t, half)[self.p.classes.index(cls)])

    def peaks_near(self, t: float, half: float) -> list[tuple[float, str, float]]:
        lo, hi = np.searchsorted(self.pk_t, t - half - 1e-9), np.searchsorted(self.pk_t, t + half + 1e-9)
        return self.pk[lo:hi]


# ----------------------------------------------------------------------------- verdad
def load_truth(name: str):
    """(partido de radiografia, eventos BAS, todas las filas de la hoja en el tramo, vocabulario)."""
    games, vocab, merge_hp = load_dataset(name)
    assert not merge_hp
    game = games[0]
    rows, _ = load_gt(ROOT / AMATEUR[name][1], game.span)
    allrows = [{"t": r["t"], "cls": r["cls"], "raw": r["raw"]} for r in rows]
    events, seen = [], Counter()
    for r in allrows:
        if r["cls"] in BAS:
            r["j"] = seen[r["cls"]]
            seen[r["cls"]] += 1
            events.append(r)
    for c, v in game.gt.items():                     # mismas equivalencias que radiografia.load_dataset
        assert np.allclose(v, [e["t"] for e in events if e["cls"] == c]), c
    return game, events, allrows, vocab


def explained(cls2: str, t2: float, ev: dict | None, allrows: list[dict], rows_t: np.ndarray) -> bool:
    """¿Hay otro evento anotado de la clase del pico (o que la explique) a ±0,5 s del pico?"""
    lo, hi = np.searchsorted(rows_t, t2 - TOL - 1e-9), np.searchsorted(rows_t, t2 + TOL + 1e-9)
    for r in allrows[lo:hi]:
        if ev is not None and r is ev:
            continue
        if ev is not None and abs(r["t"] - ev["t"]) < 1e-6 and r["cls"] in ("SHOT", "GOAL") and ev["cls"] in ("SHOT", "GOAL"):
            continue                                   # el tiro derivado de un gol es el mismo evento
        if r["cls"] == cls2 or cls2 in EQUIV.get(r["cls"], ()):
            return True
    return False


def nearby_rows(t: float, allrows: list[dict], rows_t: np.ndarray, half: float, skip: dict | None = None) -> list[dict]:
    lo, hi = np.searchsorted(rows_t, t - half - 1e-9), np.searchsorted(rows_t, t + half + 1e-9)
    return [r for r in allrows[lo:hi] if r is not skip]


def majority(votes: dict[str, tuple[float, str, float]]) -> tuple[str, int]:
    """Clase más votada (empate: mayor suma de confianzas) y número de votos."""
    cnt = Counter(v[1] for v in votes.values())
    conf = Counter()
    for v in votes.values():
        conf[v[1]] += v[2]
    best = max(cnt, key=lambda c: (cnt[c], conf[c]))
    return best, cnt[best]


# ----------------------------------------------------------------------------- candidatos
def gt_candidates(game, events, allrows, models: dict[str, Model], support: dict[str, Pred]) -> tuple[list[dict], dict]:
    rows_t = np.array([r["t"] for r in allrows])
    out, stats = [], {"b_ventana_propia_0,5s": 0, "b_laxa_nadie_empareja": Counter()}
    for e in events:
        own1 = {m: v for m, mod in models.items() if (v := mod.own(e["cls"], e["t"])) is not None}
        votes = {}
        for m, mod in models.items():
            cand = [x for x in mod.peaks_near(e["t"], TOL)
                    if x[1] != e["cls"] and x[1] not in EQUIV.get(e["cls"], ())
                    and not explained(x[1], x[0], e, allrows, rows_t)]
            if cand:
                votes[m] = max(cand, key=lambda x: x[2])
        # variante laxa de (b), solo como recuento: ningún modelo lo empareja a su umbral (aunque su clase pase de 0,2)
        if len(votes) >= MIN_MODELS and not any(mod.det.get((e["cls"], e["j"]), False) for mod in models.values()):
            stats["b_laxa_nadie_empareja"][f"{e['cls']} -> {majority(votes)[0]}"] += 1
        if not own1 or max(own1.values()) >= SEEN:
            continue
        far = {}
        for m, mod in models.items():                  # su clase, aunque sea a 1-2 s (¿desfase de la anotación?)
            lst = [(t, s) for t, s in mod.p.peaks.get(e["cls"], []) if abs(t - e["t"]) <= WIN_OWN_FAR and s >= mod.thr]
            if lst:
                far[m] = max(lst, key=lambda x: x[1])
        sup = {s: float(p.window_max(e["t"], WIN_A)[p.classes.index(e["cls"])]) for s, p in support.items() if e["cls"] in p.classes}
        kind = "clase_discutida" if len(votes) >= MIN_MODELS else "sin_puntuar"
        prop, nprop = majority(votes) if votes else ("ninguna", 0)
        out.append({"kind": kind, "t": e["t"], "gt_cls": e["cls"], "gt_raw": e["raw"], "prop": prop, "n_prop": nprop,
                    "n_votes": len(votes), "votes": votes, "own1": own1, "far": far,
                    "blind": max(own1.values()) < BLIND, "sup_seen": {s: v for s, v in sup.items() if v >= SEEN}, "n_sup": len(sup),
                    "n_det": sum(models[m].det.get((e["cls"], e["j"]), False) for m in models),
                    "near": nearby_rows(e["t"], allrows, rows_t, 3.0, skip=e)})
    # cuántos más saldrían en (b) mirando la clase propia solo a ±0,5 s (en vez de ±1 s)
    for e in events:
        own05 = [v for mod in models.values() if (v := mod.own(e["cls"], e["t"], TOL)) is not None]
        own1 = [v for mod in models.values() if (v := mod.own(e["cls"], e["t"])) is not None]
        if not own05 or max(own05) >= SEEN or max(own1) < SEEN:
            continue
        n = sum(any(x[1] != e["cls"] and x[1] not in EQUIV.get(e["cls"], ()) and not explained(x[1], x[0], e, allrows, rows_t)
                    for x in mod.peaks_near(e["t"], TOL)) for mod in models.values())
        stats["b_ventana_propia_0,5s"] += n >= MIN_MODELS
    return out, stats


def clusters(models: dict[str, Model]) -> list[dict]:
    """Agrupa los picos ≥ umbral de los modelos principales: ancla = pico con más modelos a ±0,5 s (desempate: suma de
    confianzas); cada modelo vota con su pico más alto de la ventana y ese voto (y sus picos de otra clase a ±0,25 s)
    queda consumido. Se repite mientras el mejor ancla reúna ≥ 3 modelos."""
    names = list(models)
    P = sorted((t, mi, c, s) for mi, m in enumerate(names) for (t, c, s) in models[m].pk)
    T = np.array([x[0] for x in P])
    used = np.zeros(len(P), bool)

    def window(i):
        lo, hi = np.searchsorted(T, T[i] - TOL - 1e-9), np.searchsorted(T, T[i] + TOL + 1e-9)
        best = {}
        for k in range(lo, hi):
            if not used[k] and (P[k][1] not in best or P[k][3] > P[best[P[k][1]]][3]):
                best[P[k][1]] = k
        return best, (len(best), round(sum(P[k][3] for k in best.values()), 6))

    heap = [(-sc[0], -sc[1], i) for i in range(len(P)) for sc in [window(i)[1]]]
    heapq.heapify(heap)
    out = []
    while heap:
        n, s, i = heapq.heappop(heap)
        if used[i]:
            continue
        best, sc = window(i)
        if (sc[0], sc[1]) != (-n, -s):                # puntuación caducada: se vuelve a encolar
            heapq.heappush(heap, (-sc[0], -sc[1], i))
            continue
        if sc[0] < MIN_MODELS:
            break
        votes = {names[mi]: (P[k][0], P[k][2], P[k][3]) for mi, k in best.items()}
        for mi, k in best.items():
            used[k] = True
            lo, hi = np.searchsorted(T, P[k][0] - SAME_MOMENT - 1e-9), np.searchsorted(T, P[k][0] + SAME_MOMENT + 1e-9)
            for k2 in range(lo, hi):
                if P[k2][1] == mi:
                    used[k2] = True
        out.append({"t": float(np.median([v[0] for v in votes.values()])), "votes": votes})
    out.sort(key=lambda c: c["t"])
    return out


def unannotated(models: dict[str, Model], allrows: list[dict]) -> tuple[list[dict], dict]:
    rows_t = np.array([r["t"] for r in allrows])
    cl = clusters(models)
    out, stats = [], {"grupos": len(cl), "con_verdad_1s": 0}
    for c in cl:
        d = np.abs(rows_t - c["t"])
        j = int(d.argmin())
        if d[j] <= WIN_GT_C:
            stats["con_verdad_1s"] += 1
            continue
        prop, nprop = majority(c["votes"])
        out.append({"kind": "sin_anotar_excluida" if prop in NOT_ANNOTATED else "sin_anotar", "t": c["t"], "gt_cls": "—",
                    "gt_raw": "", "prop": prop, "n_prop": nprop, "n_votes": len(c["votes"]), "votes": c["votes"],
                    "n_sin_adab": len([m for m in c["votes"] if m != "AdaSpot_big"]),
                    "nearest": (allrows[j]["raw"], float(allrows[j]["t"] - c["t"])),
                    "near": nearby_rows(c["t"], allrows, rows_t, 3.0)})
    return out, stats


# ----------------------------------------------------------------------------- evidencia
def votes_txt(c: dict, ref: float) -> str:
    return ", ".join(f"{SHORT[m]} {cls} {fmt(s)} ({rel(t - ref)})" for m, (t, cls, s) in sorted(c["votes"].items(), key=lambda kv: MAIN.index(kv[0])))


def evidence(c: dict, zoom: bool) -> str:
    if c["kind"] in ("sin_puntuar", "clase_discutida"):
        own = " · ".join(f"{SHORT[m]} {fmt(v)}" for m, v in c["own1"].items())
        s = f"{c['gt_cls']} máx ±1 s: {own}"
        s += f" | otra clase ≥ umbral ±0,5 s: {votes_txt(c, c['t']) or 'ninguno'}"
        if c["far"]:
            s += " | su clase ≥ umbral a ±2 s: " + ", ".join(f"{SHORT[m]} {fmt(v)} ({rel(t - c['t'])})" for m, (t, v) in c["far"].items())
        if c["sup_seen"]:
            s += " | apoyo ≥ 0,2: " + ", ".join(f"{k} {fmt(v)}" for k, v in sorted(c["sup_seen"].items(), key=lambda kv: -kv[1])[:4])
            s += f" (+{len(c['sup_seen']) - 4})" if len(c["sup_seen"]) > 4 else ""
        else:
            s += " | apoyo ≥ 0,2: ninguno"
        s += f" | emparejado a su umbral: {c['n_det']}/5"
    else:
        s = f"picos ≥ umbral ({c['n_votes']}/5; {c['n_sin_adab']} sin AdaSpot-b): {votes_txt(c, c['t'])}"
        s += f" | anotación más cercana: {c['nearest'][0]} a {rel(c['nearest'][1])}"
    if c["near"] and c["kind"] != "sin_anotar":
        s += " | verdad a ±3 s: " + ", ".join(f"{r['raw']} {rel(r['t'] - c['t'])}" for r in c["near"][:5])
    return s + (" | zoom: sí" if zoom else "")


# ----------------------------------------------------------------------------- muestra
def allocate(counts: dict[str, int], cap: int, first=(), min_each: int = 3) -> dict[str, int]:
    """Cupo por estrato: primero todos los de `first`, luego un mínimo por estrato y el resto proporcional."""
    if sum(counts.values()) <= cap:
        return dict(counts)
    q, left = {c: 0 for c in counts}, cap
    for c in first:
        if c in counts:
            q[c] = min(counts[c], left)
            left -= q[c]
    for c in sorted(counts, key=lambda c: counts[c]):
        if c not in first and left > 0:
            add = min(counts[c], min_each, left)
            q[c] += add
            left -= add
    rest = {c: counts[c] - q[c] for c in counts}
    tot = sum(rest.values())
    if left > 0 and tot:
        raw = {c: left * rest[c] / tot for c in rest}
        for c in raw:
            q[c] += int(raw[c])
        for c in sorted(raw, key=lambda c: -(raw[c] - int(raw[c])))[:left - sum(int(v) for v in raw.values())]:
            q[c] += 1
    return q


def sample(cands: list[dict]) -> tuple[list[dict], dict]:
    """Marca c['muestra'] y devuelve (muestra, lo que queda fuera por estrato)."""
    plan, dropped = [], {}

    def take(group: list[dict], key, cap, first=(), min_each=3, label=""):
        strata = {}
        for c in group:
            strata.setdefault(key(c), []).append(c)
        q = allocate({k: len(v) for k, v in strata.items()}, cap, first, min_each)
        for k, v in sorted(strata.items()):
            idx = np.random.default_rng(0).choice(len(v), q[k], replace=False) if q[k] < len(v) else range(len(v))
            for i in idx:
                v[i]["muestra"] = True
            if q[k] < len(v):
                dropped[f"{label} {k}"] = f"{len(v) - q[k]} de {len(v)} fuera (muestra aleatoria, semilla 0)"

    sp = [c for c in cands if c["kind"] == "sin_puntuar"]
    take([c for c in sp if c["gt_cls"] in SP_MAIN], lambda c: c["gt_cls"], CAP_SP_MAIN, ("SHOT",), 5, "sin_puntuar")
    take([c for c in sp if c["gt_cls"] not in SP_MAIN], lambda c: c["gt_cls"], CAP_SP_REST, ("GOAL",), 3, "sin_puntuar")
    take([c for c in cands if c["kind"] == "clase_discutida"], lambda c: "todas", CAP_CD, (), 0, "clase_discutida")
    sa = [c for c in cands if c["kind"] == "sin_anotar"]
    take([c for c in sa if c["prop"] != "DRIVE"], lambda c: c["prop"], CAP_SA, ("SHOT", "GOAL"), 3, "sin_anotar")
    take([c for c in sa if c["prop"] == "DRIVE"], lambda c: c["prop"], N_DRIVE, (), 0, "sin_anotar")
    ex = Counter(c["prop"] for c in cands if c["kind"] == "sin_anotar_excluida")
    if ex:
        dropped["sin_anotar de clases que el usuario no anota"] = ", ".join(f"{k} {v}" for k, v in ex.most_common()) + " (fuera por definición)"
    plan = [c for c in cands if c.get("muestra")]
    return plan, dropped


# ----------------------------------------------------------------------------- vídeo y balón
class Video:
    """Fotogramas exactos por número (pts · fps real) con PyAV."""

    def __init__(self, path: Path, threads: int = 4):
        import av
        self.c = av.open(str(path))
        self.vs = self.c.streams.video[0]
        self.vs.thread_type = "AUTO"
        self.vs.codec_context.thread_count = threads
        self.fps = float(self.vs.average_rate)
        self.n_frames = int(self.vs.frames)
        self.size = (self.vs.codec_context.width, self.vs.codec_context.height)

    def index(self, t: float) -> int:
        return int(round(t * self.fps))

    def grab(self, frames: list[int]) -> dict:
        want, first, last = set(frames), min(frames), max(frames)
        back, got = 1.0, {}
        for _ in range(5):
            self.c.seek(max(int((first / self.fps - back) / self.vs.time_base), 0), stream=self.vs, backward=True, any_frame=False)
            got, n0 = {}, None
            for fr in self.c.decode(self.vs):
                if fr.pts is None:
                    continue
                n = int(round(fr.time * self.fps))
                n0 = n if n0 is None else n0
                if n in want and n not in got:
                    got[n] = fr.to_image()
                if n >= last:
                    break
            if n0 is not None and n0 <= first:
                return got
            back *= 3
        log.warning("búsqueda inexacta cerca del fotograma %d", first)
        return got


def load_ball(video: Path, n_frames: int, cache: Path):
    """Centro y confianza del balón por fotograma desde ``<vídeo>.tracks.jsonl`` (solo el campo «ball»)."""
    path = video.with_name(video.stem + ".tracks.jsonl")
    if not path.exists():
        return None
    if cache.exists():
        z = np.load(cache)
        return z["xy"], z["conf"]
    xy = np.full((n_frames, 2), np.nan, np.float32)
    conf = np.zeros(n_frames, np.float32)
    with open(path, "rb") as f:
        for line in f:
            k = line.rfind(b'"ball": ')
            tail = line[k + 8:].strip() if k >= 0 else b"null"
            if tail.startswith(b"null"):
                continue
            i = int(line[14:line.index(b",", 14)])     # '{"frame_idx": N, ...'
            d = json.loads(tail[:-1])                  # sin la llave que cierra la línea
            if 0 <= i < n_frames:
                xy[i] = d["center_xy"]
                conf[i] = d.get("confidence") or 0.0
    np.savez_compressed(cache, xy=xy, conf=conf)
    return xy, conf


def ball_at(ball, valid: np.ndarray, n: int, gap: int = 15, hold: int = 15):
    """(x, y, origen) del balón en el fotograma n con las detecciones fiables (`valid`): detectado; interpolado entre
    detecciones a ≤ 0,5 s si el salto es verosímil (≤ BALL_MAX_SPEED px por fotograma); o el más cercano a ≤ 0,5 s."""
    xy, _ = ball
    k = int(np.searchsorted(valid, n))
    prv = valid[k - 1] if k > 0 else None
    nxt = valid[k] if k < len(valid) else None
    if nxt is not None and nxt == n:
        return float(xy[n, 0]), float(xy[n, 1]), "balón"
    if (prv is not None and nxt is not None and n - prv <= gap and nxt - n <= gap
            and np.linalg.norm(xy[nxt] - xy[prv]) / (nxt - prv) <= BALL_MAX_SPEED):
        a = (n - prv) / (nxt - prv)
        q = (1 - a) * xy[prv] + a * xy[nxt]
        return float(q[0]), float(q[1]), "interp."
    near = [x for x in (prv, nxt) if x is not None and abs(x - n) <= hold]
    if near:
        x = min(near, key=lambda x: abs(x - n))
        return float(xy[x, 0]), float(xy[x, 1]), f"a {abs(x - n)} fot."
    return None


# ----------------------------------------------------------------------------- hojas
class Sheets:
    def __init__(self, video: Video, ball):
        from PIL import ImageFont
        self.v, self.ball = video, ball
        self.valid = (np.flatnonzero(~np.isnan(ball[0][:, 0]) & (ball[1] >= BALL_MIN_CONF)) if ball is not None else None)
        self.f_title = ImageFont.truetype(FONT_B, 30)
        self.f_text = ImageFont.truetype(FONT, 22)
        self.f_cell = ImageFont.truetype(FONT_B, 28)

    def _wrap(self, draw, text: str, font, width: int) -> list[str]:
        """Corta por « · » y, si un trozo no cabe solo, por palabras."""
        out, cur = [], ""
        for part in text.split(" · "):
            nxt = part if not cur else cur + " · " + part
            if draw.textlength(nxt, font=font) <= width:
                cur = nxt
                continue
            if cur:
                out.append(cur)
            cur = "    " + part if out or cur else part
            while draw.textlength(cur, font=font) > width and " " in cur.strip():
                words, line = cur.split(" "), ""
                for i, w in enumerate(words):
                    if line and draw.textlength(line + " " + w, font=font) > width:
                        out.append(line)
                        cur = "    " + " ".join(words[i:])
                        break
                    line = w if not line else line + " " + w
                else:
                    break
        return out + [cur]

    def _compose(self, cells, labels, header: list[tuple[str, object]], marks=None):
        from PIL import Image, ImageDraw
        W = 4 * CELL_W + 3 * GAP
        probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
        lines = [(ln, f) for txt, f in header for ln in self._wrap(probe, txt, f, W - 24)]
        hh = 16 + sum(f.size + 10 for _, f in lines)
        img = Image.new("RGB", (W, hh + 3 * CELL_H + 2 * GAP), (24, 24, 24))
        d = ImageDraw.Draw(img)
        y = 10
        for ln, f in lines:
            d.text((12, y), ln, font=f, fill=(255, 255, 255) if f is self.f_title else (215, 215, 215))
            y += f.size + 10
        for k, (cell, lab) in enumerate(zip(cells, labels)):
            x0, y0 = (k % 4) * (CELL_W + GAP), hh + (k // 4) * (CELL_H + GAP)
            if cell is None:
                d.rectangle([x0, y0, x0 + CELL_W - 1, y0 + CELL_H - 1], fill=(60, 0, 0))
            else:
                img.paste(cell, (x0, y0))
            if marks and marks[k] is not None:
                mx, my = x0 + marks[k][0], y0 + marks[k][1]
                d.ellipse([mx - 22, my - 22, mx + 22, my + 22], outline=(255, 60, 60), width=3)
            centre = abs(OFFSETS[k]) < 0.15
            tw = d.textlength(lab, font=self.f_cell)
            d.rectangle([x0, y0, x0 + tw + 16, y0 + 40], fill=(0, 0, 0))
            d.text((x0 + 8, y0 + 5), lab, font=self.f_cell, fill=(255, 220, 0) if centre else (255, 255, 255))
            if centre:
                d.rectangle([x0, y0, x0 + CELL_W - 1, y0 + CELL_H - 1], outline=(255, 220, 0), width=4)
        return img

    def render(self, t: float, header: list[tuple[str, object]], out: Path, zoom: bool) -> bool:
        from PIL import Image
        frames = [self.v.index(t + o) for o in OFFSETS]
        got = self.v.grab(frames)
        cells = [got[n].resize((CELL_W, CELL_H), Image.Resampling.BILINEAR) if n in got else None for n in frames]
        labels = [rel(o) for o in OFFSETS]
        self._compose(cells, labels, header).save(out, quality=85)
        if not zoom or self.ball is None:
            return False
        W, H = self.v.size
        cw, ch = W // 2, H // 2                       # medio fotograma -> 2× respecto a la hoja normal
        pos = [ball_at(self.ball, self.valid, n) for n in frames]
        have = [k for k, p in enumerate(pos) if p is not None]
        if not have:                                   # ningún instante con balón: la detección fiable más cercana a ±3 s
            n_mid = self.v.index(t)
            k = int(np.searchsorted(self.valid, n_mid))
            near = [x for x in self.valid[max(k - 1, 0):k + 1] if abs(int(x) - n_mid) <= 3 * self.v.fps]
            x = min(near, key=lambda x: abs(int(x) - n_mid)) if near else None
            far = (float(self.ball[0][x, 0]), float(self.ball[0][x, 1])) if x is not None else (W / 2, H / 2)
        zc, zl, marks = [], [], []
        for k, (o, n, p) in enumerate(zip(OFFSETS, frames, pos)):
            # sin balón en este instante: se recorta donde estaba en el instante más próximo que sí lo tiene
            src = p if p is not None else pos[min(have, key=lambda j: abs(j - k))] if have else far
            cx, cy = min(max(src[0], cw / 2), W - cw / 2), min(max(src[1], ch / 2), H - ch / 2)
            x0, y0 = int(round(cx - cw / 2)), int(round(cy - ch / 2))
            zc.append(got[n].crop((x0, y0, x0 + cw, y0 + ch)).resize((CELL_W, CELL_H), Image.Resampling.BILINEAR) if n in got else None)
            # círculo solo con posición fresca; una detección más lejana (cámara en movimiento) solo centra el recorte
            fresh = p is not None and (p[2] in ("balón", "interp.") or int(p[2].split()[1]) <= 3)
            marks.append(((p[0] - x0) * CELL_W / cw, (p[1] - y0) * CELL_H / ch) if fresh else None)
            zl.append(f"{rel(o)} · {(p[2] if fresh else '≈ ' + p[2]) if p else 'sin balón'}")
        zh = header[:1] + [("zoom 2× (medio fotograma) centrado en el balón de source.tracks.jsonl (detecciones ≥ 0,3) · círculo rojo = "
                            "balón detectado, interpolado o a ≤ 3 fotogramas · «≈ a N fot.» = sin círculo, recorte centrado en la detección "
                            "más cercana (N fotogramas, ≤ 0,5 s) · «sin balón» = recorte centrado donde estaba en el instante más próximo con balón",
                            self.f_text)]
        self._compose(zc, zl, zh, marks).save(out.with_name(out.stem + "_zoom.jpg"), quality=85)
        return True


def header_for(c: dict, sh: Sheets) -> list[tuple[str, object]]:
    gt = f"{c['gt_cls']} («{c['gt_raw']}»)" if c["gt_raw"] else "— (nada anotado a ±1 s)"
    prop = c["prop"] + (f" ({c['n_prop']}/5)" if c["n_prop"] else "")
    h = [(f"{c['id']}  ·  {mmss(c['t'])} ({fmt(c['t'])} s)  ·  verdad: {gt}  ·  propuesta: {prop}", sh.f_title)]
    if c["kind"] in ("sin_puntuar", "clase_discutida"):
        h.append((f"{c['kind']} · {c['gt_cls']} máx. a ±1 s: " + " · ".join(f"{SHORT[m]} {fmt(v)}" for m, v in c["own1"].items())
                  + f" · emparejado a su umbral por {c['n_det']}/5 · modelos de apoyo ≥ 0,2: {len(c['sup_seen'])}/{c['n_sup']}", sh.f_text))
        h.append(("otra clase ≥ umbral a ±0,5 s: " + (votes_txt(c, c["t"]).replace(", ", " · ") or "ninguno")
                  + (" · su clase ≥ umbral a ±2 s: " + " · ".join(f"{SHORT[m]} {fmt(v)} ({rel(t - c['t'])})" for m, (t, v) in c["far"].items())
                     if c["far"] else ""), sh.f_text))
    else:
        h.append((f"{c['kind']} · picos ≥ umbral de trabajo de {c['n_votes']}/5 modelos: " + votes_txt(c, c["t"]).replace(", ", " · "), sh.f_text))
    near = " · ".join(f"{r['raw']} {rel(r['t'] - c['t'])}" for r in c["near"]) or "nada"
    h.append((f"verdad a ±3 s: {near}", sh.f_text))
    return h


# ----------------------------------------------------------------------------- partido
def run_match(name: str, sheets: bool, check: list[str]) -> dict:
    out = OUT / name
    (out / "hojas").mkdir(parents=True, exist_ok=True)
    game, events, allrows, vocab = load_truth(name)
    log.info("%s: %d filas de verdad en el tramo %s (%d de clases BAS)", name, len(allrows), game.span, len(events))
    models = {m: Model(game, m, vocab) for m in MAIN}
    for m, mod in models.items():
        prev = ROOT / "output/radiografia" / name / f"{m}.json"
        if prev.exists() and abs(json.loads(prev.read_text())["thr"] - mod.thr) > 1e-6:
            log.warning("%s %s: umbral %.2f distinto del de la radiografía", name, m, mod.thr)
    caches = sorted(p.name.split(".tdeed.", 1)[1][:-4] for p in game.stem.parent.glob(f"{game.stem.name}.tdeed.*.npz"))
    sup_names = [m for m in caches if m not in MAIN and not ENSEMBLE.search(m)]
    support = {m: light_pred(game, m) for m in sup_names}
    log.info("%s: umbrales de trabajo %s; %d modelos de apoyo", name, {SHORT[m]: mod.thr for m, mod in models.items()}, len(support))

    gtc, st_b = gt_candidates(game, events, allrows, models, support)
    sac, st_c = unannotated(models, allrows)
    cands = gtc + sac
    prefix = {"sin_puntuar": "sp", "clase_discutida": "cd", "sin_anotar": "sa", "sin_anotar_excluida": "sx"}
    for kind, p in prefix.items():
        for k, c in enumerate(sorted((c for c in cands if c["kind"] == kind), key=lambda c: c["t"]), 1):
            c["id"] = f"{name}-{p}-{k:03d}"
    cands.sort(key=lambda c: (list(prefix).index(c["kind"]), c["t"]))
    plan, dropped = sample(cands)
    has_ball = game.stem.with_name(game.stem.name + ".tracks.jsonl").exists()

    # --- hojas
    if sheets or check:
        video = Video(game.stem.with_suffix(".mp4"))
        if abs(video.fps - (game.fps or video.fps)) > 0.01:
            log.warning("%s: fps del vídeo %.4f y de AMATEUR %.4f", name, video.fps, game.fps)
        ball = load_ball(game.stem.with_suffix(".mp4"), video.n_frames, out / "balon.npz") if has_ball else None
        sh = Sheets(video, ball)
        for lab in check:
            for k, r in enumerate([r for r in allrows if r["raw"] == lab][:2]):
                c = {"id": f"{name}-comprobacion-{lab.replace(' ', '_')}-{k + 1}", "t": r["t"], "gt_cls": r["cls"], "gt_raw": r["raw"],
                     "prop": "—", "n_prop": 0, "kind": "comprobación", "votes": {}, "n_votes": 0,
                     "near": nearby_rows(r["t"], allrows, np.array([x["t"] for x in allrows]), 3.0, skip=r)}
                hdr = [(f"{c['id']}  ·  {mmss(r['t'])} ({fmt(r['t'])} s)  ·  verdad: «{lab}»  ·  fotograma {video.index(r['t'])} a {video.fps:.5f} fps", sh.f_title),
                       ("verdad a ±3 s: " + (" · ".join(f"{x['raw']} {rel(x['t'] - r['t'])}" for x in c["near"]) or "nada"), sh.f_text)]
                sh.render(r["t"], hdr, out / "hojas" / f"_{c['id']}.jpg", has_ball)
                log.info("comprobación: %s", out / "hojas" / f"_{c['id']}.jpg")
        if sheets:
            for i, c in enumerate(sorted(plan, key=lambda c: c["t"]), 1):
                path = out / "hojas" / f"{c['id']}.jpg"
                c["zoom"] = sh.render(c["t"], header_for(c, sh), path, has_ball)
                c["sheet"] = host(path)
                if i % 20 == 0:
                    log.info("%s: %d/%d hojas", name, i, len(plan))

    # --- ficheros
    fields = ["id", "tipo", "t_s", "mm:ss", "clase_verdad", "etiqueta_verdad", "clase_propuesta", "votos_propuesta", "modelos_otra_clase",
              "ciego_en_todos", "apoyo_ve", "emparejado_por", "evidencia", "en_muestra", "hoja"] + [f"{SHORT[m]}_clase_verdad_1s" for m in MAIN]
    for fn, lst in (("candidatos.csv", cands), ("muestra.csv", sorted(plan, key=lambda c: c["id"]))):
        with open(out / fn, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(fields)
            for c in lst:
                w.writerow([c["id"], c["kind"], f"{c['t']:.2f}", mmss(c["t"]), c["gt_cls"], c["gt_raw"], c["prop"], c["n_prop"], c["n_votes"],
                            "sí" if c.get("blind") else "", ";".join(sorted(c.get("sup_seen", {}))), c.get("n_det", ""),
                            evidence(c, c.get("zoom", False)), "sí" if c.get("muestra") else "", c.get("sheet", "")]
                           + [f"{c['own1'][m]:.3f}" if m in c.get("own1", {}) else "" for m in MAIN])
    sp_all = [c for c in gtc]                         # (a) = sin_puntuar ∪ clase_discutida (b ⊂ a)
    summary = {
        "partido": name, "tramo_s": list(game.span), "fps": game.fps, "modelos": {SHORT[m]: m for m in MAIN},
        "umbral_trabajo": {SHORT[m]: mod.thr for m, mod in models.items()}, "modelos_apoyo": sup_names,
        "verdad_filas": dict(Counter(r["raw"] for r in allrows).most_common()),
        "verdad_bas": dict(Counter(e["cls"] for e in events).most_common()),
        "a_sin_puntuar": {"total": len(sp_all), "por_clase": dict(Counter(c["gt_cls"] for c in sp_all).most_common()),
                          "ciegos_en_todos": dict(Counter(c["gt_cls"] for c in sp_all if c["blind"]).most_common()),
                          "visto_por_apoyo": dict(Counter(c["gt_cls"] for c in sp_all if c["sup_seen"]).most_common()),
                          "emparejado_por_alguno_a_su_umbral": dict(Counter(c["gt_cls"] for c in sp_all if c["n_det"]).most_common()),
                          "su_clase_a_1-2s_en_3+": dict(Counter(c["gt_cls"] for c in sp_all if len(c["far"]) >= MIN_MODELS).most_common()),
                          "por_clase_total_verdad": {k: sum(e["cls"] == k for e in events) for k in Counter(c["gt_cls"] for c in sp_all)}},
        "b_clase_discutida": {"total": sum(c["kind"] == "clase_discutida" for c in gtc),
                              "verdad_a_propuesta": dict(Counter(f"{c['gt_cls']} -> {c['prop']}" for c in gtc if c["kind"] == "clase_discutida").most_common()),
                              "extra_con_clase_propia_a_0,5s": st_b["b_ventana_propia_0,5s"],
                              "laxa_nadie_empareja_a_su_umbral": dict(st_b["b_laxa_nadie_empareja"].most_common())},
        "c_sin_anotar": {"grupos_3+_modelos": st_c["grupos"], "con_verdad_a_1s": st_c["con_verdad_1s"],
                         "sin_verdad": len(sac), "por_clase_propuesta": dict(Counter(c["prop"] for c in sac if c["kind"] == "sin_anotar").most_common()),
                         "excluidas_por_clase": dict(Counter(c["prop"] for c in sac if c["kind"] == "sin_anotar_excluida").most_common()),
                         "con_3+_sin_AdaSpot-b": dict(Counter(c["prop"] for c in sac if c["n_sin_adab"] >= MIN_MODELS).most_common())},
        "muestra": dict(Counter(f"{c['kind']} {c['gt_cls'] if c['kind'] == 'sin_puntuar' else c['prop'] if c['kind'] == 'sin_anotar' else ''}".strip() for c in plan).most_common()),
        "fuera_de_muestra": dropped, "pista_balon": has_ball,
    }
    (out / "resumen.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    log.info("%s: %d candidatos (%s), %d en la muestra -> %s", name, len(cands), dict(Counter(c["kind"] for c in cands)), len(plan), out)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matches", nargs="+", default=["vandalia", "la_roca"], choices=sorted(AMATEUR))
    ap.add_argument("--no-sheets", action="store_true", help="solo candidatos, muestra y recuentos")
    ap.add_argument("--check", nargs="*", default=[], help="etiquetas de la hoja (p. ej. «kick off») para hojas de comprobación")
    a = ap.parse_args()
    for m in a.matches:
        run_match(m, not a.no_sheets, a.check)


if __name__ == "__main__":
    main()
