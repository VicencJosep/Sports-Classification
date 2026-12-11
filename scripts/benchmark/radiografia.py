"""Radiografía de los spotters (T-DEED, AdaSpot y sus afinados) sobre las cachés ya puntuadas, sin GPU.

Para cada modelo y conjunto responde, con cifras, a «qué falla exactamente»:
  1. Punto de trabajo: umbral global óptimo (F1 micro, clases comunes) y P / R / F1 por clase; umbral óptimo por clase.
  2. Anatomía de los fallos (FN): otra clase · fundido · a destiempo · bajo el umbral · sin respuesta; y, para los dos últimos,
     la evidencia cruda de la clase correcta en ±0,5 s (ciego < 0,05 · tenue 0,05-0,2 · visto ≥ 0,2).
  3. Anatomía de los sobrantes (FP): otra clase · a destiempo · duplicado · sobre otro evento · sin evento (y de estos, cuántos
     están a > 1,5 s de cualquier evento anotado: «fantasma»); falsos por hora.
  4. Detectar frente a clasificar: curva «cualquier acción» (máximo por fila) → P / R / F1 de la detección sin mirar la clase;
     acierto de clase sobre los eventos detectados y matriz de confusión (verdad × clase ganadora en ±0,5 s).
  5. Tiempo: desplazamiento con signo de los aciertos (sesgo), |Δt| mediano y p90, y recall a tolerancias 0,2 / 0,5 / 1 / 2 s.
  6. Calibración: precisión de los picos por tramo de confianza (¿se traslada el umbral entre conjuntos?).
  7. Densidad: recall según cuántos eventos anotados hay a ±2 s (secuencias densas).
  8. Por partido: F1 al umbral global y umbral óptimo de cada partido (estabilidad).
  9. Entre modelos: cuántos eventos detecta cada número de modelos; lista de los que no ve ninguno (`*_dificiles.csv`).

Verdades: EFL (Labels-ball), FOOTPASS val (pase alto fundido en pase; 8 clases), SoccerTrack v2 valid (vista vcam796vl1),
y las verdades amateur del visor (Vandalia, La Roca, Mallorca, Espanyol; tramos y fps de §7.26). Post-proceso del mAP oficial
(candidatos ≥ 0,01, NMS suave de 12 filas; `eval_gt_prf.peaks`) y emparejamiento 1 a 1 greedy por confianza a ±0,5 s.

Uso (contenedor):
    python -m scripts.benchmark.radiografia --dataset pcbas --models SoccerNetBall_challenge2 SNB_tv3 AdaSpot_big AdaSpot_big_tv1
    python -m scripts.benchmark.radiografia --dataset efl_val --models SoccerNetBall_challenge2 SNB_tv3 SNB_tv3L
    python -m scripts.benchmark.radiografia --dataset vandalia --models SoccerNetBall_challenge2 SNB_tv3 SNB_pano1 AdaSpot_small_adabn
Salida: output/radiografia/<dataset>/{<dataset>.md, <modelo>.json, <dataset>_dificiles.csv}.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.benchmark.eval_bas import (LABELS_ROOT, OUT_ROOT_PCBAS, OUT_ROOT_ST2, PCBAS_CLASSES, TDEED_DIR,
                                        merge_high_pass, pcbas_games, st2_games, tdeed_eval_classes)
from scripts.benchmark.eval_gt_prf import load_cache, load_gt, peaks
from scripts.benchmark.eval_prf import prf

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("radiografia")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output/radiografia"
BAS = tdeed_eval_classes()
EXCLUDED = {"FREE KICK", "GOAL"}
TOL = 0.5
GRID = np.round(np.concatenate([[0.02, 0.03], np.arange(0.05, 0.96, 0.05)]), 2)
CONF_BINS = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.01]
FN_KINDS = ("otra clase", "fundido", "a destiempo", "bajo el umbral", "sin respuesta")
FP_KINDS = ("otra clase", "a destiempo", "duplicado", "sobre otro evento", "sin evento")

AMATEUR = {  # nombre: (vídeo, verdad, tramo s, fps forzado)
    "vandalia": ("backend/storage/videos/44ce7cc16ec49134/source.mp4",
                 "backend/storage/outputs/3905c2d4ba0500a8/full/review/ground_truth_00m00-91m23.csv", (2762, 5484), 29.97002997),
    "la_roca": ("backend/storage/videos/95cc859503cca46f/source.mp4",
                "backend/storage/outputs/1282a31e4856133b/full/review/ground_truth_00m00-107m26.csv", (194, 3193), 30.0),
    "mallorca": ("backend/storage/videos/8e759934bde2156e/source.mp4",
                 "backend/storage/outputs/433f62c92b727870/full/review/ground_truth_00m00-99m35.csv", (2865, 5975), None),
    "espanyol": ("backend/storage/videos/f0926c19277b28db/source.mp4",
                 "backend/storage/outputs/f2c9315d3394c6ee/full/review/ground_truth_00m00-136m15.csv", (1118, 4052), 30.0),
}


# ----------------------------------------------------------------------------- conjuntos
class Game:
    def __init__(self, name, stem: Path, gt: list[tuple[float, str]], span, fps=None):
        self.name, self.stem, self.span, self.fps = name, stem, span, fps
        self.gt = defaultdict(list)
        for t, c in gt:
            self.gt[c].append(t)
        self.gt = {c: np.array(sorted(v)) for c, v in self.gt.items()}


def labels_ball(path: Path) -> list[tuple[float, str]]:
    return [(float(a["position"]) / 1000.0, a["label"]) for a in json.loads(path.read_text())["annotations"]]


def load_dataset(name: str) -> tuple[list[Game], list[str], bool]:
    """(partidos, vocabulario evaluado, fundir pase alto)."""
    if name.startswith("efl_"):
        split = name.split("_", 1)[1]
        names = [g["video"] for g in json.loads((TDEED_DIR / "data/soccernetball" / f"{split}.json").read_text())]
        games = []
        for g in names:
            gt = labels_ball(LABELS_ROOT / g / "Labels-ball.json")
            games.append(Game(g.split(" - ", 1)[1][:22], LABELS_ROOT / g / "720p", gt, (0.0, max(t for t, _ in gt) + 5)))
        return games, BAS, False
    if name == "pcbas":
        games = []
        for g, stem in pcbas_games("val"):
            gt = labels_ball(OUT_ROOT_PCBAS / "labels" / g / "Labels-ball.json")
            games.append(Game(g, stem, gt, (0.0, max(t for t, _ in gt) + 5)))
        return games, list(PCBAS_CLASSES.values()), True
    if name.startswith("st2"):
        matches = name.split("_")[1:] or ["117093", "132877"]
        games = []
        for g, stem in st2_games(matches, "vcam796vl1"):
            gt = labels_ball(OUT_ROOT_ST2 / "labels" / g / "Labels-ball.json")
            if gt:
                games.append(Game(g, stem, gt, (0.0, max(t for t, _ in gt) + 5)))
        cnt = Counter(c for g in games for c, v in g.gt.items() for _ in v)
        return games, [c for c in BAS if cnt[c] >= 10], False
    if name in AMATEUR:
        video, gt_path, span, fps = AMATEUR[name]
        rows, span = load_gt(ROOT / gt_path, span)
        gt = [(r["t"], r["cls"]) for r in rows if r["cls"] in BAS]
        g = Game(name, (ROOT / video).with_suffix(""), gt, span, fps)
        return [g], [c for c in BAS if c in g.gt], False
    raise SystemExit(f"conjunto desconocido: {name}")


# ----------------------------------------------------------------------------- predicciones
class Pred:
    """Picos y probabilidades crudas de un modelo en un partido."""

    def __init__(self, game: Game, model: str, merge_hp: bool):
        self.ok = False
        path = game.stem.with_name(f"{game.stem.name}.tdeed.{model}.npz")
        if not path.exists():
            return
        c = load_cache(path, game.fps)
        probs = merge_high_pass(c.probs, tuple(c.classes)) if merge_hp and "HIGH PASS" in c.classes else c.probs
        self.classes, self.stride, self.fps = c.classes, c.stride, c.fps
        self.probs = probs
        self.peaks = peaks(probs, c.classes, c.stride, c.fps, game.span)  # cls -> [(t, conf)]
        self.ok = True

    def row(self, t: float) -> int:
        return int(round(t * self.fps / self.stride))

    def window_max(self, t: float, half_s: float = TOL) -> np.ndarray:
        """Máximo por clase de las probabilidades crudas en ±half_s alrededor de t (vector por columna)."""
        w = int(round(half_s * self.fps / self.stride))
        r = self.row(t)
        lo, hi = max(r - w, 0), min(r + w + 1, len(self.probs))
        return self.probs[lo:hi].max(0) if hi > lo else np.zeros(self.probs.shape[1], np.float32)

    def any_peaks(self, vocab: list[str], span) -> list[tuple[float, float, str]]:
        """Picos de la curva «cualquier acción» (máximo sobre el vocabulario): [(t, conf, clase ganadora en el pico)]."""
        cols = [self.classes.index(c) for c in vocab if c in self.classes]
        m = self.probs[:, cols].max(1)
        two = np.stack([1 - m, m], 1)
        pk = peaks(two, ["background", "ANY"], self.stride, self.fps, span).get("ANY", [])
        out = []
        for t, s in pk:
            r = self.row(t)
            lo, hi = max(r - 1, 0), min(r + 2, len(self.probs))
            win = self.probs[lo:hi][:, cols].max(0)
            out.append((t, s, vocab[int(win.argmax())] if len(cols) else ""))
        return out


def match(gt_t: np.ndarray, pred: list[tuple[float, float]], tol: float = TOL):
    """Greedy por confianza, 1 a 1. Devuelve (gt_match: índice del pico o -1 por GT, pred_match: índice del GT o -1 por pico)."""
    order = sorted(range(len(pred)), key=lambda i: -pred[i][1])
    gm = np.full(len(gt_t), -1, int)
    pm = np.full(len(pred), -1, int)
    if not len(gt_t):
        return gm, pm
    for i in order:
        d = np.abs(gt_t - pred[i][0]).astype(float)
        d[gm >= 0] = np.inf
        j = int(np.argmin(d))
        if d[j] <= tol:
            gm[j] = i
            pm[i] = j
    return gm, pm


def counts_at(games, preds, vocab, thr, tol=TOL):
    out = {c: [0, 0, 0] for c in vocab}
    for g, p in zip(games, preds):
        for c in vocab:
            pk = [x for x in p.peaks.get(c, []) if x[1] >= thr]
            gm, pm = match(g.gt.get(c, np.zeros(0)), pk, tol)
            out[c][0] += int((gm >= 0).sum()); out[c][1] += int((pm < 0).sum()); out[c][2] += int((gm < 0).sum())
    return out


def micro_f1(cnt, classes):
    tp, fp, fn = (sum(cnt[c][i] for c in classes if c in cnt) for i in range(3))
    return prf(tp, fp, fn)


def best_thr(games, preds, classes, tol=TOL):
    return float(max(GRID, key=lambda t: micro_f1(counts_at(games, preds, classes, t, tol), classes)[2]))


# ----------------------------------------------------------------------------- análisis
def analyse(model: str, games: list[Game], vocab: list[str], merge_hp: bool, hours: float) -> dict | None:
    preds = [Pred(g, model, merge_hp) for g in games]
    if not all(p.ok for p in preds):
        log.warning("%s: faltan cachés en %s", model, [g.name for g, p in zip(games, preds) if not p.ok])
        return None
    vocab_m = [c for c in vocab if c in preds[0].classes]  # AdaSpot no tiene FREE KICK ni GOAL
    common = [c for c in vocab_m if c not in EXCLUDED]
    thr = best_thr(games, preds, common)
    cnt = counts_at(games, preds, vocab_m, thr)
    res = {"model": model, "thr": thr, "classes": vocab_m, "common": common, "gt": {c: int(sum(len(g.gt.get(c, [])) for g in games)) for c in vocab_m},
           "micro": micro_f1(cnt, common), "per_class": {}, "fn": {}, "fp": {}, "evidence": {}, "confusion": {},
           "timing": {}, "calib": {}, "density": {}, "games": {}, "any": {}, "detected": {}}
    macro = []
    for c in vocab_m:
        tp, fp, fn = cnt[c]
        p, r, f = prf(tp, fp, fn)
        own = float(max(GRID, key=lambda t: micro_f1(counts_at(games, preds, [c], t), [c])[2]))
        cnt_own = counts_at(games, preds, [c], own)[c]
        res["per_class"][c] = {"tp": tp, "fp": fp, "fn": fn, "p": p, "r": r, "f1": f, "fp_h": fp / hours,
                               "thr_own": own, "f1_own": prf(*cnt_own)[2], "p_own": prf(*cnt_own)[0], "r_own": prf(*cnt_own)[1]}
        if c in common and res["gt"][c]:
            macro.append(f)
    res["macro"] = float(np.mean(macro)) if macro else 0.0

    # --- taxonomía de FN y FP, evidencia, confusión, tiempo, densidad, por partido, detección
    fn_kind = {c: Counter() for c in vocab_m}; fp_kind = {c: Counter() for c in vocab_m}
    evid = {c: Counter() for c in vocab_m}  # evidencia de la clase correcta en ±0,5 s para TODOS los eventos
    evid_fn = {c: Counter() for c in vocab_m}  # solo para los no detectados
    conf = {c: Counter() for c in vocab_m}  # clase ganadora (máximo en ±0,5 s entre las clases del vocabulario)
    dts = {c: [] for c in vocab_m}
    dens_hit = Counter(); dens_tot = Counter()
    calib_hit = np.zeros(len(CONF_BINS) - 1); calib_n = np.zeros(len(CONF_BINS) - 1)
    rec_tol = {}
    detected_flags = []  # (game, t, cls, detectado, evidencia)
    for g, p in zip(games, preds):
        cols = {c: p.classes.index(c) for c in vocab_m}
        all_gt = np.array(sorted(t for c in vocab_m for t in g.gt.get(c, [])))
        # emparejamiento al umbral por clase
        matched_gt = {}; matched_pk = {}
        for c in vocab_m:
            pk = [x for x in p.peaks.get(c, []) if x[1] >= thr]
            gm, pm = match(g.gt.get(c, np.zeros(0)), pk)
            matched_gt[c], matched_pk[c] = (gm, pk), pm
            for j, t in enumerate(g.gt.get(c, [])):
                if gm[j] >= 0:
                    dts[c].append(pk[gm[j]][0] - t)
        # calibración: todos los picos ≥ 0,01, emparejados greedy
        for c in vocab_m:
            pk = p.peaks.get(c, [])
            gm, pm = match(g.gt.get(c, np.zeros(0)), pk)
            for i, (t, s) in enumerate(pk):
                b = int(np.searchsorted(CONF_BINS, s, side="right") - 1)
                b = min(max(b, 0), len(CONF_BINS) - 2)
                calib_n[b] += 1; calib_hit[b] += pm[i] >= 0
        for c in vocab_m:
            gm, pk = matched_gt[c]
            pm = matched_pk[c]
            gts = g.gt.get(c, np.zeros(0))
            # FP taxonomy
            for i, (t, s) in enumerate(pk):
                if pm[i] >= 0:
                    continue
                kind = "sin evento"
                others_fn = [(c2, t2) for c2 in vocab_m if c2 != c for j2, t2 in enumerate(g.gt.get(c2, [])) if matched_gt[c2][0][j2] < 0 and abs(t2 - t) <= TOL]
                if others_fn:
                    kind = "otra clase"
                elif any(gm[j] < 0 and TOL < abs(t2 - t) <= 1.5 for j, t2 in enumerate(gts)):
                    kind = "a destiempo"
                elif any(gm[j] >= 0 and abs(t2 - t) <= TOL for j, t2 in enumerate(gts)):
                    kind = "duplicado"
                elif any(matched_gt[c2][0][j2] >= 0 and abs(t2 - t) <= TOL for c2 in vocab_m if c2 != c for j2, t2 in enumerate(g.gt.get(c2, []))):
                    kind = "sobre otro evento"
                fp_kind[c][kind] += 1
                if kind == "sin evento" and (not len(all_gt) or np.abs(all_gt - t).min() > 1.5):
                    fp_kind[c]["fantasma"] += 1
            # FN taxonomy + evidencia + confusión + densidad
            for j, t in enumerate(gts):
                wm = p.window_max(t)
                ev = float(wm[cols[c]])
                evb = "ciego" if ev < 0.05 else "tenue" if ev < 0.2 else "visto"
                evid[c][evb] += 1
                win_vocab = {c2: float(wm[cols[c2]]) for c2 in vocab_m}
                winner = max(win_vocab, key=win_vocab.get)
                conf[c][winner if win_vocab[winner] >= 0.05 else "(nada ≥ 0,05)"] += 1
                n_near = int(((np.abs(all_gt - t) <= 2.0) & (np.abs(all_gt - t) > 1e-6)).sum())
                dkey = "0" if n_near == 0 else "1" if n_near == 1 else "2+"
                dens_tot[dkey] += 1
                det = gm[j] >= 0
                dens_hit[dkey] += det
                detected_flags.append((g.name, t, c, bool(det), ev, winner))
                if det:
                    continue
                kind = "sin respuesta"
                if any(matched_pk[c2][i2] < 0 and abs(t2 - t) <= TOL for c2 in vocab_m if c2 != c for i2, (t2, s2) in enumerate(matched_gt[c2][1])):
                    kind = "otra clase"
                elif any(gm[j2] >= 0 and abs(gts[j2] - t) <= 2 * TOL and abs(pk[gm[j2]][0] - t) <= TOL for j2 in range(len(gts)) if j2 != j):
                    kind = "fundido"
                elif any(pm[i2] < 0 and TOL < abs(t2 - t) <= 1.5 for i2, (t2, s2) in enumerate(pk)):
                    kind = "a destiempo"
                elif any(0.01 <= s2 < thr and abs(t2 - t) <= TOL for t2, s2 in p.peaks.get(c, [])):
                    kind = "bajo el umbral"
                fn_kind[c][kind] += 1
                evid_fn[c][evb] += 1
        # por partido
        cg = counts_at([g], [p], common, thr)
        res["games"][g.name] = {"f1": micro_f1(cg, common)[2], "thr_own": best_thr([g], [p], common),
                                "n_gt": int(sum(len(g.gt.get(c, [])) for c in common))}
    # recall a varias tolerancias (umbral global)
    for tol in (0.2, 0.5, 1.0, 2.0):
        ct = counts_at(games, preds, common, thr, tol)
        tp = sum(ct[c][0] for c in common); fn = sum(ct[c][2] for c in common)
        rec_tol[str(tol)] = tp / max(tp + fn, 1)
    # detección «cualquier acción»
    any_rows = []
    for g, p in zip(games, preds):
        all_gt = sorted((t, c) for c in common for t in g.gt.get(c, []))
        gt_t = np.array([t for t, _ in all_gt]); gt_c = [c for _, c in all_gt]
        ap = p.any_peaks(common, g.span)
        any_rows.append((gt_t, gt_c, ap))
    def any_counts(th):
        tp = fp = fn = 0; cls_ok = 0; confm = Counter()
        for gt_t, gt_c, ap in any_rows:
            pk = [(t, s) for t, s, _ in ap if s >= th]
            gm, pm = match(gt_t, pk)
            tp += int((gm >= 0).sum()); fp += int((pm < 0).sum()); fn += int((gm < 0).sum())
            for j, i in enumerate(gm):
                if i >= 0:
                    win = [w for (t, s, w) in ap if s >= th][i]
                    cls_ok += win == gt_c[j]
                    confm[(gt_c[j], win)] += 1
        return tp, fp, fn, cls_ok, confm
    thr_any = float(max(GRID, key=lambda t: prf(*any_counts(t)[:3])[2]))
    tp, fp, fn, cls_ok, confm = any_counts(thr_any)
    pa, ra, fa = prf(tp, fp, fn)
    res["any"] = {"thr": thr_any, "p": pa, "r": ra, "f1": fa, "tp": tp, "fp": fp, "fn": fn, "fp_h": fp / hours,
                  "class_acc": cls_ok / max(tp, 1), "confusion": {f"{a}|{b}": n for (a, b), n in confm.items()}}
    res["fn"] = {c: dict(fn_kind[c]) for c in vocab_m}
    res["fp"] = {c: dict(fp_kind[c]) for c in vocab_m}
    res["evidence"] = {c: dict(evid[c]) for c in vocab_m}
    res["evidence_fn"] = {c: dict(evid_fn[c]) for c in vocab_m}
    res["confusion"] = {c: dict(conf[c]) for c in vocab_m}
    for c in vocab_m:
        d = np.array(dts[c])
        res["timing"][c] = {"n": int(len(d)), "mean": float(d.mean()) if len(d) else 0.0, "med_abs": float(np.median(np.abs(d))) if len(d) else 0.0,
                            "p90_abs": float(np.percentile(np.abs(d), 90)) if len(d) else 0.0,
                            "within_0.1": float((np.abs(d) <= 0.1).mean()) if len(d) else 0.0}
    dall = np.array([x for c in common for x in dts[c]])
    res["timing"]["_all"] = {"n": int(len(dall)), "mean": float(dall.mean()) if len(dall) else 0.0,
                             "med_abs": float(np.median(np.abs(dall))) if len(dall) else 0.0,
                             "p90_abs": float(np.percentile(np.abs(dall), 90)) if len(dall) else 0.0,
                             "within_0.1": float((np.abs(dall) <= 0.1).mean()) if len(dall) else 0.0}
    res["recall_tol"] = rec_tol
    # desplazamiento constante de todos los picos: ¿hay un sesgo de ancla que el post-proceso podría corregir?
    f_base = res["micro"][2]
    shifts = {}
    for sh in np.round(np.arange(-0.40, 0.41, 0.08), 2):
        shifted = []
        for p in preds:
            q = Pred.__new__(Pred)
            q.peaks = {c: [(t + sh, s) for t, s in v] for c, v in p.peaks.items()}
            shifted.append(q)
        shifts[f"{sh:+.2f}"] = micro_f1(counts_at(games, shifted, common, thr), common)[2]
    best_sh = max(shifts, key=shifts.get)
    res["shift"] = {"grid": shifts, "best": best_sh, "gain": shifts[best_sh] - f_base}
    res["calib"] = {f"{CONF_BINS[i]:.2f}-{CONF_BINS[i + 1]:.2f}": {"n": int(calib_n[i]), "prec": float(calib_hit[i] / calib_n[i]) if calib_n[i] else None}
                    for i in range(len(CONF_BINS) - 1)}
    res["density"] = {k: {"n": dens_tot[k], "recall": dens_hit[k] / dens_tot[k] if dens_tot[k] else None} for k in ("0", "1", "2+")}
    res["_flags"] = detected_flags
    return res


# ----------------------------------------------------------------------------- informe
def pct(x, nd=0):
    return "—" if x is None else f"{100 * x:.{nd}f}"


def table(rows: list[list], header: list[str]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def report(dataset: str, games: list[Game], vocab: list[str], results: list[dict], hours: float) -> str:
    L = [f"# Radiografía de spotters: `{dataset}` ({len(games)} partido(s), {hours:.2f} h evaluadas)", ""]
    L.append("Protocolo: candidatos ≥ 0,01 + NMS suave de 12 filas; emparejamiento 1 a 1 greedy por confianza a ±0,5 s; umbral global "
             "óptimo (F1 micro, clases comunes, oráculo) y umbral óptimo por clase. Las cifras de las clases con pocos eventos orientan, no deciden.")
    L.append("")
    gt = results[0]["gt"]
    L.append("Eventos anotados: " + ", ".join(f"{c} {gt[c]}" for c in vocab if gt.get(c)) + ".")
    L.append("")
    # 1 resumen
    L += ["## 1. Punto de trabajo (umbral global óptimo)", ""]
    rows = []
    for r in results:
        p, rr, f = r["micro"]
        a = r["any"]
        rows.append([f"`{r['model']}`", f"{r['thr']:.2f}", pct(p), pct(rr), pct(f, 1), pct(r["macro"], 1),
                     f"{a['thr']:.2f}", pct(a["p"]), pct(a["r"]), pct(a["f1"], 1), pct(a["class_acc"]),
                     f"{sum(r['per_class'][c]['fp'] for c in r['common']) / hours:.0f}"])
    L.append(table(rows, ["Modelo", "Umbral", "P", "R", "F1 micro", "macro-F1", "Umbral «acción»", "P det.", "R det.", "F1 det.",
                          "Clase bien (de las detectadas)", "FP/h"]))
    L.append("")
    L.append("«det.» = curva «cualquier acción» (máximo por fila sobre el vocabulario) emparejada con cualquier evento anotado: mide **detectar**; "
             "«clase bien» = en los eventos así detectados, la clase con mayor probabilidad en el pico coincide con la anotada: mide **clasificar**.")
    L.append("")
    # 2 por clase
    L += ["## 2. Por clase: P / R / F1 al umbral global · F1 al umbral propio (umbral)", ""]
    header = ["Clase", "GT"] + [f"`{r['model']}`" for r in results]
    rows = []
    for c in vocab:
        if not gt.get(c):
            continue
        row = [c, gt[c]]
        for r in results:
            pc = r["per_class"].get(c)
            row.append("—" if pc is None else f"{pct(pc['p'])} / {pct(pc['r'])} / {pct(pc['f1'])} · {pct(pc['f1_own'])} ({pc['thr_own']:.2f})")
        rows.append(row)
    L.append(table(rows, header)); L.append("")
    # 3 FN
    L += ["## 3. Eventos no detectados (FN) al umbral global: por qué", "",
          "Categorías (la primera que se cumple): **otra clase** = hay un pico sobrante de otra clase a ±0,5 s (lo vio, erró la etiqueta); "
          "**fundido** = un acierto vecino de la misma clase se llevó el pico (dos eventos pegados, un pico); **a destiempo** = pico sobrante de su "
          "clase entre 0,5 y 1,5 s; **bajo el umbral** = pico de su clase a ±0,5 s con confianza entre 0,01 y el umbral; **sin respuesta** = nada. "
          "Evidencia cruda de la clase correcta en ±0,5 s (todos los eventos): ciego < 0,05 · tenue 0,05-0,2 · visto ≥ 0,2.", ""]
    for r in results:
        rows = []
        tot = Counter(); ev_tot = Counter()
        for c in r["classes"]:
            n = r["gt"].get(c, 0)
            if not n:
                continue
            fnk = r["fn"][c]; ev = r["evidence"][c]; evf = r["evidence_fn"][c]
            nfn = sum(fnk.values())
            tot.update(fnk); ev_tot.update(ev)
            rows.append([c, n, nfn] + [fnk.get(k, 0) for k in FN_KINDS] +
                        [f"{pct(ev.get('ciego', 0) / n)} / {pct(ev.get('tenue', 0) / n)} / {pct(ev.get('visto', 0) / n)}",
                         f"{evf.get('ciego', 0)} / {evf.get('tenue', 0)} / {evf.get('visto', 0)}"])
        n = sum(r["gt"].values()); nfn = sum(tot.values())
        rows.append(["**total**", n, nfn] + [f"{tot.get(k, 0)} ({pct(tot.get(k, 0) / max(nfn, 1))} %)" for k in FN_KINDS] +
                    [f"{pct(ev_tot.get('ciego', 0) / n)} / {pct(ev_tot.get('tenue', 0) / n)} / {pct(ev_tot.get('visto', 0) / n)}", ""])
        L.append(f"**`{r['model']}`** (umbral {r['thr']:.2f})"); L.append("")
        L.append(table(rows, ["Clase", "GT", "FN"] + list(FN_KINDS) + ["Evidencia ciego/tenue/visto (% de GT)", "FN: ciego/tenue/visto"]))
        L.append("")
    # 4 FP
    L += ["## 4. Predicciones sobrantes (FP) al umbral global: qué son", "",
          "**otra clase** = hay un evento no detectado de otra clase a ±0,5 s (etiqueta errónea); **a destiempo** = evento no detectado de su clase a "
          "0,5-1,5 s; **duplicado** = segundo pico sobre un evento de su clase ya acertado; **sobre otro evento** = cae sobre un evento acertado de otra "
          "clase; **sin evento** = nada anotado a ±0,5 s, y de ellos **fantasma** = nada anotado a ±1,5 s.", ""]
    for r in results:
        rows = []; tot = Counter()
        for c in r["classes"]:
            fpk = r["fp"][c]
            nfp = sum(v for k, v in fpk.items() if k != "fantasma")
            if not nfp and not r["gt"].get(c):
                continue
            tot.update(fpk)
            rows.append([c, nfp, f"{nfp / hours:.1f}"] + [fpk.get(k, 0) for k in FP_KINDS] + [fpk.get("fantasma", 0)])
        nfp = sum(v for k, v in tot.items() if k != "fantasma")
        rows.append(["**total**", nfp, f"{nfp / hours:.1f}"] + [f"{tot.get(k, 0)} ({pct(tot.get(k, 0) / max(nfp, 1))} %)" for k in FP_KINDS] +
                    [f"{tot.get('fantasma', 0)} ({pct(tot.get('fantasma', 0) / max(nfp, 1))} %)"])
        L.append(f"**`{r['model']}`** (umbral {r['thr']:.2f})"); L.append("")
        L.append(table(rows, ["Clase", "FP", "FP/h"] + list(FP_KINDS) + ["fantasma"])); L.append("")
    # 5 confusión
    L += ["## 5. Clase ganadora en ±0,5 s de cada evento anotado (máximo crudo por clase; filas = verdad, en % de la fila)", ""]
    for r in results:
        cls = [c for c in r["classes"] if r["gt"].get(c)]
        cols = cls + ["(nada ≥ 0,05)"]
        rows = []
        for c in cls:
            n = r["gt"][c]; cf = r["confusion"][c]
            rows.append([c, n] + [("**" + pct(cf.get(k, 0) / n) + "**" if k == c else pct(cf.get(k, 0) / n)) if cf.get(k) else "·" for k in cols])
        L.append(f"**`{r['model']}`**"); L.append("")
        L.append(table(rows, ["Verdad", "GT"] + [k.replace("PLAYER SUCCESSFUL TACKLE", "TACKLE").replace("BALL PLAYER BLOCK", "BLOCK") for k in cols]))
        L.append("")
    # 6 tiempo + tolerancia
    L += ["## 6. Precisión temporal de los aciertos y recall según la tolerancia (umbral global)", ""]
    rows = []
    for r in results:
        t = r["timing"]["_all"]; rt = r["recall_tol"]
        rows.append([f"`{r['model']}`", t["n"], f"{1000 * t['mean']:+.0f} ms", f"{1000 * t['med_abs']:.0f} ms", f"{1000 * t['p90_abs']:.0f} ms",
                     pct(t["within_0.1"]), pct(rt["0.2"]), pct(rt["0.5"]), pct(rt["1.0"]), pct(rt["2.0"])])
    L.append(table(rows, ["Modelo", "Aciertos", "Sesgo medio (pred − GT)", "|Δt| mediano", "|Δt| p90", "≤ 0,1 s", "R ±0,2 s", "R ±0,5 s", "R ±1 s", "R ±2 s"]))
    L.append("")
    rows = []
    for r in results:
        for c in r["common"]:
            t = r["timing"].get(c)
            if t and t["n"] >= 10:
                rows.append([f"`{r['model']}`", c, t["n"], f"{1000 * t['mean']:+.0f}", f"{1000 * t['med_abs']:.0f}", f"{1000 * t['p90_abs']:.0f}"])
    L.append("<details><summary>Por clase (ms): sesgo medio, |Δt| mediano, p90</summary>\n\n" + table(rows, ["Modelo", "Clase", "n", "sesgo", "mediana", "p90"]) + "\n\n</details>")
    L.append("")
    L.append("Desplazar todos los picos un tiempo constante (sesgo de ancla entre la verdad y el modelo): F1 micro al umbral global según el desplazamiento, y el mejor.")
    L.append("")
    grid = list(results[0]["shift"]["grid"].keys())
    rows = [[f"`{r['model']}`"] + [("**" + pct(r["shift"]["grid"][g], 1) + "**" if g == r["shift"]["best"] else pct(r["shift"]["grid"][g], 1)) for g in grid]
            + [f"{r['shift']['best']} s ({100 * r['shift']['gain']:+.1f})"] for r in results]
    L.append(table(rows, ["Modelo"] + [g + " s" for g in grid] + ["Mejor (ganancia F1)"])); L.append("")
    # 7 calibración
    L += ["## 7. Calibración: precisión de los picos por tramo de confianza (todos los picos ≥ 0,01, emparejados a ±0,5 s)", ""]
    bins = list(results[0]["calib"].keys())
    rows = [[f"`{r['model']}`"] + [f"{pct(r['calib'][b]['prec'])} ({r['calib'][b]['n']})" for b in bins] for r in results]
    L.append(table(rows, ["Modelo"] + bins)); L.append("")
    # 8 densidad
    L += ["## 8. Recall según la densidad local (otros eventos anotados a ±2 s)", ""]
    rows = [[f"`{r['model']}`"] + [f"{pct(r['density'][k]['recall'])} ({r['density'][k]['n']})" for k in ("0", "1", "2+")] for r in results]
    L.append(table(rows, ["Modelo", "0 vecinos", "1 vecino", "2 o más"])); L.append("")
    # 9 por partido
    if len(games) > 1:
        L += ["## 9. Por partido: F1 al umbral global · umbral óptimo del partido", ""]
        rows = []
        for r in results:
            rows.append([f"`{r['model']}`"] + [f"{pct(r['games'][g.name]['f1'], 1)} · {r['games'][g.name]['thr_own']:.2f}" for g in games])
        L.append(table(rows, ["Modelo"] + [f"{g.name} ({r['games'][g.name]['n_gt']})" for g in games])); L.append("")
    # 10 entre modelos
    L += ["## 10. Entre modelos: cuántos modelos detectan cada evento (umbral global de cada uno)", ""]
    flags = defaultdict(dict)
    for r in results:
        for g, t, c, det, ev, win in r["_flags"]:
            flags[(g, t, c)][r["model"]] = (det, ev, win)
    k_count = Counter(sum(v[m][0] for m in v) for v in flags.values())
    L.append(", ".join(f"por {k} modelo(s): {n}" for k, n in sorted(k_count.items())) + f" (de {len(flags)} eventos en el vocabulario común de los modelos).")
    none = [(k, v) for k, v in flags.items() if not any(v[m][0] for m in v)]
    by_cls = Counter(k[2] for k, _ in none)
    L.append("Eventos que no ve ninguno, por clase: " + ", ".join(f"{c} {n}" for c, n in by_cls.most_common()) + f". Lista en `{dataset}_dificiles.csv`.")
    L.append("")
    return "\n".join(L), none


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="efl_val | efl_test | pcbas | st2[_m1_m2] | vandalia | la_roca | mallorca | espanyol")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    games, vocab, merge_hp = load_dataset(a.dataset)
    hours = sum(g.span[1] - g.span[0] for g in games) / 3600.0
    out = a.out or OUT / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for m in a.models:
        log.info("%s: analizando %s ...", a.dataset, m)
        r = analyse(m, games, vocab, merge_hp, hours)
        if r is None:
            continue
        results.append(r)
        (out / f"{m}.json").write_text(json.dumps({k: v for k, v in r.items() if k != "_flags"}, indent=1, ensure_ascii=False))
    if not results:
        raise SystemExit("ningún modelo con cachés")
    md, none = report(a.dataset, games, vocab, results, hours)
    (out / f"{a.dataset}.md").write_text(md)
    with open(out / f"{a.dataset}_dificiles.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["partido", "t_s", "mm:ss", "clase"] + [f"evid_{r['model']}" for r in results] + [f"gana_{r['model']}" for r in results])
        for (g, t, c), v in sorted(none, key=lambda kv: (kv[0][0], kv[0][1])):
            w.writerow([g, f"{t:.2f}", f"{int(t // 60)}:{int(t % 60):02d}", c] + [f"{v[r['model']][1]:.3f}" if r['model'] in v else "" for r in results]
                       + [v[r['model']][2] if r['model'] in v else "" for r in results])
    log.info("-> %s", out / f"{a.dataset}.md")


if __name__ == "__main__":
    main()
