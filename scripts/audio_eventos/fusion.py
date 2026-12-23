"""Fusión audio + spotter en los 4 partidos amateur: tiros, goles y orden de jugadas de resumen (exp/audio-eventos).

Tres preguntas, todas sobre cachés existentes y los rasgos de audio de ``features.py`` (CPU):
 A. Tiros: ¿gana el spotter si el audio le baja el umbral donde la grada reacciona? Umbral solo frente a umbral doble
    (alto en general, bajo con pico de audio), ajustado en un partido y aplicado a otro, y un decisor aprendido
    (regresión logística, un partido fuera) sobre p_SHOT + audio.
 B. Goles: cadenas baratas sobre los picos de audio (20/h): audio solo, grada AST, tiro del spotter antes, saque de
    centro de la cabeza SN después, veto de silbato; y la regresión logística un partido fuera.
 C. Jugadas de resumen (gol ∪ tiro): candidatos = picos de tiro del spotter ∪ picos de audio; AUC y aciertos en el
    top-5/10 por partido según el criterio de orden (spotter, audio, suma de percentiles, aprendido).
    docker exec -w /app -e PYTHONPATH=/app Sports-Classification python -m scripts.audio_eventos.fusion
"""
from __future__ import annotations

import itertools
import json
import warnings
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.audio_eventos.common import GROUPS, MATCHES, OUT, cache, cache_window, gt_events, gt_rows, mmss, win_max
from scripts.audio_eventos.correlacion import NOTABLE, PRIORITY, Signals
from scripts.benchmark.eval_gt_prf import peaks, prf

warnings.filterwarnings("ignore")
TOL = 1.0
GRID = [0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60]
A_GRID = [3, 4, 5, 6, 8, 10]
L: list[str] = []


def say(s: str = "") -> None:
    L.append(s)
    print(s)


# ------------------------------------------------------------------ utilidades de evaluación
def match_tp(gt: np.ndarray, pred_t: np.ndarray, pred_s: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Para cada predicción (orden de confianza), 1 si empareja un GT libre con gt ∈ [t+lo, t+hi]."""
    used = np.zeros(len(gt), bool)
    tp = np.zeros(len(pred_t), bool)
    for j in np.argsort(-pred_s):
        if not len(gt):
            break
        d = gt - pred_t[j]
        ok = (d >= lo) & (d <= hi) & ~used
        if ok.any():
            i = int(np.argmin(np.where(ok, np.abs(d), np.inf)))
            used[i] = True
            tp[j] = True
    return tp


def ap_score(gt: np.ndarray, pred_t: np.ndarray, pred_s: np.ndarray, lo: float, hi: float) -> float:
    if not len(gt) or not len(pred_t):
        return 0.0
    order = np.argsort(-pred_s)
    tp = match_tp(gt, pred_t, pred_s, lo, hi)[order]
    ctp = np.cumsum(tp)
    prec = ctp / (np.arange(len(tp)) + 1)
    rec = ctp / len(gt)
    ap, prev = 0.0, 0.0
    for p, r, hit in zip(prec, rec, tp):
        if hit:
            ap += p * (r - prev)
            prev = r
    return float(ap)


def prf_at(gt: np.ndarray, pred_t: np.ndarray, keep: np.ndarray, pred_s: np.ndarray, lo: float, hi: float) -> tuple[float, float, float, int, int]:
    t, s = pred_t[keep], pred_s[keep]
    tp = match_tp(gt, t, s, lo, hi).sum() if len(t) else 0
    p, r, f = prf(int(tp), int(len(t) - tp), int(len(gt) - tp))
    return p, r, f, int(tp), int(len(t) - tp)


def fmt(p, r, f, tp=None, fp=None) -> str:
    s = f"{p:.0%}/{r:.0%} F1 {f:.2f}"
    return s + (f" ({tp} ac., {fp} falsos)" if tp is not None else "")


# ------------------------------------------------------------------ datos por partido
def build(sigs: dict[str, Signals], model: str) -> dict[str, dict]:
    data = {}
    for key, m in MATCHES.items():
        sig = sigs[key]
        c = cache(key, model)
        c2 = cache(key, "SoccerNetBall_challenge2")
        cp = cache(key, "SNB_pano1")
        rows = gt_rows(key)
        ev = gt_events(key)
        shots = np.array([r["t"] for r in rows if r["cls"] == "SHOT"])
        goals = np.array([r["t"] for r in ev if r["cls"] == "GOAL"])
        plays = np.array([r["t"] for r in ev if GROUPS.get(r["cls"]) in ("gol", "tiro")])
        pk = peaks(c.probs, c.classes, c.stride, c.fps, m["span"]).get("SHOT", [])
        pt = np.array([t for t, _ in pk]); ps = np.array([s for _, s in pk])
        feats = []
        for t in pt:
            feats.append([win_max(sig.t, sig.rel, t - 1, t + 12), win_max(sig.t, sig.rel3, t - 1, t + 12),
                          win_max(sig.t_ast, sig.crowd, t - 3, t + 8), win_max(sig.t, sig.tonal, t - 3, t + 8),
                          win_max(sig.t_ast, sig.ast["Speech"], t - 3, t + 8)])
        shot_feats = np.array(feats) if feats else np.zeros((0, 5))
        # picos de audio (20/h) con rasgos para goles
        apk = sig.peaks(m["span"], 20)
        arows = []
        for tp, h in apk:
            f = dict(t=tp, db3=h, db=win_max(sig.t, sig.rel, tp - 3, tp + 3), crowd=win_max(sig.t_ast, sig.crowd, tp - 8, tp + 2),
                     whistle_before=win_max(sig.t, sig.tonal, tp - 12, tp + 1), whistle_after=win_max(sig.t, sig.tonal, tp + 1, tp + 25),
                     speech=win_max(sig.t_ast, sig.ast["Speech"], tp - 8, tp + 2), applause=win_max(sig.t_ast, sig.ast["Applause"], tp - 8, tp + 4),
                     shot_tv3=float(cache_window(c, tp - 12, tp + 2)[c.classes.index("SHOT")]),
                     shot_pano1=float(cache_window(cp, tp - 12, tp + 2)[cp.classes.index("SHOT")]) if cp is not None else 0.0,
                     goal_bas=float(cache_window(c, tp - 12, tp + 5)[c.classes.index("GOAL")]) if "GOAL" in c.classes else 0.0,
                     goal_pano1=float(cache_window(cp, tp - 12, tp + 5)[cp.classes.index("GOAL")]) if cp is not None else 0.0,
                     group=next((GROUPS.get(r["cls"], "otro") for r in sorted(ev, key=lambda r: (PRIORITY.get(GROUPS.get(r["cls"], "otro"), 9), abs(r["t"] - tp))) if tp - 15 <= r["t"] <= tp + 3), "nada"),
                     sn_goal=float(cache_window(c2, tp - 12, tp + 5, sn=True)[c2.classes_sn.index("Goal")]) if c2 is not None and c2.probs_sn is not None else 0.0,
                     kickoff_after=float(cache_window(c2, tp, tp + 120, sn=True)[c2.classes_sn.index("Kick-off")]) if c2 is not None and c2.probs_sn is not None else 0.0,
                     sustain=win_max(sig.t, sig.rel15, tp - 3, tp + 3))
            f["hit"] = bool(len(goals)) and bool(((goals >= tp - 15) & (goals <= tp + 3)).any())
            f["play"] = bool(len(plays)) and bool(((plays >= tp - 15) & (plays <= tp + 3)).any())
            arows.append(f)
        data[key] = dict(shots=shots, goals=goals, plays=plays, pt=pt, ps=ps, sf=shot_feats, apeaks=arows, span=m["span"])
    return data


# ------------------------------------------------------------------ A. tiros
def shots_block(data: dict, model: str) -> None:
    say(f"## A. Tiros con `{model}`: umbral solo, umbral doble con audio y decisor aprendido (tolerancia ±{TOL:.0f} s)")
    say()
    say("| Variante | ajustado en | Vandalia | La Roca | Mallorca | Espanyol |")
    say("|---|---|---|---|---|---|")

    def single(key, thr):
        d = data[key]
        return prf_at(d["shots"], d["pt"], d["ps"] >= thr, d["ps"], -TOL, TOL)

    def double(key, lo, hi, a):
        d = data[key]
        keep = (d["ps"] >= hi) | ((d["ps"] >= lo) & (d["sf"][:, 1] >= a))
        return prf_at(d["shots"], d["pt"], keep, d["ps"], -TOL, TOL)

    for key in MATCHES:
        thr = max(GRID, key=lambda t: single(key, t)[2])
        say(f"| spotter solo, umbral {thr:.2f} (oráculo) | {key} | " + " | ".join(fmt(*single(k, thr)) for k in MATCHES) + " |")
    say("| spotter solo, umbral 0,08 (`shot_min_score` de highlights) | – | " + " | ".join(fmt(*single(k, 0.08)) for k in MATCHES) + " |")
    for key in MATCHES:
        best = max(itertools.product(GRID, GRID, A_GRID), key=lambda p: double(key, *p)[2] if p[0] < p[1] else -1)
        say(f"| umbral doble: ≥ {best[1]:.2f}, o ≥ {best[0]:.2f} con audio 3 s ≥ {best[2]} dB (oráculo) | {key} | "
            + " | ".join(fmt(*double(k, *best)) for k in MATCHES) + " |")
    # decisor aprendido, un partido fuera
    say()
    say("Decisor aprendido (regresión logística sobre log p_SHOT, audio instantáneo y 3 s, grada AST, silbato, voz; un partido fuera; umbral = mejor F1 en los otros tres):")
    say()
    say("| Partido fuera | AP spotter solo | AP decisor | P/R/F1 spotter (umbral de los otros 3) | P/R/F1 decisor |")
    say("|---|---:|---:|---|---|")
    for key in MATCHES:
        tr = [k for k in MATCHES if k != key]
        X = np.concatenate([np.column_stack([np.log(data[k]["ps"] + 1e-3), data[k]["sf"]]) for k in tr])
        y = np.concatenate([match_tp(data[k]["shots"], data[k]["pt"], data[k]["ps"], -TOL, TOL) for k in tr])
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000)).fit(X, y)
        d = data[key]
        Xt = np.column_stack([np.log(d["ps"] + 1e-3), d["sf"]])
        pr = clf.predict_proba(Xt)[:, 1] if len(Xt) else np.zeros(0)
        # umbral del decisor y del spotter en los partidos de entrenamiento
        ptr = clf.predict_proba(X)[:, 1]
        thr_d = max(np.linspace(0.05, 0.95, 19), key=lambda t: prf(int((ptr >= t)[y].sum()), int((ptr >= t)[~y].sum()), int((~(ptr >= t))[y].sum()))[2])
        thr_s = max(GRID, key=lambda t: sum(single(k, t)[2] for k in tr))
        ap_s = ap_score(d["shots"], d["pt"], d["ps"], -TOL, TOL)
        ap_d = ap_score(d["shots"], d["pt"], pr, -TOL, TOL)
        say(f"| {key} | {ap_s:.2f} | {ap_d:.2f} | {fmt(*single(key, thr_s))} (umbral {thr_s:.2f}) | {fmt(*prf_at(d['shots'], d['pt'], pr >= thr_d, pr, -TOL, TOL))} |")
    say()


# ------------------------------------------------------------------ B. goles
def goals_block(data: dict) -> None:
    say("## B. Goles a partir de los picos de audio (20/h): cadenas y decisor aprendido")
    say()
    tot = sum(len(d["goals"]) for d in data.values())
    say(f"Goles en los tramos anotados: {tot} (" + ", ".join(f"{k} {len(d['goals'])}" for k, d in data.items()) + "). "
        "Un pico acierta si hay gol en [tp−15, tp+3] s. «Falsos hasta el último gol» = candidatos sin gol por delante del último gol en el orden de la señal.")
    say()
    keys = list(MATCHES)

    def eval_rank(score_fn, name):
        cells = []
        for key in keys:
            ar = data[key]["apeaks"]
            if not data[key]["goals"].size:
                cells.append(f"{sum(1 for a in ar)} cand.")
                continue
            s = np.array([score_fn(a) for a in ar])
            hit = np.array([a["hit"] for a in ar])
            order = np.argsort(-s)
            hits_sorted = hit[order]
            found = int(hit.sum())
            last = int(np.where(hits_sorted)[0].max()) + 1 if found else 0
            auc = roc_auc_score(hit, s) if 0 < hit.sum() < len(hit) else float("nan")
            fp_last = last - found
            cells.append(f"{found}/{len(data[key]['goals'])} goles en los picos; falsos hasta el último {fp_last}; AUC {auc:.2f}")
        say(f"| {name} | " + " | ".join(cells) + " |")

    say("| Criterio de orden | " + " | ".join(keys) + " |")
    say("|---|" + "---|" * len(keys))
    eval_rank(lambda a: a["db3"], "altura del pico (media 3 s)")
    eval_rank(lambda a: a["db"], "RMS instantáneo")
    eval_rank(lambda a: a["sustain"], "media 15 s (producción)")
    eval_rank(lambda a: a["crowd"], "grada AST (cheering/crowd/applause)")
    eval_rank(lambda a: a["applause"], "AST Applause")
    eval_rank(lambda a: a["db3"] - 20 * a["whistle_before"], "altura − veto silbato antes")
    eval_rank(lambda a: a["db3"] + 10 * a["shot_tv3"], "altura + tiro tv3 antes")
    eval_rank(lambda a: a["db3"] + 10 * a["shot_pano1"], "altura + tiro pano1 antes")
    eval_rank(lambda a: a["db3"] + 10 * a["kickoff_after"], "altura + saque de centro SN después")
    eval_rank(lambda a: a["db3"] + 10 * a["sn_goal"], "altura + «Goal» SN")
    eval_rank(lambda a: a["db3"] + 20 * a["goal_pano1"], "altura + GOAL pano1")
    eval_rank(lambda a: a["crowd"] + 20 * a["goal_pano1"] - 10 * a["whistle_before"], "grada + GOAL pano1 − silbato")
    eval_rank(lambda a: a["crowd"] + 10 * a["kickoff_after"] - 10 * a["whistle_before"], "grada + saque − silbato")
    # decisor aprendido un partido fuera
    FEATS = ["db3", "db", "sustain", "crowd", "applause", "speech", "whistle_before", "whistle_after", "shot_tv3", "shot_pano1", "goal_bas", "goal_pano1", "sn_goal", "kickoff_after"]
    say()
    say("Decisor aprendido (regresión logística sobre " + ", ".join(FEATS) + "; un partido fuera):")
    say()
    say("| Partido fuera | goles | en los picos | falsos hasta el último gol | AUC | 3 rasgos con más peso |")
    say("|---|---:|---:|---:|---:|---|")
    for key in keys:
        tr = [k for k in keys if k != key]
        X = np.array([[a[f] for f in FEATS] for k in tr for a in data[k]["apeaks"]])
        y = np.array([a["hit"] for k in tr for a in data[k]["apeaks"]])
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=1000)).fit(X, y)
        ar = data[key]["apeaks"]
        Xt = np.array([[a[f] for f in FEATS] for a in ar])
        s = clf.predict_proba(Xt)[:, 1]
        hit = np.array([a["hit"] for a in ar])
        coef = clf[-1].coef_[0]
        top = ", ".join(f"{FEATS[i]} {coef[i]:+.1f}" for i in np.argsort(-np.abs(coef))[:3])
        if not hit.any():
            say(f"| {key} | 0 | – | – | – | {top} |")
            continue
        order = np.argsort(-s)
        last = int(np.where(hit[order])[0].max()) + 1
        say(f"| {key} | {len(data[key]['goals'])} | {int(hit.sum())} | {last - int(hit.sum())} | {roc_auc_score(hit, s):.2f} | {top} |")
    # baseline: clase GOAL del spotter y Goal de la cabeza SN
    say()
    say("Línea base sin audio (picos de la clase de gol del spotter, acierto si gol en ±5 s; AP y goles recuperados a cualquier umbral ≥ 0,01):")
    say()
    say("| Señal | " + " | ".join(keys) + " |")
    say("|---|" + "---|" * len(keys))
    for mod, sn, cls in (("SNB_tv3", False, "GOAL"), ("SoccerNetBall_challenge2", False, "GOAL"), ("SoccerNetBall_challenge2", True, "Goal"), ("SNB_pano1", False, "GOAL")):
        cells = []
        for key in keys:
            c = cache(key, mod)
            if c is None or (sn and c.probs_sn is None):
                cells.append("–"); continue
            probs, classes = (c.probs_sn, c.classes_sn) if sn else (c.probs, c.classes)
            pk = peaks(probs, classes, c.stride, c.fps, data[key]["span"]).get(cls, [])
            g = data[key]["goals"]
            if not g.size:
                cells.append(f"{sum(s >= 0.1 for _, s in pk)} picos ≥ 0,1"); continue
            pt = np.array([t for t, _ in pk]); ps = np.array([s for _, s in pk])
            tp = match_tp(g, pt, ps, -5, 5) if len(pt) else np.zeros(0, bool)
            cells.append(f"AP {ap_score(g, pt, ps, -5, 5):.2f}; {int(tp.sum())}/{len(g)} goles; {int(((ps >= 0.1) & ~tp).sum())} falsos ≥ 0,1")
        say(f"| {mod}{' (cabeza SN)' if sn else ''} {cls} | " + " | ".join(cells) + " |")
    say()


# ------------------------------------------------------------------ C. jugadas de resumen
def highlights_block(data: dict, sigs: dict[str, Signals], model: str) -> None:
    say(f"## C. Jugadas de resumen (gol ∪ tiro): candidatos = picos de tiro de `{model}` ≥ 0,05 ∪ picos de audio 20/h")
    say()
    say("Acierto: jugada en ±3 s de un pico de tiro, o en [tp−15, tp+3] de un pico de audio sin tiro cerca. Se funden pico de audio y pico de tiro a ≤ 12 s.")
    say()
    cands = {}
    for key, d in data.items():
        rows = []
        used_a = set()
        for t, s, f in zip(d["pt"], d["ps"], d["sf"]):
            if s < 0.05:
                continue
            near = [i for i, a in enumerate(d["apeaks"]) if t - 2 <= a["t"] <= t + 12]
            used_a.update(near)
            a_db = max([d["apeaks"][i]["db3"] for i in near], default=f[1])
            rows.append(dict(t=t, src="tiro", shot=s, audio=a_db, crowd=f[2], hit=bool(((d["plays"] >= t - 3) & (d["plays"] <= t + 3)).any()), goal=bool(((d["goals"] >= t - 3) & (d["goals"] <= t + 3)).any())))
        for i, a in enumerate(d["apeaks"]):
            if i in used_a:
                continue
            rows.append(dict(t=a["t"], src="audio", shot=a["shot_tv3"], audio=a["db3"], crowd=a["crowd"], hit=a["play"], goal=a["hit"]))
        cands[key] = rows
    say("| Criterio de orden | " + " | ".join(f"{k} (cand. / jugadas)" for k in data) + " |")
    say("|---|" + "---|" * len(data))

    def report(name, score_fn):
        cells = []
        for key, rows in cands.items():
            s = np.array([score_fn(r, key) for r in rows]); hit = np.array([r["hit"] for r in rows]); goal = np.array([r["goal"] for r in rows])
            order = np.argsort(-s)
            auc = roc_auc_score(hit, s) if 0 < hit.sum() < len(hit) else float("nan")
            n_play = len(data[key]["plays"])
            # jugadas distintas en el top-k: una jugada puede tener dos candidatos; contamos jugadas cubiertas
            def covered(k):
                sel = [rows[i] for i in order[:k]]
                plays = data[key]["plays"]
                cov = np.zeros(len(plays), bool)
                for r in sel:
                    lo, hi = (r["t"] - 3, r["t"] + 3) if r["src"] == "tiro" else (r["t"] - 15, r["t"] + 3)
                    cov |= (plays >= lo) & (plays <= hi)
                return int(cov.sum())
            g5 = int(goal[order[:10]].sum())
            cells.append(f"{len(rows)} / {n_play}: AUC {auc:.2f}, top-5 {covered(5)}, top-10 {covered(10)} (goles {min(g5, len(data[key]['goals']))}/{len(data[key]['goals'])})")
        say(f"| {name} | " + " | ".join(cells) + " |")

    def pct(rows, field):
        v = np.array([r[field] for r in rows])
        return rankdata(v) / len(v)

    report("spotter (p_SHOT; audio solo = 0)", lambda r, k: r["shot"] if r["src"] == "tiro" else 0.0)
    report("audio (media 3 s)", lambda r, k: r["audio"])
    report("grada AST", lambda r, k: r["crowd"])
    pcts = {k: dict(shot=pct(rows, "shot"), audio=pct(rows, "audio"), crowd=pct(rows, "crowd")) for k, rows in cands.items()}
    idx = {k: {id(r): i for i, r in enumerate(rows)} for k, rows in cands.items()}
    report("percentil spotter + percentil audio", lambda r, k: pcts[k]["shot"][idx[k][id(r)]] + pcts[k]["audio"][idx[k][id(r)]])
    report("percentil spotter + audio + grada", lambda r, k: pcts[k]["shot"][idx[k][id(r)]] + pcts[k]["audio"][idx[k][id(r)]] + pcts[k]["crowd"][idx[k][id(r)]])
    # aprendido un partido fuera
    FE = lambda r: [np.log(r["shot"] + 1e-3), r["audio"], r["crowd"], 1.0 if r["src"] == "tiro" else 0.0]
    learned = {}
    for key in cands:
        tr = [k for k in cands if k != key]
        X = np.array([FE(r) for k in tr for r in cands[k]]); y = np.array([r["hit"] for k in tr for r in cands[k]])
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000)).fit(X, y)
        learned[key] = clf.predict_proba(np.array([FE(r) for r in cands[key]]))[:, 1]
    report("aprendido (un partido fuera)", lambda r, k: learned[k][idx[k][id(r)]])
    say()
    (OUT / "candidatos_resumen.json").write_text(json.dumps(cands, indent=1, default=float))


def chain_block(data: dict) -> None:
    say("## D. Cadena barata de ocasiones: pico de audio (20/h) + tiro del spotter antes + sin silbato antes")
    say()
    say("Se conserva un pico si SHOT ≥ umbral en [tp−12, tp+2] s (tv3 o pano1) y la racha de silbato en [tp−12, tp+1] < 0,25. Qué evento real tiene cada pico conservado:")
    say()
    say("| Regla | picos conservados | gol | tiro | córner+libre | falta | saque c. | banda/otro/nada | precisión ocasión (gol+tiro) | goles 9 | tiros 32 |")
    say("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    tot_goals = sum(len(d["goals"]) for d in data.values())
    rules = [("todos los picos", lambda a: True),
             ("tv3 SHOT ≥ 0,10", lambda a: a["shot_tv3"] >= 0.10),
             ("tv3 SHOT ≥ 0,10 y sin silbato", lambda a: a["shot_tv3"] >= 0.10 and a["whistle_before"] < 0.25),
             ("pano1 SHOT ≥ 0,10", lambda a: a["shot_pano1"] >= 0.10),
             ("pano1 SHOT ≥ 0,20 y sin silbato", lambda a: a["shot_pano1"] >= 0.20 and a["whistle_before"] < 0.25),
             ("tv3 o pano1 SHOT ≥ 0,10 y sin silbato", lambda a: (a["shot_tv3"] >= 0.10 or a["shot_pano1"] >= 0.10) and a["whistle_before"] < 0.25),
             ("sin silbato y grada ≥ 3", lambda a: a["whistle_before"] < 0.25 and a["crowd"] >= 3),
             ("sin silbato, grada ≥ 3 y tv3 o pano1 SHOT ≥ 0,10", lambda a: a["whistle_before"] < 0.25 and a["crowd"] >= 3 and (a["shot_tv3"] >= 0.10 or a["shot_pano1"] >= 0.10))]
    for name, fn in rules:
        kept = [a for d in data.values() for a in d["apeaks"] if fn(a)]
        by = defaultdict(int)
        for a in kept:
            by[a["group"]] += 1
        occ = by["gol"] + by["tiro"]
        # tiros de la verdad cubiertos
        shots_found = 0
        for key, d in data.items():
            pk = [a["t"] for a in d["apeaks"] if fn(a)]
            shots_found += sum(any(tp - 15 <= t <= tp + 3 for tp in pk) for t in d["plays"] if t not in d["goals"])
        say(f"| {name} | {len(kept)} | {by['gol']} | {by['tiro']} | {by['córner+libre']} | {by['falta']} | {by['saque de centro']} | "
            f"{by['banda'] + by['pase alto/cabezazo/centro'] + by['pase/conducción'] + by['nada']} | {occ / max(len(kept), 1):.0%} | {by['gol']}/{tot_goals} | {shots_found}/32 |")
    say()


def main() -> None:
    sigs = {k: Signals(k) for k in MATCHES}
    say("# Fusión audio + spotter en los 4 partidos amateur")
    say()
    for model in ("SNB_tv3", "SNB_pano1"):
        data = build(sigs, model)
        shots_block(data, model)
        if model == "SNB_tv3":
            goals_block(data)
            chain_block(data)
        highlights_block(data, sigs, model)
    (OUT / "fusion.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
