"""Audio aprendido en los 4 partidos amateur (exp/audio-eventos), siempre dejando un partido fuera:

 1. Clasificar los picos de audio (30/h): ocasión (gol, tiro) / parada (falta, córner, libre, saque de centro); gol / resto;
    notable / nada, con rasgos a mano (RMS, grada, silbato, spotter) frente al embedding de AST (768) y los dos juntos.
 2. Detector denso de ocasiones solo con audio: por segundo, regresión logística sobre el embedding de AST + sonoridad →
    picos → AP y recall de gol ∪ tiro frente a la sonoridad sola (media 3 s).
    docker exec -w /app -e PYTHONPATH=/app Sports-Classification python -m scripts.audio_eventos.aprendido
"""
from __future__ import annotations

import warnings
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.audio_eventos.common import GROUPS, MATCHES, OUT, audio, cache, cache_window, gt_events, win_max
from scripts.audio_eventos.correlacion import NOTABLE, PRIORITY, Signals
from scripts.audio_eventos.fusion import ap_score

warnings.filterwarnings("ignore")
L: list[str] = []


def say(s: str = "") -> None:
    L.append(s)
    print(s, flush=True)


def emb_window(a, lo: float, hi: float) -> np.ndarray:
    i0, i1 = np.searchsorted(a.t_ast, lo), np.searchsorted(a.t_ast, hi, side="right")
    return a.ast_emb[i0:i1].astype(np.float32).mean(0) if i1 > i0 else np.zeros(a.ast_emb.shape[1], np.float32)


def peak_dataset(sigs, auds) -> dict[str, dict]:
    data = {}
    for key, m in MATCHES.items():
        sig, a = sigs[key], auds[key]
        ev = gt_events(key)
        for r in ev:
            r["group"] = GROUPS.get(r["cls"], "otro")
        c = cache(key, "SNB_tv3")
        cp = cache(key, "SNB_pano1")
        rows = []
        for tp, h in sig.peaks(m["span"], 30):
            near = [r for r in ev if tp - 15 <= r["t"] <= tp + 3]
            near.sort(key=lambda r: (PRIORITY.get(r["group"], 9), abs(r["t"] - tp)))
            g = near[0]["group"] if near else "nada"
            hand = [h, win_max(sig.t, sig.rel1, tp - 3, tp + 3), win_max(sig.t, sig.rel15, tp - 3, tp + 3),
                    win_max(sig.t_ast, sig.crowd, tp - 8, tp + 2), win_max(sig.t_ast, sig.ast["Applause"], tp - 8, tp + 4),
                    win_max(sig.t_ast, sig.ast["Speech"], tp - 8, tp + 2), win_max(sig.t, sig.tonal, tp - 12, tp + 1),
                    win_max(sig.t, sig.tonal, tp + 1, tp + 25)]
            spot = [float(cache_window(c, tp - 12, tp + 2)[c.classes.index("SHOT")]),
                    float(cache_window(cp, tp - 12, tp + 2)[cp.classes.index("SHOT")]) if cp is not None else 0.0]
            rows.append(dict(t=tp, group=g, hand=np.array(hand), spot=np.array(spot), emb=emb_window(a, tp - 8, tp + 2)))
        data[key] = rows
    return data


def lomo(data, label_fn, feat_fn, C=0.1) -> tuple[float, float, int, str]:
    """Un partido fuera: AUC y exactitud equilibrada agregadas sobre los 4 partidos (predicciones concatenadas)."""
    ys, ps = [], []
    for key in data:
        tr = [k for k in data if k != key]
        Xtr = np.array([feat_fn(r) for k in tr for r in data[k] if label_fn(r) is not None])
        ytr = np.array([label_fn(r) for k in tr for r in data[k] if label_fn(r) is not None])
        te = [r for r in data[key] if label_fn(r) is not None]
        if not te or len(set(ytr)) < 2:
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000)).fit(Xtr, ytr)
        ps += list(clf.predict_proba(np.array([feat_fn(r) for r in te]))[:, 1])
        ys += [label_fn(r) for r in te]
    ys, ps = np.array(ys), np.array(ps)
    if len(set(ys)) < 2:
        return float("nan"), float("nan"), len(ys), ""
    return roc_auc_score(ys, ps), balanced_accuracy_score(ys, ps >= 0.5), len(ys), f"{int(ys.sum())} positivos"


def part1(sigs, auds) -> None:
    data = peak_dataset(sigs, auds)
    say("## 1. Clasificar los picos de audio (30/h) dejando un partido fuera")
    say()
    cnt = Counter(r["group"] for rows in data.values() for r in rows)
    say("Picos: " + ", ".join(f"{g} {n}" for g, n in cnt.most_common()) + f" (total {sum(cnt.values())}).")
    say()
    say("| Tarea | n (positivos) | rasgos a mano: AUC / exact. equil. | + spotter | embedding AST | mano + spotter + embedding |")
    say("|---|---|---|---|---|---|")
    STOP = ("falta", "córner+libre", "saque de centro")
    tasks = [("ocasión (gol, tiro) frente a parada (falta, córner, libre, saque)",
              lambda r: 1 if r["group"] in ("gol", "tiro") else (0 if r["group"] in STOP else None)),
             ("gol frente a resto", lambda r: 1 if r["group"] == "gol" else 0),
             ("gol o tiro frente a resto", lambda r: 1 if r["group"] in ("gol", "tiro") else 0),
             ("notable (gol, tiro, falta, córner, libre, saque) frente a nada/otro", lambda r: 1 if r["group"] in NOTABLE else 0),
             ("falta frente a resto", lambda r: 1 if r["group"] == "falta" else 0)]
    for name, lab in tasks:
        cells = []
        for feat, C in ((lambda r: r["hand"], 0.3), (lambda r: np.concatenate([r["hand"], r["spot"]]), 0.3),
                        (lambda r: r["emb"], 0.02), (lambda r: np.concatenate([r["hand"], r["spot"], r["emb"]]), 0.02)):
            auc, bacc, n, pos = lomo(data, lab, feat, C)
            cells.append(f"{auc:.2f} / {bacc:.0%}")
        say(f"| {name} | {n} ({pos}) | " + " | ".join(cells) + " |")
    say()


def part2(sigs, auds) -> None:
    say("## 2. Detector denso de ocasiones (gol ∪ tiro) solo con audio, dejando un partido fuera")
    say()
    say("Por segundo s del tramo: rasgos = embedding de AST de la ventana [s−5, s+5], sonoridad (RMS 1 s, media 3 s y 15 s), "
        "grada, silbato en [s−10, s]. Positivo si hay gol o tiro en [s−12, s]. Picos de la curva (separación 20 s) → "
        "acierto si gol/tiro en [tp−15, tp+3].")
    say()
    grids = {}
    for key, m in MATCHES.items():
        sig, a = sigs[key], auds[key]
        ev = [r for r in gt_events(key) if GROUPS.get(r["cls"]) in ("gol", "tiro")]
        plays = np.array([r["t"] for r in ev])
        s = np.arange(np.ceil(m["span"][0]) + 5, np.floor(m["span"][1]) - 5)
        i = np.clip(np.searchsorted(a.t_ast, s - 5), 0, len(a.t_ast) - 1)
        emb = a.ast_emb[i].astype(np.float32)
        hand = np.array([[win_max(sig.t, sig.rel1, x - 0.5, x + 0.5), win_max(sig.t, sig.rel3, x - 0.5, x + 0.5),
                          win_max(sig.t, sig.rel15, x - 0.5, x + 0.5), win_max(sig.t_ast, sig.crowd, x - 6, x - 4),
                          win_max(sig.t, sig.tonal, x - 10, x)] for x in s])
        y = np.array([bool(((plays >= x - 12) & (plays <= x)).any()) for x in s])
        grids[key] = dict(s=s, X=np.column_stack([hand, emb]), Xh=hand, y=y, plays=plays)

    def peaks_of(s, curve, sep=20.0, k=None):
        order = np.argsort(-curve)
        chosen = []
        for i in order:
            if all(abs(s[i] - t) >= sep for t, _ in chosen):
                chosen.append((float(s[i]), float(curve[i])))
            if k and len(chosen) >= k:
                break
        return np.array([t for t, _ in chosen]), np.array([v for _, v in chosen])

    say("| Partido fuera | gol ∪ tiro | sonoridad 3 s: AP, recall a 20 picos/h | mano (5 rasgos) aprendido: AP, recall | embedding + mano aprendido: AP, recall |")
    say("|---|---:|---|---|---|")
    for key in grids:
        g = grids[key]
        hours = (g["s"][-1] - g["s"][0]) / 3600
        k20 = int(round(20 * hours))
        cells = []
        for name, Xf in (("rel3", None), ("hand", "Xh"), ("emb", "X")):
            if Xf is None:
                curve = g["Xh"][:, 1]
            else:
                tr = [k for k in grids if k != key]
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.02 if Xf == "X" else 0.3, class_weight="balanced", max_iter=2000))
                clf.fit(np.concatenate([grids[k][Xf] for k in tr]), np.concatenate([grids[k]["y"] for k in tr]))
                curve = clf.predict_proba(g[Xf])[:, 1]
            pt, ps = peaks_of(g["s"], curve)
            ap = ap_score(g["plays"], pt, ps, -3, 15)   # jugada en [tp-15, tp+3]  <=> tp en [t-3, t+15]
            pt20 = pt[:k20]
            rec = sum(any(tp - 15 <= t <= tp + 3 for tp in pt20) for t in g["plays"])
            cells.append(f"AP {ap:.2f}, {rec}/{len(g['plays'])}")
        say(f"| {key} | {len(g['plays'])} | " + " | ".join(cells) + " |")
    say()


def main() -> None:
    sigs = {k: Signals(k) for k in MATCHES}
    auds = {k: audio(k) for k in MATCHES}
    say("# Audio aprendido en los 4 partidos amateur (un partido fuera)")
    say()
    part1(sigs, auds)
    part2(sigs, auds)
    (OUT / "aprendido.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
