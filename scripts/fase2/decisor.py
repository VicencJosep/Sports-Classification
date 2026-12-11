"""Fase 2, v0: decisor aprendido sobre las fichas de candidatos (sin GPU).

Entrena un clasificador de árboles (HistGradientBoosting) que, para cada candidato de «hay acción», decide la clase
(o fondo) mirando su ficha (antes / en / después del instante, cabeza de eventos de SoccerNet-v2, ritmo, audio). Se
compara con la etiqueta que pone el detector sobre los MISMOS candidatos: si el decisor gana, la información de contexto
corrige la clase sin tocar el detector (§7.23 §3).

Entrenamiento solo con partidos que ningún detector vio (FOOTPASS train); evaluación en FOOTPASS val (3 partidos). El
umbral de decisión se elige en el entrenamiento por validación cruzada por partidos, nunca en la evaluación.

Métrica: por clase, precisión / recall / F1 a ±0,5 s y 1 a 1 (el emparejamiento ya lo hizo ficha.py); los eventos sin
candidato cuentan como no detectados.

Uso (contenedor): python -m scripts.fase2.decisor --train output/fase2/fichas/footpass_train.npz \
                      --eval output/fase2/fichas/footpass_valid.npz --md-out output/fase2/decisor_v0.md
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

CLASSES = ["drive", "pass", "cross", "throw-in", "shot", "header"]
# Entrada y bloqueo fuera del vocabulario (decisión del usuario, 2026-12-01: FOOTPASS los define distinto que BAS y no se
# aprenden, §7.24): sus candidatos no cuentan ni como acierto ni como fallo y no entrenan.
IGNORE = ("tackle", "block")
BAS_TO_FP = {"PASS": "pass", "HIGH PASS": "pass", "DRIVE": "drive", "CROSS": "cross", "THROW IN": "throw-in",
             "SHOT": "shot", "GOAL": "shot", "HEADER": "header"}
GRID = np.round(np.arange(0.05, 0.96, 0.025), 3)


def load(path: Path) -> dict:
    z = np.load(path, allow_pickle=True)
    d = {k: z[k] for k in z.files}
    keep = ~np.isin(d["y"], IGNORE)
    for k in ("X", "y", "match", "t", "score"):
        if k in d and len(d[k]) == len(keep):
            d[k] = d[k][keep]
    return d


def class_scores(d: dict, models: list[str]) -> np.ndarray:
    """Probabilidad por clase FOOTPASS (BAS sumado por clase) promediada entre modelos: (N, nº de clases)."""
    names = list(d["names"])
    per = np.zeros((len(d["X"]), len(CLASSES)), np.float32)
    for m in models:
        for bas, fp in BAS_TO_FP.items():
            key = f"{m}:{bas}"
            if key in names:
                per[:, CLASSES.index(fp)] += d["X"][:, names.index(key)]
    return per / len(models)


def detector_prediction(d: dict, model: str) -> tuple[np.ndarray, np.ndarray]:
    """Clase y confianza «hay acción» del detector en cada candidato (lo que hace el pipeline: un umbral global)."""
    per = class_scores(d, [model])
    return np.array(CLASSES)[per.argmax(1)], d["X"][:, list(d["names"]).index(f"{model}:hay_accion")]


def class_prediction(d: dict, models: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Clase y su propia probabilidad (para umbral por clase), promediando modelos si hay varios."""
    per = class_scores(d, models)
    return np.array(CLASSES)[per.argmax(1)], per.max(1)


def best_thr_per_class(pred, score, y, missed) -> dict:
    out = {}
    for c in CLASSES:
        def f1(t):
            sel = (pred == c) & (score >= t)
            tp = int((sel & (y == c)).sum()); fp = int((sel & (y != c)).sum())
            return prf(tp, fp, int((y == c).sum()) - tp + missed.get(c, 0))[2]
        out[c] = float(max(GRID, key=f1))
    return out


def counts(pred: np.ndarray, score: np.ndarray, y: np.ndarray, thr, missed: Counter) -> dict:
    """thr: umbral global (float) o por clase (dict)."""
    out = {}
    for c in CLASSES:
        sel = (pred == c) & (score >= (thr[c] if isinstance(thr, dict) else thr))
        tp = int((sel & (y == c)).sum())
        fp = int((sel & (y != c)).sum())
        fn = int((y == c).sum()) - tp + missed.get(c, 0)
        out[c] = (tp, fp, fn)
    return out


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def micro(cnt: dict) -> tuple[float, float, float]:
    return prf(*(sum(v[i] for v in cnt.values()) for i in range(3)))


def best_thr(pred, score, y, missed) -> float:
    return float(max(GRID, key=lambda t: micro(counts(pred, score, y, t, missed))[2]))


def fit(X, y, seed=0):
    # pesos: raíz de la frecuencia inversa (las clases raras pesan más sin desbordar la precisión)
    freq = Counter(y)
    w = np.array([1.0 / np.sqrt(freq[v]) for v in y])
    w *= len(w) / w.sum()
    clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                         early_stopping=True, validation_fraction=0.1, random_state=seed)
    clf.fit(X, y, sample_weight=w)
    return clf


def decide(clf, X) -> tuple[np.ndarray, np.ndarray]:
    P = clf.predict_proba(X)
    cl = list(clf.classes_)
    act = [i for i, c in enumerate(cl) if c != "background"]
    j = np.array(act)[P[:, act].argmax(1)]
    return np.array(cl)[j], P[np.arange(len(P)), j]


def missed_counter(d: dict) -> Counter:
    return Counter(str(m[2]) for m in d["missed"]) if len(d["missed"]) else Counter()


def signal_group(name: str, ref_model: str) -> str:
    """Grupo de señal de un rasgo (para la ablación): lo que el agente tendría como herramientas separadas."""
    p = name.split(":")[0]
    if p == ref_model:
        return "instante_ref"
    if p.startswith("despues_"):
        return "bas_despues"
    if p.startswith("sn_"):
        return "eventos_sn"
    if p in ("ritmo", "audio", "partido", "estado"):
        return p
    return "instante_otros"


# ablación acumulativa: cada fila añade un grupo de señales a la anterior (las que no añaden rasgos se saltan)
ABLATION = [("Detector de referencia en el instante", ["instante_ref"]),
            ("+ AdaSpot-b en el instante", ["instante_otros"]),
            ("+ acciones BAS después (0-40 s)", ["bas_despues"]),
            ("+ eventos SN-v2 antes / en / después", ["eventos_sn"]),
            ("+ ritmo", ["ritmo"]),
            ("+ audio y posición en el partido", ["audio", "partido"]),
            ("+ estado del juego (posiciones anotadas de FOOTPASS, `estado.py`)", ["estado"])]


def train_decisor(Xtr, ytr, groups, miss_tr, Xev):
    """Umbral por validación cruzada por partidos en el entrenamiento; modelo final con todo el entrenamiento."""
    oof_c, oof_s = np.empty(len(ytr), object), np.zeros(len(ytr))
    for k, (a, b) in enumerate(GroupKFold(n_splits=min(5, len(set(groups)))).split(Xtr, ytr, groups)):
        clf = fit(Xtr[a], ytr[a], seed=k)
        oof_c[b], oof_s[b] = decide(clf, Xtr[b])
    thr = best_thr(oof_c.astype(str), oof_s, ytr, miss_tr)
    clf = fit(Xtr, ytr)
    c, s = decide(clf, Xev)
    return thr, c, s, clf


def doubt_report(clf, X, c, s, y, thr, missed, n_matches, taus=(0.5, 0.6, 0.7, 0.8)) -> list[str]:
    """Zona de duda: candidatos cuya clase más probable (fondo incluido) no llega a τ. Es donde el agente consultaría la
    comprensión de vídeo; el techo es el F1 si esa consulta acertara siempre (la decisión pasa a ser la verdad: acción
    correcta o descartar). Da el coste (consultas por partido) frente a lo máximo que se puede ganar."""
    pmax = clf.predict_proba(X).max(1)
    base = counts(c, s, y, thr, missed)
    above = s >= thr
    errs = (above & (c != y)) | (~above & (y != "background"))
    mf = lambda cnt: 100 * np.mean([prf(*cnt[k])[2] for k in CLASSES])
    lines = ["", f"**Zona de duda y techo del agente** (sin consultar: micro-F1 {100 * micro(base)[2]:.1f}, macro-F1 "
                 f"{mf(base):.1f}, F1 tiro {100 * prf(*base['shot'])[2]:.0f}; {errs.sum()} errores con candidato)", "",
             "| Duda si p máx < τ | Consultas por partido | Errores dentro | Techo micro-F1 | Techo macro-F1 | Techo F1 tiro |",
             "|---:|---:|---:|---:|---:|---:|"]
    for tau in taus:
        zone = pmax < tau
        oc, os_ = c.copy().astype(object), s.copy()
        act = zone & (y != "background")
        oc[act], os_[act] = y[act], 1.0
        os_[zone & (y == "background")] = 0.0
        ceil = counts(oc.astype(str), os_, y, thr, missed)
        lines.append(f"| {tau:.1f} | {zone.sum() / n_matches:.0f} | {100 * (errs & zone).sum() / max(errs.sum(), 1):.0f} % | "
                     f"{100 * micro(ceil)[2]:.1f} | {mf(ceil):.1f} | {100 * prf(*ceil['shot'])[2]:.0f} |")
    return lines


def confusion_line(name, c, s, y, thr, cls="shot") -> str:
    m = y == cls
    got = Counter(np.where(s[m] >= thr, c[m], "descartado"))
    return f"- {name}: " + ", ".join(f"{k} {v}" for k, v in got.most_common())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--ref-model", default="SoccerNetBall_challenge2")
    ap.add_argument("--ablation", action="store_true", help="añade la tabla de ablación acumulativa por grupos de señales")
    ap.add_argument("--md-out", type=Path)
    args = ap.parse_args()
    tr, ev = load(args.train), load(args.eval)
    assert list(tr["names"]) == list(ev["names"]), "las fichas de entrenamiento y evaluación tienen rasgos distintos"
    ytr = np.array([v if v in CLASSES else "background" for v in tr["y"]])
    yev = np.array([v if v in CLASSES else "background" for v in ev["y"]])
    miss_tr, miss_ev = missed_counter(tr), missed_counter(ev)
    groups = tr["match"]
    thr_dec, dec_c, dec_s, clf = train_decisor(tr["X"], ytr, groups, miss_tr, ev["X"])

    # líneas base sin entrenar, mismo procedimiento de umbral (elegido en el entrenamiento): el detector tal como lo usa el
    # pipeline (umbral global sobre «hay acción»), el detector con umbral por clase (calibración) y la media de los dos
    # detectores con umbral por clase (combinación sin aprender)
    det_c_tr, det_s_tr = detector_prediction(tr, args.ref_model)
    thr_det = best_thr(det_c_tr, det_s_tr, ytr, miss_tr)
    det_c, det_s = detector_prediction(ev, args.ref_model)
    names = [str(n) for n in tr["names"]]
    both = [m for m in (args.ref_model, "AdaSpot_big") if f"{m}:PASS" in names]
    rows = [("Producción, umbral global", thr_det, det_c, det_s)]
    for label, models in ((f"Producción, umbral por clase", [args.ref_model]), ("Media producción + AdaSpot-b, umbral por clase", both)):
        if len(models) == 1 and label.startswith("Media"):
            continue
        pc_tr, ps_tr = class_prediction(tr, models)
        thr_pc = best_thr_per_class(pc_tr, ps_tr, ytr, miss_tr)
        rows.append((label, thr_pc, *class_prediction(ev, models)))
    rows.append(("Decisor v0", thr_dec, dec_c, dec_s))
    rows = [(name, t, counts(c, s, yev, t, miss_ev)) for name, t, c, s in rows]
    n_ev = Counter(yev) + miss_ev
    thr_txt = lambda t: "por clase" if isinstance(t, dict) else f"umbral {t:.2f}"
    lines = [f"**Fase 2 en {args.eval.name}** (entrena con {args.train.name}: {len(set(tr['match']))} partidos, "
             f"{len(ytr)} candidatos; evalúa {len(set(ev['match']))} partidos, {len(yev)} candidatos; entrada y bloqueo fuera). "
             "Umbrales elegidos en el entrenamiento. P / R por clase a ±0,5 s.", "",
             "| Clase | Nº | " + " | ".join(f"{n} ({thr_txt(t)})" for n, t, _ in rows) + " |",
             "|---|---:|" + "---|" * len(rows)]
    for c in CLASSES:
        cells = []
        for _, _, cnt in rows:
            p, r, f = prf(*cnt[c])
            cells.append(f"{100 * p:.0f} / {100 * r:.0f} (F1 {100 * f:.0f})")
        lines.append(f"| {c} | {n_ev[c]} | " + " | ".join(cells) + " |")
    tot = []
    for _, _, cnt in rows:
        p, r, f = micro(cnt)
        tot.append(f"**{100 * p:.0f} / {100 * r:.0f} (F1 {100 * f:.0f})**")
    lines.append(f"| **Total** | {sum(n_ev[c] for c in CLASSES)} | " + " | ".join(tot) + " |")
    macro = []
    for _, _, cnt in rows:
        macro.append(f"{100 * np.mean([prf(*cnt[c])[2] for c in CLASSES]):.1f}")
    lines.append(f"| Macro-F1 | | " + " | ".join(macro) + " |")
    for name, t, _ in rows:
        if isinstance(t, dict):
            lines.append(f"- Umbrales de «{name}»: " + ", ".join(f"{c} {v:.2f}" for c, v in t.items()))
    lines += doubt_report(clf, ev["X"], dec_c, dec_s, yev, thr_dec, miss_ev, len(set(ev["match"])))
    lines += ["", "**Tiros con candidato: qué decide cada uno**"]
    lines.append(confusion_line("Detector", det_c, det_s, yev, thr_det))
    lines.append(confusion_line("Decisor v0", dec_c, dec_s, yev, thr_dec))

    if args.ablation:
        names = [str(n) for n in tr["names"]]
        gof = np.array([signal_group(n, args.ref_model) for n in names])
        lines += ["", "**Ablación acumulativa por señales** (mismo procedimiento de umbral en cada fila)", "",
                  "| Señales | Nº rasgos | Micro P / R / F1 | Macro-F1 | F1 tiro | F1 cabezazo | F1 centro |",
                  "|---|---:|---|---:|---:|---:|---:|"]
        used, n_prev = [], 0
        for label, gs in ABLATION:
            used += gs
            cols = np.isin(gof, used)
            if cols.sum() == n_prev:
                continue
            n_prev = int(cols.sum())
            t, c, s, _ = train_decisor(tr["X"][:, cols], ytr, groups, miss_tr, ev["X"][:, cols])
            cnt = counts(c, s, yev, t, miss_ev)
            p, r, f = micro(cnt)
            mf = np.mean([prf(*cnt[k])[2] for k in CLASSES])
            per = [100 * prf(*cnt[k])[2] for k in ("shot", "header", "cross")]
            lines.append(f"| {label} | {cols.sum()} | {100 * p:.0f} / {100 * r:.0f} / {100 * f:.1f} | {100 * mf:.1f} | "
                         + " | ".join(f"{v:.0f}" for v in per) + " |")
            print(lines[-1], flush=True)
    md = "\n".join(lines)
    print(md)
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md + "\n")


if __name__ == "__main__":
    main()
