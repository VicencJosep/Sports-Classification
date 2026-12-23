"""¿Puede el audio detectar «gran acción» (gol, tiro, falta, córner) y decir cuál es? Amateur, cámara única (§7.16).

1. Detección: los K picos más altos por hora de cada partido (umbral relativo al partido; supresión 20 s). Un pico es
   acierto si hay gol, tiro, falta, córner o libre anotado en [t_fuerte − 15, t_fuerte + 3]; un evento queda
   detectado si algún pico cae en [t − 3, t + 15].
2. Clasificación (instante del evento conocido: cota superior): rasgos de audio en [t − 2, t + 15] y validación
   dejando uno fuera; clases gol / tiro sin gol / falta / córner + libre (los 3 goles de Mallorca, añadidos).

    docker exec -w /app Sports-Classification python -m scripts.benchmark.audio_detect_classify \\
        > output/audio_highlights/detect_classify.log
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.benchmark.audio_highlights_probe import OUT, derived, relative
from scripts.benchmark.audio_peaks_events import MATCHES, grada, load_events, peaks

BIG = {"goal": "gol", "shot": "tiro", "foul": "falta", "corner": "córner+libre", "free kick": "córner+libre"}
CLASSES = ["gol", "tiro", "falta", "córner+libre"]
RATES = [6, 10, 15, 20, 30, 45, 60]          # picos por hora


def load(key: str) -> dict[str, np.ndarray]:
    s = derived(dict(np.load(OUT / "cache" / f"{key}.npz")))
    s["grada"] = grada(s)
    for c in ["Clapping", "Speech", "Yell", "Screaming", "Hubbub, speech noise, speech babble"]:
        s[f"ast:{c}_rel"] = relative(np.log(s[f"ast:{c}"] + 1e-4))
    zr = (s["rms_sus15"] - s["rms_sus15"].mean()) / s["rms_sus15"].std()
    zg = (s["grada"] - s["grada"].mean()) / s["grada"].std()
    s["mixta"] = np.maximum(zr, zg)
    return s


def detection(data) -> None:
    print("\n## 1. Detección: K picos por hora en cada partido (La Roca 50 min + Vandalia 45 min)\n")
    for sig in ["rms_sus15", "grada", "mixta"]:
        print(f"\n### Señal `{sig}`\n")
        print("| Picos/h | picos | aciertos | falsos | falsos/h | precisión | detectados: gol | tiro | falta | córner+libre |"
              " total |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for rate in RATES:
            n_pk = tp = 0
            hours = 0.0
            det = {c: [0, 0] for c in CLASSES}
            fp_kind: dict[str, int] = {}
            for key, (s, ev, lo, hi) in data.items():
                hours += (hi - lo) / 3600
                k = max(1, round(rate * (hi - lo) / 3600))
                pk = peaks(s[sig], -1e9, lo, hi, nms_s=20)
                pk = sorted(pk, key=lambda p: -s[sig][p])[:k]
                louds = [p + int(np.argmax(s["rms_rel"][p: p + 15])) if sig == "rms_sus15" else p for p in pk]
                n_pk += len(louds)
                for t in louds:
                    near = [BIG[l] for e, l in ev if t - 15 <= e <= t + 3 and l in BIG]
                    if near:
                        tp += 1
                    else:
                        other = [l for e, l in ev if t - 15 <= e <= t + 3]
                        kind = "sin evento" if not other else other[0]
                        fp_kind[kind] = fp_kind.get(kind, 0) + 1
                for e, l in ev:
                    if l in BIG:
                        c = BIG[l]
                        det[c][1] += 1
                        det[c][0] += any(e - 3 <= t <= e + 15 for t in louds)
            tot = sum(d[0] for d in det.values()), sum(d[1] for d in det.values())
            print(f"| {rate} | {n_pk} | {tp} | {n_pk - tp} | {(n_pk - tp) / hours:.0f} | {tp / n_pk:.0%} | "
                  + " | ".join(f"{det[c][0]}/{det[c][1]}" for c in CLASSES) + f" | {tot[0]}/{tot[1]} ({tot[0] / tot[1]:.0%}) |")
            if rate in (15, 30):
                print(f"|  | falsos de {rate}/h: " + ", ".join(f"{k} {v}" for k, v in sorted(fp_kind.items(),
                                                                                          key=lambda x: -x[1]))
                      + " |" + " |" * 9)


def features(s: dict[str, np.ndarray], t: float) -> list[float]:
    a, b = int(t - 2), int(t + 15)
    rms = s["rms_rel"][a:b]
    f = [rms.max(), rms.mean(), float((rms > 3).sum()), s["rms_rel"][int(t - 10): int(t)].mean(),
         s["rms_rel"][int(t + 15): int(t + 30)].mean()]
    for c in ["Cheering_rel", "Crowd_rel", "Applause_rel", "Clapping_rel", "Shout_rel", "Yell_rel", "Screaming_rel",
              "Speech_rel", "Hubbub, speech noise, speech babble_rel"]:
        f.append(s[f"ast:{c}"][a:b].max())
    f.append(s["ast:Whistle_rel"][int(t - 4): int(t + 5)].max())
    return [float(x) for x in f]


def classification(data, mall) -> None:
    X, y, src = [], [], []
    for key, (s, ev, lo, hi) in data.items():
        for e, l in ev:
            if l in BIG and int(e) + 30 < len(s["rms_rel"]) and int(e) - 10 >= 0:
                X.append(features(s, e))
                y.append(BIG[l])
                src.append(key)
    s_m, goals = mall
    for g in goals:
        X.append(features(s_m, g))
        y.append("gol")
        src.append("mallorca")
    X, y = np.array(X), np.array(y)
    print(f"\n## 2. Clasificación con el instante conocido: {len(y)} eventos ("
          + ", ".join(f"{c} {int((y == c).sum())}" for c in CLASSES) + "), dejando uno fuera\n")
    models = {
        "logística": make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=5000, class_weight="balanced")),
        "bosque": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=0),
    }
    for task, yy in [("4 clases", y),
                     ("ocasión (gol, tiro) / parada (falta, córner, libre)",
                      np.where(np.isin(y, ["gol", "tiro"]), "ocasión", "parada")),
                     ("gol / resto", np.where(y == "gol", "gol", "resto"))]:
        labels = list(dict.fromkeys([c for c in CLASSES + ["ocasión", "parada", "resto"] if c in set(yy)]))
        major = max(np.mean(yy == c) for c in labels)
        print(f"\n### {task} (azar = clase mayoritaria {major:.0%})\n")
        for name, m in models.items():
            pred = cross_val_predict(m, X, yy, cv=LeaveOneOut())
            cm = confusion_matrix(yy, pred, labels=labels)
            bal = np.mean([cm[i, i] / cm[i].sum() for i in range(len(labels))])
            print(f"**{name}**: acierto {np.mean(pred == yy):.0%}, acierto medio por clase {bal:.0%}\n")
            print("| real \\ predicho | " + " | ".join(labels) + " |\n|---|" + "---|" * len(labels))
            for i, c in enumerate(labels):
                print(f"| {c} | " + " | ".join(str(v) for v in cm[i]) + " |")
            print()


def main() -> None:
    data = {}
    for key, m in MATCHES.items():
        s = load(key)
        ev = load_events(m["csv"])
        data[key] = (s, ev, int(ev[0][0]) - 5, min(len(s["rms_rel"]), int(ev[-1][0]) + 5))
    gt = json.loads(Path("ground_truth/highlights_goals.json").read_text())["matches"]["mallorca"]
    detection(data)
    classification(data, (load("mallorca"), [g["t_s"] for g in gt["goals"]]))


if __name__ == "__main__":
    main()
