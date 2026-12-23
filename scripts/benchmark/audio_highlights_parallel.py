"""Jugadas de resumen (goles + ocasiones) frente al audio y a los detectores visuales, en paralelo (§7.16, sección 6).

Verdad: ``output/cruce_soccerhigh/referencias.json`` (La Roca y Vandalia: goles y tiros sin gol; supuesto: toda
ocasión con tiro entra en el resumen). Señales por segundo en tiempo del vídeo completo:
- audio: ``rms_sus15`` y AST grada (``audio_peaks_events``);
- imagen: probabilidad de SoccerHigh (``*/soccerhigh_scores.npy``, 2 fps) y SHOT / GOAL de T-DEED ``challenge2``
  (las anclas visuales de producción).

1. Puesto de cada jugada: percentil de su respuesta entre todas las ventanas del tramo anotado.
2. Disparadores en paralelo: K picos por hora de cada detector (supresión 20 s); jugadas encontradas por cada uno y
   por la unión audio + imagen con el mismo presupuesto de picos.
3. Segundo decisor sobre los picos de audio: el clasificador ocasión / parada de ``audio_detect_classify``, entrenado
   con el otro partido (+ goles de Mallorca), descarta los picos que ve como «parada».

    docker exec -w /app Sports-Classification python -m scripts.benchmark.audio_highlights_parallel \\
        > output/audio_highlights/parallel.log
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.benchmark.audio_detect_classify import BIG, features, load
from scripts.benchmark.audio_peaks_events import MATCHES, load_events, peaks

REF = json.loads(Path("output/cruce_soccerhigh/referencias.json").read_text())["matches"]
VISUAL = {
    "la_roca": {"sh": "output/cruce_soccerhigh/la_roca_soccerhigh/soccerhigh_scores.npy",
                "tdeed": "output/la_roca_inferencia/la_roca_56m.tdeed.SoccerNetBall_challenge2.npz", "offset": 0.0},
    "vandalia": {"sh": "output/vandalia/soccerhigh/soccerhigh_scores.npy",
                 "tdeed": "output/vandalia/vandalia_2t.tdeed.SoccerNetBall_challenge2.npz", "offset": 2722.72},
}
RATES = [10, 20, 30]


def per_second(values: np.ndarray, times: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros(n, np.float32)
    idx = np.clip(times.astype(int), 0, n - 1)
    np.maximum.at(out, idx, values.astype(np.float32))
    return out


def visual(key: str, n: int) -> dict[str, np.ndarray]:
    v = VISUAL[key]
    sh = np.load(v["sh"])
    z = np.load(v["tdeed"])
    cls = [str(c) for c in z["classes"]]
    t = np.arange(len(z["probs"])) * int(z["stride"]) / float(z["fps"]) + v["offset"]
    return {"soccerhigh": per_second(sh, np.arange(len(sh)) / 2.0, n),
            "tdeed_shot": per_second(z["probs"][:, cls.index("SHOT")], t, n),
            "tdeed_goal": per_second(z["probs"][:, cls.index("GOAL")], t, n)}


# Ventana de respuesta de cada señal alrededor de una jugada en t (la de rms_sus15 indexa el inicio de su media).
WIN = {"rms_sus15": (-15, 2), "grada": (-2, 15), "soccerhigh": (-8, 8), "tdeed_shot": (-3, 3), "tdeed_goal": (-3, 8)}


def wmax(v: np.ndarray, t: float, sig: str) -> float:
    a, b = WIN[sig]
    return float(v[int(max(0, t + a)): int(min(len(v), t + b + 1))].max())


def top_peaks(v: np.ndarray, lo: int, hi: int, k: int) -> list[int]:
    return sorted(sorted(peaks(v, -1e9, lo, hi, nms_s=20), key=lambda p: -v[p])[:k])


def hit(play_t: float, pk: list[int], sig: str) -> bool:
    a, b = WIN[sig]
    return any(play_t + a - 1 <= p <= play_t + b + 1 for p in pk)


def main() -> None:
    sigs = ["rms_sus15", "grada", "soccerhigh", "tdeed_shot", "tdeed_goal"]
    data = {}
    for key in ["la_roca", "vandalia"]:
        s = load(key)
        n = len(s["rms_rel"])
        s.update(visual(key, n))
        ref = REF[key]
        lo, hi = (int(x) for x in ref["annotated_range_s"])
        hi = min(hi, n - 16)
        plays = [(g["t_s"], "gol") for g in ref["goals"]] + [(c["t_s"], "ocasión") for c in ref["chances"]]
        data[key] = (s, sorted(plays), lo, hi, load_events(MATCHES[key]["csv"]))

    # 1. Puesto de cada jugada
    print("## 1. Percentil de cada jugada de resumen entre todas las ventanas del tramo (100 = la más alta)\n")
    print("| Partido | t | jugada | RMS (dB) | RMS | grada | SoccerHigh | T-DEED tiro | T-DEED gol |")
    print("|---|---|---|---|---|---|---|---|---|")
    pct = {sig: {"gol": [], "ocasión": []} for sig in sigs}
    for key, (s, plays, lo, hi, _) in data.items():
        base = {sig: np.array([wmax(s[sig], t, sig) for t in range(lo, hi)]) for sig in sigs}
        for t, kind in plays:
            row = []
            for sig in sigs:
                p = 100 * np.mean(base[sig] < wmax(s[sig], t, sig))
                pct[sig][kind].append(p)
                row.append(f"{p:.0f}")
            print(f"| {key} | {int(t // 3600)}:{int(t % 3600 // 60):02d}:{int(t % 60):02d} | {kind} | "
                  f"{wmax(s['rms_sus15'], t, 'rms_sus15'):.1f} | " + " | ".join(row) + " |")
    print("\n| Señal | percentil mediano de los goles | … de las ocasiones | ocasiones ≥ p90 |\n|---|---|---|---|")
    for sig in sigs:
        oc = np.array(pct[sig]["ocasión"])
        print(f"| {sig} | {np.median(pct[sig]['gol']):.0f} | {np.median(oc):.0f} | {(oc >= 90).sum()}/{len(oc)} |")

    # 2. Disparadores en paralelo
    print("\n## 2. Disparadores en paralelo: K picos por hora de cada detector (La Roca + Vandalia: 6 goles y 14 ocasiones)\n")
    print("| Detector | picos/h | picos | jugadas encontradas (gol / ocasión) | picos sobre jugada | picos sobre falta, córner o libre |")
    print("|---|---|---|---|---|---|")
    combos = {"audio (RMS)": ["rms_sus15"], "audio (grada)": ["grada"], "SoccerHigh": ["soccerhigh"],
              "T-DEED tiro": ["tdeed_shot"], "audio RMS + SoccerHigh": ["rms_sus15", "soccerhigh"],
              "audio RMS + T-DEED tiro": ["rms_sus15", "tdeed_shot"],
              "audio RMS + SoccerHigh + T-DEED tiro": ["rms_sus15", "soccerhigh", "tdeed_shot"]}
    for rate in RATES:
        for name, members in combos.items():
            found = {"gol": 0, "ocasión": 0}
            n_pk = on_play = on_other = 0
            for key, (s, plays, lo, hi, ev) in data.items():
                k = max(1, round(rate * (hi - lo) / 3600 / len(members)))   # mismo presupuesto total
                pks = {sig: top_peaks(s[sig], lo, hi, k) for sig in members}
                for sig, pk in pks.items():
                    n_pk += len(pk)
                    for p in pk:
                        a, b = WIN[sig]
                        if any(t + a - 1 <= p <= t + b + 1 for t, _ in plays):
                            on_play += 1
                        elif any(p - b - 1 <= e <= p - a + 1 for e, l in ev if l in ("foul", "corner", "free kick")):
                            on_other += 1
                for t, kind in plays:
                    found[kind] += any(hit(t, pk, sig) for sig, pk in pks.items())
            tot = {kd: sum(1 for d in data.values() for _, k2 in d[1] if k2 == kd) for kd in ("gol", "ocasión")}
            print(f"| {name} | {rate} | {n_pk} | **{found['gol'] + found['ocasión']}/{sum(tot.values())}** "
                  f"({found['gol']}/{tot['gol']} / {found['ocasión']}/{tot['ocasión']}) | {on_play / n_pk:.0%} | "
                  f"{on_other / n_pk:.0%} |")

    # 3. Segundo decisor sobre los picos de audio
    mall = load("mallorca")
    mall_goals = [g["t_s"] for g in json.loads(Path("ground_truth/highlights_goals.json").read_text())
                  ["matches"]["mallorca"]["goals"]]
    print("\n## 3. Picos de audio (RMS) + segundo decisor ocasión / parada (entrenado con el otro partido)\n")
    print("| Picos/h | partido | picos | jugadas encontradas | picos tras el decisor | jugadas que quedan | picos de falta/córner/libre antes → después | resto antes → después |")
    print("|---|---|---|---|---|---|---|---|")
    for rate in RATES:
        for key, (s, plays, lo, hi, ev) in data.items():
            X, y = [], []
            for other, (so, _, _, _, evo) in data.items():
                if other == key:
                    continue
                for e, l in evo:
                    if l in BIG and int(e) + 30 < len(so["rms_rel"]):
                        X.append(features(so, e))
                        y.append("ocasión" if BIG[l] in ("gol", "tiro") else "parada")
            for g in mall_goals:
                X.append(features(mall, g))
                y.append("ocasión")
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=5000, class_weight="balanced"))
            clf.fit(X, y)
            k = max(1, round(rate * (hi - lo) / 3600))
            pk = top_peaks(s["rms_sus15"], lo, hi, k)
            louds = [p + int(np.argmax(s["rms_rel"][p: p + 15])) for p in pk]
            # El evento precede a la reacción: se clasifica en t_fuerte − 1 s.
            keep = [t for t in louds if clf.predict([features(s, t - 1)])[0] == "ocasión"]

            def count(ts):
                found = sum(any(pt - 3 <= t <= pt + 15 for t in ts) for pt, _ in plays)
                stop = sum(1 for t in ts if not any(pt - 3 <= t <= pt + 15 for pt, _ in plays)
                           and any(t - 15 <= e <= t + 3 for e, l in ev if l in ("foul", "corner", "free kick")))
                rest = sum(1 for t in ts if not any(pt - 3 <= t <= pt + 15 for pt, _ in plays)) - stop
                return found, stop, rest

            f0, s0, r0 = count(louds)
            f1, s1, r1 = count(keep)
            print(f"| {rate} | {key} | {len(louds)} | {f0}/{len(plays)} | {len(keep)} | {f1}/{len(plays)} | "
                  f"{s0} → {s1} | {r0} → {r1} |")

    candidate_scores(data, mall, mall_goals)


def candidate_scores(data, mall, mall_goals, vis_rate: int = 20, audio_rate: int = 10) -> None:
    """4. ¿Separan las puntuaciones los candidatos con jugada de los falsos? Candidatos = T-DEED tiro (20/h) + audio
    RMS (10/h), fundidos si distan ≤ 10 s. Cada puntuación se pasa a percentil dentro de su partido."""
    from sklearn.metrics import roc_auc_score

    rows = []           # (partido, t, fuentes, etiqueta, {puntuación: valor})
    for key, (s, plays, lo, hi, ev) in data.items():
        h = (hi - lo) / 3600
        cand = [(float(p), "imagen") for p in top_peaks(s["tdeed_shot"], lo, hi, round(vis_rate * h))]
        for p in top_peaks(s["rms_sus15"], lo, hi, round(audio_rate * h)):
            cand.append((float(p + int(np.argmax(s["rms_rel"][p: p + 15])) - 1), "audio"))
        cand.sort()
        merged: list[list] = []
        for t, src in cand:
            if merged and t - merged[-1][0] <= 10:
                merged[-1][1].add(src)
            else:
                merged.append([t, {src}])
        X, y = [], []                       # decisor ocasión / parada entrenado con el otro partido + Mallorca
        for other, (so, _, _, _, evo) in data.items():
            if other != key:
                for e, l in evo:
                    if l in BIG and int(e) + 30 < len(so["rms_rel"]):
                        X.append(features(so, e))
                        y.append("ocasión" if BIG[l] in ("gol", "tiro") else "parada")
        for g in mall_goals:
            X.append(features(mall, g))
            y.append("ocasión")
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=5000, class_weight="balanced"))
        clf.fit(X, y)
        i_oc = list(clf.classes_).index("ocasión")
        base = {sig: np.sort([wmax(s[sig], t, sig) for t in range(lo, hi)])
                for sig in ["rms_sus15", "grada", "tdeed_shot", "tdeed_goal", "soccerhigh"]}
        for t, srcs in merged:
            # el pico de audio va tras la jugada y el de imagen en ella: se mira [t − 5, t + 5] y se toma el máximo
            sc = {sig: max(np.searchsorted(base[sig], wmax(s[sig], t + d, sig)) / len(base[sig]) for d in (-5, 0, 5))
                  for sig in base}
            sc["p_ocasion"] = float(clf.predict_proba([features(s, t)])[0, i_oc])
            near = [k for pt, k in plays if pt - 5 <= t <= pt + 15]
            lab = "gol" if "gol" in near else ("ocasión" if near else "falso")
            rows.append((key, t, "+".join(sorted(srcs)), lab, sc))

    sc_names = ["rms_sus15", "grada", "tdeed_shot", "tdeed_goal", "soccerhigh", "p_ocasion"]
    combos = {"audio + T-DEED tiro": ["rms_sus15", "tdeed_shot"],
              "audio + T-DEED tiro + SoccerHigh": ["rms_sus15", "tdeed_shot", "soccerhigh"],
              "audio + T-DEED tiro + decisor": ["rms_sus15", "tdeed_shot", "p_ocasion"],
              "todo": ["rms_sus15", "grada", "tdeed_shot", "tdeed_goal", "soccerhigh", "p_ocasion"]}
    for r in rows:
        for name, ks in combos.items():
            r[4][name] = float(np.mean([r[4][k] for k in ks]))
    y = np.array([r[3] != "falso" for r in rows])
    print(f"\n## 4. Puntuación de los candidatos: {len(rows)} (T-DEED {vis_rate}/h + audio {audio_rate}/h, fundidos a "
          f"≤ 10 s), {y.sum()} con jugada y {(~y).sum()} falsos\n")
    print("| Puntuación (percentil en el partido) | AUC con jugada / falso | mediana con jugada | mediana falsos |")
    print("|---|---|---|---|")
    for name in sc_names + list(combos):
        v = np.array([r[4][name] for r in rows])
        print(f"| {name} | {roc_auc_score(y, v):.2f} | {np.median(v[y]):.2f} | {np.median(v[~y]):.2f} |")
    for name in ["audio + T-DEED tiro", "todo"]:
        print(f"\nOrden por `{name}` (los dos partidos, cada uno con su lista):\n")
        print("| Partido | primeros N | con jugada | goles | ocasiones | jugadas distintas |\n|---|---|---|---|---|---|")
        for key, (_, plays, _, _, _) in data.items():
            rk = sorted([r for r in rows if r[0] == key], key=lambda r: -r[4][name])
            for n_top in (5, 10, 15, len(rk)):
                top = rk[:n_top]
                found = {pt for pt, _ in plays for r in top if pt - 5 <= r[1] <= pt + 15}
                print(f"| {key} | {n_top} | {sum(r[3] != 'falso' for r in top)} | {sum(r[3] == 'gol' for r in top)} | "
                      f"{sum(r[3] == 'ocasión' for r in top)} | {len(found)}/{len(plays)} |")


if __name__ == "__main__":
    main()
