"""Correlación audio ↔ eventos de la verdad ↔ puntuaciones de los spotters en los 4 partidos amateur (exp/audio-eventos).

Entrada: ``output/audio_eventos/<partido>/audio.npz`` (``features.py``), hojas de verdad y cachés de spotters de ``common``.
Salida: ``output/audio_eventos/correlacion.md`` (tablas) y ``eventos.json`` (una ficha por gol/tiro con audio y top-3).
    docker exec -w /app -e PYTHONPATH=/app Sports-Classification python -m scripts.audio_eventos.correlacion
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from sklearn.metrics import roc_auc_score

from scripts.audio_eventos.common import ES, GROUPS, MATCHES, OUT, audio, cache, cache_window, gt_events, mmss, win_argmax, win_max

MODELS = ["SNB_tv3", "SoccerNetBall_challenge2", "SNB_pano1", "AdaSpot_big", "AdaSpot_big_adabn", "AdaSpot_small_adabn"]
SHORT = {"SNB_tv3": "tv3", "SoccerNetBall_challenge2": "c2", "SNB_pano1": "pano1", "AdaSpot_big": "AdaB",
         "AdaSpot_big_adabn": "AdaB+bn", "AdaSpot_small_adabn": "AdaS+bn"}
CROWD = ["Cheering", "Crowd", "Applause"]
AST_KEEP = ["Cheering", "Crowd", "Applause", "Clapping", "Whistle", "Whistling", "Speech", "Shout", "Yell", "Screaming",
            "Chant", "Music", "Air horn, truck horn", "Hubbub, speech noise, speech babble", "Roar"]
NOTABLE = ("gol", "tiro", "falta", "córner+libre", "saque de centro")
PRIORITY = {g: i for i, g in enumerate(NOTABLE + ("banda", "pase alto/cabezazo/centro", "pase/conducción"))}
W_BEFORE, W_AFTER = 2.0, 15.0        # respuesta de un evento: máximo en [t-2, t+15]
P_BEFORE, P_AFTER = 15.0, 3.0        # un pico explica un evento en [tp-15, tp+3]


class Signals:
    """Curvas de audio de un partido en ejes comunes: paso 0,25 s (RMS) y 1 s (AST, ventana que empieza en t)."""

    def __init__(self, key: str):
        a = audio(key)
        self.t = a.t_rms
        self.rel = a.rms_rel
        n3, n15 = int(3 / 0.25), int(15 / 0.25)
        self.rel3 = uniform_filter1d(self.rel, n3, origin=-(n3 // 2), mode="nearest")      # media hacia delante 3 s
        self.rel15 = uniform_filter1d(self.rel, n15, origin=-(n15 // 2), mode="nearest")
        self.rel1 = 10 * np.log10(uniform_filter1d(10 ** (self.rel / 10), 4, mode="nearest"))  # RMS de 1 s (como §7.16)
        self.tonal = np.minimum(a.whistle_run, 20) / 20.0        # silbato propio: racha (tramas de 32 ms), tope 20
        self.whistle_hz = a.whistle_hz
        self.t_ast = a.t_ast
        lab = a.ast_labels
        lg = a.ast_logits.astype(np.float32)
        self.ast = {}
        for name in AST_KEEP:
            col = lg[:, lab.index(name)]
            self.ast[name] = col - median_filter(col, size=301, mode="nearest")
        self.crowd = np.max([self.ast[c] for c in CROWD], 0)
        self.whistle_ast = self.ast["Whistle"]
        self.duration = float(a.duration_s)

    def response(self, t: float) -> dict:
        lag, mx = win_argmax(self.t, self.rel1, t - W_BEFORE, t + W_AFTER)
        return dict(db=mx, lag=lag - t, db025=win_max(self.t, self.rel, t - W_BEFORE, t + W_AFTER), db3=win_max(self.t, self.rel3, t - W_BEFORE, t + W_AFTER),
                    crowd=win_max(self.t_ast, self.crowd, t - 3, t + 5), whistle=win_max(self.t, self.tonal, t - 3, t + 5),
                    whistle_ast=win_max(self.t_ast, self.whistle_ast, t - 5, t + 3),
                    speech=win_max(self.t_ast, self.ast["Speech"], t - 3, t + 5))

    def peaks(self, span: tuple[float, float], per_hour: float, sep: float = 20.0, curve: str = "rel3") -> list[tuple[float, float]]:
        c = getattr(self, curve)
        lo, hi = np.searchsorted(self.t, span[0]), np.searchsorted(self.t, span[1])
        seg, ts = c[lo:hi], self.t[lo:hi]
        k = int(round(per_hour * (span[1] - span[0]) / 3600))
        order = np.argsort(-seg)
        chosen: list[tuple[float, float]] = []
        for i in order:
            if all(abs(ts[i] - tc) >= sep for tc, _ in chosen):
                chosen.append((float(ts[i]), float(seg[i])))
            if len(chosen) >= k:
                break
        return sorted(chosen)


def auc_curve(sig: Signals, curve_t: np.ndarray, curve: np.ndarray, pos_t: list[float], span: tuple[float, float],
              before: float, after: float, exclude_t: list[float]) -> float:
    """AUC de «máximo de la curva en [s-before, s+after]» entre los instantes de evento y los segundos del tramo
    alejados ≥ 20 s de cualquier evento del grupo (``exclude_t``)."""
    grid = np.arange(np.ceil(span[0]), np.floor(span[1]))
    resp = np.array([win_max(curve_t, curve, s - before, s + after) for s in grid])
    excl = np.array(exclude_t) if exclude_t else np.zeros(0)
    far = np.ones(len(grid), bool) if not len(excl) else (np.abs(grid[:, None] - excl[None, :]).min(1) >= 20)
    pos = np.array([win_max(curve_t, curve, t - before, t + after) for t in pos_t])
    y = np.concatenate([np.ones(len(pos)), np.zeros(far.sum())])
    s = np.concatenate([pos, resp[far]])
    ok = ~np.isnan(s)
    return float(roc_auc_score(y[ok], s[ok])) if len(pos) >= 2 else float("nan")


def top3(c, lo: float, hi: float, sn: bool = False) -> list[tuple[str, float]]:
    v = cache_window(c, lo, hi, sn)
    classes = c.classes_sn if sn else c.classes
    idx = [i for i in np.argsort(-v) if classes[i] != "background"][:3]
    return [(classes[i], float(v[i])) for i in idx]


def rank_of(c, cls: str, lo: float, hi: float, sn: bool = False) -> tuple[int, float]:
    v = cache_window(c, lo, hi, sn)
    classes = c.classes_sn if sn else c.classes
    if cls not in classes:
        return 99, 0.0
    i = classes.index(cls)
    nb = v.copy()
    nb[classes.index("background")] = -1
    return int((nb > nb[i]).sum()) + 1, float(v[i])


def fmt_top(tt: list[tuple[str, float]]) -> str:
    return " / ".join(f"{ES.get(k, k)} {p:.2f}" for k, p in tt)


def main(only: list[str] | None = None) -> None:
    L: list[str] = ["# Correlación audio ↔ eventos ↔ spotters (4 partidos amateur)", ""]
    events_out = []
    per_group_resp: dict[str, list[dict]] = defaultdict(list)
    per_group_match: dict[tuple[str, str], list[dict]] = defaultdict(list)
    auc_rows = []
    peak_tables: dict[float, list[dict]] = defaultdict(list)
    caches_all = {}
    sigs = {}
    for key, m in MATCHES.items():
        if only and key not in only:
            continue
        sig = Signals(key)
        sigs[key] = sig
        ev = gt_events(key)
        for r in ev:
            r["group"] = GROUPS.get(r["cls"], "otro")
        cs = {mod: cache(key, mod) for mod in MODELS}
        caches_all[key] = cs
        n_by = Counter(r["group"] for r in ev)
        L.append(f"## {m['name']} — tramo {mmss(m['span'][0])}-{mmss(m['span'][1])}, "
                 f"{len(ev)} eventos: " + ", ".join(f"{g} {n}" for g, n in n_by.most_common()))
        L.append(f"Cachés: {', '.join(SHORT[k] for k, v in cs.items() if v is not None)}")
        L.append("")
        # --- respuesta de cada evento
        for r in ev:
            resp = sig.response(r["t"])
            r.update(resp)
            per_group_resp[r["group"]].append(r)
            per_group_match[(key, r["group"])].append(r)
        # --- AUC por grupo
        for g in NOTABLE + ("banda", "pase alto/cabezazo/centro", "pase/conducción"):
            ts = [r["t"] for r in ev if r["group"] == g]
            if len(ts) < 2:
                continue
            auc_rows.append(dict(match=key, group=g, n=len(ts),
                                 rms=auc_curve(sig, sig.t, sig.rel1, ts, m["span"], W_BEFORE, W_AFTER, ts),
                                 rms3=auc_curve(sig, sig.t, sig.rel3, ts, m["span"], W_BEFORE, W_AFTER, ts),
                                 crowd=auc_curve(sig, sig.t_ast, sig.crowd, ts, m["span"], 3, 5, ts),
                                 whistle=auc_curve(sig, sig.t, sig.tonal, ts, m["span"], 3, 5, ts),
                                 whistle_ast=auc_curve(sig, sig.t_ast, sig.whistle_ast, ts, m["span"], 5, 3, ts),
                                 speech=auc_curve(sig, sig.t_ast, sig.ast["Speech"], ts, m["span"], 3, 5, ts)))
        # --- picos de audio -> eventos
        for per_hour in (10, 20, 30, 60):
            for tp, h in sig.peaks(m["span"], per_hour):
                near = [r for r in ev if tp - P_BEFORE <= r["t"] <= tp + P_AFTER]
                near.sort(key=lambda r: (PRIORITY.get(r["group"], 9), abs(r["t"] - tp)))
                best = near[0] if near else None
                rec = dict(match=key, tp=tp, db3=h, group=best["group"] if best else "nada", dt=(best["t"] - tp) if best else None,
                           crowd=win_max(sig.t_ast, sig.crowd, tp - 8, tp + 2), whistle=win_max(sig.t, sig.tonal, tp - 10, tp + 2))
                for mod in ("SNB_tv3", "SoccerNetBall_challenge2", "SNB_pano1"):
                    c = cs.get(mod)
                    if c is None:
                        continue
                    rec[f"top_{mod}"] = top3(c, tp - 12, tp + 2)
                    rec[f"shot_{mod}"] = rank_of(c, "SHOT", tp - 12, tp + 2)
                c2 = cs.get("SoccerNetBall_challenge2")
                if c2 is not None and c2.probs_sn is not None:
                    rec["top_sn"] = top3(c2, tp - 12, tp + 3, sn=True)
                    rec["kickoff_after"] = rank_of(c2, "Kick-off", tp, tp + 120, sn=True)[1]
                    rec["goal_sn"] = rank_of(c2, "Goal", tp - 12, tp + 3, sn=True)[1]
                peak_tables[per_hour].append(rec)
        # --- fichas de goles y tiros con top-3 de los spotters
        for r in ev:
            if r["group"] not in ("gol", "tiro"):
                continue
            pk20 = [tp for tp, _ in sig.peaks(m["span"], 20)]
            fic = dict(match=key, t=r["t"], mmss=mmss(r["t"]), cls=r["cls"], raw=r["raw"], db=r["db"], lag=r["lag"], db3=r["db3"],
                       crowd=r["crowd"], whistle=r["whistle"], tops={}, shot_rank={}, goal_rank={}, sn_top=None,
                       peak20=any(tp - P_BEFORE <= r["t"] <= tp + P_AFTER for tp in pk20))
            for mod, c in cs.items():
                if c is None:
                    continue
                fic["tops"][mod] = top3(c, r["t"] - 1.5, r["t"] + 1.5)
                fic["shot_rank"][mod] = rank_of(c, "SHOT", r["t"] - 1.5, r["t"] + 1.5)
                if "GOAL" in c.classes:
                    fic["goal_rank"][mod] = rank_of(c, "GOAL", r["t"] - 1.5, r["t"] + 10)
            c2 = cs.get("SoccerNetBall_challenge2")
            if c2 is not None and c2.probs_sn is not None:
                fic["sn_top"] = top3(c2, r["t"] - 3, r["t"] + 3, sn=True)
                fic["sn_goal"] = rank_of(c2, "Goal", r["t"] - 3, r["t"] + 10, sn=True)[1]
                fic["sn_kickoff"] = rank_of(c2, "Kick-off", r["t"], r["t"] + 120, sn=True)[1]
            events_out.append(fic)

    # ------------------------------------------------------------------ 1. qué suena
    L += ["## 1. Qué suena: respuesta del audio a cada evento de la verdad (máximo de RMS relativo en [t−2, t+15] s)", "",
          "| Grupo | n | mediana dB (RMS 1 s) | media dB | ≥ 4 dB | ≥ 6 dB | ≥ 10 dB | retardo mediano s | media 3 s | grada AST | silbato propio (racha/20) | AST Whistle |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g in NOTABLE + ("banda", "pase alto/cabezazo/centro", "pase/conducción"):
        rs = per_group_resp.get(g, [])
        if not rs:
            continue
        db = np.array([r["db"] for r in rs])
        L.append(f"| {g} | {len(rs)} | {np.median(db):.1f} | {db.mean():.1f} | {(db >= 4).mean():.0%} | {(db >= 6).mean():.0%} | "
                 f"{(db >= 10).mean():.0%} | {np.median([r['lag'] for r in rs]):+.1f} | {np.median([r['db3'] for r in rs]):.1f} | "
                 f"{np.median([r['crowd'] for r in rs]):.1f} | {np.median([r['whistle'] for r in rs]):.2f} | {np.median([r['whistle_ast'] for r in rs]):.1f} |")
    L += ["", "Por partido (mediana del máximo de RMS relativo, dB; n entre paréntesis):", "",
          "| Grupo | " + " | ".join(only or MATCHES) + " |", "|---|" + "---:|" * len(only or MATCHES)]
    for g in NOTABLE + ("banda", "pase alto/cabezazo/centro", "pase/conducción"):
        cells = []
        for key in (only or MATCHES):
            rs = per_group_match.get((key, g), [])
            cells.append(f"{np.median([r['db'] for r in rs]):.1f} ({len(rs)})" if rs else "–")
        L.append(f"| {g} | " + " | ".join(cells) + " |")
    L += ["", "AUC de cada señal (evento frente a segundos del tramo a ≥ 20 s de cualquier evento del grupo):", "",
          "| Partido | Grupo | n | RMS inst. | RMS 3 s | grada AST | silbato propio | AST Whistle | AST Speech |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a in auc_rows:
        L.append(f"| {a['match']} | {a['group']} | {a['n']} | {a['rms']:.2f} | {a['rms3']:.2f} | {a['crowd']:.2f} | "
                 f"{a['whistle']:.2f} | {a['whistle_ast']:.2f} | {a['speech']:.2f} |")

    # ------------------------------------------------------------------ 2. picos -> eventos
    L += ["", "## 2. Picos de audio (media 3 s, umbral relativo por partido, separación 20 s) → qué evento hay en [tp−15, tp+3] s", ""]
    for per_hour, recs in sorted(peak_tables.items()):
        n = len(recs)
        by = Counter(r["group"] for r in recs)
        notable = sum(by[g] for g in NOTABLE)
        L.append(f"**{per_hour} picos/h** ({n} picos): precisión «algo notable» {notable / n:.0%}; " +
                 ", ".join(f"{g} {by[g]}" for g in NOTABLE + ("banda", "pase alto/cabezazo/centro", "pase/conducción", "nada") if by[g]))
        # recall por grupo
        rec_cells = []
        for g in NOTABLE:
            tot = len(per_group_resp.get(g, []))
            if not tot:
                continue
            found = 0
            for key in (only or MATCHES):
                ev = [r for r in per_group_match.get((key, g), [])]
                pk = [r["tp"] for r in recs if r["match"] == key]
                found += sum(any(tp - P_BEFORE <= r["t"] <= tp + P_AFTER for tp in pk) for r in ev)
            rec_cells.append(f"{g} {found}/{tot}")
        L.append("  Recall: " + ", ".join(rec_cells))
        L.append("")
    L += ["Por partido, 20 picos/h:", "", "| Partido | picos | gol | tiro | falta | córner+libre | saque c. | banda | otro | nada |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key in (only or MATCHES):
        recs = [r for r in peak_tables[20] if r["match"] == key]
        by = Counter(r["group"] for r in recs)
        otro = by["pase alto/cabezazo/centro"] + by["pase/conducción"]
        L.append(f"| {key} | {len(recs)} | {by['gol']} | {by['tiro']} | {by['falta']} | {by['córner+libre']} | {by['saque de centro']} | {by['banda']} | {otro} | {by['nada']} |")

    # ------------------------------------------------------------------ 3. qué dicen los spotters en los picos
    L += ["", "## 3. En los picos de audio (20/h), qué ponen los spotters en [tp−12, tp+2] s", "",
          "Top-1 de SNB_tv3 (clase con mayor probabilidad máxima en la ventana) según el evento real del pico:", ""]
    recs = peak_tables[20]
    cross: dict[str, Counter] = defaultdict(Counter)
    for r in recs:
        if "top_SNB_tv3" in r:
            cross[r["group"]][r["top_SNB_tv3"][0][0]] += 1
    allcls = Counter()
    for c in cross.values():
        allcls.update(c)
    cols = [k for k, _ in allcls.most_common(8)]
    L.append("| Evento del pico | n | " + " | ".join(ES.get(k, k) for k in cols) + " |")
    L.append("|---|---:|" + "---:|" * len(cols))
    for g in NOTABLE + ("banda", "pase alto/cabezazo/centro", "pase/conducción", "nada"):
        if g in cross:
            n = sum(cross[g].values())
            L.append(f"| {g} | {n} | " + " | ".join(str(cross[g][k]) for k in cols) + " |")
    L += ["", "Tiro en el top-3 de la ventana (y probabilidad ≥ 0,10) por evento real del pico, por modelo:", "",
          "| Evento del pico | n | tv3 top-3 | tv3 ≥0,10 | c2 top-3 | c2 ≥0,10 | pano1 top-3 | pano1 ≥0,10 | SN «Goal» ≥0,10 | saque de centro SN tras el pico ≥0,20 | grada AST mediana | silbato mediano |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g in NOTABLE + ("banda", "pase alto/cabezazo/centro", "pase/conducción", "nada"):
        rs = [r for r in recs if r["group"] == g]
        if not rs:
            continue
        cells = [g, str(len(rs))]
        for mod in ("SNB_tv3", "SoccerNetBall_challenge2", "SNB_pano1"):
            rr = [r for r in rs if f"shot_{mod}" in r]
            cells.append(f"{sum(r[f'shot_{mod}'][0] <= 3 for r in rr)}/{len(rr)}" if rr else "–")
            cells.append(f"{sum(r[f'shot_{mod}'][1] >= 0.10 for r in rr)}/{len(rr)}" if rr else "–")
        rr = [r for r in rs if "goal_sn" in r]
        cells.append(f"{sum(r['goal_sn'] >= 0.10 for r in rr)}/{len(rr)}" if rr else "–")
        cells.append(f"{sum(r['kickoff_after'] >= 0.20 for r in rr)}/{len(rr)}" if rr else "–")
        cells.append(f"{np.median([r['crowd'] for r in rs]):.1f}")
        cells.append(f"{np.median([r['whistle'] for r in rs]):.2f}")
        L.append("| " + " | ".join(cells) + " |")

    # ------------------------------------------------------------------ 4. goles y tiros: audio + top-3
    L += ["", "## 4. Cada gol y tiro de la verdad: audio y top-3 de los spotters en ±1,5 s", "",
          "Resumen por modelo: rango de SHOT (o GOAL en los goles, columna «gol») entre las clases en ±1,5 s, separando los eventos con pico de audio (20/h, en [tp−15, tp+3]) de los que no:", "",
          "| Modelo | clase | con pico: n | top-1 | top-3 | p ≥ 0,10 | p ≥ 0,05 | sin pico: n | top-1 | top-3 | p ≥ 0,10 | p ≥ 0,05 |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for cls_name, field in (("tiro (todos, gol incluido)", "shot_rank"), ("gol: clase GOAL", "goal_rank")):
        for mod in MODELS:
            sub = [f for f in events_out if mod in f[field] and (cls_name.startswith("tiro") or f["cls"] == "GOAL")]
            if not sub:
                continue
            cells = [SHORT[mod], cls_name]
            for loud in (True, False):
                ss = [f for f in sub if f["peak20"] == loud]
                rk = [f[field][mod] for f in ss]
                cells += [str(len(ss)), f"{sum(r[0] == 1 for r in rk)}", f"{sum(r[0] <= 3 for r in rk)}",
                          f"{sum(r[1] >= 0.10 for r in rk)}", f"{sum(r[1] >= 0.05 for r in rk)}"]
            L.append("| " + " | ".join(cells) + " |")
    L += ["", "Cabeza SoccerNet de producción (challenge2) en los goles: «Goal» en [t−3, t+10] y «Kick-off» en los 120 s siguientes:", "",
          "| Partido | gol | RMS dB | grada | SN Goal | SN Kick-off después | tv3 top-3 ±1,5 s | SN top-3 ±3 s |", "|---|---|---:|---:|---:|---:|---|---|"]
    for f in events_out:
        if f["cls"] == "GOAL" and f.get("sn_top") is not None:
            L.append(f"| {f['match']} | {f['mmss']} | {f['db']:+.1f} | {f['crowd']:.1f} | {f.get('sn_goal', 0):.2f} | {f.get('sn_kickoff', 0):.2f} | "
                     f"{fmt_top(f['tops'].get('SNB_tv3', []))} | {fmt_top(f['sn_top'])} |")
    L += ["", "Complementariedad en gol ∪ tiro: pico de audio (20/h) frente a «el spotter lo ve» (SHOT ≥ 0,10 en ±1,5 s):", "",
          "| Partido | gol ∪ tiro | audio sí, tv3 sí | audio sí, tv3 no | audio no, tv3 sí | audio no, tv3 no | ∪ (audio o tv3) | audio sí, pano1 sí | audio sí, pano1 no | audio no, pano1 sí | audio no, pano1 no | ∪ (audio o pano1) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key in list(only or MATCHES) + ["total"]:
        sub = [f for f in events_out if key == "total" or f["match"] == key]
        if not sub:
            continue
        cells = [key, str(len(sub))]
        for mod in ("SNB_tv3", "SNB_pano1"):
            sees = [f["shot_rank"].get(mod, (99, 0.0))[1] >= 0.10 for f in sub]
            aud = [f["peak20"] for f in sub]
            cells += [str(sum(a and s_ for a, s_ in zip(aud, sees))), str(sum(a and not s_ for a, s_ in zip(aud, sees))),
                      str(sum((not a) and s_ for a, s_ in zip(aud, sees))), str(sum((not a) and not s_ for a, s_ in zip(aud, sees))),
                      str(sum(a or s_ for a, s_ in zip(aud, sees)))]
        L.append("| " + " | ".join(cells) + " |")
    L += ["", "## 5. Ficha de los picos de audio (20/h): evento real y top-3 de los spotters en [tp−12, tp+2] (cabeza SN en [tp−12, tp+3])", "",
          "| Partido | pico | media 3 s | grada | silbato antes | evento (Δt) | tv3 top-3 | pano1 top-3 | SN top-3 |", "|---|---|---:|---:|---:|---|---|---|---|"]
    for r in peak_tables[20]:
        evs = f"{r['group']} ({r['dt']:+.0f} s)" if r["dt"] is not None else "nada"
        L.append(f"| {r['match']} | {mmss(r['tp'])} | {r['db3']:.1f} | {r['crowd']:.1f} | {r['whistle']:.2f} | {evs} | "
                 f"{fmt_top(r.get('top_SNB_tv3', []))} | {fmt_top(r.get('top_SNB_pano1', []))} | {fmt_top(r.get('top_sn', []))} |")
    L += ["", "Ficha completa (gol y tiro), ordenada por partido y tiempo:", "",
          "| Partido | t | clase | RMS dB (retardo) | media 3 s | grada | silbato | tv3 top-3 | c2 top-3 | pano1 top-3 | AdaB top-3 | AdaB+bn top-3 |",
          "|---|---|---|---:|---:|---:|---:|---|---|---|---|---|"]
    for f in events_out:
        L.append(f"| {f['match']} | {f['mmss']} | {ES.get(f['cls'], f['cls'])} | {f['db']:+.1f} ({f['lag']:+.0f}) | {f['db3']:.1f} | {f['crowd']:.1f} | {f['whistle']:.2f} | "
                 + " | ".join(fmt_top(f["tops"].get(m, [])) or "–" for m in ("SNB_tv3", "SoccerNetBall_challenge2", "SNB_pano1", "AdaSpot_big", "AdaSpot_big_adabn")) + " |")

    (OUT / "correlacion.md").write_text("\n".join(L) + "\n")
    (OUT / "eventos.json").write_text(json.dumps(events_out, indent=1, ensure_ascii=False, default=float))
    (OUT / "picos.json").write_text(json.dumps({str(k): v for k, v in peak_tables.items()}, indent=1, ensure_ascii=False, default=float))
    print("\n".join(L))


if __name__ == "__main__":
    import sys
    main(sys.argv[1:] or None)
