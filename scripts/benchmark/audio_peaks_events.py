"""Picos de audio frente a eventos anotados en partidos amateurs de cámara única (informe §7.16).

Partidos con eventos anotados y audio: La Roca–Montmeló (``ground_truth/ground_truth_00m00-107m26.csv``, primeros
53 min de ``output/la_roca_inferencia/la_roca_56m.mp4``) y Vandalia–Colomera (``ground_truth/vandalia_colomera_2a_parte.csv``,
2.ª parte, tiempos del vídeo completo del backend). Mallorca (solo 3 goles) entra en las curvas de gol.

Señales por segundo (las de ``audio_highlights_probe``): ``rms_rel`` (dB sobre la mediana móvil de 5 min),
``rms_sus15`` (su media en los 15 s siguientes: la de producción), AST ``grada`` = máx. de *Cheering*, *Crowd* y
*Applause* relativos, y AST *Whistle* relativo.

1. Pico → evento: picos de ``rms_sus15`` (≥ 6 dB como en producción, y ≥ 4 dB) y de ``grada`` (umbral que da tantos
   picos como el RMS ≥ 4 dB), con supresión de 30 s; cada pico se atribuye al evento más importante en
   [t_fuerte − 15, t_fuerte + 3], con t_fuerte el segundo más fuerte de su ventana.
2. Evento → audio: respuesta = máx. de la señal en [t − 2, t + 15]; AUC frente a la misma medida en todos los segundos
   del tramo anotado, fracción con respuesta ≥ 6 dB y curva media alineada en el evento (−20…+40 s).
3. Silbato: fracción de cada tipo de evento con pico de silbato en ±4 s.

    docker exec -w /app -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e CUDA_VISIBLE_DEVICES=1 Sports-Classification \\
        python -m scripts.benchmark.audio_peaks_events > output/audio_highlights/peaks_events.log
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr

from scripts.annotation_csv import parse_time
from scripts.benchmark.audio_highlights_probe import AST, OUT, backend_video, derived, pcm_from_video, signals

FIG_DIR = Path("docs/comparativa_benchmark/img")

MATCHES = {
    "la_roca": {"csv": "ground_truth/ground_truth_00m00-107m26.csv",
                "video": "output/la_roca_inferencia/la_roca_56m.mp4", "nombre": "La Roca–Montmeló"},
    "vandalia": {"csv": "ground_truth/vandalia_colomera_2a_parte.csv", "backend": "3905c2d4ba0500a8",
                 "nombre": "Vandalia–Colomera (2.ª parte)"},
}
# Del más al menos importante (para atribuir un pico a un evento).
PRIORITY = ["goal", "shot", "corner", "free kick", "foul", "kick off", "throw in", "header", "high pass", "drive",
            "pass"]
ES = {"goal": "gol", "shot": "tiro sin gol", "corner": "córner", "free kick": "libre", "foul": "falta",
      "kick off": "saque de centro", "kick off tras gol": "saque tras gol", "throw in": "banda",
      "header": "cabezazo", "high pass": "pase alto", "drive": "conducción", "pass": "pase"}
ACTIONS = {"pass", "drive", "high pass", "header"}


def load_events(path: str) -> list[tuple[float, str]]:
    ev = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            t = parse_time(row["tiempo"])
            if t is not None:
                ev.append((t, row["etiqueta"].strip().lower()))
    ev.sort()
    goals = [t for t, l in ev if l == "goal"]
    out = []
    for t, l in ev:
        if l == "shot" and any(abs(t - g) <= 5 for g in goals):
            continue                                      # el tiro del gol cuenta como gol
        if l == "kick off" and any(0 < t - g <= 180 for g in goals):
            l = "kick off tras gol"
        out.append((t, l))
    return out


def grada(s: dict[str, np.ndarray]) -> np.ndarray:
    return np.max([s["ast:Cheering_rel"], s["ast:Crowd_rel"], s["ast:Applause_rel"]], 0)


def peaks(v: np.ndarray, thr: float, lo: int, hi: int, nms_s: int = 30) -> list[int]:
    idx = [i for i in np.argsort(-v[lo:hi]) + lo if v[i] >= thr]
    kept: list[int] = []
    for i in idx:
        if all(abs(i - k) > nms_s for k in kept):
            kept.append(int(i))
    return sorted(kept)


def attribute(t_loud: float, ev: list[tuple[float, str]]) -> tuple[str, list[str]]:
    near = [(t, l) for t, l in ev if t_loud - 15 <= t <= t_loud + 3]
    in_play = any(abs(t - t_loud) <= 30 and l in ACTIONS for t, l in ev)
    if not near:
        return ("nada, balón en juego" if in_play else "nada, balón parado"), []
    key = lambda l: PRIORITY.index("kick off" if l == "kick off tras gol" else l)
    best = min((l for _, l in near), key=key)
    return best, sorted({l for _, l in near}, key=key)


def window_max(v: np.ndarray, t: float, a: float = -2, b: float = 15) -> float:
    return float(v[int(max(0, t + a)): int(min(len(v), t + b))].max())


def triggered(v: np.ndarray, times: list[float], pre: int = 20, post: int = 40) -> np.ndarray:
    rows = [v[int(t) - pre: int(t) + post + 1] for t in times if int(t) - pre >= 0 and int(t) + post < len(v)]
    return np.mean(rows, 0) if rows else np.full(pre + post + 1, np.nan)


def main() -> None:
    ast = AST()
    data = {}
    for key, m in MATCHES.items():
        cache = OUT / "cache" / f"{key}.npz"
        x = None
        if not cache.exists():
            x = pcm_from_video(Path(m["video"]) if "video" in m else backend_video(m["backend"]))
        s = derived(signals(key, x, ast))
        s["grada"] = grada(s)
        ev = load_events(m["csv"])
        lo, hi = int(ev[0][0]) - 5, min(len(s["rms_rel"]), int(ev[-1][0]) + 5)
        data[key] = (s, ev, lo, hi)
    s_mall = derived(signals("mallorca", None, ast))
    s_mall["grada"] = grada(s_mall)
    mall_goals = [g["t_s"] for g in json.loads(Path("ground_truth/highlights_goals.json").read_text())
                  ["matches"]["mallorca"]["goals"]]

    summary: dict = {}
    for key, (s, ev, lo, hi) in data.items():
        name = MATCHES[key]["nombre"]
        counts = {}
        for _, l in ev:
            counts[l] = counts.get(l, 0) + 1
        print(f"\n# {name}: tramo {lo // 60}:{lo % 60:02d}-{hi // 60}:{hi % 60:02d} ({(hi - lo) / 60:.0f} min), "
              + ", ".join(f"{ES[l]} {n}" for l, n in sorted(counts.items(), key=lambda x: -x[1])))

        # 1. Pico → evento
        n4 = len(peaks(s["rms_sus15"], 4.0, lo, hi))
        g_sorted = sorted(s["grada"][p] for p in peaks(s["grada"], -1e9, lo, hi))[::-1]
        g_thr = g_sorted[n4 - 1] if len(g_sorted) >= n4 else g_sorted[-1]
        summary[key] = {"peaks": {}}
        for label, sig, thr in [("rms_sus15 ≥ 6 dB (producción)", "rms_sus15", 6.0),
                                ("rms_sus15 ≥ 4 dB", "rms_sus15", 4.0),
                                (f"AST grada ≥ {g_thr:.2f} (mismo nº de picos)", "grada", g_thr)]:
            pk = peaks(s[sig], thr, lo, hi)
            rows, cats = [], {}
            for p in pk:
                if sig == "rms_sus15":
                    t_loud = p + int(np.argmax(s["rms_rel"][p: p + 15]))
                else:
                    t_loud = p
                cat, near = attribute(t_loud, ev)
                cats[cat] = cats.get(cat, 0) + 1
                rows.append((t_loud, float(s[sig][p]), cat, near))
            summary[key]["peaks"][label] = cats
            print(f"\n## {label}: {len(pk)} picos\n")
            print("| Atribuido a | picos |\n|---|---|")
            for c, n in sorted(cats.items(), key=lambda x: -x[1]):
                print(f"| {ES.get(c, c)} | {n} |")
            if sig == "rms_sus15" and thr == 4.0 or sig == "grada":
                print("\n| t | valor | atribuido | eventos en [t−15, t+3] |\n|---|---|---|---|")
                for t, v, c, near in rows:
                    print(f"| {int(t // 3600)}:{int(t % 3600 // 60):02d}:{int(t % 60):02d} | {v:.2f} | "
                          f"{ES.get(c, c)} | {', '.join(ES.get(n, n) for n in near)} |")

        # 2. Evento → audio
        print("\n## Respuesta de audio por tipo de evento (máx. en [t−2, t+15]) frente a todos los segundos\n")
        print("| Evento | n | RMS mediana (dB) | RMS ≥ 6 dB | AUC RMS | AUC grada | retardo del máximo medio RMS (s) |")
        print("|---|---|---|---|---|---|---|")
        base_rms = np.array([window_max(s["rms_sus15"], t, -17, 0) for t in range(lo + 17, hi)])
        base_g = np.array([window_max(s["grada"], t) for t in range(lo, hi - 15)])
        summary[key]["events"] = {}
        for lab in ["goal", "shot", "kick off tras gol", "corner", "free kick", "foul", "throw in", "kick off",
                    "header", "high pass", "drive", "pass"]:
            ts = [t for t, l in ev if l == lab]
            if not ts:
                continue
            # rms_sus15[i] promedia [i, i+15]: la reacción tras t la recogen los índices [t−15, t+2]
            r = np.array([window_max(s["rms_sus15"], t, -15, 2) for t in ts])
            g = np.array([window_max(s["grada"], t) for t in ts])
            auc_r = mannwhitneyu(r, base_rms).statistic / (len(r) * len(base_rms))
            auc_g = mannwhitneyu(g, base_g).statistic / (len(g) * len(base_g))
            curve = triggered(s["rms_rel"], ts)
            lag = int(np.nanargmax(curve[15:]) - 5) if np.isfinite(curve).any() else 0
            summary[key]["events"][lab] = {"n": len(ts), "auc_rms": auc_r, "auc_grada": auc_g,
                                           "rms_med": float(np.median(r)), "frac6": float(np.mean(r >= 6))}
            print(f"| {ES[lab]} | {len(ts)} | {np.median(r):.1f} | {np.mean(r >= 6):.0%} | {auc_r:.2f} | "
                  f"{auc_g:.2f} | {lag} |")

        # Juego frente a parada: densidad de acciones por bloque de 10 s contra el audio medio.
        bins = np.arange(lo, hi - 10, 10)
        n_act = np.array([sum(1 for t, l in ev if b <= t < b + 10 and l in ACTIONS) for b in bins])
        a_mean = np.array([s["rms_rel"][b: b + 10].mean() for b in bins])
        rho, pv = spearmanr(n_act, a_mean)
        print(f"\nBloques de 10 s: Spearman(acciones, RMS medio) = {rho:.2f} (p = {pv:.1g}); RMS medio en bloques "
              f"sin acciones {a_mean[n_act == 0].mean():.1f} dB frente a {a_mean[n_act > 0].mean():.1f} dB con acciones.")

        # 3. Silbato
        w = s["ast:Whistle_rel"]
        wp = peaks(w, np.percentile(w[lo:hi], 95), lo, hi, nms_s=5)
        print(f"\n## Silbato (AST *Whistle* relativo, picos sobre el p95, supresión 5 s): {len(wp)} picos\n")
        print("| Evento | n | con pico de silbato en ±4 s |\n|---|---|---|")
        rnd = np.random.default_rng(0).uniform(lo, hi, 500)
        for lab in ["foul", "free kick", "kick off", "kick off tras gol", "goal", "corner", "throw in", "shot", "pass"]:
            ts = [t for t, l in ev if l == lab]
            if ts:
                print(f"| {ES[lab]} | {len(ts)} | {np.mean([any(abs(p - t) <= 4 for p in wp) for t in ts]):.0%} |")
        print(f"| (instante al azar) | 500 | {np.mean([any(abs(p - t) <= 4 for p in wp) for t in rnd]):.0%} |")
        summary[key]["s"], summary[key]["ev"] = s, ev

    # Curvas medias alineadas en el evento (las dos partidos juntos; goles también de Mallorca).
    pre, post = 20, 40
    groups = {"goal": [], "shot": [], "corner+free kick": [], "foul": [], "throw in": [], "pass": []}
    curves_rms = {g: [] for g in groups}
    curves_ast = {g: [] for g in groups}
    for key, (s, ev, lo, hi) in data.items():
        for g in groups:
            labs = g.split("+")
            ts = [t for t, l in ev if l in labs]
            curves_rms[g] += [s["rms_rel"][int(t) - pre: int(t) + post + 1] for t in ts]
            curves_ast[g] += [s["grada"][int(t) - pre: int(t) + post + 1] for t in ts]
    curves_rms["goal"] += [s_mall["rms_rel"][int(t) - pre: int(t) + post + 1] for t in mall_goals]
    curves_ast["goal"] += [s_mall["grada"][int(t) - pre: int(t) + post + 1] for t in mall_goals]
    for d in (curves_rms, curves_ast):
        for g in d:
            d[g] = _full(d[g], pre + post + 1)
    print("\n## Curva media alineada en el evento (La Roca + Vandalia; goles + Mallorca)\n")
    print("| Evento | n | RMS a −10…0 s | máx. RMS en 0…+40 s | en t = | grada máx. | en t = | RMS a +30…+40 s |")
    print("|---|---|---|---|---|---|---|---|")
    for g in groups:
        c = np.mean(curves_rms[g], 0)
        a = np.mean(curves_ast[g], 0)
        print(f"| {' + '.join(ES[x] for x in g.split('+'))} | {len(curves_rms[g])} | {c[pre - 10: pre].mean():.1f} | "
              f"{c[pre:].max():.1f} | +{np.argmax(c[pre:])} | {a[pre:].max():.2f} | +{np.argmax(a[pre:])} | "
              f"{c[pre + 30:].mean():.1f} |")
    figure(curves_rms, curves_ast, pre, post, summary)


def _full(cs: list[np.ndarray], n: int) -> list[np.ndarray]:
    return [c for c in cs if len(c) == n]


def figure(curves_rms, curves_ast, pre, post, summary) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#ec4647", "#257de0", "#f2a600", "#00b894", "#6a4ce2", "#666666"]
    ink, ink2 = "#191919", "#666666"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc", "axes.labelcolor": ink, "xtick.color": ink2,
                         "ytick.color": ink2, "axes.spines.top": False, "axes.spines.right": False})
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    t = np.arange(-pre, post + 1)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    for ax, curves, ylab in [(axes[0], curves_rms, "RMS sobre la mediana de 5 min (dB)"),
                             (axes[1], curves_ast, "AST grada (log-prob. relativa)")]:
        for (g, cs), col in zip(curves.items(), colors):
            lab = " + ".join(ES[x] for x in g.split("+")) + f" (n={len(cs)})"
            ax.plot(t, np.mean(cs, 0), color=col, lw=2 if g in ("goal", "shot") else 1.4, label=lab)
        ax.axvline(0, color="#cccccc", lw=1)
        ax.axhline(0, color="#e5e5e5", lw=0.8)
        ax.grid(axis="y", color="#f0f0f0", lw=0.8)
        ax.set_ylabel(ylab)
        ax.set_xlabel("segundos desde el evento anotado")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Audio medio alrededor de cada tipo de evento: La Roca + Vandalia (goles también de Mallorca)",
                 fontsize=10, color=ink, x=0.01, ha="left")
    fig.text(0.01, 0.005, "Cámara única, micrófono de la cámara. Goles: 8 de 9 (el último de Vandalia está a < 40 s del final del vídeo). "
             "AST usa ventanas de 10 s: su curva se adelanta unos 5 s.",
             fontsize=7.5, color=ink2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(FIG_DIR / "7.16_audio_curva_por_evento.png", dpi=150)
    plt.close(fig)

    # Línea temporal por partido: RMS sostenido con los eventos que importan.
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.6))
    marks = [("goal", "#ec4647", "gol"), ("shot", "#257de0", "tiro sin gol"),
             ("foul", "#00b894", "falta"), ("corner", "#f2a600", "córner")]
    for ax, key in zip(axes, ["la_roca", "vandalia"]):
        s, ev = summary[key]["s"], summary[key]["ev"]
        lo, hi = int(ev[0][0]) - 5, int(ev[-1][0]) + 5
        x = np.arange(lo, hi) / 60
        ax.plot(x, s["rms_sus15"][lo:hi], color="#666666", lw=1, label="RMS sostenido 15 s")
        ax.axhline(6, color="#bbbbbb", lw=0.8, ls="--")
        ax.text(x[0], 6.3, "umbral de producción 6 dB", fontsize=7, color=ink2)
        for lab, col, txt in marks:
            ts = [tt for tt, l in ev if l == lab]
            ys = [window_max(s["rms_sus15"], tt, -15, 2) for tt in ts]
            ax.scatter(np.array(ts) / 60, ys, s=28 if lab == "goal" else 18, color=col, zorder=3, label=txt,
                       edgecolors="white", linewidths=0.8)
        ax.set_title(MATCHES[key]["nombre"], fontsize=9, loc="left", color=ink)
        ax.set_ylabel("dB")
        ax.grid(axis="y", color="#f0f0f0", lw=0.8)
    axes[1].set_xlabel("minuto del vídeo")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7.5, ncol=5, loc="upper right", bbox_to_anchor=(0.99, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG_DIR / "7.16_audio_linea_temporal.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
