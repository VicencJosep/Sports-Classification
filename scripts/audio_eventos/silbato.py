"""El silbato propio como detector de parada (falta, córner, libre, saque de centro) y como filtro de la cabeza SoccerNet
de producción (Foul, Corner) en los 4 partidos amateur (exp/audio-eventos).

    docker exec -w /app -e PYTHONPATH=/app Sports-Classification python -m scripts.audio_eventos.silbato
"""
from __future__ import annotations

import numpy as np

from scripts.audio_eventos.common import GROUPS, MATCHES, OUT, audio, cache, gt_events, mmss
from scripts.audio_eventos.fusion import ap_score, match_tp
from scripts.benchmark.eval_gt_prf import peaks, prf

L: list[str] = []


def say(s: str = "") -> None:
    L.append(s)
    print(s, flush=True)


def whistles(a, span, min_run: int, sep: float = 3.0) -> list[tuple[float, float]]:
    """Silbatos: pasos de 0,25 s con racha ≥ min_run tramas, fundidos si distan < sep s; (t del inicio, racha máxima)."""
    t, run = a.t_rms, a.whistle_run
    sel = np.where((run >= min_run) & (t >= span[0]) & (t <= span[1]))[0]
    out = []
    for i in sel:
        if out and t[i] - out[-1][2] < sep:
            out[-1] = (out[-1][0], max(out[-1][1], float(run[i])), float(t[i]))
        else:
            out.append((float(t[i]), float(run[i]), float(t[i])))
    return [(t0, r) for t0, r, _ in out]


def main() -> None:
    say("# Silbato propio: paradas y filtro de la cabeza SoccerNet (4 partidos amateur)")
    say()
    say("Silbato = racha de tramas de 32 ms con pico estrecho y estable en 2-4,5 kHz (ver `features.spectral`). Parada de la verdad = falta, córner, libre directo o saque de centro. "
        "Un silbato acierta si hay parada en [t−3, t+8] s (el pitido precede o sigue a la anotación); recall = paradas con silbato en [t−8, t+3].")
    say()
    say("| Partido | paradas (falta / córner+libre / saque) | racha ≥ | silbatos/h | precisión (parada) | con falta | recall paradas | recall faltas | recall saques | bandas con silbato |")
    say("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    pooled = {}
    for key, m in MATCHES.items():
        a = audio(key)
        ev = gt_events(key)
        stops = np.array([r["t"] for r in ev if GROUPS.get(r["cls"]) in ("falta", "córner+libre", "saque de centro")])
        fouls = np.array([r["t"] for r in ev if r["cls"] == "Foul"])
        kicks = np.array([r["t"] for r in ev if r["cls"] == "Kick-off"])
        throws = np.array([r["t"] for r in ev if r["cls"] == "THROW IN"])
        n_f, n_c, n_k = len(fouls), sum(GROUPS.get(r["cls"]) == "córner+libre" for r in ev), len(kicks)
        hours = (m["span"][1] - m["span"][0]) / 3600
        for min_run in (5, 8, 12):
            ws = whistles(a, m["span"], min_run)
            wt = np.array([t for t, _ in ws])
            hit = np.array([((stops >= t - 3) & (stops <= t + 8)).any() for t in wt]) if len(wt) else np.zeros(0, bool)
            hit_f = np.array([((fouls >= t - 3) & (fouls <= t + 8)).any() for t in wt]) if len(wt) else np.zeros(0, bool)
            rec = sum(((wt >= t - 8) & (wt <= t + 3)).any() for t in stops) if len(wt) else 0
            rec_f = sum(((wt >= t - 8) & (wt <= t + 3)).any() for t in fouls) if len(wt) else 0
            rec_k = sum(((wt >= t - 8) & (wt <= t + 3)).any() for t in kicks) if len(wt) else 0
            thr_w = sum(((wt >= t - 8) & (wt <= t + 3)).any() for t in throws) if len(wt) else 0
            say(f"| {key} | {len(stops)} ({n_f} / {n_c} / {n_k}) | {min_run} | {len(ws) / hours:.0f} | {hit.mean() if len(hit) else 0:.0%} | {hit_f.sum()} | "
                f"{rec}/{len(stops)} | {rec_f}/{n_f} | {rec_k}/{n_k} | {thr_w}/{len(throws)} |")
            pooled.setdefault(min_run, []).append((len(ws), int(hit.sum()), rec, len(stops), rec_f, n_f))
    say()
    for min_run, rows in pooled.items():
        n, h, r, s, rf, nf = (sum(x[i] for x in rows) for i in range(6))
        say(f"- Racha ≥ {min_run}: {n} silbatos, precisión {h / max(n, 1):.0%}, recall de paradas {r}/{s}, de faltas {rf}/{nf}.")
    # cabeza SN: Foul y Corner con y sin silbato
    say()
    say("## Cabeza SoccerNet de producción (challenge2): picos de Foul y Corner, solos y exigiendo silbato en [t−3, t+8] (tolerancia ±5 s)")
    say()
    say("| Partido | clase | n verdad | AP solo | AP con silbato (racha ≥ 8) | mejor F1 solo (P/R, umbral) | mejor F1 con silbato (P/R, umbral) |")
    say("|---|---|---:|---:|---:|---|---|")
    GRID = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    for key, m in MATCHES.items():
        a = audio(key)
        c2 = cache(key, "SoccerNetBall_challenge2")
        if c2 is None or c2.probs_sn is None:
            continue
        ev = gt_events(key)
        wt = np.array([t for t, _ in whistles(a, m["span"], 8)])
        pk = peaks(c2.probs_sn, c2.classes_sn, c2.stride, c2.fps, m["span"])
        for cls, gcls in (("Foul", "Foul"), ("Corner", "Corner")):
            g = np.array([r["t"] for r in ev if r["cls"] == gcls])
            if len(g) < 2:
                continue
            pt = np.array([t for t, _ in pk.get(cls, [])]); ps = np.array([s for _, s in pk.get(cls, [])])
            if not len(pt):
                say(f"| {key} | {cls} | {len(g)} | – | – | – | – |"); continue
            gate = np.array([((wt >= t - 3) & (wt <= t + 8)).any() for t in pt]) if len(wt) else np.zeros(len(pt), bool)
            ap0 = ap_score(g, pt, ps, -5, 5)
            ap1 = ap_score(g, pt[gate], ps[gate], -5, 5)

            def best(mask):
                res = []
                for thr in GRID:
                    keep = mask & (ps >= thr)
                    tp = match_tp(g, pt[keep], ps[keep], -5, 5).sum() if keep.any() else 0
                    res.append((prf(int(tp), int(keep.sum() - tp), int(len(g) - tp)), thr))
                (p, r, f), thr = max(res, key=lambda x: x[0][2])
                return f"{f:.2f} ({p:.0%}/{r:.0%}, {thr:.2f})"
            say(f"| {key} | {cls} | {len(g)} | {ap0:.2f} | {ap1:.2f} | {best(np.ones(len(pt), bool))} | {best(gate)} |")
    say()
    (OUT / "silbato.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
