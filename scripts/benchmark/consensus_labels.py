"""Pseudoetiquetas por consenso de varios spotters sobre un vídeo sin anotar (sin GPU, sobre las cachés).

Para afinar T-DEED con metraje amateur sin anotar (`SNB_tv1`, hoja de ruta §2.1) hace falta una etiqueta de la que fiarse
más que de un solo modelo. Regla: un evento se acepta cuando **≥ --agree modelos distintos** emiten un pico de la misma
clase a ±--tol-s s, cada uno por encima de su umbral (``--thresholds modelo=umbral``; por defecto 0,20). Los picos que no
llegan al consenso pero superan ``--ignore-min`` en algún modelo se guardan como **«ignorar»**: al entrenar no se usan ni
como positivo ni como fondo (no se enseña al modelo a callarse donde quizá hay acción). Igual que en ``eval_gt_prf.py``,
los picos salen con el post-proceso del mAP oficial (candidatos ≥ 0,01 y NMS suave).

Con ``--gt`` (hoja del visor o ``.gt.json``) mide la calidad de la pseudoetiqueta contra una verdad: precisión / recall
por clase del consenso a ±0,5 s y cuánta verdad caería en «ignorar». Ojo: en Mallorca y Espanyol la verdad nace de
producción, así que el consenso que incluya producción sale favorecido (§7.20 §3).

Uso (contenedor):
    python -m scripts.benchmark.consensus_labels --video backend/storage/videos/8e759934bde2156e/source.mp4 \
        --models SoccerNetBall_challenge2 SNB_pano1 AdaSpot_small_adabn --span 2865 5975 \
        --gt backend/storage/outputs/433f62c92b727870/full/review/ground_truth_00m00-99m35.csv \
        --json-out output/eventos_amateur/mallorca_consenso.json
Salida JSON: ``events`` [{t, cls, models, score}], ``ignore`` [{t, cls, model, score}], ``stats`` y, con --gt, ``eval``.
``--labels-ball-out`` escribe además un ``Labels-ball.json`` (gameTime "1 - mm:ss", position en ms) para el afinado.
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.benchmark.eval_gt_prf import BAS, ES, NAMES, load_cache, load_gt, match_flags, peaks, prf

logger = logging.getLogger("consensus_labels")


def consensus(pk_by_model: dict[str, dict[str, list]], thresholds: dict[str, float], agree: int, tol_s: float,
              ignore_min: float) -> tuple[list[dict], list[dict]]:
    """Agrupa los picos de todos los modelos por clase, de mayor a menor confianza: cada grupo son los picos de modelos
    distintos a ±tol_s del pico semilla. Grupo con ≥ agree modelos → evento (instante = media); el resto → ignorar."""
    events, ignore = [], []
    classes = sorted({c for pk in pk_by_model.values() for c in pk})
    for c in classes:
        cand = [(t, s, m) for m, pk in pk_by_model.items() for t, s in pk.get(c, []) if s >= min(thresholds[m], ignore_min)]
        cand.sort(key=lambda x: -x[1])
        used = [False] * len(cand)
        for i, (t, s, m) in enumerate(cand):
            if used[i] or s < thresholds[m]:
                continue
            group = {m: (t, s)}
            for j, (t2, s2, m2) in enumerate(cand):
                if not used[j] and j != i and m2 not in group and abs(t2 - t) <= tol_s and s2 >= thresholds[m2]:
                    group[m2] = (t2, s2)
            for j, (t2, _, m2) in enumerate(cand):      # marca también los picos cercanos por debajo del umbral
                if abs(t2 - t) <= tol_s and m2 in group:
                    used[j] = True
            used[i] = True
            if len(group) >= agree:
                events.append({"t": round(float(np.mean([v[0] for v in group.values()])), 2), "cls": c,
                               "models": sorted(group), "score": round(float(np.mean([v[1] for v in group.values()])), 3)})
            else:
                ignore.append({"t": round(t, 2), "cls": c, "model": m, "score": round(s, 3)})
        for j, (t, s, m) in enumerate(cand):             # picos sueltos entre ignore_min y el umbral
            if not used[j]:
                ignore.append({"t": round(t, 2), "cls": c, "model": m, "score": round(s, 3)})
    events.sort(key=lambda e: e["t"])
    ignore.sort(key=lambda e: e["t"])
    return events, ignore


def evaluate(events: list[dict], ignore: list[dict], rows: list[dict], tol_s: float, reference: str | None) -> dict:
    """P/R del consenso por clase contra la verdad, qué parte de la verdad no cubierta caería en «ignorar» y la precisión
    según quién coincide (todos los modelos, el de referencia + otros, sin el de referencia): medido el 2026-11-28, dos
    modelos de la misma familia se corroboran los falsos positivos y solo el acuerdo de todos es fiable."""
    out, tot = {}, [0, 0, 0]
    gt = defaultdict(list)
    for r in rows:
        gt[r["cls"]].append(r["t"])
    masked = 0
    n_models_max = max((len(e["models"]) for e in events), default=0)
    by_subset: dict[str, list[int]] = defaultdict(lambda: [0, 0])

    def subset(e: dict) -> str:
        if len(e["models"]) == n_models_max:
            return f"todos ({n_models_max})"
        return "con referencia" if reference in e["models"] else "sin referencia"

    for c in sorted(set(gt) | {e["cls"] for e in events}):
        g = np.array(gt.get(c, []))
        ev = sorted((e for e in events if e["cls"] == c), key=lambda e: -e["score"])
        used = np.zeros(len(g), bool)
        fp = 0
        for e in ev:                                   # mismo emparejamiento que match_flags, anotando el subconjunto
            ok = False
            if len(g):
                d = np.abs(g - e["t"])
                d[used] = np.inf
                i = int(np.argmin(d))
                if d[i] <= tol_s:
                    used[i] = True
                    ok = True
            fp += not ok
            by_subset[subset(e)][0] += ok
            by_subset[subset(e)][1] += 1
        if not len(g):
            continue
        tp, fn = int(used.sum()), int((~used).sum())
        ign = np.array([x["t"] for x in ignore if x["cls"] == c]) if ignore else np.zeros(0)
        n_masked = int(sum(len(ign) and np.min(np.abs(ign - t)) <= tol_s for t in g[~used]))
        masked += n_masked
        out[c] = {"n": len(g), "tp": tp, "fp": fp, "fn": fn, "prf": prf(tp, fp, fn), "fn_en_ignorar": n_masked}
        for i, v in enumerate((tp, fp, fn)):
            tot[i] += v
    out["TOTAL"] = {"n": len(rows), "tp": tot[0], "fp": tot[1], "fn": tot[2], "prf": prf(*tot), "fn_en_ignorar": masked}
    out["por_subconjunto"] = {k: {"n": v[1], "precision": v[0] / max(v[1], 1), "recall_aportado": v[0] / max(len(rows), 1)}
                              for k, v in by_subset.items()}
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, required=True, help="vídeo junto al que están las cachés .tdeed.<modelo>.npz")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--thresholds", nargs="*", default=[], metavar="MODELO=UMBRAL", help="umbral por modelo (0,20 si falta)")
    ap.add_argument("--default-threshold", type=float, default=0.20)
    ap.add_argument("--agree", type=int, default=2, help="modelos distintos que deben coincidir (2)")
    ap.add_argument("--require", metavar="MODELO", help="el evento debe incluir este modelo (p. ej. producción)")
    ap.add_argument("--reference", metavar="MODELO", default="SoccerNetBall_challenge2",
                    help="modelo de referencia para el desglose de precisión con --gt")
    ap.add_argument("--tol-s", type=float, default=0.5)
    ap.add_argument("--ignore-min", type=float, default=0.10, help="picos sin consenso por encima de esto → ignorar")
    ap.add_argument("--span", type=float, nargs=2, metavar=("INICIO_S", "FIN_S"))
    ap.add_argument("--fps", type=float, help="fps real para cachés sin ese campo (AdaSpot a 30 fps)")
    ap.add_argument("--gt", type=Path, help="verdad para medir la pseudoetiqueta")
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--labels-ball-out", type=Path, help="Labels-ball.json de T-DEED con los eventos del consenso")
    args = ap.parse_args()

    thresholds = {m: args.default_threshold for m in args.models}
    for kv in args.thresholds:
        m, v = kv.split("=")
        thresholds[m] = float(v)
    caches = {m: load_cache(args.video.with_name(f"{args.video.stem}.tdeed.{m}.npz"), args.fps) for m in args.models}
    span = tuple(args.span) if args.span else (0.0, min(c.probs.shape[0] * c.stride / c.fps for c in caches.values()))
    pk_by_model = {m: peaks(c.probs, c.classes, c.stride, c.fps, span) for m, c in caches.items()}
    events, ignore = consensus(pk_by_model, thresholds, args.agree, args.tol_s, args.ignore_min)
    if args.require:
        kept = [e for e in events if args.require in e["models"]]
        ignore += [{"t": e["t"], "cls": e["cls"], "model": "+".join(e["models"]), "score": e["score"]}
                   for e in events if args.require not in e["models"]]
        ignore.sort(key=lambda e: e["t"])
        events = kept

    minutes = (span[1] - span[0]) / 60
    by_cls = defaultdict(int)
    for e in events:
        by_cls[e["cls"]] += 1
    by_n = defaultdict(int)
    for e in events:
        by_n[len(e["models"])] += 1
    stats = {"span": span, "minutes": round(minutes, 1), "thresholds": thresholds, "agree": args.agree,
             "n_events": len(events), "events_per_min": round(len(events) / max(minutes, 1e-6), 2),
             "by_class": dict(sorted(by_cls.items(), key=lambda kv: -kv[1])), "by_n_models": dict(sorted(by_n.items())),
             "n_ignore": len(ignore), "ignore_per_min": round(len(ignore) / max(minutes, 1e-6), 2),
             "peaks_per_model": {m: sum(1 for c in pk for _, s in pk[c] if s >= thresholds[m]) for m, pk in pk_by_model.items()}}
    logger.info("consenso ≥ %d de %d modelos: %d eventos (%.1f/min), %d a ignorar (%.1f/min); por modelo %s",
                args.agree, len(args.models), len(events), stats["events_per_min"], len(ignore), stats["ignore_per_min"],
                {NAMES.get(m, m): n for m, n in stats["peaks_per_model"].items()})
    print("| Clase | Eventos del consenso | " + " | ".join(f"{n} modelos" for n in sorted(by_n)) + " |")
    print("|---|---:|" + "---:|" * len(by_n))
    for c, n in stats["by_class"].items():
        cnt = defaultdict(int)
        for e in events:
            if e["cls"] == c:
                cnt[len(e["models"])] += 1
        print(f"| {ES.get(c, c)} | {n} | " + " | ".join(str(cnt[k]) for k in sorted(by_n)) + " |")

    result = {"video": str(args.video), "models": args.models, "stats": stats, "events": events, "ignore": ignore}
    if args.gt:
        rows, _ = load_gt(args.gt, span)
        result["eval"] = ev = evaluate(events, ignore, rows, args.tol_s, args.reference)
        print(f"\nContra `{args.gt.name}` ({len(rows)} filas), ±{args.tol_s:g} s:\n")
        print("| Clase | Nº | Precisión / recall del consenso | F1 | Verdad perdida que cae en «ignorar» |")
        print("|---|---:|---|---:|---:|")
        for c, v in ev.items():
            if c == "TOTAL" or c in BAS:
                p, r, f = v["prf"]
                print(f"| {'**Total**' if c == 'TOTAL' else ES.get(c, c)} | {v['n']} | {100 * p:.0f} / {100 * r:.0f} | "
                      f"{100 * f:.0f} | {v['fn_en_ignorar']} de {v['fn']} |")
        print(f"\nPrecisión según quién coincide (referencia {NAMES.get(args.reference, args.reference)}): " + "; ".join(
            f"{k} {v['n']} eventos, {100 * v['precision']:.0f} % (aportan el {100 * v['recall_aportado']:.0f} % de la verdad)"
            for k, v in ev["por_subconjunto"].items()) + ".")
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=1, ensure_ascii=False, default=float))
    if args.labels_ball_out:
        anns = [{"gameTime": f"1 - {int((e['t'] - span[0]) // 60):02d}:{int((e['t'] - span[0]) % 60):02d}",
                 "label": e["cls"], "position": str(int(round((e["t"] - span[0]) * 1000))), "team": "not provided",
                 "visibility": "visible", "confidence": e["score"], "models": ",".join(e["models"])} for e in events]
        args.labels_ball_out.parent.mkdir(parents=True, exist_ok=True)
        args.labels_ball_out.write_text(json.dumps({"UrlLocal": str(args.video), "span_s": list(span),
                                                    "annotations": anns}, indent=1, ensure_ascii=False))
        logger.info("Labels-ball.json con %d eventos: %s", len(anns), args.labels_ball_out)


if __name__ == "__main__":
    main()
