"""SoccerHigh solo (el modelo, sin reglas ni VLM) contra una referencia de jugadas puntuales.

La referencia es la de ``ground_truth/highlights_goals.json``: ``goals`` y ``chances`` (ocasiones sin gol) de un
partido, con ``other_events`` (faltas, córners...) para saber qué hay en un tramo que no tiene ninguna de las dos y
``annotated_range_s`` para no puntuar lo que nadie anotó. Sin GPU: usa los rasgos VideoMAEv2 ya cacheados junto al
vídeo (``python -m analytics.highlights.soccerhigh --video ...``) y pasa el resumidor (3 M parámetros) en CPU.

Mide, solo dentro del tramo anotado:

1. **Por jugada**: confianza máxima de SoccerHigh a ±``--window-s`` y su percentil entre las ventanas del tramo que
   no tienen jugada cerca; AUC jugada frente a ventana sin jugada (0,5 = azar).
2. **Tramos** a varios umbrales (0,5 es el del paper y el de ``analytics/highlights``): cuántos, cuántos segundos, qué
   jugadas cubren y qué contienen (gol / ocasión / otro evento anotado / nada).
3. **Ranking**: picos de la curva (NMS de ``--nms-s``) por confianza; HIT@K = jugadas con un pico de los K primeros a
   ±``--window-s``, y la lista de los primeros picos con lo que hay en cada uno.
4. **Selección @T** del paper (los mejores tramos hasta T segundos) con umbral bajo, como
   ``scripts/soccerhigh_only_highlights.py``.

    docker exec -w /app Sports-Classification python -m scripts.evaluate_soccerhigh_points --match vandalia
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analytics.highlights.soccerhigh import (
    DEFAULT_CHECKPOINT, FPS, SoccerHighSummarizer, features_cache_path, predict_frames, segments_from_frames,
    select_to_length,
)
from analytics.highlights.vlm import hms

GT_PATH = Path("ground_truth/highlights_goals.json")


def backend_video(match_id: str, part_id: str, storage_dir: Path) -> Path:
    match = json.loads((storage_dir / "matches" / match_id / "match.json").read_text())
    part = next(p for p in match["parts"] if p["id"] == part_id)
    video_dir = storage_dir / "videos" / part["video_id"]
    return video_dir / json.loads((video_dir / "video.json").read_text())["stored_filename"]


def window_max(prob: np.ndarray, t_s: float, w_s: float) -> float:
    lo, hi = max(0, int((t_s - w_s) * FPS)), min(len(prob), int((t_s + w_s) * FPS) + 1)
    return float(prob[lo:hi].max()) if hi > lo else 0.0


def auc(pos: list[float], neg: list[float]) -> float | None:
    """P(jugada > ventana sin jugada), empates a la mitad (Mann-Whitney)."""
    if not pos or not neg:
        return None
    p, n = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((p > n).sum() + 0.5 * (p == n).sum()) / (p.size * n.size))


def content(start_s: float, end_s: float, plays: list[dict], others: list[dict], margin_s: float) -> str:
    inside = [p["kind"] for p in plays if start_s - margin_s <= p["t_s"] <= end_s + margin_s]
    if "gol" in inside:
        return "gol"
    if inside:
        return "ocasión"
    other = sorted({e["label"] for e in others if start_s - margin_s <= e["t_s"] <= end_s + margin_s})
    return ",".join(other) if other else "nada"


def peaks(prob: np.ndarray, lo_s: float, hi_s: float, nms_s: float) -> list[tuple[float, float]]:
    """Picos (t_s, confianza) por confianza descendente, separados al menos ``nms_s``."""
    idx = [i for i in np.argsort(-prob) if lo_s <= i / FPS <= hi_s]
    chosen: list[int] = []
    for i in idx:
        if all(abs(i - j) > nms_s * FPS for j in chosen):
            chosen.append(i)
    return [(i / FPS, float(prob[i])) for i in chosen]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--match", required=True, help="clave del partido en el GT")
    ap.add_argument("--gt", type=Path, default=GT_PATH)
    ap.add_argument("--storage-dir", type=Path, default=Path("backend/storage"))
    ap.add_argument("--features", type=Path, help="rasgos .npy (por defecto, la caché junto al vídeo del backend)")
    ap.add_argument("--window-s", type=float, default=10.0, help="radio alrededor de cada jugada (s)")
    ap.add_argument("--margin-s", type=float, default=2.0, help="holgura para decir que un tramo cubre una jugada")
    ap.add_argument("--nms-s", type=float, default=30.0)
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.5, 0.3, 0.2, 0.1, 0.05])
    ap.add_argument("--budgets-s", type=float, nargs="+", default=[60.0, 120.0, 180.0])
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    spec = json.loads(args.gt.read_text())["matches"][args.match]
    feats_path = args.features or features_cache_path(backend_video(spec["backend_match"], spec.get("part", "full"),
                                                                     args.storage_dir))
    feats = np.load(feats_path, mmap_mode="r")
    prob, offsets = predict_frames(SoccerHighSummarizer.from_checkpoint(DEFAULT_CHECKPOINT), feats)
    lo_s, hi_s = spec.get("annotated_range_s") or (0.0, len(prob) / FPS)
    plays = sorted([{"t_s": g["t_s"], "kind": "gol", "note": g.get("note", "")} for g in spec.get("goals", [])]
                   + [{"t_s": c["t_s"], "kind": "ocasión", "note": c.get("note", "")} for c in spec.get("chances", [])],
                   key=lambda p: p["t_s"])
    plays = [p for p in plays if lo_s <= p["t_s"] <= hi_s]
    others = spec.get("other_events", [])
    w = args.window_s
    in_range = prob[int(lo_s * FPS):int(hi_s * FPS) + 1]

    print(f"=== {args.match}: {spec['name']}")
    print(f"    rasgos {feats_path} ({len(prob)} fotogramas a {FPS} fps = {len(prob) / FPS / 60:.1f} min); tramo "
          f"anotado {hms(lo_s)}-{hms(hi_s)}; {sum(p['kind'] == 'gol' for p in plays)} goles y "
          f"{sum(p['kind'] == 'ocasión' for p in plays)} ocasiones")
    print(f"    curva en el tramo: media {in_range.mean():.3f}, p50 {np.median(in_range):.3f}, "
          f"p90 {np.percentile(in_range, 90):.3f}, p99 {np.percentile(in_range, 99):.3f}, máx {in_range.max():.3f}")

    # 1. Por jugada
    neg_centres = [t for t in np.arange(lo_s + w, hi_s - w, 5.0) if all(abs(t - p["t_s"]) > 2 * w for p in plays)]
    neg = [window_max(prob, t, w) for t in neg_centres]
    for p in plays:
        p["max_conf"] = round(window_max(prob, p["t_s"], w), 3)
        p["percentile"] = round(100.0 * float(np.mean(np.asarray(neg) < p["max_conf"])), 1) if neg else None
    res = {"match": args.match, "curve": {"mean": float(in_range.mean()), "p90": float(np.percentile(in_range, 90)),
                                          "max": float(in_range.max())},
           "auc_all": auc([p["max_conf"] for p in plays], neg),
           "auc_goals": auc([p["max_conf"] for p in plays if p["kind"] == "gol"], neg),
           "auc_chances": auc([p["max_conf"] for p in plays if p["kind"] == "ocasión"], neg),
           "plays": plays, "n_negative_windows": len(neg)}
    fmt = lambda x: "-" if x is None else f"{x:.2f}"
    print(f"\n  1. Por jugada (máximo a ±{w:.0f} s; percentil entre {len(neg)} ventanas sin jugada a menos de "
          f"{2 * w:.0f} s): AUC todas {fmt(res['auc_all'])}, goles {fmt(res['auc_goals'])}, ocasiones "
          f"{fmt(res['auc_chances'])}")
    for p in plays:
        print(f"      {hms(p['t_s'])} {p['kind']:<8} {p['note']:<20} conf {p['max_conf']:.3f}  percentil {p['percentile']}")

    # 2. Tramos por umbral
    print("\n  2. Tramos (centro en el tramo anotado): umbral | n | segundos | goles cubiertos | ocasiones | contenido")
    res["thresholds"] = []
    for th in args.thresholds:
        segs = [s.to_dict() for s in segments_from_frames(prob, offsets, th)]
        segs = [s for s in segs if lo_s <= (s["start_s"] + s["end_s"]) / 2 <= hi_s]
        cov = lambda kind: sum(1 for p in plays if p["kind"] == kind and any(
            s["start_s"] - args.margin_s <= p["t_s"] <= s["end_s"] + args.margin_s for s in segs))
        for s in segs:
            s["content"] = content(s["start_s"], s["end_s"], plays, others, args.margin_s)
        kinds = {k: sum(1 for s in segs if (s["content"] if s["content"] in ("gol", "ocasión", "nada") else "otro") == k)
                 for k in ("gol", "ocasión", "otro", "nada")}
        row = {"threshold": th, "n": len(segs), "total_s": round(sum(s["end_s"] - s["start_s"] for s in segs), 1),
               "goals_covered": cov("gol"), "chances_covered": cov("ocasión"), "content": kinds, "segments": segs}
        res["thresholds"].append(row)
        print(f"      {th:4.2f} | {row['n']:3d} | {row['total_s']:6.1f} | {row['goals_covered']}/"
              f"{sum(p['kind'] == 'gol' for p in plays)} | {row['chances_covered']}/"
              f"{sum(p['kind'] == 'ocasión' for p in plays)} | {kinds}")

    # 3. Ranking por picos
    pk = peaks(prob, lo_s, hi_s, args.nms_s)
    res["hit_at_k"] = {}
    print(f"\n  3. Picos (NMS {args.nms_s:.0f} s): HIT@K = jugadas con un pico de los K primeros a ±{w:.0f} s")
    for k in (len([p for p in plays if p["kind"] == "gol"]), 10, 20, 40):
        top = pk[:k]
        hit = [p for p in plays if any(abs(t - p["t_s"]) <= w for t, _ in top)]
        good = sum(1 for t, _ in top if any(abs(t - p["t_s"]) <= w for p in plays))
        res["hit_at_k"][k] = {"plays_hit": len(hit), "goals_hit": sum(p["kind"] == "gol" for p in hit),
                              "peaks_on_play": good}
        print(f"      K={k:2d}: jugadas {len(hit)}/{len(plays)} (goles {res['hit_at_k'][k]['goals_hit']}), "
              f"picos sobre jugada {good}/{len(top)}")
    print("      primeros 15 picos:")
    for r, (t, c) in enumerate(pk[:15], 1):
        print(f"        #{r:2d} {hms(t)} {c:.3f}  {content(t - w, t + w, plays, others, 0.0)}")
    res["top_peaks"] = [{"t_s": t, "conf": c, "content": content(t - w, t + w, plays, others, 0.0)} for t, c in pk[:40]]

    # 4. Selección @T
    pool = [s for s in segments_from_frames(prob, offsets, min(args.thresholds))
            if lo_s <= (s.start + s.end) / 2 / FPS <= hi_s]
    res["at_t"] = {}
    print(f"\n  4. Selección @T (tramos > {min(args.thresholds)}, mejores hasta T s)")
    for budget in args.budgets_s:
        chosen = [s.to_dict() for s in select_to_length(pool, int(budget * FPS))]
        cov_g = sum(1 for p in plays if p["kind"] == "gol" and any(
            s["start_s"] - args.margin_s <= p["t_s"] <= s["end_s"] + args.margin_s for s in chosen))
        cov_c = sum(1 for p in plays if p["kind"] == "ocasión" and any(
            s["start_s"] - args.margin_s <= p["t_s"] <= s["end_s"] + args.margin_s for s in chosen))
        res["at_t"][budget] = {"n": len(chosen), "goals_covered": cov_g, "chances_covered": cov_c,
                               "segments": chosen}
        print(f"      T={budget:4.0f} s: {len(chosen)} tramos, goles {cov_g}, ocasiones {cov_c}; contenido "
              f"{[content(s['start_s'], s['end_s'], plays, others, args.margin_s) for s in chosen]}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
