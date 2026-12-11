"""Ensemble por eventos al estilo PAVE (fusión ponderada de eventos con filtro de acuerdo) sobre las cachés de varios
spotters (``<vídeo>.tdeed.<modelo>.npz``). Sin GPU.

Regla de PAVE (ganador de SoccerNet 2026 PCBAS, arXiv 2606.28389 §Ensemble): decodificar los eventos de cada modelo,
agruparlos por clase a ±12 fotogramas (25 fps) por asignación voraz al grupo más cercano en orden de puntuación
descendente, puntuar cada grupo con la media de las puntuaciones de sus modelos × (n / N)^0,5 («agreement boost») y
descartar los grupos que apoyan menos de ``--min-models`` modelos, salvo las clases de ``--exempt`` (en PAVE la entrada,
la más rara). En su ablación la fusión con min_models = 2 gana a la media, al máximo y al NMS en todas las
combinaciones (+4,2 de Macro-F1 en val con 4 variantes).

Aquí los eventos de cada modelo salen del mismo post-proceso del mAP oficial (candidatos ≥ 0,01 y NMS suave de T-DEED,
ventana 12 filas a 12,5 fps), la tolerancia es ``--tol-s`` (0,5 s = ±6 filas) y el resultado se escribe como caché de
impulsos ``<vídeo>.tdeed.<nombre>.npz`` (la probabilidad del grupo en su fila central, cero en el resto) para que
``eval_bas.py`` y ``eval_prf.py`` lo midan como a cualquier modelo. Compárese con la media fotograma a fotograma de
``fuse_scores.py`` sobre los mismos modelos.

Uso (contenedor):
    python -m scripts.benchmark.ensemble_eventos --models SNB_tv3 SNB_tv3_s1 SNB_tv3_anc --name ENSE3 --datasets val pcbas
    python -m scripts.benchmark.eval_prf --model ENSE3 --dataset pcbas --tag val_merged
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from core.ball_spotting import read_scores
from scripts.benchmark.eval_bas import OUT_ROOT, _tdeed_eval, candidates, pcbas_games  # noqa: F401 (_tdeed_eval: comprobación)
from scripts.benchmark.fuse_scores import efl_games, write_cache

SNMS_WINDOW_ROWS = 12  # ventana del NMS suave de T-DEED en filas a 12,5 fps (WINDOWS_SNB[1], stride 2)


def soft_nms(frames: np.ndarray, scores: np.ndarray, window: int, thr: float = 0.01) -> list[tuple[int, float]]:
    """Equivalente vectorizado de ``util.eval.soft_non_maximum_supression`` de T-DEED para una clase: toma el máximo,
    atenúa los vecinos a ±window por (d / window)^2 (el propio máximo queda a 0) y repite hasta que el máximo baje de thr.
    ``frames`` ascendente para que el desempate del argmax coincida con el ``max`` de la lista original."""
    s = scores.astype(np.float64).copy()
    out = []
    while True:
        i = int(s.argmax())
        if s[i] < thr:
            break
        out.append((int(frames[i]), float(s[i])))
        m = np.abs(frames - frames[i]) <= window
        s[m] *= (frames[m] - frames[i]).astype(np.float64) ** 2 / window ** 2
        s[i] = -1.0
    return out


def decode(probs: np.ndarray, classes: tuple[str, ...], tdeed_eval=None) -> list[dict]:
    """Eventos de un modelo con el post-proceso del mAP oficial: candidatos ≥ 0,01 y NMS suave (ventana 12 filas).
    Con ``tdeed_eval`` usa la implementación original (lenta, para comprobar); si no, ``soft_nms``."""
    if tdeed_eval is not None:
        pred = [{"video": "v", "events": candidates(probs, classes), "fps": 12.5}]
        return tdeed_eval.soft_non_maximum_supression(pred, window=SNMS_WINDOW_ROWS, threshold=0.01)[0]["events"]
    events = []
    for j, c in enumerate(classes[1:], start=1):
        rows = np.flatnonzero(probs[:, j] >= 0.01)
        for row, score in soft_nms(rows, probs[rows, j], SNMS_WINDOW_ROWS):
            events.append({"label": c, "frame": row, "score": score})
    events.sort(key=lambda e: e["frame"])
    return events


def fuse_events(events: list[list[dict]], weights: np.ndarray, tol_rows: int, min_models: int, exempt: set[str],
                boost: float, n_models_by_class: dict[str, int], exempt_score: str = "mean") -> list[tuple[int, str, float, int]]:
    """``events[i]``: eventos del modelo i (``frame`` en filas). Devuelve [(fila, clase, puntuación, n modelos)].

    Agrupación voraz por clase en orden de puntuación: cada evento se une al grupo más cercano (≤ tol_rows) de su clase
    en el que su modelo aún no esté; si no hay, abre uno. El centro del grupo es la fila de su primer evento (el mejor).
    Puntuación = media ponderada de las puntuaciones de los modelos del grupo × (n / N)^boost."""
    by_class: dict[str, list[tuple[float, int, int]]] = defaultdict(list)  # clase -> [(score, fila, modelo)]
    for i, evs in enumerate(events):
        for e in evs:
            by_class[e["label"]].append((float(e["score"]), int(e["frame"]), i))
    out = []
    for c, lst in by_class.items():
        lst.sort(key=lambda t: -t[0])
        clusters: list[dict] = []  # {"center": fila, "members": {modelo: (score, fila)}}
        for score, row, m in lst:
            best, best_d = None, tol_rows + 1
            for cl in clusters:
                d = abs(cl["center"] - row)
                if d <= tol_rows and d < best_d and m not in cl["members"]:
                    best, best_d = cl, d
            if best is None:
                clusters.append({"center": row, "members": {m: (score, row)}})
            else:
                best["members"][m] = (score, row)
        n_total = n_models_by_class[c]
        for cl in clusters:
            n = len(cl["members"])
            if n < min_models and c not in exempt:
                continue
            ms = list(cl["members"])
            if c in exempt and exempt_score == "max":  # clase rara: la confianza de un solo modelo sobrevive sin diluirse
                out.append((cl["center"], c, max(cl["members"][m][0] for m in ms), n))
                continue
            w = weights[ms] / max(weights[ms].sum(), 1e-9)
            mean = float(sum(wi * cl["members"][m][0] for wi, m in zip(w, ms)))
            out.append((cl["center"], c, mean * (n / n_total) ** boost, n))
    return out


def impulses(fused: list[tuple[int, str, float, int]], n_rows: int, classes: tuple[str, ...]) -> np.ndarray:
    probs = np.zeros((n_rows, len(classes)), np.float32)
    idx = {c: j for j, c in enumerate(classes)}
    for row, c, score, _ in fused:
        if 0 <= row < n_rows and c in idx:
            probs[row, idx[c]] = max(probs[row, idx[c]], min(score, 1.0))
    probs[:, 0] = np.clip(1 - probs[:, 1:].sum(1), 0, 1)
    return probs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--name", required=True, help="Nombre de la caché resultante")
    ap.add_argument("--weights", type=float, nargs="+", help="Un peso por modelo (por defecto, iguales)")
    ap.add_argument("--datasets", nargs="*", default=["val", "pcbas"], help="val = Middlesbrough; test = Stoke + Reading; "
                    "pcbas = FOOTPASS val")
    ap.add_argument("--tol-s", type=float, default=0.5, help="tolerancia de agrupación (PAVE: ±12 fotogramas a 25 fps)")
    ap.add_argument("--min-models", type=int, default=2, help="modelos mínimos por grupo (PAVE: 2)")
    ap.add_argument("--exempt", nargs="*", default=["PLAYER SUCCESSFUL TACKLE"], help="clases que saltan el filtro de acuerdo")
    ap.add_argument("--boost", type=float, default=0.5, help="exponente de (n/N) en la puntuación del grupo (PAVE: 0,5)")
    ap.add_argument("--exempt-score", default="mean", choices=["mean", "max"], help="puntuación de las clases exentas: "
                    "mean = media × boost como las demás (PAVE); max = máximo de sus modelos, sin boost (un tiro visto por "
                    "un solo modelo no se diluye entre N)")
    ap.add_argument("--videos", nargs="*", default=[], help="vídeos sueltos además de --datasets (p. ej. los amateur)")
    args = ap.parse_args()
    w = np.array(args.weights or [1.0] * len(args.models), np.float64)
    assert len(w) == len(args.models)
    out_dir = OUT_ROOT / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ensemble.json").write_text(json.dumps(vars(args), indent=1))
    stats = defaultdict(int)
    jobs = [(ds, g, stem) for ds in args.datasets for g, stem in (pcbas_games("val") if ds == "pcbas" else efl_games(ds))]
    jobs += [("video", Path(v).parent.name, Path(v).with_suffix("")) for v in args.videos]
    for ds, game, stem in jobs:
        if True:
            sc = [read_scores(stem.with_name(f"{stem.name}.tdeed.{m}.npz")) for m in args.models]
            classes = sc[0].classes
            n_rows = min(len(s.probs) for s in sc)
            tol_rows = max(1, round(args.tol_s * sc[0].fps / sc[0].stride))
            n_by_class = {c: sum(c in s.classes for s in sc) for c in classes[1:]}
            events = [decode(s.probs[:n_rows], s.classes) for s in sc]
            fused = fuse_events(events, w, tol_rows, args.min_models, set(args.exempt), args.boost, n_by_class, args.exempt_score)
            for _, c, _, n in fused:
                stats[f"{c}|{n}"] += 1
            path = write_cache(stem, args.name, impulses(fused, n_rows, classes), classes, sc[0].stride, sc[0].fps)
            kept = sum(1 for f in fused if f[2] >= 0.01)
            print(f"{ds} {game}: {sum(len(e) for e in events)} eventos de {len(sc)} modelos -> {kept} grupos -> {path.name}")
    (out_dir / "ensemble_stats.json").write_text(json.dumps(dict(stats), indent=1))


if __name__ == "__main__":
    main()
