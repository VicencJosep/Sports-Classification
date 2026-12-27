"""Movimiento de cámara entre fotogramas y propagación de la homografía (cámaras amateur).

Las cámaras amateur (PTZ u operador) panean y hacen zoom, y PnLCalib (`core/homography.py`) solo resuelve el 6-10 % de
los fotogramas (§7.29), pero en ráfagas: la mediana entre dos H válidas es 0,2 s y el 41-84 % del tiempo hay una a menos
de 15 s. Entre dos fotogramas, una cámara que gira sobre su centro óptico transforma la imagen con una homografía
imagen → imagen W (pan, tilt y zoom). Si en el ancla ``a`` hay una H válida (imagen → campo), en otro fotograma ``t``:
``H_t = H_a · W(t → a)``. Este módulo estima W entre fotogramas consecutivos del paso de calibración con flujo óptico
disperso sobre puntos de fondo (RANSAC descarta a los jugadores), encadena desde la H válida más cercana y escribe
``<vídeo>.homography_prop.jsonl`` con las H propagadas marcadas (``source: "propagated"``, ancla y distancia). Lo
consume ``core.homography.project_tracks`` igual que la caché del modelo.

Validación (``--validate``): cada H del modelo se deja fuera y se predice desde su vecina válida a 0-2, 2-5, 5-15 y
15-30 s; el error es la distancia mediana en metros entre las dos proyecciones de una rejilla de puntos de imagen. El
suelo es la propia coherencia del modelo a 0,2 s. Solo CPU: ~0,5× tiempo real a 1080p.

Uso:  python -m core.camera_motion VÍDEO [--span INICIO FIN] [--max-gap-s 15] [--validate] [--out RUTA]
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from bisect import bisect_left
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np

from core.homography import FieldCalibrator, _iter_jsonl, video_fps

logger = logging.getLogger(__name__)

SCALE: float = 0.25          # flujo óptico sobre 480x270 (de 1920x1080): sobra para pan/zoom y va a 1 ms por par
MIN_INLIERS: int = 25        # puntos coherentes con la W para darla por buena
MAX_CORNERS: int = 600


def pair_warps(video: Path, stride: int, span: Optional[tuple[float, float]] = None,
               scale: float = SCALE) -> Iterator[tuple[int, int, Optional[np.ndarray], int]]:
    """``(frame_prev, frame, W_prev->frame en píxeles del vídeo, nº de inliers)`` para cada par de fotogramas
    consecutivos del paso ``stride``. W = None si el flujo no da puntos suficientes (plano negro, corte...)."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el vídeo: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    first = int(span[0] * fps) // stride * stride if span else 0
    last = int(span[1] * fps) if span else None
    if first:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    S = np.diag([scale, scale, 1.0]); S_inv = np.linalg.inv(S)
    lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    prev_gray = None; prev_idx = -1; idx = first
    while True:
        ok, frame = cap.read()
        if not ok or (last is not None and idx > last):
            break
        if idx % stride == 0:
            gray = cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                W, n_in = None, 0
                p0 = cv2.goodFeaturesToTrack(prev_gray, MAX_CORNERS, 0.01, 8)
                if p0 is not None and len(p0) >= MIN_INLIERS:
                    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, **lk)
                    good = st.reshape(-1) == 1
                    if good.sum() >= MIN_INLIERS:
                        Wd, mask = cv2.findHomography(p0[good], p1[good], cv2.RANSAC, 2.0)
                        if Wd is not None and mask is not None and int(mask.sum()) >= MIN_INLIERS:
                            n_in = int(mask.sum())
                            W = S_inv @ Wd @ S            # a píxeles del vídeo original
                            W /= W[2, 2]
                yield prev_idx, idx, W, n_in
            prev_gray, prev_idx = gray, idx
        idx += 1
    cap.release()


def _load_model_h(homography_jsonl: Path) -> tuple[list[int], dict[int, np.ndarray], dict[int, dict]]:
    frames, hs, recs = [], {}, {}
    for rec in _iter_jsonl(homography_jsonl):
        frames.append(rec["frame_idx"]); recs[rec["frame_idx"]] = rec
        if rec.get("homography") is not None:
            hs[rec["frame_idx"]] = np.asarray(rec["homography"], dtype=float)
    return sorted(frames), hs, recs


def _chain(warps: dict[tuple[int, int], Optional[np.ndarray]], frames: list[int], a: int, t: int) -> Optional[np.ndarray]:
    """W(t → a) encadenando los pares entre ``a`` y ``t`` (ambos del paso de calibración)."""
    ia, it = bisect_left(frames, a), bisect_left(frames, t)
    M = np.eye(3)
    if a < t:   # x_t = W_{t-s→t} ... W_{a→a+s} x_a  ->  x_a = inv(M) x_t
        for i in range(ia, it):
            W = warps.get((frames[i], frames[i + 1]))
            if W is None:
                return None
            M = W @ M
        return np.linalg.inv(M)
    for i in range(it, ia):     # x_a = W_{a-s→a} ... W_{t→t+s} x_t
        W = warps.get((frames[i], frames[i + 1]))
        if W is None:
            return None
        M = W @ M
    return M


def trusted_frames(tracks_2d: Path, homography_jsonl: Path, min_players: int = 3, min_inside: float = 0.9) -> set[int]:
    """H del modelo que se pueden usar de ancla: las que proyectan dentro del campo al menos ``min_inside`` de los
    jugadores de sus fotogramas (con ``min_players`` o más). Medido en La Roca (§7.34): con 4-6 keypoints el modelo
    devuelve una H «válida» (reproyección 0 px) que manda a la mitad de los jugadores fuera del campo en el 54 % de los
    casos, y ni el nº de keypoints ni el error de reproyección lo distinguen; la propia coherencia con el tracking sí."""
    valid = sorted(r["frame_idx"] for r in _iter_jsonl(homography_jsonl) if r.get("homography") is not None)
    if not valid:
        return set()
    inside: dict[int, list[float]] = {}
    for rec in _iter_jsonl(tracks_2d):
        if not rec.get("homography_ok"):
            continue
        tracks = rec.get("tracks", [])
        if len(tracks) < min_players:
            continue
        a = _nearest_anchors(valid, rec["frame_idx"], max_gap=10 ** 9)
        if a:
            inside.setdefault(a[0], []).append(float(np.mean(["field_xy" in t for t in tracks])))
    return {f for f, v in inside.items() if np.mean(v) >= min_inside}


def _nearest_anchors(valid: list[int], t: int, max_gap: int, exclude: Optional[int] = None) -> list[int]:
    pos = bisect_left(valid, t); out = []
    for i in (pos - 1, pos):
        if 0 <= i < len(valid) and valid[i] != exclude and abs(valid[i] - t) <= max_gap:
            out.append(valid[i])
    return sorted(out, key=lambda a: abs(a - t))


def propagate(video: Path, homography_jsonl: Path, out_path: Path, max_gap_s: float = 15.0,
              span: Optional[tuple[float, float]] = None, validate: bool = False,
              trusted: Optional[set[int]] = None) -> dict:
    """Escribe ``out_path`` con las H del modelo (``source: "model"``) y las propagadas desde la H válida más cercana
    (``source: "propagated"``, ``anchor_frame``, ``anchor_gap_s``). Con ``trusted`` (ver ``trusted_frames``) solo esas H
    del modelo sirven de ancla y las demás se tratan como ausentes (se propagan también). Devuelve el resumen (y la
    validación si se pide)."""
    fps = video_fps(video)
    frames, model_h, recs = _load_model_h(homography_jsonl)
    stride = frames[1] - frames[0] if len(frames) > 1 else 1
    started = time.perf_counter()
    warps: dict[tuple[int, int], Optional[np.ndarray]] = {}
    n_pairs = n_ok = 0
    for f0, f1, W, _ in pair_warps(video, stride, span):
        warps[(f0, f1)] = W; n_pairs += 1; n_ok += W is not None
    logger.info("Movimiento de cámara: %d pares, %d con W (%.0f%%), %.0f s", n_pairs, n_ok, 100 * n_ok / max(n_pairs, 1),
                time.perf_counter() - started)
    span_frames = [f for f in frames if (span is None or span[0] * fps <= f <= span[1] * fps)]
    if trusted is not None:
        model_h = {f: H for f, H in model_h.items() if f in trusted}
    valid = sorted(f for f in model_h if f in set(span_frames))
    max_gap = int(max_gap_s * fps)
    summary = {"frames": len(span_frames), "model": len(valid), "propagated": 0, "pairs": n_pairs, "pairs_with_warp": n_ok,
               "trusted_only": trusted is not None}

    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "w") as f:
        for t in span_frames:
            rec = dict(recs[t]); rec["source"] = "model" if t in model_h else None
            if t not in model_h:
                for a in _nearest_anchors(valid, t, max_gap):
                    M = _chain(warps, frames, a, t)
                    if M is not None:
                        H = model_h[a] @ M; H /= H[2, 2]
                        rec.update(homography=H.tolist(), source="propagated", anchor_frame=a,
                                   anchor_gap_s=round(abs(a - t) / fps, 2))
                        summary["propagated"] += 1
                        break
                if rec["source"] is None and rec.get("homography") is not None:
                    # H del modelo NO fiable y sin ancla a mano: antes se escribía con source nulo y se leía como
                    # buena (la fuga, docs/identidad/diseno.md §3.1). Se anula y se marca.
                    rec.update(homography=None, source="untrusted")
                    summary["untrusted"] = summary.get("untrusted", 0) + 1
            f.write(json.dumps(rec) + "\n")
    tmp.rename(out_path)
    logger.info("Homografías: %d del modelo + %d propagadas de %d fotogramas (paso %d) -> %s", summary["model"],
                summary["propagated"], summary["frames"], stride, out_path)

    if validate and len(valid) > 1:
        h_img, w_img = _frame_size(video)
        grid = np.array([[x, y] for x in np.linspace(0.1, 0.9, 5) * w_img for y in np.linspace(0.45, 0.95, 3) * h_img])
        buckets = {"0-2 s": (0, 2), "2-5 s": (2, 5), "5-15 s": (5, 15), "15-30 s": (15, 30)}
        errs: dict[str, list[float]] = {k: [] for k in buckets}
        for t in valid:
            for name, (lo, hi) in buckets.items():
                anchors = [a for a in valid if lo * fps < abs(a - t) <= hi * fps and a != t]
                if not anchors:
                    continue
                a = min(anchors, key=lambda a: abs(a - t))
                M = _chain(warps, frames, a, t)
                if M is None:
                    continue
                H = model_h[a] @ M
                ref = FieldCalibrator.project_points(grid, model_h[t]); pred = FieldCalibrator.project_points(grid, H)
                inside = np.all(np.isfinite(ref), axis=1) & (ref[:, 0] > -5) & (ref[:, 0] < 110) & (ref[:, 1] > -5) & (ref[:, 1] < 73)
                if inside.sum() >= 5 and np.all(np.isfinite(pred[inside])):
                    errs[name].append(float(np.median(np.linalg.norm(pred[inside] - ref[inside], axis=1))))
        summary["validation"] = {k: {"n": len(v), "median_m": round(float(np.median(v)), 2) if v else None,
                                     "p90_m": round(float(np.percentile(v, 90)), 2) if v else None} for k, v in errs.items()}
    return summary


def _frame_size(video: Path) -> tuple[int, int]:
    cap = cv2.VideoCapture(str(video)); h, w = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap.release(); return h, w


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--homography", type=Path, default=None, help="caché del modelo (por defecto <vídeo>.homography.jsonl)")
    ap.add_argument("--out", type=Path, default=None, help="salida (por defecto <vídeo>.homography_prop.jsonl)")
    ap.add_argument("--span", type=float, nargs=2, metavar=("INICIO_S", "FIN_S"))
    ap.add_argument("--max-gap-s", type=float, default=15.0)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--trusted-from", type=Path, default=None,
                    help="tracks_2d.jsonl del mismo vídeo: solo sirven de ancla las H que dejan a los jugadores dentro del campo")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    hom = a.homography or a.video.with_suffix(".homography.jsonl")
    out = a.out or a.video.with_suffix(".homography_prop.jsonl")
    trusted = trusted_frames(a.trusted_from, hom) if a.trusted_from else None
    if trusted is not None:
        logger.info("Anclas fiables: %d", len(trusted))
    summary = propagate(a.video, hom, out, a.max_gap_s, tuple(a.span) if a.span else None, a.validate, trusted)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
