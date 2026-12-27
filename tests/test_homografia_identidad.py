"""Fuga de H no fiables (docs/identidad/diseno.md §3.1) y calibración desde los picos crudos, sin GPU ni pesos.

    docker exec -w /app Sports-Classification python -m pytest -q tests/test_homografia_identidad.py
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import config
from core.homography import FieldCalibrator, HomographySequence, solve_from_raw

PNL = Path(config.HomographyConfig().pnlcalib_repo_path)
H1 = np.diag([0.05, 0.05, 1.0])


def _write_jsonl(path: Path, recs: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return path


def test_sequence_skips_untrusted_sources(tmp_path):
    recs = [
        {"frame_idx": 0, "homography": H1.tolist()},                                   # caché plana: modelo
        {"frame_idx": 5, "homography": H1.tolist(), "source": "model"},
        {"frame_idx": 10, "homography": H1.tolist(), "source": None},                   # la fuga
        {"frame_idx": 15, "homography": None, "source": "untrusted"},
        {"frame_idx": 20, "homography": (2 * H1).tolist(), "source": "propagated", "anchor_gap_s": 0.2},
    ]
    seq = HomographySequence.load(_write_jsonl(tmp_path / "h.jsonl", recs), max_gap_frames=2)
    assert len(seq) == 3
    assert seq.at(0) is not None and seq.at(5) is not None and seq.at(20) is not None
    assert seq.at(10) is None and seq.at(15) is None


def _textured_video(path: Path, n: int = 30) -> Path:
    rng = np.random.default_rng(0)
    back = cv2.GaussianBlur(rng.integers(0, 255, (360, 640 + 3 * n, 3), dtype=np.uint8), (5, 5), 0)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (640, 360))
    for i in range(n):
        vw.write(np.ascontiguousarray(back[:, 3 * i: 3 * i + 640]))
    vw.release()
    return path


def test_propagate_nulls_untrusted_model_h_without_anchor(tmp_path):
    from core.camera_motion import propagate

    video = _textured_video(tmp_path / "v.avi")
    recs = [{"frame_idx": i, "homography": H1.tolist() if i in (0, 29) else None, "num_keypoints": 8,
             "reprojection_error": 1.0} for i in range(30)]
    hom = _write_jsonl(tmp_path / "v.homography.jsonl", recs)
    out = tmp_path / "v.homography_prop.jsonl"
    summary = propagate(video, hom, out, max_gap_s=0.2, trusted={0})  # 29 no es fiable y no hay ancla a 5 fotogramas
    rows = {r["frame_idx"]: r for r in map(json.loads, out.read_text().splitlines())}
    assert rows[0]["source"] == "model"
    assert rows[29]["source"] == "untrusted" and rows[29]["homography"] is None
    assert summary.get("untrusted") == 1
    assert rows[15]["homography"] is None and rows[15]["source"] is None  # sin H ni ancla: sigue vacío
    assert len(HomographySequence.load(out, max_gap_frames=0)) == 1 + summary["propagated"]


def test_bench_separates_untrusted_from_model(tmp_path):
    from scripts.estado_juego.tracking_vs_footpass import origen_h

    video = tmp_path / "g.mp4"
    _write_jsonl(video.with_suffix(".homography_prop.jsonl"), [
        {"frame_idx": 0, "homography": H1.tolist(), "source": "model"},
        {"frame_idx": 2, "homography": H1.tolist(), "source": None},
        {"frame_idx": 4, "homography": H1.tolist(), "source": "propagated"},
        {"frame_idx": 6, "homography": None, "source": "untrusted"},
    ])
    assert origen_h(video) == {0: "model", 2: "untrusted", 4: "propagated"}


def _pitch_points() -> np.ndarray:
    src = (PNL / "utils" / "utils_calib.py").read_text()
    first = src.split("keypoint_world_coords_2D = ", 1)[1].split("keypoint_aux_world_coords_2D", 1)[0]
    return np.array(ast.literal_eval(first.strip()), dtype=float)  # (57, 2), origen en la esquina


def _synthetic_peaks() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Picos de una cámara sintética que mira la mitad izquierda: rejilla de 2 px en 960×540, como PnLCalib."""
    world = _pitch_points()
    H_w2i = cv2.getPerspectiveTransform(np.float32([[0, 0], [60, 0], [60, 68], [0, 68]]),
                                        np.float32([[120, 60], [840, 60], [950, 530], [10, 530]]))
    uv = cv2.perspectiveTransform(world.reshape(-1, 1, 2), H_w2i).reshape(-1, 2)
    vis = (uv[:, 0] > 2) & (uv[:, 0] < 956) & (uv[:, 1] > 2) & (uv[:, 1] < 536)
    vis[[11, 14, 15, 18]] = False  # ids 12, 15, 16 y 19: larguero, fuera del plano del suelo
    kp = np.zeros((57, 3), np.float32)
    kp[:, :2] = 2 * np.round(uv / 2)
    kp[vis, 2] = 0.9
    return kp, np.zeros((23, 2, 3), np.float32), vis


@pytest.mark.skipif(not (PNL / "model" / "cls_hrnet.py").exists(), reason="sin el código de PnLCalib")
def test_solve_raw_recovers_a_known_camera_and_float16_is_exact():
    solver = FieldCalibrator.solver_only()
    kp, lines, vis = _synthetic_peaks()
    r32 = solver.solve_raw(kp, lines, 1920, 1080)
    r16 = solver.solve_raw(kp.astype(np.float16), lines.astype(np.float16), 1920, 1080)
    assert r32.ok and r16.ok
    assert np.array_equal(r32.homography, r16.homography)
    img = kp[vis, :2] * 2  # rejilla de 960×540 -> 1920×1080
    back = FieldCalibrator.project_points(img, r32.homography)
    assert np.median(np.linalg.norm(back - _pitch_points()[vis], axis=1)) < 0.3
    # Con el umbral por encima de la confianza no queda ningún punto.
    assert not solver.solve_raw(kp, lines, 1920, 1080, kp_threshold=0.95).ok


@pytest.mark.skipif(not (PNL / "model" / "cls_hrnet.py").exists(), reason="sin el código de PnLCalib")
def test_solve_from_raw_writes_the_jsonl_and_simulates_the_stride(tmp_path):
    kp, lines, _ = _synthetic_peaks()
    frames = np.arange(0, 20, dtype=np.int32)
    arrays = {"calib.frame_idx": frames, "calib.kp": np.repeat(kp[None], 20, 0).astype(np.float16),
              "calib.lines": np.repeat(lines[None], 20, 0).astype(np.float16),
              "meta": np.array(json.dumps({"width": 1920, "height": 1080}))}
    with open(tmp_path / "calib_00000.npz", "wb") as f:
        np.savez(f, **arrays)
    out = solve_from_raw(tmp_path, tmp_path / "h.jsonl", frame_filter=lambda i: i % 5 == 0)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [r["frame_idx"] for r in rows] == [0, 5, 10, 15]
    assert all(r["homography"] is not None for r in rows)
