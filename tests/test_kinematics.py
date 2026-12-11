"""Velocidad y distancia en el plano del campo (core.kinematics) y encadenado del movimiento de cámara
(core.camera_motion), con series sintéticas. Sin vídeo ni GPU.

    docker exec -w /app Sports-Classification python -m pytest tests/test_kinematics.py -q
"""

import json

import numpy as np
import pytest

from core.camera_motion import _chain
from core.kinematics import compute_kinematics, series_kinematics

FPS = 25.0


def test_constant_velocity_gives_that_speed_and_distance():
    n = 250                                             # 10 s a 3 m/s en diagonal
    frames = np.arange(n)
    xy = np.column_stack([frames / FPS * 3.0, frames / FPS * 0.0])
    speed, distance, seconds = series_kinematics(frames, xy, FPS)
    assert np.nanmedian(speed) == pytest.approx(3.0, abs=0.05)
    assert distance == pytest.approx(30.0, rel=0.03)
    assert seconds == pytest.approx((n - 1) / FPS)


def test_jitter_is_smoothed_out_of_the_speed():
    rng = np.random.default_rng(0)
    n = 250
    frames = np.arange(n)
    xy = np.column_stack([frames / FPS * 2.0, np.zeros(n)]) + rng.normal(0, 0.4, (n, 2))   # ±0,4 m de temblor
    speed, distance, _ = series_kinematics(frames, xy, FPS)
    assert np.nanmedian(speed) == pytest.approx(2.0, abs=0.3)
    assert distance < 30.0                              # el crudo daría cientos de metros


def test_an_impossible_jump_is_not_a_speed_nor_a_distance():
    n = 100
    frames = np.arange(n)
    xy = np.column_stack([np.zeros(n), np.zeros(n)])
    xy[50:, 0] = 40.0                                   # salto de 40 m en un fotograma (error de H)
    speed, distance, _ = series_kinematics(frames, xy, FPS)
    assert distance < 5.0
    assert np.nanmax(speed) < 12.0 or np.isnan(np.nanmax(speed))


def test_gaps_split_the_tracklet_and_short_runs_give_no_speed():
    frames = np.concatenate([np.arange(0, 60), np.arange(200, 210)])   # 2,4 s + hueco de 5,6 s + 0,4 s
    xy = np.column_stack([frames / FPS, np.zeros(len(frames))])
    speed, _, seconds = series_kinematics(frames, xy, FPS)
    assert np.isfinite(speed[:60]).all() and np.isnan(speed[60:]).all()
    assert seconds == pytest.approx(59 / FPS)


def test_compute_kinematics_writes_stats_and_speeds(tmp_path):
    path = tmp_path / "tracks_2d.jsonl"
    with open(path, "w") as f:
        for i in range(100):
            rec = {"frame_idx": i, "timestamp_s": i / FPS, "homography_ok": True,
                   "tracks": [{"tracker_id": 1, "field_xy": [i / FPS * 4.0, 10.0]},     # 4 m/s
                              {"tracker_id": 2}],                                        # sin posición
                   "ball": {"center_xy": [0, 0], "field_xy": [i / FPS * 10.0, 30.0]}}  # 10 m/s
            f.write(json.dumps(rec) + "\n")
    stats = compute_kinematics(path, FPS, tmp_path / "player_stats.json", rewrite=True)
    assert set(stats["players"]) == {"1"}
    assert stats["players"]["1"]["max_speed_mps"] == pytest.approx(4.0, abs=0.1)
    assert stats["players"]["1"]["distance_m"] == pytest.approx(99 / FPS * 4.0, rel=0.05)   # el suavizado acorta los extremos
    assert stats["ball"]["max_speed_mps"] == pytest.approx(10.0, abs=0.3)
    assert json.loads((tmp_path / "player_stats.json").read_text())["players"]["1"]["avg_speed_mps"] == pytest.approx(4.0, abs=0.2)
    rows = [json.loads(l) for l in open(path)]
    assert rows[50]["tracks"][0]["speed_mps"] == pytest.approx(4.0, abs=0.1)
    assert rows[50]["tracks"][1]["speed_mps"] is None
    assert rows[50]["ball"]["speed_mps"] == pytest.approx(10.0, abs=0.3)
    assert not list(tmp_path.glob("*.tmp"))


def _shift(dx, dy):
    return np.array([[1.0, 0, dx], [0, 1.0, dy], [0, 0, 1.0]])


def test_chain_maps_the_target_frame_back_to_the_anchor():
    frames = [0, 5, 10, 15]
    warps = {(0, 5): _shift(10, 0), (5, 10): _shift(10, 0), (10, 15): _shift(0, 4)}   # cámara que panea
    M = _chain(warps, frames, a=0, t=15)          # W(15 -> 0)
    assert np.allclose(M @ np.array([120.0, 54.0, 1.0]), [100.0, 50.0, 1.0])
    M = _chain(warps, frames, a=15, t=0)          # W(0 -> 15)
    assert np.allclose(M @ np.array([100.0, 50.0, 1.0]), [120.0, 54.0, 1.0])
    assert _chain({**warps, (5, 10): None}, frames, a=0, t=15) is None     # un eslabón sin W corta la cadena
