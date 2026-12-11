"""Puntuaciones del pipeline a partir de dos modelos de T-DEED (``core.ball_spotting.merge_scores`` y
``ensure_pipeline_scores``): acciones del modelo afinado, cabeza SoccerNet del segundo y tiro por máximo (§7.33).
Sin vídeo ni GPU.

    docker exec -w /app Sports-Classification python -m pytest tests/test_ball_spotting_merge.py -q
"""

from dataclasses import replace

import numpy as np
import pytest

import config
from core.ball_spotting import (
    SpotScores,
    ensure_pipeline_scores,
    merge_scores,
    pipeline_cache_tag,
    pipeline_scores_path,
    read_scores,
    scores_cache_path,
    spot_events,
    write_scores,
)

CLASSES = ("background", "PASS", "SHOT")
SN_CLASSES = ("background", "Corner")


def _scores(shot, corner=None, pass_=0.0, stride=2, fps=25.0) -> SpotScores:
    shot = np.asarray(shot, np.float32)
    probs = np.zeros((len(shot), 3), np.float32)
    probs[:, 1] = pass_
    probs[:, 2] = shot
    probs[:, 0] = 1.0 - probs[:, 1:].sum(axis=1)
    sn_probs = None
    if corner is not None:
        corner = np.asarray(corner, np.float32)
        sn_probs = np.stack([1.0 - corner, corner], axis=1)
    return SpotScores(probs=probs, classes=CLASSES, stride=stride, fps=fps,
                      sn_probs=sn_probs, sn_classes=SN_CLASSES if corner is not None else ())


def test_shot_takes_the_max_and_the_other_columns_stay_from_the_primary():
    primary = _scores([0.1, 0.8, 0.1, 0.0], pass_=0.1)
    secondary = _scores([0.0, 0.2, 0.0, 0.9], pass_=0.5)
    merged = merge_scores(primary, secondary)
    assert merged.curve("SHOT").tolist() == pytest.approx([0.1, 0.8, 0.1, 0.9])
    assert merged.curve("PASS").tolist() == pytest.approx([0.1] * 4)   # las acciones no se tocan
    assert merged.classes == CLASSES and merged.stride == 2 and merged.fps == 25.0


def test_the_soccernet_head_comes_from_the_secondary():
    primary = _scores([0.0] * 3, corner=[0.9, 0.9, 0.9])     # la fase 1 no entrena esta cabeza
    secondary = _scores([0.0] * 3, corner=[0.0, 0.7, 0.0])
    merged = merge_scores(primary, secondary)
    assert merged.curve("Corner").tolist() == pytest.approx([0.0, 0.7, 0.0])


def test_rows_are_cut_to_the_shorter_cache():
    merged = merge_scores(_scores([0.1, 0.2, 0.3]), _scores([0.5, 0.0], corner=[0.0, 0.0]))
    assert merged.probs.shape == (2, 3) and merged.sn_probs.shape == (2, 2)
    assert merged.curve("SHOT").tolist() == pytest.approx([0.5, 0.2])


def test_caches_of_different_videos_are_refused():
    with pytest.raises(ValueError):
        merge_scores(_scores([0.1], stride=2), _scores([0.1], stride=1))


def test_a_shot_only_the_second_model_sees_is_spotted():
    n = 400
    quiet = np.zeros(n, np.float32)
    seen_by_second = quiet.copy()
    seen_by_second[200:203] = 0.8
    merged = merge_scores(_scores(quiet), _scores(seen_by_second, corner=quiet))
    events = spot_events(merged, {"shot": (0.3, 4.0)}, smooth_frames=1)
    assert [e.label for e in events] == ["shot"]
    assert events[0].t_s == pytest.approx(201 * 2 / 25.0, abs=0.1)


def test_pipeline_tag_names_both_models_or_just_one():
    spot_cfg = config.PipelineConfig().ball_spotting
    assert pipeline_cache_tag(spot_cfg) == "SNB_tv3+SoccerNetBall_challenge2"
    assert pipeline_cache_tag(replace(spot_cfg, event_model_name="")) == "SNB_tv3"
    assert pipeline_cache_tag(replace(spot_cfg, event_model_name="SNB_tv3")) == "SNB_tv3"


def test_merged_scores_round_trip_through_the_cache(tmp_path):
    scores = merge_scores(_scores([0.1, 0.8]), _scores([0.9, 0.0], corner=[0.0, 0.4]))
    path = write_scores(tmp_path / "v.tdeed.X.npz", scores)
    back = read_scores(path)
    assert back.classes == CLASSES and back.sn_classes == SN_CLASSES and back.stride == 2 and back.fps == 25.0
    assert back.curve("SHOT").tolist() == pytest.approx([0.9, 0.8], abs=1e-3)   # float16
    assert back.curve("Corner").tolist() == pytest.approx([0.0, 0.4], abs=1e-3)
    assert not list(tmp_path.glob("*.tmp.npz"))


def test_ensure_pipeline_scores_merges_the_member_caches_without_inference(tmp_path):
    spot_cfg = replace(config.PipelineConfig().ball_spotting, model_name="A", event_model_name="B")
    video = tmp_path / "partido.mp4"
    with pytest.raises(FileNotFoundError):
        ensure_pipeline_scores(video, spot_cfg, compute=False)
    write_scores(scores_cache_path(video, "A"), _scores([0.1, 0.7, 0.0], corner=[0.0, 0.0, 0.0]))
    write_scores(scores_cache_path(video, "B"), _scores([0.6, 0.0, 0.0], corner=[0.0, 0.0, 0.5]))
    path = ensure_pipeline_scores(video, spot_cfg, compute=False)
    assert path == pipeline_scores_path(video, spot_cfg) == tmp_path / "partido.tdeed.A+B.npz"
    merged = read_scores(path)
    assert merged.curve("SHOT").tolist() == pytest.approx([0.6, 0.7, 0.0], abs=1e-3)
    assert merged.curve("Corner").tolist() == pytest.approx([0.0, 0.0, 0.5], abs=1e-3)
    # La segunda llamada reutiliza la caché fundida.
    assert ensure_pipeline_scores(video, spot_cfg, compute=False) == path
