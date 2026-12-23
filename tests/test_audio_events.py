"""analytics/audio_events.py con señales sintéticas: ni vídeo ni modelos."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from analytics.audio_events import add_audio_events
from analytics.engine import EventSpan
from config import AudioEventsConfig, BallSpottingConfig

DUR = 600.0
FPS = 30.0


def features(peak_t: float = 300.0, crowd_db: float = 8.0, whistle: bool = False) -> dict:
    t = np.arange(0, DUR, 0.25, dtype=np.float32)
    rel = np.zeros_like(t)
    rel[(t >= peak_t) & (t < peak_t + 5)] = 12.0                     # griterío de 5 s
    wr = np.zeros_like(t)
    if whistle:
        wr[(t >= peak_t - 6) & (t < peak_t - 4)] = 20.0              # silbato 5 s antes del pico
    t_ast = np.arange(0, DUR - 10, 1.0, dtype=np.float32)
    labels = ["Speech", "Cheering", "Crowd", "Applause", "Music"]
    lg = np.zeros((len(t_ast), len(labels)), np.float32)
    lg[(t_ast >= peak_t - 5) & (t_ast < peak_t + 5), 1] = crowd_db  # Cheering
    return dict(t_rms=t, rms_rel=rel, whistle_run=wr, t_ast=t_ast, ast_logits=lg, ast_labels=labels, duration_s=np.float32(DUR))


def curves(shot_t: float = 294.0, shot_p: float = 0.5, goal_p: float = 0.1) -> dict:
    t = np.arange(0, DUR, 2 / FPS, dtype=np.float32)
    shot = (shot_p * np.clip(1 - np.abs(t - shot_t) / 0.5, 0, None)).astype(np.float32)  # pico triangular en shot_t
    goal = (goal_p * np.clip(1 - np.abs(t - shot_t) / 0.5, 0, None)).astype(np.float32)
    return dict(t=t, shot=shot, goal=goal, fps=FPS, caches=["sintético"])


def actions(every_s: float = 5.0) -> list:
    return [SimpleNamespace(frame_idx=int(s * FPS)) for s in np.arange(0, DUR, every_s)]


def run(events, feats, cv, acts=None, goals_summary=None, **over):
    cfg = AudioEventsConfig(**over)
    return add_audio_events("v.mp4", "/tmp/audio_events_test", events, acts if acts is not None else actions(), cfg, BallSpottingConfig(),
                            goals_summary=goals_summary, features=feats, curves=cv)


def test_goal_added_from_audio(tmp_path):
    events, summary = run([], features(), curves())
    goals = [e for e in events if e.label == "goal"]
    assert len(goals) == 1 and goals[0].source == "audio" and goals[0].goal_source == "audio"
    assert abs((goals[0].start_s + goals[0].end_s) / 2 - 294.0) < 0.2
    assert summary["n_goals"] == 1 and summary["n_shots"] == 0


def test_shot_when_crowd_is_low():
    events, summary = run([], features(crowd_db=2.0), curves())
    assert [e.label for e in events] == ["shot"] and events[0].source == "audio"
    assert summary["n_shots"] == 1


def test_whistle_vetoes_the_peak():
    events, summary = run([], features(whistle=True), curves())
    assert events == [] and summary["candidates"][0]["decision"].startswith("silbato")


def test_no_shot_from_spotter_no_event():
    events, _ = run([], features(), curves(shot_p=0.05))
    assert events == []


def test_pipeline_shot_relabelled_to_goal():
    shot = EventSpan(label="shot", start_s=293.0, end_s=295.0, peak_confidence=0.6, mean_confidence=0.6, n_windows=1)
    events, summary = run([shot], features(), curves())
    assert len(events) == 1 and events[0].label == "goal" and events[0].source == "audio"
    assert summary["candidates"][0]["decision"] == "tiro del pipeline → gol"


def test_existing_goal_not_duplicated():
    goal = EventSpan(label="goal", start_s=293.0, end_s=295.0, peak_confidence=0.6, mean_confidence=0.6, n_windows=1, goal_source="scoreboard")
    events, summary = run([goal], features(), curves())
    assert len(events) == 1 and events[0].source is None and summary["n_goals"] == 0


def test_ball_not_in_play_is_ignored():
    events, summary = run([], features(), curves(), acts=[])
    assert events == [] and summary["n_candidates"] == 0


def test_source_survives_telemetry():
    events, _ = run([], features(), curves())
    assert events[0].to_telemetry()["source"] == "audio"


def scoreboard(changes):
    return {"scoreboard": {"available": True, "n_samples": 100, "n_valid": 95, "changes": [{"t_lo": a, "t_hi": a + 4, "before": [0, 0], "after": [1, 0]} for a in changes]}}


def test_reliable_scoreboard_without_change_demotes_goal_to_shot():
    events, summary = run([], features(), curves(), goals_summary=scoreboard([]))
    assert [e.label for e in events] == ["shot"] and summary["candidates"][0]["scoreboard"]
    assert summary["scoreboard_reliable"] is True


def test_scoreboard_change_after_the_shot_keeps_the_goal():
    events, _ = run([], features(), curves(), goals_summary=scoreboard([320.0]))
    assert [e.label for e in events] == ["goal"]


def test_unreliable_scoreboard_is_ignored():
    sb = scoreboard([]); sb["scoreboard"]["n_valid"] = 10
    events, _ = run([], features(), curves(), goals_summary=sb)
    assert [e.label for e in events] == ["goal"]


def test_goal_needs_the_companion_goal_class():
    events, _ = run([], features(), curves(goal_p=0.0))
    assert [e.label for e in events] == ["shot"]
