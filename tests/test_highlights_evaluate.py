"""Evaluador de highlights (``analytics/highlights/evaluate.py``): ocasiones sin gol, tramo anotado y contenido de
cada clip, sin vídeo ni modelos."""

from analytics.highlights.evaluate import evaluate_match

GOALS = [{"t_s": 100.0, "note": "gol"}]
CHANCES = [{"t_s": 300.0}, {"t_s": 500.0}]
OTHERS = [{"t_s": 700.0, "label": "corner"}]


def _clip(i: int, anchor: float, label: str = "shot", desc: str = "") -> dict:
    return {"id": f"c{i}", "anchor_s": anchor, "start_s": anchor - 10.0, "end_s": anchor + 10.0, "label": label,
            "title": f"t{i}", "description": desc}


def _report() -> dict:
    clips = [_clip(1, 102.0, "goal"), _clip(2, 298.0), _clip(3, 705.0, "play"), _clip(4, 900.0, "play"),
             _clip(5, 2000.0, "goal")]
    return {"candidates": [{k: c[k] for k in ("id", "anchor_s", "start_s", "end_s")} for c in clips], "highlights": clips}


def test_ocasiones_y_contenido_de_los_clips():
    m = evaluate_match(_report(), GOALS, 15.0, {"c1", "c2"}, chances=CHANCES, other_events=OTHERS,
                       annotated_range_s=[0.0, 1000.0])
    assert m["n_clips_outside_range"] == 1 and m["n_clips"] == 4          # el clip de 2000 s no se puntúa
    assert m["clip_recall"] == 1.0 and m["false_goal_labels"] == 0
    assert m["n_chances"] == 2 and m["chance_clip_recall"] == 0.5 and m["chance_judged_recall"] == 0.5
    assert m["clip_content"] == {"gol": 1, "ocasión": 1, "otro": 1, "nada": 1}
    assert [r["other"] for r in m["clips"]][2] == ["corner"]


def test_sin_ocasiones_ni_tramo_es_como_antes():
    m = evaluate_match(_report(), GOALS, 15.0, set())
    assert m["n_clips"] == 5 and m["n_clips_outside_range"] == 0
    assert m["n_chances"] == 0 and m["chance_clip_recall"] is None
    assert m["false_goal_labels"] == 1                                    # el clip "goal" de 2000 s sin gol
