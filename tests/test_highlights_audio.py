"""Audio en analytics/highlights (§7.15-7.17): anclas con umbral fijo o relativo, grada de AST como ancla, rasgo
y voto de gol, y el brazo sin audio. Señales sintéticas, sin vídeo ni modelos."""
from dataclasses import replace

import numpy as np

from analytics.highlights.candidates import build_candidates, find_anchors
from analytics.highlights.pipeline import goal_decision
from analytics.highlights.signals import GRID_S, MatchSignals
from config import HighlightsConfig


def _signals(duration_s: float = 1800.0, bumps=((200.0, 10.0), (500.0, 7.0), (800.0, 4.0))) -> MatchSignals:
    """Audio con picos sostenidos de 15 s en ``bumps`` (t, dB) y acciones de balón cada 2 s (balón en juego)."""
    n = int(duration_s / GRID_S)
    t = ((np.arange(n) + 0.5) * GRID_S).astype(np.float32)
    rel = np.zeros(n, np.float32)
    for t0, db in bumps:
        rel[(t >= t0) & (t < t0 + 15.0)] = db
    k = int(15.0 / GRID_S)
    sustained = np.convolve(np.concatenate([rel, np.full(k - 1, rel[-1])]), np.ones(k) / k, mode="valid").astype(np.float32)
    actions = [{"t_s": float(s), "frame_idx": int(s * 25), "tracker_id": -1, "team": -1, "label": "pass",
                "confidence": 0.9, "spot_score": 0.9} for s in np.arange(2.0, duration_s, 2.0)]
    return MatchSignals(
        duration_s=duration_s, fps=25.0, t=t, has_audio=True, audio_rel=rel, audio_sustained=sustained, curves={},
        possessor=np.full(n, -1), team=np.full(n, -1), ball_xy=np.full((n, 2), np.nan, np.float32),
        possessor_xy=np.full((n, 2), np.nan, np.float32), players_left_frac=np.full(n, np.nan, np.float32),
        n_players_xy=np.zeros(n, np.float32), actions=actions,
    )


def _audio_anchor_times(sig: MatchSignals, cfg: HighlightsConfig, source: str = "audio") -> list[float]:
    return [t for t, src, _ in find_anchors(sig, cfg) if src == source]


def test_umbral_fijo_y_relativo():
    sig = _signals()
    fixed = _audio_anchor_times(sig, HighlightsConfig())                   # >= 6 dB: los de 10 y 7 dB
    assert len(fixed) == 2 and abs(fixed[0] - 199.0) < 1.0 and abs(fixed[1] - 499.0) < 1.0
    # Relativo: 2 picos por hora en 0,5 h -> el más alto, aunque los demás también superen los 6 dB.
    rel = _audio_anchor_times(sig, HighlightsConfig(audio_anchor_mode="relative", audio_peaks_per_hour=2.0))
    assert len(rel) == 1 and abs(rel[0] - 199.0) < 1.0
    # ...y 8 por hora -> los tres, el de 4 dB incluido (no llegaría con el umbral fijo).
    rel = _audio_anchor_times(sig, HighlightsConfig(audio_anchor_mode="relative", audio_peaks_per_hour=8.0))
    assert len(rel) == 3


def test_sin_balon_en_juego_no_hay_ancla():
    sig = _signals()
    sig.actions = [a for a in sig.actions if not (150.0 <= a["t_s"] <= 260.0)]      # descanso alrededor del primero
    assert [round(t) for t in _audio_anchor_times(sig, HighlightsConfig())] == [499]


def test_sin_audio_no_hay_anclas_ni_rasgos():
    sig = replace(_signals(), has_audio=False)
    cands = build_candidates(sig, HighlightsConfig(audio_crowd_enabled=True))
    assert cands == [] and not sig.has_crowd


def test_grada_ast_como_ancla_rasgo_y_voto():
    sig = _signals(bumps=((200.0, 10.0),))
    # Celebración que el RMS sostenido no ve: la grada de AST (ventanas de 10 s) hace un pico suave con el máximo
    # unos 3 s después del gol (800 s), y el RMS instantáneo sube justo en el gol.
    crowd = np.maximum(0.0, 5.0 * (1.0 - np.abs(sig.t - 803.0) / 8.0)).astype(np.float32)
    sig.audio_rel[(sig.t >= 800.0) & (sig.t < 803.0)] = 2.0
    sig.audio_crowd = crowd
    assert sig.has_crowd
    cfg = HighlightsConfig(audio_crowd_enabled=True)
    assert [round(t) for t in _audio_anchor_times(sig, cfg, "crowd")] == [799]
    cands = {round(c.anchor_s): c for c in build_candidates(sig, cfg)}
    c = cands[799]
    assert c.sources == ["crowd"] and 4.5 <= c.features["crowd"] <= 5.0
    # La puntuación por reglas: grada + los pases de la jugada (acciones sintéticas cada 2 s), nada más.
    assert abs(c.rule_score - cfg.w_crowd * c.features["crowd"] - cfg.w_passes * min(c.features["n_passes"], 10.0)) < 1e-6
    # Sin la opción, la curva cacheada no cuenta.
    off = {round(c.anchor_s): c for c in build_candidates(sig, HighlightsConfig())}
    assert 799 not in off and off[199].features["crowd"] == 0.0

    verdict = {"is_shot": True, "_celebration_seen": True}
    f = {"shot": 0.1, "audio_sustained": 2.0, "crowd": 4.0, "next_deadball_s": 999.0}
    assert goal_decision(verdict, f, True, None, 6.0, 3.0) == (True, "celebration+audio")
    assert goal_decision(verdict, f, True, None, 6.0, None)[0] is False


def test_ventana_corta_capta_celebracion_breve():
    """Una subida de +15 dB durante 3 s pasa el umbral de 6 dB con la media de 3 s y no con la de 15 s."""
    from analytics.highlights.signals import sustained_from_rel

    rel = np.zeros(200, np.float32)
    rel[100:106] = 15.0                     # 3 s a +15 dB (rejilla de 0,5 s)
    larga = sustained_from_rel(rel, 15.0)
    corta = sustained_from_rel(rel, 3.0)
    assert larga.shape == corta.shape == rel.shape
    assert larga.max() < 6.0 < corta.max()
    assert abs(float(corta[100]) - 15.0) < 1e-5        # la ventana de 3 s cabe entera en la subida
    assert abs(float(larga[100]) - 3.0) < 1e-5         # 6 de 30 celdas a +15 dB
    assert float(corta[99]) < float(corta[100])        # media hacia delante: el pico empieza donde empieza la subida


def test_audio_del_grupo_cubre_la_celebracion_tras_el_tiro():
    """Tiro de T-DEED a 1000 s y griterío de 1012 a 1027 s: el ancla del grupo es el tiro, pero los rasgos de audio
    deben ver la celebración (antes se medían solo en [ancla - 1, ancla + 6] y el gol se quedaba con 1-2 dB)."""
    sig = _signals(bumps=((1012.0, 10.0),))
    shot = np.zeros(sig.n_bins, np.float32)
    shot[int(1000.0 / GRID_S)] = 0.5
    sig = replace(sig, curves={"shot": shot})
    cfg = HighlightsConfig()
    cands = [c for c in build_candidates(sig, cfg) if "shot" in c.sources]
    assert len(cands) == 1 and "audio" in cands[0].sources     # tiro y audio fusionados en un grupo
    assert abs(cands[0].anchor_s - 1000.0) < 1.0                # el ancla sigue siendo el tiro
    assert cands[0].features["audio_sustained"] >= 9.0           # y el audio es el de la celebración, no el del tiro
    assert cands[0].features["audio_peak"] >= 9.0
    assert cands[0].end_s >= 1012.0 + cfg.post_min_s                # y el clip llega hasta la celebración


def test_grada_baja_veta_el_gol_por_griterio():
    """RMS alto con grada AST baja es una protesta (falta): con audio_crowd_veto no vale como griterío de gol."""
    verdict = {"is_shot": True, "_celebration_seen": True}
    protesta = {"audio_sustained": 10.0, "crowd": 1.0, "shot": 0.2}
    celebracion = {"audio_sustained": 10.0, "crowd": 7.0, "shot": 0.2}
    assert goal_decision(verdict, protesta, True, None, 6.0, 3.0) == (True, "celebration+audio")
    assert goal_decision(verdict, protesta, True, None, 6.0, 3.0, crowd_veto=True) == (False, "none")
    assert goal_decision(verdict, celebracion, True, None, 6.0, 3.0, crowd_veto=True) == (True, "celebration+audio")
    assert goal_decision(verdict, protesta, True, None, 6.0, None, crowd_veto=True) == (True, "celebration+audio")  # sin grada: nada que vetar
