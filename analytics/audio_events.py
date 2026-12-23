"""Tiros y goles que el audio añade a la telemetría de un partido completo (``source="audio"``).

Cadena medida en `docs/comparativa_benchmark/7.36_audio_eventos_amateur.md`:
  1. candidatos = picos del griterío (media de 3 s del RMS sobre la mediana móvil de 5 min; ``peaks_per_hour`` picos por
     hora, separados ``peak_sep_s``) con el balón en juego (≥ ``min_actions`` acciones de balón en ±30 s);
  2. en [pico − 12, pico + 2] s se mira el SHOT del spotter de producción y del compañero (``SNB_pano1``, el que ve el
     tiro lejano amateur): sin SHOT ≥ ``shot_min`` o con silbato antes (parada: falta, córner) el pico se descarta;
  3. si la grada de AST (cheering / crowd / applause, relativa a su mediana móvil) sube ≥ ``goal_crowd_min`` y la clase
     GOAL del compañero responde (≥ ``goal_companion_min``) es «gol»; si no, «tiro». Con marcador leído y sin cambio, tiro. Si el pipeline ya tenía ese tiro o gol cerca no se duplica; un tiro del pipeline junto a un gol de
     audio se reetiqueta a gol.
Los eventos nuevos o reetiquetados llevan ``source="audio"`` (y ``goal_source="audio"`` los goles); el frontend los marca.
Deja ``audio_events.json`` en la carpeta de salida con todos los candidatos y la decisión de cada uno.

Prueba en seco sobre un análisis ya hecho (no toca ``telemetry.json``; escribe ``telemetry.audio.json``):
    python -m analytics.audio_events --source <vídeo> --output-dir <carpeta con telemetry.json> --dry-run
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from analytics.audio_features import ensure_audio_features

logger = logging.getLogger(__name__)

CROWD = ("Cheering", "Crowd", "Applause")
HALF_SPAN_S = 1.0  # tramo del evento añadido: ±1 s alrededor del instante del tiro


def _win_max(t: np.ndarray, c: np.ndarray, lo: float, hi: float) -> float:
    i0, i1 = np.searchsorted(t, lo), np.searchsorted(t, hi, side="right")
    if i1 <= i0:
        return float(c[min(i0, len(c) - 1)])
    return float(c[i0:i1].max())


def _win_argmax(t: np.ndarray, c: np.ndarray, lo: float, hi: float) -> tuple[float, float]:
    i0, i1 = np.searchsorted(t, lo), np.searchsorted(t, hi, side="right")
    if i1 <= i0:
        j = min(i0, len(c) - 1)
        return float(t[j]), float(c[j])
    j = i0 + int(np.argmax(c[i0:i1]))
    return float(t[j]), float(c[j])


class AudioSignals:
    """Curvas que usa la cadena, a partir de los rasgos de ``analytics.audio_features``."""

    def __init__(self, feats: dict):
        self.t = np.asarray(feats["t_rms"], np.float32)
        rel = np.asarray(feats["rms_rel"], np.float32)
        n3 = int(3 / 0.25)
        self.rel3 = uniform_filter1d(rel, n3, origin=-(n3 // 2), mode="nearest")   # media hacia delante de 3 s
        self.whistle = np.minimum(np.asarray(feats["whistle_run"], np.float32), 20) / 20.0
        self.t_ast = np.asarray(feats["t_ast"], np.float32)
        labels = [str(x) for x in feats["ast_labels"]]
        lg = np.asarray(feats["ast_logits"], np.float32)
        cols = [lg[:, labels.index(c)] for c in CROWD]
        self.crowd = np.max([c - median_filter(c, size=301, mode="nearest") for c in cols], 0)
        self.duration = float(feats["duration_s"])

    def peaks(self, per_hour: float, sep_s: float, min_db: float = 0.0,
              keep: Optional[Callable[[float], bool]] = None) -> list[tuple[float, float]]:
        """Los K picos más altos de la media de 3 s (K = per_hour × horas) que superen ``min_db``, separados ≥ sep_s;
        ``keep`` filtra (balón en juego)."""
        k = max(1, int(round(per_hour * self.duration / 3600)))
        chosen: list[tuple[float, float]] = []
        for i in np.argsort(-self.rel3):
            if self.rel3[i] < min_db:
                break
            t = float(self.t[i])
            if keep is not None and not keep(t):
                continue
            if all(abs(t - tc) >= sep_s for tc, _ in chosen):
                chosen.append((t, float(self.rel3[i])))
            if len(chosen) >= k:
                break
        return sorted(chosen)


def spotter_curves(video: Path, spot_cfg, companion: str, device: str = "cuda") -> dict:
    """Eje de tiempo y curvas SHOT y GOAL: máximo fila a fila del spotter de producción y del compañero."""
    from core.ball_spotting import TDEEDSpotter, pipeline_scores_path, read_scores, scores_cache_path

    prod_path = pipeline_scores_path(video, spot_cfg)
    if not prod_path.exists():
        prod_path = scores_cache_path(video, spot_cfg.model_name)
    if not prod_path.exists():
        from core.ball_spotting import ensure_pipeline_scores
        prod_path = ensure_pipeline_scores(video, spot_cfg)
    prod = read_scores(prod_path)
    t = prod.frame_indices() / prod.fps
    shot = prod.curve("SHOT")
    goal = prod.curve("GOAL") if "GOAL" in prod.classes else np.zeros_like(shot)
    used = [prod_path.name]
    if companion:
        cpath = scores_cache_path(video, companion)
        if not cpath.exists():
            spotter = TDEEDSpotter(companion, spot_cfg.repo_dir, spot_cfg.checkpoints_dir)
            spotter.ensure_scores(video, cpath)
            spotter.release()
        comp = read_scores(cpath, fps=prod.fps)
        if comp.stride == prod.stride:
            n = min(len(shot), len(comp.probs))
            shot = np.maximum(shot[:n], comp.curve("SHOT")[:n])
            if "GOAL" in comp.classes:
                goal = np.maximum(goal[:n], comp.curve("GOAL")[:n])
            t = t[:n]
            used.append(cpath.name)
        else:
            logger.warning("Caché del compañero %s con otro stride (%d frente a %d): se ignora", cpath.name, comp.stride, prod.stride)
    return dict(t=t.astype(np.float32), shot=shot.astype(np.float32), goal=goal.astype(np.float32), fps=float(prod.fps), caches=used)


def _mid(e) -> float:
    return (float(e.start_s) + float(e.end_s)) / 2


def _scoreboard(goals_summary: Optional[dict], min_valid: float) -> tuple[bool, list[tuple[float, float]]]:
    """(¿marcador leído de forma fiable?, cambios [(t_lo, t_hi)]) a partir del resumen de ``analytics/goals.py``."""
    sb = (goals_summary or {}).get("scoreboard") or {}
    if not sb.get("available") or not sb.get("n_samples"):
        return False, []
    reliable = sb.get("n_valid", 0) >= min_valid * sb["n_samples"]
    return reliable, [(float(c["t_lo"]), float(c["t_hi"])) for c in sb.get("changes", [])]


def add_audio_events(video: Path | str, output_dir: Path | str, events: Sequence, ball_actions: Sequence, cfg, spot_cfg,
                     device: str = "cuda", *, goals_summary: Optional[dict] = None, features: Optional[dict] = None,
                     curves: Optional[dict] = None) -> tuple[list, dict]:
    """Devuelve ``(eventos, resumen)``: los eventos de entrada más los tiros y goles del audio, ordenados por tiempo.

    ``events`` son ``EventSpan`` (se reetiquetan en sitio los tiros que pasan a gol); ``ball_actions`` objetos o dicts con
    ``frame_idx``; ``goals_summary`` es ``telemetry.goals`` (si el rótulo del marcador se leyó bien, un gol de audio sin
    cambio de marcador se queda en tiro). ``features`` y ``curves`` permiten inyectar señales (tests); si no, se calculan
    o leen de las cachés.
    """
    from analytics.engine import EventSpan

    sb_reliable, sb_changes = _scoreboard(goals_summary, cfg.scoreboard_min_valid) if cfg.goal_respects_scoreboard else (False, [])

    video, output_dir = Path(video), Path(output_dir)
    feats = features if features is not None else ensure_audio_features(video, device, with_ast=True)
    sig = AudioSignals(feats)
    cv = curves if curves is not None else spotter_curves(video, spot_cfg, cfg.companion_model, device)
    fps = float(cv["fps"])
    frames = [a["frame_idx"] if isinstance(a, dict) else a.frame_idx for a in ball_actions]
    act_t = np.sort(np.asarray(frames, np.float64) / fps) if len(frames) else np.zeros(0)

    def in_play(tp: float) -> bool:
        n = np.searchsorted(act_t, tp + cfg.in_play_after_s) - np.searchsorted(act_t, tp - cfg.in_play_before_s)
        return int(n) >= cfg.min_actions

    peaks = sig.peaks(cfg.peaks_per_hour, cfg.peak_sep_s, cfg.peak_min_db, keep=in_play)
    ev_list = list(events)
    candidates = []
    n_goals = n_shots = 0
    for tp, h in peaks:
        lo, hi = tp - cfg.window_before_s, tp + cfg.window_after_s
        t_shot, shot_max = _win_argmax(cv["t"], cv["shot"], lo, hi)
        goal_p = _win_max(cv["t"], cv["goal"], lo, hi + 3)
        whistle = _win_max(sig.t, sig.whistle, tp - 12, tp + 1)
        crowd = _win_max(sig.t_ast, sig.crowd, tp - 8, tp + 2)
        shot_max, whistle, crowd = round(shot_max, 3), round(whistle, 2), round(crowd, 2)  # las comparaciones van sobre lo que se apunta
        goal_p = round(goal_p, 3)
        rec = dict(t_peak=round(tp, 2), db3=round(h, 1), t_shot=round(t_shot, 2), shot=shot_max, goal_p=goal_p,
                   whistle=whistle, crowd=crowd, decision="descartado")
        if shot_max < cfg.shot_min:
            rec["decision"] = "sin tiro del spotter"
        elif whistle >= cfg.whistle_max:
            rec["decision"] = "silbato antes (parada)"
        else:
            is_goal = crowd >= cfg.goal_crowd_min and whistle <= cfg.goal_whistle_max and goal_p >= cfg.goal_companion_min
            if is_goal and sb_reliable and not any(t_shot - 5 <= lo <= t_shot + 60 for lo, _ in sb_changes):
                is_goal = False
                rec["scoreboard"] = "sin cambio de marcador: se queda en tiro"
            near_goal = [e for e in ev_list if e.label == "goal" and abs(_mid(e) - t_shot) <= cfg.dedup_goal_s]
            near_shot = [e for e in ev_list if e.label in ("shot", "goal") and abs(_mid(e) - t_shot) <= cfg.dedup_shot_s]
            if is_goal:
                if near_goal:
                    rec["decision"] = "ya había gol"
                elif near_shot:
                    e = min(near_shot, key=lambda e: abs(_mid(e) - t_shot))
                    e.label, e.source, e.goal_source = "goal", "audio", "audio"
                    rec["decision"] = "tiro del pipeline → gol"
                    n_goals += 1
                else:
                    ev_list.append(EventSpan(label="goal", start_s=max(0.0, t_shot - HALF_SPAN_S), end_s=t_shot + HALF_SPAN_S,
                                             peak_confidence=shot_max, mean_confidence=shot_max, n_windows=1,
                                             goal_source="audio", source="audio"))
                    rec["decision"] = "gol"
                    n_goals += 1
            elif near_shot:
                rec["decision"] = "ya había tiro"
            else:
                ev_list.append(EventSpan(label="shot", start_s=max(0.0, t_shot - HALF_SPAN_S), end_s=t_shot + HALF_SPAN_S,
                                         peak_confidence=shot_max, mean_confidence=shot_max, n_windows=1, source="audio"))
                rec["decision"] = "tiro"
                n_shots += 1
        candidates.append(rec)
    ev_list.sort(key=lambda e: float(e.start_s))
    summary = dict(n_candidates=len(peaks), n_goals=n_goals, n_shots=n_shots, caches=cv.get("caches", []),
                   scoreboard_reliable=sb_reliable,
                   config=asdict(cfg), candidates=candidates)
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "audio_events.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float))
    except OSError as exc:
        logger.warning("No se pudo escribir audio_events.json: %s", exc)
    logger.info("Audio: %d picos con balón en juego, %d goles y %d tiros añadidos (%s)", len(peaks), n_goals, n_shots,
                ", ".join(cv.get("caches", [])))
    return ev_list, summary


def main() -> None:
    import config
    from analytics.engine import EventSpan

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True, help="carpeta con telemetry.json de un análisis hecho")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dry-run", action="store_true", help="escribe telemetry.audio.json en vez de reescribir telemetry.json")
    ap.add_argument("--companion", default=None, help="modelo compañero (por defecto el de config.AudioEventsConfig)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = config.PipelineConfig()
    acfg = cfg.audio_events if args.companion is None else type(cfg.audio_events)(**{**asdict(cfg.audio_events), "companion_model": args.companion})
    telemetry = json.loads((args.output_dir / "telemetry.json").read_text())
    fields = EventSpan.__dataclass_fields__
    events = [EventSpan(**{k: v for k, v in e.items() if k in fields}) for e in telemetry["events"]]
    events, summary = add_audio_events(args.source, args.output_dir, events, telemetry["ball_actions"], acfg, cfg.ball_spotting, args.device,
                                       goals_summary=telemetry.get("goals"))
    telemetry["events"] = [e.to_telemetry() for e in events]
    out = args.output_dir / ("telemetry.audio.json" if args.dry_run else "telemetry.json")
    out.write_text(json.dumps(telemetry, indent=2))
    print(f"{summary['n_candidates']} candidatos, {summary['n_goals']} goles y {summary['n_shots']} tiros por audio -> {out}")
    for c in summary["candidates"]:
        print(f"  {int(c['t_peak']) // 60}:{int(c['t_peak']) % 60:02d}  +{c['db3']} dB  grada {c['crowd']}  silbato {c['whistle']}  "
              f"SHOT {c['shot']} ({int(c['t_shot']) // 60}:{int(c['t_shot']) % 60:02d})  -> {c['decision']}"
              + (f"  [{c['scoreboard']}]" if c.get("scoreboard") else ""))


if __name__ == "__main__":
    main()
