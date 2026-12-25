"""Análisis rápido de una parte sin tracking: acciones de balón y eventos de T-DEED, goles por marcador y eventos por
audio. Deja la parte como «completada» en el backend para verla en el visor; el tracking (jugadores, equipos,
homografía) se hace después con el análisis normal, que reutiliza todas estas cachés.

Por parte (``<match>:<part>``, la lee del backend): calcula si faltan las cachés de T-DEED de producción
(``SNB_tv3`` + ``challenge2``), la del compañero de audio (``SNB_pano1``) y los rasgos de audio; escribe
``outputs/<match>/<part>/output/telemetry.json`` con las acciones sin jugador (``tracker_id = -1``), los eventos con los
umbrales automáticos, los goles confirmados por el marcador (``analytics/goals.py``, sin saque de centro porque no hay
tracking) y los eventos de audio (``analytics/audio_events.py``, ``source="audio"``); marca ``run.json`` como completado
(``mode`` = ``full-match``, ``stage`` = ``acciones+audio``) y pide al backend que lo reingiera.

    CUDA_VISIBLE_DEVICES=1 python -m scripts.acciones_audio 36ef6d13ddb3bc2e:first-half 36ef6d13ddb3bc2e:second-half

Con ``--video`` analiza un vídeo suelto, sin backend: deja ``telemetry.json``, ``audio_events.json`` y ``eventos.csv`` en
``--output-dir`` (lo usa ``scripts/partidos_youtube.sh``). Las cachés anteriores al vídeo se recalculan, ``--sin-marcador``
se salta la lectura del rótulo con el VLM y, si se usó Ollama, el modelo se descarga de la GPU al acabar.

    CUDA_VISIBLE_DEVICES=1 python -m scripts.acciones_audio --video output/partidos/x/video.mp4 --output-dir output/partidos/x/analisis
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import logging
import sys
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path

import config
from analytics.audio_events import add_audio_events
from analytics.audio_features import audio_cache_path, ensure_audio_features
from analytics.engine import FullMatchTelemetry, PossessionChangeAction, calibrate_spot_thresholds, spotted_ball_actions, spotted_event_spans
from core.ball_spotting import TDEEDSpotter, ensure_pipeline_scores, pipeline_cache_tag, read_scores, scores_cache_path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("acciones_audio")
STORAGE = Path("backend/storage")
API = "http://localhost:8100/api"


def analyze_video(video: Path, out: Path, name: str, use_scoreboard: bool = True) -> list:
    """Cachés de T-DEED y audio, acciones, eventos y goles de ``video``; escribe ``out/telemetry.json`` y devuelve los eventos."""
    cfg = config.PipelineConfig()
    spot_cfg = cfg.ball_spotting
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    cache = ensure_pipeline_scores(video, spot_cfg)                     # SNB_tv3 + challenge2 (fundida)
    log.info("%s: T-DEED de producción listo (%.0f s)", name, time.time() - t0)
    comp = cfg.audio_events.companion_model
    if comp and not scores_cache_path(video, comp).exists():
        sp = TDEEDSpotter(comp, spot_cfg.repo_dir, spot_cfg.checkpoints_dir)
        sp.ensure_scores(video, scores_cache_path(video, comp))
        sp.release()
    log.info("%s: compañero %s listo (%.0f s)", name, comp, time.time() - t0)
    ensure_audio_features(video, "cuda")
    log.info("%s: audio listo (%.0f s)", name, time.time() - t0)

    scores = read_scores(cache)
    labels = spot_cfg.tdeed_event_labels
    th = calibrate_spot_thresholds(scores, spot_cfg, labels)
    spotted = spotted_ball_actions(scores, th.action_min_score, spot_cfg.action_nms_s)
    actions = [PossessionChangeAction(frame_idx=a.frame_idx, tracker_id=-1, label=a.label, confidence=a.score,
                                      probabilities=a.probabilities, is_background=False, spot_score=a.score) for a in spotted]
    nms_of = {label: nms for label, _, nms in spot_cfg.event_params}
    params = {label: (th.event_min_scores[label], nms_of[label]) for label in labels}
    events = spotted_event_spans(scores, params, spot_cfg.event_smooth_frames, spot_cfg.tdeed_estimated_event_labels)
    n_frames = int(len(scores.probs) * scores.stride)
    tel = FullMatchTelemetry(source_video=str(video), events=sorted(events, key=lambda e: e.start_s), ball_actions=actions,
                             n_frames=n_frames, n_possession_changes=len(actions), spot_thresholds=asdict(th))
    tel_path = out / "telemetry.json"
    tel_path.write_text(json.dumps(tel.to_telemetry(), indent=2))
    try:
        from analytics.goals import confirm_goals
        tel.events, tel.goals = confirm_goals(video, out, tel.events, cfg.highlights, use_scoreboard=use_scoreboard)
        log.info("%s: goles confirmados %s", name, [g["t_s"] for g in (tel.goals or {}).get("confirmed", [])])
    except Exception:  # noqa: BLE001 - sin tracking puede faltar algo; los goles por audio siguen
        log.exception("confirm_goals falló; se sigue sin goles por marcador")
    tel.events, summary = add_audio_events(video, out, tel.events, tel.ball_actions, cfg.audio_events, spot_cfg,
                                           goals_summary=tel.goals)
    tel_path.write_text(json.dumps(tel.to_telemetry(), indent=2))
    sb = (tel.goals or {}).get("scoreboard")
    marcador = ("no pedido" if not use_scoreboard else "NO leído (VLM no disponible o fallo: ver avisos)" if sb is None
                else "sin rótulo legible" if not sb["available"]
                else f"{sb['n_valid']}/{sb['n_samples']} lecturas, {len(sb['changes'])} cambios")
    log.info("%s: %d acciones, %d eventos (audio: %d goles, %d tiros; marcador: %s) en %.0f s", name, len(actions),
             len(tel.events), summary["n_goals"], summary["n_shots"], marcador, time.time() - t0)
    return tel.events


def unload_vlm() -> None:
    """Ollama deja el VLM cargado 5 min tras la última consulta (10-14 GB de una GPU compartida): se descarga ya.
    Solo si está cargado: pedir la descarga de un modelo que no lo está lo cargaría primero."""
    h = config.PipelineConfig().highlights
    if h.vlm_api != "ollama":
        return
    try:
        with urllib.request.urlopen(f"{h.vlm_base_url}/api/ps", timeout=10) as r:
            loaded = {m.get("name") for m in json.load(r).get("models", [])}
        if h.vlm_model in loaded:
            body = json.dumps({"model": h.vlm_model, "keep_alive": 0}).encode()
            req = urllib.request.Request(f"{h.vlm_base_url}/api/generate", data=body, headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=60).read()
            log.info("VLM %s descargado de Ollama", h.vlm_model)
    except (OSError, ValueError):  # sin Ollama o respuesta rara: no hay nada que descargar
        pass


def drop_stale(video: Path, out: Path) -> None:
    """Cachés de este análisis anteriores al vídeo (se volvió a recortar o a bajar): se borran para recalcularlas."""
    cfg = config.PipelineConfig()
    spot = cfg.ball_spotting
    tags = {spot.model_name, spot.event_model_name, pipeline_cache_tag(spot), cfg.audio_events.companion_model} - {""}
    t = video.stat().st_mtime
    for p in [scores_cache_path(video, tag) for tag in sorted(tags)] + [audio_cache_path(video), out / "scoreboard.json"]:
        if p.exists() and p.stat().st_mtime < t:
            log.warning("%s es anterior al vídeo: se borra y se recalcula", p)
            p.unlink()


def write_events_csv(events: list, path: Path) -> None:
    """Lista de eventos para revisar a mano; se escribe la última, así que marca el análisis como terminado."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["minuto", "segundo", "evento", "confianza", "origen", "estimado"])
        for e in events:
            t = round((e.start_s + e.end_s) / 2, 1)
            origen = e.source or e.goal_source or "spotter"
            w.writerow([f"{int(t) // 60}:{int(t) % 60:02d}", f"{t:.1f}", e.label, f"{e.peak_confidence:.3f}",
                        "spotter" if origen == "tdeed" else origen, "si" if e.estimated else ""])
    tmp.replace(path)


def run_part(match_id: str, part_id: str) -> None:
    run_path = STORAGE / "outputs" / match_id / part_id / "run.json"
    run = json.loads(run_path.read_text())
    analyze_video(STORAGE / "videos" / run["video_id"] / "source.mp4", run_path.parent / "output", f"{match_id}/{part_id}")

    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    run.update(status="completed", stage=None, error=None, exit_code=0, pid=None, finished_at=now,
               command=["python", "-m", "scripts.acciones_audio", f"{match_id}:{part_id}"])
    run_path.write_text(json.dumps(run, indent=2))
    req = urllib.request.Request(f"{API}/matches/{match_id}/parts/{part_id}/reingest", method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        log.info("%s/%s: reingerido en el backend (%s)", match_id, part_id, r.status)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Análisis rápido sin tracking: acciones, goles y tiros")
    ap.add_argument("parts", nargs="*", metavar="partido:parte", help="partes del backend")
    ap.add_argument("--video", type=Path, help="vídeo suelto, sin backend")
    ap.add_argument("--output-dir", type=Path, help="carpeta de resultados de --video")
    ap.add_argument("--sin-marcador", action="store_true", help="con --video: no leer el rótulo del marcador con el VLM")
    args = ap.parse_args()
    if bool(args.video) != bool(args.output_dir) or bool(args.video) == bool(args.parts):
        ap.error("indica partes del backend o bien --video con --output-dir")
    if args.video:  # sin try: el que llama necesita el código de salida
        if not args.video.is_file():
            ap.error(f"no existe el vídeo {args.video}")
        (args.output_dir / "eventos.csv").unlink(missing_ok=True)  # solo queda si ESTA ejecución termina bien
        drop_stale(args.video, args.output_dir)
        try:
            events = analyze_video(args.video, args.output_dir, args.output_dir.parent.name, not args.sin_marcador)
        finally:
            if not args.sin_marcador:
                unload_vlm()
        write_events_csv(events, args.output_dir / "eventos.csv")
        sys.exit(0)
    for item in args.parts:
        m, p = item.split(":")
        try:
            run_part(m, p)
        except Exception:  # noqa: BLE001 - una parte rota no para las demás
            log.exception("%s falló", item)
    log.info("FIN")
