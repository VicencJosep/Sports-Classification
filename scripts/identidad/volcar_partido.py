"""Pasada de GPU con volcado (docs/identidad/volcado.md §3, punto 11): todo a ``output/identidad/volcado/<nombre>/``.

Etapas (``--etapas``, en este orden):

- ``tracking``: detector + BoT-SORT como §7.44, con ``DumpWriter`` (``part_*.npz``) y ``tracks.jsonl`` de la pasada.
  Con ``--sin-volcado`` es la pasada de referencia (solo ``tracks.jsonl``), para comprobar que el volcado no cambia la
  salida. Si la carpeta ya tiene partes, se reanuda tras la última (los ``tracker_id`` se regeneran luego con
  ``scripts/identidad/reproducir.py``).
- ``equipos``: PRTReID y visibilidad de toda candidata del volcado (``team_*.npz``).
- ``equipos_ref``: ``assign_teams`` de hoy sobre ``tracks.jsonl`` (``teams.json``), solo para la puerta G1.
- ``calib``: picos crudos de PnLCalib en los fotogramas múltiplos de 2 o de 5 (``calib/``) y ``homography.jsonl``
  derivado en CPU.

Uso (dentro del contenedor; ``cola_gpu.sh`` lo envuelve):
    python scripts/identidad/volcar_partido.py game_10 --stride 1 --end-frame 3000 --salida output/identidad/volcado/humo_p1
    python scripts/identidad/volcar_partido.py --video RUTA.mp4 --stride 2 --etapas tracking

Aborta si un partido de FOOTPASS no es 1920 × 1080 a 25 fps (train se extrajo primero a 352 × 640). Nunca escribe
junto al vídeo: las cachés de hoy se reutilizan sin avisar.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from core import det_dump  # noqa: E402

logger = logging.getLogger("volcar_partido")
LABELS = ROOT / "datasets/spotter_tv/labels/footpass"
SALIDA = ROOT / "output/identidad/volcado"
CODIGO = ["config.py", "core/tracking.py", "core/osnet.py", "core/classification.py", "core/homography.py",
          "core/camera_motion.py", "core/det_dump.py", "scripts/identidad/volcar_partido.py",
          "Soccer_Master/SoccerMaster/models", "Soccer_Master/SoccerMaster/configs", "models/homography/PnLCalib"]


def video_de(game: str) -> Path:
    for p in sorted(LABELS.glob("*.json")):
        lab = json.loads(p.read_text())
        if lab["match"] == game:
            return ROOT / lab["video"]["1"]
    raise SystemExit(f"partido {game} no está en {LABELS}")


def info_video(video: Path) -> dict:
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"no se puede abrir {video}")
    info = {"ruta": str(video.relative_to(ROOT) if video.is_relative_to(ROOT) else video),
            "bytes": video.stat().st_size, "fps": cap.get(cv2.CAP_PROP_FPS),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "frames_cabecera": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    cap.release()
    return info


def _sizes(paths: list[Path]) -> dict:
    out = {}
    for p in paths:
        if p.is_dir():
            for f in sorted(p.iterdir()):
                if f.is_file():
                    out[str(f.relative_to(ROOT))] = f.stat().st_size
        elif p.exists():
            out[str(p.relative_to(ROOT))] = p.stat().st_size
    return out


def _versiones() -> dict:
    out = {"python": platform.python_version()}
    for mod in ("torch", "ultralytics", "lap", "supervision", "numpy", "cv2"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception as e:  # noqa: BLE001
            out[mod] = f"sin importar: {type(e).__name__}"
    return out


def _gpu() -> dict:
    try:
        import torch

        if torch.cuda.is_available():
            return {"nombre": torch.cuda.get_device_name(0), "visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
                    "pico_vram_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
    except Exception:  # noqa: BLE001
        pass
    return {"nombre": None}


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str))
    os.replace(tmp, path)


def etapa_tracking(video: Path, out: Path, args, tcfg, manifest: dict) -> None:
    from core.tracking import PlayerTracker, build_detector

    volcar = not args.sin_volcado
    min_frame, first_part, sesion = args.start_frame, 0, 0
    partes = det_dump.part_paths(out)
    if volcar and partes:
        last = det_dump.part_meta(partes[-1])
        first_part = last["parte"] + 1
        min_frame = last["frames"][1] + 1
        sesion = len(manifest.get("sesiones", []))
        logger.info("reanudando: %d partes, siguiente fotograma %d", len(partes), min_frame)
    warm = max(2, args.stride) if min_frame > args.start_frame else 0  # GMC, diff y warp2 calientes en el corte
    start = max(args.start_frame, min_frame - warm)

    detector = build_detector(tcfg.detector, device=args.device, ball_imgsz=tcfg.ball_imgsz,
                              ball_model_path=tcfg.ball_model_path, keep_raw=volcar, spatial_only=args.spatial_only)
    person = getattr(detector, "person_detector", detector)
    sink = None
    if volcar:
        sink = det_dump.DumpWriter(out, stride=args.stride, code=manifest["codigo"], gmc_method=tcfg.gmc_method,
                                   min_frame=min_frame, first_part=first_part)
    tracker = PlayerTracker.from_config(detector, tcfg, device=args.device, sink=sink)
    manifest.update({
        "detector": {"nombre": tcfg.detector, "score_threshold": getattr(person, "score_threshold", None),
                     "fp16": getattr(person, "fp16", None), "spatial_only": args.spatial_only,
                     "clip": getattr(person, "chunk_size", None)},
        "class_maps": person.class_maps() if hasattr(person, "class_maps") else {},
    })
    tracks_name = "tracks.jsonl" if sesion == 0 else f"tracks_sesion{sesion}.jsonl"
    tracks = out / tracks_name
    tmp = tracks.with_name(tracks.name + ".tmp")
    t0, n, filas_emitidas = time.time(), 0, 0
    with open(tmp, "w") as f:
        for r in tracker.process_video(video, stride=args.stride, start_frame=start, end_frame=args.end_frame):
            if r.frame_idx < min_frame:
                continue
            f.write(json.dumps(r.to_telemetry()) + "\n")
            n += 1
            filas_emitidas += len(r.tracks)
            if n % 2500 == 0:
                logger.info("tracking: %d registros (fotograma %d), %.2f reg/s", n, r.frame_idx, n / (time.time() - t0))
    if sink is not None:
        sink.close()
    os.replace(tmp, tracks)
    dt = time.time() - t0
    bytes_volcado = sum(p.stat().st_size for p in det_dump.part_paths(out)) if volcar else 0
    manifest.setdefault("sesiones", []).append({
        "sesion": sesion, "inicio": min_frame, "tracks": tracks_name, "registros": n, "segundos": round(dt),
        "reg_por_s": round(n / max(dt, 1e-9), 3), "filas_emitidas": filas_emitidas,
        "filas_volcado": sink.n_det if sink else 0, "fotogramas_leidos": getattr(tracker, "last_frames_read", None),
        "kB_por_fila": round(bytes_volcado / 1024 / max(sink.n_det, 1), 3) if sink else None,
        "gpu": _gpu(), "carga_media": os.getloadavg(),
    })
    if sesion:
        manifest["reanudada"] = True  # los tracker_id de cada sesión empiezan de nuevo: usar reproducir.py
    logger.info("tracking: %d registros en %.0f s (%.2f reg/s)", n, dt, n / max(dt, 1e-9))


def etapa_equipos(video: Path, out: Path, args, manifest: dict) -> None:
    from core.classification import PRTReIdEmbedder, embed_dump_candidates

    ccfg = config.ClassificationConfig()
    if list(out.glob("team_*.npz")):
        logger.info("equipos: ya hay team_*.npz en %s", out)
        return
    emb = PRTReIdEmbedder(weights_path=ccfg.reid_weights_path, backbone_weights_path=ccfg.reid_backbone_weights_path,
                          device=args.device, image_size=ccfg.image_size)
    t0 = time.time()
    n = embed_dump_candidates(video, out, emb, batch_size=ccfg.batch_size, code=manifest["codigo"])
    manifest["equipos"] = {"filas": n, "segundos": round(time.time() - t0), "embedder": "prtreid",
                           "batch_size": ccfg.batch_size, "gpu": _gpu()}


def etapa_equipos_ref(video: Path, out: Path, args, manifest: dict) -> None:
    from main import _build_team_by_tracker_id

    t0 = time.time()
    _build_team_by_tracker_id(video, out / "tracks.jsonl", out / "teams.json", config.PipelineConfig(), args.device,
                              False)
    manifest["equipos_ref"] = {"segundos": round(time.time() - t0)}


def etapa_calib(video: Path, out: Path, args, manifest: dict) -> None:
    from core.homography import ensure_calib_raw, solve_from_raw

    hcfg = config.HomographyConfig()
    t0 = time.time()
    n = ensure_calib_raw(video, out / "calib", hcfg, device=args.device, start_frame=args.start_frame,
                         end_frame=args.end_frame, code=manifest["codigo"])
    t1 = time.time()
    solve_from_raw(out / "calib", out / "homography_2_5.jsonl", hcfg)
    manifest["calib"] = {"fotogramas": n, "segundos_gpu": round(t1 - t0), "segundos_cpu": round(time.time() - t1),
                         "kp_threshold": hcfg.kp_threshold, "line_threshold": hcfg.line_threshold, "gpu": _gpu()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("game", nargs="?", help="partido de FOOTPASS (game_10...)")
    ap.add_argument("--video", type=Path, help="ruta de un vídeo cualquiera en vez de un partido")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--etapas", default="tracking,equipos,calib")
    ap.add_argument("--start-frame", type=int, default=0)
    ap.add_argument("--end-frame", type=int, default=None)
    ap.add_argument("--lost-track-buffer", type=int, default=None, help="actualizaciones a 30 fps (config: 72)")
    ap.add_argument("--salida", type=Path, default=None)
    ap.add_argument("--sin-volcado", action="store_true", help="pasada de referencia: solo tracks.jsonl")
    ap.add_argument("--spatial-only", action="store_true", help="atajo del detector: solo las 16 capas espaciales")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if bool(args.game) == bool(args.video):
        raise SystemExit("indica un partido o --video, no los dos")
    video = video_de(args.game) if args.game else args.video.resolve()
    info = info_video(video)
    if args.game and (info["width"], info["height"], round(info["fps"])) != (1920, 1080, 25):
        raise SystemExit(f"{video}: {info['width']}x{info['height']} a {info['fps']} fps; se espera 1920x1080 a 25 "
                         "(¿el vídeo de 352x640?)")
    out = (args.salida or SALIDA / (args.game or video.stem)).resolve()
    if out == video.parent.resolve():
        raise SystemExit("la salida no puede ir junto al vídeo")
    out.mkdir(parents=True, exist_ok=True)

    tcfg = config.TrackingConfig()
    if args.lost_track_buffer is not None:
        tcfg = replace(tcfg, lost_track_buffer=args.lost_track_buffer)
    mpath = out / "manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {}
    codigo = det_dump.code_hash([ROOT / c for c in CODIGO])
    if manifest.get("codigo") and manifest["codigo"] != codigo:
        raise SystemExit(f"{out}: el volcado existente se hizo con otro código; usa otra --salida")
    manifest.update({
        "esquema": det_dump.ESQUEMA, "codigo": codigo, "partido": args.game, "video": info, "stride": args.stride,
        "tramo": [args.start_frame, args.end_frame], "volcado": not args.sin_volcado,
        "tracking": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(tcfg).items()},
        "pesos": _sizes([ROOT / "Soccer_Master/SoccerMaster/pretrained_models/SoccerMaster", ROOT / "models/reid",
                         ROOT / "models/homography/weights", ROOT / "models/ball"]),
        "versiones": _versiones(), "imagen": os.environ.get("IMAGEN_ID"),
        "git": {"commit": os.environ.get("GIT_COMMIT"), "sucio": os.environ.get("GIT_SUCIO")},
        "maquina": platform.node(),
    })
    _write_json(mpath, manifest)
    for etapa in [e.strip() for e in args.etapas.split(",") if e.strip()]:
        t0 = time.time()
        logger.info("etapa %s -> %s", etapa, out)
        if etapa == "tracking":
            etapa_tracking(video, out, args, tcfg, manifest)
        elif etapa == "equipos":
            etapa_equipos(video, out, args, manifest)
        elif etapa == "equipos_ref":
            etapa_equipos_ref(video, out, args, manifest)
        elif etapa == "calib":
            etapa_calib(video, out, args, manifest)
        else:
            raise SystemExit(f"etapa desconocida: {etapa}")
        manifest.setdefault("tiempos", {})[etapa] = round(time.time() - t0)
        _write_json(mpath, manifest)
    logger.info("hecho: %s", out)


if __name__ == "__main__":
    main()
