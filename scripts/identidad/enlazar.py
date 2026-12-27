"""Identidad v0 desde un volcado (docs/identidad/diseno.md §2.1): escribe ``<salida>/identity.json`` y comprueba las
invariantes del contrato (§6). Solo CPU.

Tabla de entrada: las detecciones **emitidas** del volcado (``flags & EMITIDA``), con su ``tracker_id`` de la pasada
en línea o, con ``--tracks``, el de una repetición (``reproducir.py``), unido por (fotograma, caja). Rol desde el
argmax en línea, equipo de ``teams.json``, logits de dorsal del volcado y apariencia = OSNet del tracker. Con
``--tracks2d`` y ``--homografia`` entra la posición, solo en fotogramas con H del modelo (veto físico).

    python scripts/identidad/enlazar.py output/identidad/volcado/game_10 --teams output/identidad/volcado/game_10/teams.json \
        --salida output/identidad/identidad/game_10
    python scripts/identidad/banco.py game_10 --tracks .../tracks.jsonl --teams .../teams.json \
        --identidad output/identidad/identidad/game_10/identity.json --salida output/identidad/banco/game_10/v0
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core import det_dump as dd  # noqa: E402
from core.identity import IdentidadConfig, comprobar_invariantes, enlazar  # noqa: E402


def tabla_desde_volcado(dump: Path, teams: Path | None, tracks: Path | None = None, tracks2d: Path | None = None,
                        homografia: Path | None = None) -> dict:
    m = dd.read_manifest(dump)
    det = dd.load(dump, "det", ["frame_idx", "tracker_id", "flags", "xyxy", "role_id", "jn_logits", "dh_logits",
                                "dt_logits", "reid"])
    emit = (det["flags"] & dd.EMITIDA) > 0
    tid = det["tracker_id"].copy()
    if tracks is not None:  # ids de una repetición: unión exacta por (fotograma, caja)
        key = {}
        for r in dd.iter_jsonl(tracks):
            for t in r["tracks"]:
                key[(int(r["frame_idx"]), *np.float32(t["xyxy"]).tolist())] = int(t["tracker_id"])
        tid = np.array([key.get((int(f), *b.tolist()), -1) for f, b in zip(det["frame_idx"], det["xyxy"])])
        emit = tid >= 0
    roles = {int(k): v for k, v in m.get("class_maps", {}).get("role", {}).items()}
    team_of = {}
    if teams is not None and teams.exists():
        team_of = {int(t["tracker_id"]): int(t["team_cluster"]) for t in json.loads(teams.read_text())["teams"]}
    sel = np.flatnonzero(emit)
    t = {"frame": det["frame_idx"][sel].astype(np.int64), "tid": tid[sel].astype(np.int64),
         "xyxy": det["xyxy"][sel].astype(np.float64),
         "role": np.array([roles.get(int(r), "other") for r in det["role_id"][sel]], dtype=object),
         "team": np.array([team_of.get(int(u), -1) for u in tid[sel]]),
         "jn": det["jn_logits"][sel].astype(np.float32), "dh": det["dh_logits"][sel].astype(np.float32),
         "dt": det["dt_logits"][sel].astype(np.float32), "app": det["reid"][sel].astype(np.float32)}
    if tracks2d is not None:
        modelo = set()
        if homografia is not None:
            for r in dd.iter_jsonl(homografia):
                if r.get("homography") is not None and r.get("source", "model") == "model":
                    modelo.add(int(r["frame_idx"]))
        pos = {}
        for r in dd.iter_jsonl(tracks2d):
            f = int(r["frame_idx"])
            for tr in r["tracks"]:
                if tr.get("field_xy") is not None and (not modelo or f in modelo):
                    pos[(f, int(tr["tracker_id"]))] = tr["field_xy"]
        t["xy"] = np.array([pos.get((int(f), int(u)), (np.nan, np.nan)) for f, u in zip(t["frame"], t["tid"])])
    return t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("volcado", type=Path)
    ap.add_argument("--teams", type=Path, default=None)
    ap.add_argument("--tracks", type=Path, default=None, help="tracks.jsonl de una repetición (otros tracker_id)")
    ap.add_argument("--tracks2d", type=Path, default=None)
    ap.add_argument("--homografia", type=Path, default=None, help="caché de H: solo posiciones con H del modelo")
    ap.add_argument("--plantilla", type=Path, default=None, help='JSON {"0": [dorsales], "1": [...]} del usuario')
    ap.add_argument("--sin-apariencia", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="CAMPO=VALOR", help="campo de IdentidadConfig")
    ap.add_argument("--salida", type=Path, required=True)
    args = ap.parse_args()

    cfg = IdentidadConfig(apariencia=not args.sin_apariencia)
    nombres = {f.name: f.type for f in fields(IdentidadConfig)}
    for kv in args.set:
        k, v = kv.split("=", 1)
        if k not in nombres:
            raise SystemExit(f"{k} no es un campo de IdentidadConfig")
        setattr(cfg, k, json.loads(v))
    plantilla = None
    if args.plantilla:
        plantilla = {int(k): [int(x) for x in v] for k, v in json.loads(args.plantilla.read_text()).items()}
    t = tabla_desde_volcado(args.volcado, args.teams, args.tracks, args.tracks2d, args.homografia)
    ident = enlazar(t, cfg, plantilla)
    ident["volcado"] = {"ruta": str(args.volcado), "codigo": dd.read_manifest(args.volcado).get("codigo")}
    errores = comprobar_invariantes(ident)
    ident["invariantes"] = errores or "ok"
    args.salida.mkdir(parents=True, exist_ok=True)
    (args.salida / "identity.json").write_text(json.dumps(ident, indent=1, default=float))
    segs = ident["segments"]
    con = [s for s in segs if s["player_id"] is not None]
    ev = {}
    for s in con:
        ev[s["evidence"]] = ev.get(s["evidence"], 0) + 1
    print(f"segmentos {len(segs)}, asignados {len(con)} {ev} | jugadores {len(ident['players'])} | "
          f"plantilla {ident['plantilla']} | invariantes {ident['invariantes'] if not errores else len(errores)}")
    if errores:
        print("\n".join(errores[:10]))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
