"""Identidad v0: de tracklets a jugadores con nombre, por reglas y con abstención (docs/identidad/diseno.md §2.1).

Entrada: una tabla por detección emitida (``frame``, ``tid``, ``xyxy``, ``role``, ``team``, logits de dorsal y,
opcionales, ``app`` (apariencia normalizada), ``xy`` (metros, solo con H del modelo) y ``live``). Salida: el
``identity.json`` del contrato (§6) con ``players`` y ``segments``.

Pasos de v0 (los de §2.1 que no dependen de ``core/shots.py`` ni del Viterbi de equipo, que vienen después):

1. Segmentos: cada tracklet se parte en sus huecos internos ≥ 1 s (un track perdido se recupera solo por apariencia) y
   en los cortes de plano que se pasen. Fuera: rol ``other`` y menos de 0,5 s.
2. Voto de dorsal con rechazo (``core.identity.dorsal``).
3. Plantilla por equipo: inducida (dorsal en ≥ 5 segmentos votados en ≥ 3 minutos distintos; dos confundibles, 7 y 17,
   solo si coinciden alguna vez a la vez) o la del usuario. Cada dorsal, activo de su primera semilla − 3 min a la
   última + 3 min.
4. Semillas y fusión por (equipo, dorsal), por masa decreciente, con exclusión temporal (nunca dos segmentos de una
   identidad a la vez) y veto físico (5 m + 9 m/s · Δt) cuando hay posición en los dos extremos.
5. Porteros: rol votado ``goalkeeper`` → (equipo, portero), uno por equipo a la vez. Árbitros → ``official``, fuera de
   plantillas y exclusión.
6. Apariencia solo como apoyo: un segmento sin semilla se asigna a una identidad activa de su equipo sin solape si el
   coseno con su galería (las semillas más cercanas en el tiempo) y el margen sobre la segunda superan los umbrales.
   Si hay duda, queda sin asignar.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

from core.identity.dorsal import DorsalConfig, Voto, calidad, confirmadas, lecturas_por_deteccion, votar

VERSION = "v0"


@dataclass
class IdentidadConfig:
    fps: float = 25.0
    hueco_corte_s: float = 1.0
    min_segmento_s: float = 0.5
    plantilla_min_segmentos: int = 5
    plantilla_min_minutos: int = 3
    actividad_margen_s: float = 180.0
    semilla_min_cuota: float = 0.9
    semilla_min_live: float = 0.5
    veto_m: float = 5.0
    veto_mps: float = 9.0
    apariencia: bool = True
    ap_min_coseno: float = 0.8
    ap_min_margen: float = 0.1
    ap_galeria: int = 5
    dorsal: DorsalConfig = field(default_factory=DorsalConfig)


@dataclass
class Segmento:
    sid: int
    tid: int
    f0: int
    f1: int
    rows: np.ndarray
    role: str
    team: int
    voto: Optional[Voto] = None
    live: float = 1.0
    app: Optional[np.ndarray] = None
    xy_in: Optional[np.ndarray] = None
    xy_out: Optional[np.ndarray] = None
    player_id: Optional[int] = None
    evidence: Optional[str] = None
    conf: float = 0.0


def _mayoria(v) -> object:
    return Counter(v).most_common(1)[0][0] if len(v) else None


def segmentos(t: dict, cfg: IdentidadConfig, cortes: Optional[np.ndarray] = None) -> list[Segmento]:
    """Parte cada tracklet en sus huecos ≥ ``hueco_corte_s`` y en los cortes de plano (fotogramas donde empieza un
    plano nuevo)."""
    frames, tids = np.asarray(t["frame"]), np.asarray(t["tid"])
    cortes = np.sort(np.asarray(cortes if cortes is not None else [], dtype=np.int64))
    out: list[Segmento] = []
    order = np.lexsort((frames, tids))
    for rows in np.split(order, np.flatnonzero(np.diff(tids[order])) + 1):
        if not len(rows):
            continue
        f = frames[rows]
        cut = (np.diff(f) > cfg.hueco_corte_s * cfg.fps)
        if len(cortes):
            cut |= np.searchsorted(cortes, f[:-1], side="right") != np.searchsorted(cortes, f[1:], side="right")
        for part in np.split(rows, np.flatnonzero(cut) + 1):
            fp = frames[part]
            teams = [int(x) for x in np.asarray(t["team"])[part] if int(x) >= 0]
            seg = Segmento(len(out), int(tids[part[0]]), int(fp[0]), int(fp[-1]), part,
                           str(_mayoria(np.asarray(t["role"])[part])), int(_mayoria(teams)) if teams else -1)
            if "live" in t:
                seg.live = float(np.mean(np.asarray(t["live"])[part]))
            if "app" in t and t["app"] is not None:
                a = np.asarray(t["app"], dtype=np.float32)[part]
                a = a[np.linalg.norm(a, axis=1) > 0]
                if len(a):
                    m = a.mean(0)
                    seg.app = m / (np.linalg.norm(m) + 1e-9)
            if "xy" in t and t["xy"] is not None:
                xy = np.asarray(t["xy"], dtype=np.float64)[part]
                ok = np.isfinite(xy).all(1)
                k = max(1, int(0.5 * cfg.fps))
                if ok[:k].any():
                    seg.xy_in = np.median(xy[:k][ok[:k]], axis=0)
                if ok[-k:].any():
                    seg.xy_out = np.median(xy[-k:][ok[-k:]], axis=0)
            out.append(seg)
    return out


def _dur(s: Segmento, fps: float) -> float:
    return (s.f1 - s.f0 + 1) / fps


def votar_segmentos(t: dict, segs: list[Segmento], cfg: IdentidadConfig, plantilla: Optional[dict] = None) -> None:
    lect = lecturas_por_deteccion(t["jn"], t.get("dh"), t.get("dt"), cfg.dorsal)
    q = calidad(np.asarray(t["frame"]), np.asarray(t["xyxy"]), cfg.dorsal)
    minuto = (np.asarray(t["frame"]) // int(60 * cfg.fps)).astype(int)
    for s in segs:
        rows = s.rows
        conf = confirmadas([lect[r] for r in rows], cfg.dorsal.ventana)
        roster = (plantilla or {}).get(s.team)
        s.voto = votar(conf, q[rows], roster, minuto[rows], cfg.dorsal)


def plantilla_inducida(segs: list[Segmento], cfg: IdentidadConfig) -> dict[int, list[int]]:
    """Dorsales sostenidos por ≥ N segmentos con voto «ok» en ≥ M minutos distintos, por equipo. Dos confundibles (uno
    contiene al otro) se aceptan ambos solo si coinciden alguna vez en el mismo fotograma; si no, el de más apoyo."""
    apoyo: dict[tuple[int, int], list[Segmento]] = defaultdict(list)
    for s in segs:
        if s.role == "player" and s.team >= 0 and s.voto is not None and s.voto.estado == "ok":
            apoyo[(s.team, s.voto.mejor)].append(s)
    ok: dict[int, dict[int, list[Segmento]]] = defaultdict(dict)
    for (team, n), ss in apoyo.items():
        mins = set().union(*(s.voto.minutos for s in ss))
        if len(ss) >= cfg.plantilla_min_segmentos and len(mins) >= cfg.plantilla_min_minutos:
            ok[team][n] = ss
    out: dict[int, list[int]] = {}
    for team, d in ok.items():
        keep = set(d)
        for a in sorted(d):
            for b in sorted(d):
                if a < b and str(a) in str(b) and a in keep and b in keep:
                    if not any(x.f0 <= y.f1 and y.f0 <= x.f1 for x in d[a] for y in d[b]):
                        keep.discard(a if len(d[a]) < len(d[b]) else b)
        out[team] = sorted(keep)
    return out


def _solapa(s: Segmento, otros: list[Segmento]) -> bool:
    return any(s.f0 <= o.f1 and o.f0 <= s.f1 for o in otros)


def _recorrible(s: Segmento, otros: list[Segmento], cfg: IdentidadConfig) -> bool:
    """Veto físico solo con posición en los dos extremos: el anterior y el siguiente de la identidad."""
    antes = [o for o in otros if o.f1 < s.f0]
    despues = [o for o in otros if o.f0 > s.f1]
    for a, b in ((max(antes, key=lambda o: o.f1) if antes else None, s),
                 (s, min(despues, key=lambda o: o.f0) if despues else None)):
        if a is None or b is None or a.xy_out is None or b.xy_in is None:
            continue
        dt = (b.f0 - a.f1) / cfg.fps
        if np.linalg.norm(a.xy_out - b.xy_in) > cfg.veto_m + cfg.veto_mps * dt:
            return False
    return True


def enlazar(t: dict, cfg: IdentidadConfig = IdentidadConfig(), plantilla: Optional[dict[int, list[int]]] = None,
            cortes: Optional[np.ndarray] = None) -> dict:
    """Asigna ``player_id`` a los segmentos. ``plantilla``: {equipo: [dorsales]} del usuario; None = inducida."""
    segs = segmentos(t, cfg, cortes)
    validos = [s for s in segs if s.role != "other" and _dur(s, cfg.fps) >= cfg.min_segmento_s]
    votar_segmentos(t, validos, cfg)
    origen = "usuario" if plantilla is not None else "inducida"
    if plantilla is None:
        plantilla = plantilla_inducida(validos, cfg)
    votar_segmentos(t, validos, cfg, plantilla)  # segunda vuelta: crédito de una cifra con la plantilla ya fijada

    players: dict[int, dict] = {}
    miembros: dict[int, list[Segmento]] = defaultdict(list)
    clave: dict[tuple, int] = {}

    def nuevo(state: str, team: Optional[int], role: str, jersey: Optional[int]) -> int:
        pid = len(players) + 1
        players[pid] = {"player_id": pid, "state": state, "team": team, "role": role, "jersey": jersey}
        return pid

    def asignar(s: Segmento, pid: int, evidence: str, conf: float) -> None:
        s.player_id, s.evidence, s.conf = pid, evidence, conf
        miembros[pid].append(s)

    # Semillas por masa decreciente
    semillas = [s for s in validos if s.role == "player" and s.team >= 0 and s.live >= cfg.semilla_min_live
                and s.voto.estado == "ok" and s.voto.cuota >= cfg.semilla_min_cuota
                and s.voto.mejor in plantilla.get(s.team, [])]
    for s in sorted(semillas, key=lambda x: -x.voto.masas[x.voto.mejor]):
        k = (s.team, s.voto.mejor)
        pid = clave.get(k)
        if pid is None:
            pid = clave[k] = nuevo("named", s.team, "player", s.voto.mejor)
        if not _solapa(s, miembros[pid]) and _recorrible(s, miembros[pid], cfg):
            asignar(s, pid, "jersey", s.voto.cuota)

    # Porteros: uno por equipo a la vez; árbitros: oficiales, uno por segmento
    for s in sorted((x for x in validos if x.player_id is None), key=lambda x: x.f0):
        if s.role == "goalkeeper" and s.team >= 0:
            k = (s.team, "GK")
            pid = clave.get(k)
            if pid is None:
                pid = clave[k] = nuevo("named", s.team, "goalkeeper", None)
            if not _solapa(s, miembros[pid]):
                asignar(s, pid, "goalkeeper", 1.0)
        elif s.role == "referee":
            asignar(s, nuevo("official", None, "referee", None), "official", 1.0)

    # Actividad de cada dorsal: primera semilla − margen a última + margen
    margen = int(cfg.actividad_margen_s * cfg.fps)
    activo = {pid: (min(x.f0 for x in ss) - margen, max(x.f1 for x in ss) + margen)
              for pid, ss in miembros.items() if players[pid]["state"] == "named" and players[pid]["role"] == "player"}

    # Apariencia como apoyo
    if cfg.apariencia:
        pendientes = [s for s in validos if s.player_id is None and s.role == "player" and s.team >= 0
                      and s.app is not None]
        propuestas = []
        for s in pendientes:
            cand = []
            for pid, (a0, a1) in activo.items():
                if players[pid]["team"] != s.team or not (a0 <= s.f0 and s.f1 <= a1) or _solapa(s, miembros[pid]):
                    continue
                gal = sorted((x for x in miembros[pid] if x.app is not None and x.evidence == "jersey"),
                             key=lambda x: min(abs(x.f0 - s.f1), abs(s.f0 - x.f1)))[:cfg.ap_galeria]
                if gal:
                    cand.append((float(np.mean([g.app @ s.app for g in gal])), pid))
            if not cand:
                continue
            cand.sort(reverse=True)
            margen_ap = cand[0][0] - (cand[1][0] if len(cand) > 1 else -1.0)
            if cand[0][0] >= cfg.ap_min_coseno and margen_ap >= cfg.ap_min_margen:
                propuestas.append((margen_ap, cand[0][0], s, cand[0][1]))
        for margen_ap, cos, s, pid in sorted(propuestas, key=lambda x: -x[0]):
            if not _solapa(s, miembros[pid]) and _recorrible(s, miembros[pid], cfg):
                asignar(s, pid, "appearance", cos)

    for pid, ss in miembros.items():
        players[pid]["n_segments"] = len(ss)
        players[pid]["n_frames"] = int(sum(len(x.rows) for x in ss))
    return {
        "version": VERSION, "origen_plantilla": origen, "plantilla": {str(k): v for k, v in plantilla.items()},
        "config": _cfg_dict(cfg),
        "players": [p for p in players.values() if p.get("n_segments")],
        "segments": [{"tracker_id": s.tid, "f0": s.f0, "f1": s.f1, "player_id": s.player_id, "conf": round(s.conf, 4),
                      "evidence": s.evidence, "role": s.role, "team": s.team,
                      "jersey_vote": None if s.voto is None else
                      {"mejor": s.voto.mejor, "cuota": round(s.voto.cuota, 3), "masa": round(s.voto.total, 3),
                       "estado": s.voto.estado}} for s in segs],
    }


def _cfg_dict(cfg: IdentidadConfig) -> dict:
    d = asdict(cfg)
    return d


def comprobar_invariantes(ident: dict) -> list[str]:
    """Las del contrato (§6): un ``player_id`` como mucho una vez por fotograma (salvo oficiales, uno por segmento);
    cada (tracker_id, fotograma) en un solo segmento; un dorsal de un equipo, un solo ``player_id`` y al revés."""
    errores = []
    por_pid: dict[int, list[tuple[int, int]]] = defaultdict(list)
    por_tid: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for s in ident["segments"]:
        por_tid[s["tracker_id"]].append((s["f0"], s["f1"]))
        if s["player_id"] is not None:
            por_pid[s["player_id"]].append((s["f0"], s["f1"]))
    for nombre, d in (("player_id", por_pid), ("tracker_id", por_tid)):
        for k, iv in d.items():
            iv.sort()
            for (a0, a1), (b0, b1) in zip(iv[:-1], iv[1:]):
                if b0 <= a1:
                    errores.append(f"{nombre} {k}: segmentos solapados {a0}-{a1} y {b0}-{b1}")
    claves = Counter((p["team"], p["jersey"], p["role"]) for p in ident["players"] if p["state"] == "named")
    errores += [f"clave repetida {k}" for k, n in claves.items() if n > 1]
    return errores


def apply_identity(registro: dict, ident: dict, _indice: dict | None = None) -> dict:
    """Registro de ``tracks.jsonl`` con ``player_id`` e ``id_conf`` en cada track ((tracker_id, fotograma) →
    segmento → ``player_id``). ``_indice``: el de ``indice_segmentos`` para no reconstruirlo por registro."""
    idx = _indice if _indice is not None else indice_segmentos(ident)
    f = int(registro["frame_idx"])
    out = dict(registro)
    out["tracks"] = []
    for t in registro.get("tracks", []):
        t = dict(t)
        pid, conf = None, 0.0
        for f0, f1, p, c in idx.get(int(t["tracker_id"]), ()):
            if f0 <= f <= f1:
                pid, conf = p, c
                break
        t["player_id"], t["id_conf"] = pid, conf
        out["tracks"].append(t)
    return out


def indice_segmentos(ident: dict) -> dict[int, list[tuple[int, int, Optional[int], float]]]:
    idx: dict[int, list] = defaultdict(list)
    for s in ident["segments"]:
        idx[int(s["tracker_id"])].append((s["f0"], s["f1"], s["player_id"], s.get("conf", 0.0)))
    return idx
