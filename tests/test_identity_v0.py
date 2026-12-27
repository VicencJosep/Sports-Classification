"""Identidad v0 (``core/identity``) con tablas sintéticas: voto de dorsal con rechazo, plantilla, semillas, unión por
equipo y dorsal con exclusión, apariencia solo como apoyo, porteros, árbitros e invariantes.

    docker exec -w /app Sports-Classification python -m pytest -q tests/test_identity_v0.py
"""
from __future__ import annotations

import numpy as np
import pytest

from core.identity import IdentidadConfig, apply_identity, comprobar_invariantes, enlazar, indice_segmentos
from core.identity.dorsal import DorsalConfig, calidad, confirmadas, lecturas_por_deteccion, votar

MIN = 1500  # fotogramas por minuto a 25 fps


def _logits(n: int | None, fuerza: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    jn = np.full(101, -6.0); dh = np.full(10, -6.0); dt = np.full(11, -6.0)
    if n is None:
        jn[100] = 2.0; dh[9] = 2.0; dt[10] = 2.0
    else:
        jn[n] = fuerza
        dh[9 if n < 10 else n // 10 - 1] = fuerza
        dt[n % 10] = fuerza
    return jn, dh, dt


class Tabla:
    def __init__(self) -> None:
        self.cols: dict[str, list] = {k: [] for k in ("frame", "tid", "xyxy", "role", "team", "jn", "dh", "dt", "app")}

    def tracklet(self, tid: int, f0: int, n: int, x: float, role: str = "player", team: int = 0,
                 dorsal: int | None = None, app: np.ndarray | None = None, lecturas=None) -> None:
        for k in range(n):
            num = lecturas[k % len(lecturas)] if lecturas is not None else dorsal
            jn, dh, dt = _logits(num)
            self.cols["frame"].append(f0 + k); self.cols["tid"].append(tid)
            self.cols["xyxy"].append([x, 300, x + 30, 380]); self.cols["role"].append(role)
            self.cols["team"].append(team); self.cols["jn"].append(jn); self.cols["dh"].append(dh); self.cols["dt"].append(dt)
            self.cols["app"].append(np.zeros(4) if app is None else app)

    def dict(self) -> dict:
        d = {k: np.asarray(v) for k, v in self.cols.items()}
        d["role"] = d["role"].astype(object)
        return d


A_APP = np.array([1.0, 0.1, 0.0, 0.0]); B_APP = np.array([0.0, 1.0, 0.1, 0.0])


@pytest.fixture(scope="module")
def caso():
    t = Tabla()
    tid = 1
    segs = {}
    for m in range(6):  # el 7 (A) y el 17 (B) del equipo 0: 6 segmentos en 6 minutos; coinciden a la vez en el minuto 0
        t.tracklet(tid, m * MIN, 50, 100, dorsal=7, app=A_APP); segs.setdefault("A", []).append(tid); tid += 1
        t.tracklet(tid, m * MIN + (0 if m == 0 else 300), 50, 400, dorsal=17, app=B_APP); segs.setdefault("B", []).append(tid); tid += 1
    t.tracklet(50, 0, 40, 700, dorsal=7)                                  # otra persona que lee 7 a la vez que A: exclusión
    t.tracklet(51, 2 * MIN + 600, 50, 100, dorsal=10)                     # el 10 solo en 2 segmentos: fuera de plantilla
    t.tracklet(52, 3 * MIN + 600, 50, 100, dorsal=10)
    t.tracklet(53, 4 * MIN + 600, 50, 100, lecturas=[7, 7, 1, 1])         # ambiguo, sin apariencia
    t.tracklet(54, 5 * MIN + 600, 50, 100, dorsal=None, app=A_APP * 1.01)  # ilegible, se parece a A
    t.tracklet(55, 5 * MIN + 900, 50, 900, dorsal=None, app=np.array([0.5, 0.5, 0.5, 0.5]))  # ilegible y dudoso
    t.tracklet(60, 100, 60, 1200, role="referee", team=-1)
    t.tracklet(61, 200, 60, 1500, role="goalkeeper", team=1)
    t.tracklet(62, 4000, 60, 1500, role="goalkeeper", team=1)
    t.tracklet(70, 3000, 10, 1600)                                        # 0,4 s: demasiado corto
    tabla = t.dict()
    return tabla, segs, enlazar(tabla, IdentidadConfig())


def _pid(ident, tid):
    return {s["tracker_id"]: s["player_id"] for s in ident["segments"]}[tid]


def test_readings_agreement_and_rejection():
    cfg = DorsalConfig()
    jn, dh, dt = _logits(17)
    (r,) = lecturas_por_deteccion(jn[None], dh[None], dt[None], cfg)
    assert r == [(17, pytest.approx(1 / (1 + np.exp(-1))))]  # acuerdo: evidencia completa
    jn2, _, _ = _logits(9)
    (r2,) = lecturas_por_deteccion(jn2[None], dh[None], dt[None], cfg)
    assert sorted(n for n, _ in r2) == [9, 17] and all(c < 0.4 for _, c in r2)  # desacuerdo: parcial para las dos
    il = _logits(None)
    assert lecturas_por_deteccion(il[0][None], il[1][None], il[2][None], cfg) == [[]]
    # Confirmación por vecina, calidad y rechazo
    assert confirmadas([[(7, 0.7)], [(3, 0.7)], [(7, 0.7)]]) == [[], [], []]
    assert confirmadas([[(7, 0.7)], [(7, 0.7)], [(3, 0.7)]]) == [[(7, 0.7)], [(7, 0.7)], []]
    q = calidad(np.array([0, 0, 0]), np.array([[0, 0, 30, 80], [10, 0, 40, 80], [200, 0, 230, 30]]), cfg)
    assert q.tolist() == [0, 0, 0]  # dos solapadas y una baja
    v = votar([[(7, 0.7)]] * 3, [1, 1, 1], cfg=cfg)
    assert v.estado == "sin_dorsal"
    v = votar([[(7, 0.7)]] * 5, [1] * 5, cfg=cfg)
    assert v.estado == "ok" and v.mejor == 7
    v = votar([[(7, 0.7)]] * 5, [1] * 5, plantilla=[7, 17], cfg=cfg)
    assert v.estado == "ok" and v.mejor == 7 and v.masas[17] == pytest.approx(0.5 * v.masas[7])
    v = votar([[(17, 0.7)]] * 8 + [[(7, 0.7)]] * 2, [1] * 10, plantilla=[7, 17], cfg=cfg)
    assert v.mejor == 17 and v.estado == "ok"  # el 17 leído a veces como 7 no se reparte
    v = votar([[(17, 0.7)]] * 3 + [[(7, 0.7)]] * 3, [1] * 6, plantilla=[7, 17], cfg=cfg)
    assert v.mejor == 17 and v.estado == "ambiguo"


def test_roster_keeps_confusable_pair_that_coexists(caso):
    _, _, ident = caso
    assert ident["origen_plantilla"] == "inducida"
    assert ident["plantilla"]["0"] == [7, 17]


def test_seeds_merge_by_team_and_dorsal(caso):
    _, segs, ident = caso
    a = {_pid(ident, t) for t in segs["A"]}; b = {_pid(ident, t) for t in segs["B"]}
    assert len(a) == len(b) == 1 and a != b and None not in a | b
    players = {p["player_id"]: p for p in ident["players"]}
    assert players[a.pop()]["jersey"] == 7 and players[b.pop()]["jersey"] == 17


def test_exclusion_roster_and_doubt_leave_unassigned(caso):
    _, segs, ident = caso
    assert _pid(ident, 50) is None                      # leía 7 a la vez que una semilla de A con más masa
    assert _pid(ident, 51) is None and _pid(ident, 52) is None  # el 10 no entra en la plantilla
    assert _pid(ident, 53) is None                      # ambiguo y sin apariencia
    assert _pid(ident, 55) is None                      # apariencia sin margen
    assert _pid(ident, 70) is None                      # demasiado corto


def test_appearance_only_supports(caso):
    _, segs, ident = caso
    s = {x["tracker_id"]: x for x in ident["segments"]}
    assert s[54]["player_id"] == _pid(ident, segs["A"][0]) and s[54]["evidence"] == "appearance"
    assert all(s[t]["evidence"] == "jersey" for t in segs["A"])


def test_goalkeepers_officials_and_invariants(caso):
    tabla, _, ident = caso
    assert _pid(ident, 61) == _pid(ident, 62) is not None
    players = {p["player_id"]: p for p in ident["players"]}
    assert players[_pid(ident, 61)]["role"] == "goalkeeper" and players[_pid(ident, 60)]["state"] == "official"
    assert comprobar_invariantes(ident) == []
    rec = {"frame_idx": 0, "tracks": [{"tracker_id": 1}, {"tracker_id": 50}]}
    out = apply_identity(rec, ident, indice_segmentos(ident))
    assert out["tracks"][0]["player_id"] == _pid(ident, 1) and out["tracks"][1]["player_id"] is None
    assert "player_id" not in rec["tracks"][0]  # no reescribe el registro de entrada


def test_internal_gap_splits_the_tracklet():
    t = Tabla()
    t.tracklet(1, 0, 30, 100, dorsal=7)
    t.tracklet(1, 30 + 40, 30, 100, dorsal=7)  # hueco de 1,6 s dentro del mismo tracker_id
    ident = enlazar(t.dict(), IdentidadConfig(), plantilla={0: [7]})
    assert len([s for s in ident["segments"] if s["tracker_id"] == 1]) == 2
    assert ident["origen_plantilla"] == "usuario"
    assert comprobar_invariantes(ident) == []


def test_invariant_checker_flags_overlaps():
    bad = {"players": [{"player_id": 1, "state": "named", "team": 0, "jersey": 7, "role": "player"},
                       {"player_id": 2, "state": "named", "team": 0, "jersey": 7, "role": "player"}],
           "segments": [{"tracker_id": 1, "f0": 0, "f1": 10, "player_id": 1},
                        {"tracker_id": 2, "f0": 5, "f1": 15, "player_id": 1}]}
    errs = comprobar_invariantes(bad)
    assert any("player_id 1" in e for e in errs) and any("clave repetida" in e for e in errs)
