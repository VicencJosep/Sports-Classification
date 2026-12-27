"""Banco de identidad (``scripts/identidad/banco.py``) con una verdad y un tracking sintéticos de respuesta conocida.

    docker exec -w /app Sports-Classification python -m pytest -q tests/test_banco_identidad.py

Dos jugadores en 400 fotogramas (dos mitades de 200): el 101 (club 1, dorsal 7) en tres tracklets (1, 2 y 5; el 2 lee
un 8 que no está en la plantilla) y el 201 (club 2, dorsal 9) en uno solo (3), que sale de la verdad 4 s y vuelve con
el mismo id. Solo se evalúan los fotogramas pares.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from scripts.identidad import banco

N, H2 = 400, 200


def _gt() -> np.ndarray:
    rows = []
    for f in range(N):
        for pid, shirt, x0 in ((101, 7, 100.0), (201, 9, 600.0)):
            if pid == 201 and 40 <= f < 140:
                continue
            bx = x0 + 0.5 * f + 2 * np.sin(f)  # sin tramos lineales
            rows.append([f, pid, 1, shirt, 2, 0.3 if pid == 101 else 0.6, 0.4, 0, 0, bx, 300, 30, 70, 0])
    return np.array(rows, dtype=float)


def _tracks(gt: np.ndarray) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {f: [] for f in range(N)}
    for r in gt:
        f, pid = int(r[0]), int(r[1])
        if pid == 101:
            tid, jersey = (1, 7) if f < 100 else (2, 8) if f < 200 else (5, 7)
            xy = None
        else:
            tid, jersey = 3, 9
            xy = [r[5] * 105 + 1.0, r[6] * 68]  # 1 m de error en x
        t = {"tracker_id": tid, "xyxy": [r[9], r[10], r[9] + r[11], r[10] + r[12]], "role": "player", "jersey": jersey}
        if xy is not None:
            t["field_xy"] = xy
        out[f].append(t)
    return out


@pytest.fixture(scope="module")
def pares():
    gt = _gt()
    return banco.construir_pares(gt, H2, _tracks(gt))


TEAM = {1: 0, 2: 0, 5: 0, 3: 1}


def test_pairs_cover_even_frames_only(pares):
    assert len(pares["frame"]) == 200 + 150 and np.all(pares["frame"] % 2 == 0)
    assert np.all(pares["tid"] >= 0) and not pares["lineal"].any()


def test_name_levels_and_error_split(pares):
    for nivel in ("cruda", "tracklet"):
        r = banco.ccn(pares, banco.nombres(pares, nivel, TEAM), np.ones(len(pares["frame"]), bool))
        assert r["recall"] == 1.0 and r["CN"] == 1.0
        assert r["CCN"] == pytest.approx(300 / 350, abs=1e-4) and r["EN"] == pytest.approx(300 / 350, abs=1e-4)
        assert r["err_fuera_plantilla"] == 50 and r["err_otro_jugador"] == 0


def test_identity_metrics_for_tracklets(pares):
    u = pares["tid"].astype(np.int64)
    r = banco.identidad_metricas(pares, u, np.ones(len(u), bool), 2 / 25, min_caja_s=1)
    assert r["IDR_m"] == pytest.approx(250 / 350, abs=1e-4)
    assert r["PI"] == 1.0 and r["PI_frac_ids_90"] == 1.0 and r["identidades"] == 4
    assert r["Frag1s"]["titular"] == 1.0 and r["Frag_antigua_mediana"] == 1.0
    assert r["CIM"]["min"] == pytest.approx(0.5, abs=1e-4)  # el 101: su mayor tracklet cubre la mitad


def test_reentry_and_windows(pares):
    u = pares["tid"].astype(np.int64)
    re = banco.reentradas(pares, u, 2 / 25)
    assert re["por_hueco"]["2-5 s"] == {"misma": 1} and re["misma_sobre_no_nulas"] == 1.0
    v = banco.ventanas(pares, u, np.ones(len(u), bool))
    assert v["30s"] is not None and v["partido"] == pytest.approx(250 / 350, abs=1e-4)


def test_position_by_origin(pares):
    origen = {f: ("model" if f < 200 else "propagated", 0.0) for f in range(N)}
    p = banco.posicion(pares, origen, np.ones(len(pares["frame"]), bool))
    assert p["global"]["n"] == 150 and p["global"]["mediana"] == pytest.approx(1.0, abs=1e-3)
    assert p["por_origen"]["model"]["n"] == 50 and p["por_origen"]["propagated"]["n"] == 100
    assert p["CU2"] == pytest.approx(150 / 350, abs=1e-4)


def test_identity_file_level(tmp_path, pares):
    ident = {"players": [{"player_id": 1, "state": "named", "team": 0, "role": "player", "jersey": 7},
                         {"player_id": 2, "state": "named", "team": 1, "role": "player", "jersey": 9}],
             "segments": [{"tracker_id": 1, "f0": 0, "f1": 99, "player_id": 1},
                          {"tracker_id": 2, "f0": 100, "f1": 199, "player_id": 1},
                          {"tracker_id": 5, "f0": 200, "f1": 399, "player_id": 1},
                          {"tracker_id": 3, "f0": 0, "f1": 399, "player_id": 2}]}
    (tmp_path / "id.json").write_text(json.dumps(ident))
    res = banco.evaluar(pares, TEAM, banco.Identidad(tmp_path / "id.json"), {}, 2 / 25, con_intervalos=False)
    assert res["todas"]["nombres"]["identidad"]["CCN"] == 1.0
    assert res["todas"]["identidad"]["IDR_m"] == 1.0
    assert res["todas"]["nombres"]["cruda"]["CCN"] == pytest.approx(300 / 350, abs=1e-4)


def test_pairs_roundtrip(tmp_path, pares):
    banco.guardar_pares(tmp_path / "p.npz", pares)
    back = banco.cargar_pares(tmp_path / "p.npz")
    assert set(back) == set(pares) and np.array_equal(back["tid"], pares["tid"])
