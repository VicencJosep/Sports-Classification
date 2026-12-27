"""Volcado por detección (``core/det_dump.py``) y repetición del tracker, con un detector doble: sin GPU ni pesos.

    docker exec -w /app Sports-Classification python -m pytest -q tests/test_det_dump.py

Comprueba lo que pide la puerta G1 (docs/identidad/volcado.md §4) en pequeño: la telemetría no cambia con el
sumidero; cada emitida está en el volcado con su caja; personas y balón se funden con la clave nueva; la repetición
rehace los registros; una pasada cortada y reanudada da el mismo volcado; ``start_frame`` conserva los ``frame_idx``;
y el paso 2 simulado desde un volcado a paso 1 coincide con una pasada real a paso 2.
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
import supervision as sv

from core import det_dump
from core.tracking import BALL_CLASS_ID, ROLE_TO_CLASS_ID, HybridDetector, PlayerTracker, _with_role_data

W, H, N = 640, 360, 24
_RNG = np.random.default_rng(0)
_BACKDROP = _RNG.integers(0, 255, (H, W + 2 * N, 3), dtype=np.uint8)
ROLES = {0: "player", 1: "goalkeeper", 2: "referee", 3: "other"}
JN = {i: str(i) for i in range(100)}


def _frame(i: int) -> np.ndarray:
    """Fondo con textura que panea 2 px por fotograma; el índice va escrito en dos píxeles (el doble lo lee)."""
    f = np.ascontiguousarray(_BACKDROP[:, 2 * i: 2 * i + W]).copy()
    f[0, 0, 0], f[0, 1, 0] = i % 256, i // 256
    return f


def _objects(i: int) -> list[tuple]:
    """(consulta, caja, score, rol, dorsal) del fotograma i: deterministas por fotograma, no por llamada."""
    r = np.random.default_rng(1000 + i)
    out = []
    for k in range(6):  # jugadores que cruzan
        x = 40 + 90 * k + 3 * i
        y = 120 + 8 * k
        jit = r.normal(0, 0.8, 4)
        score = 0.9 if k != 4 else (0.18 if i % 3 else 0.6)  # uno flojo: segunda pasada de ByteTrack
        if k == 5 and 8 <= i < 11:
            continue  # sale del plano y vuelve (buffer)
        out.append((10 + k, [x + jit[0], y + jit[1], x + 30 + jit[2], y + 70 + jit[3]], score, 0, 3 + k))
    out.append((60, [41 + 3 * i, 121, 70 + 3 * i, 189], 0.5, 0, 3))  # duplicado del 0 (NMS 0,7)
    out.append((70, [500, 30, 506, 36], 0.4, 0, 3))                    # caja minúscula (< 300 px²)
    out.append((80, [300, 200, 330, 270], 0.07, 0, 3))                 # débil (0,05-0,1)
    return out


class RawDetector:
    """Doble de SoccerMasterDetector con canal lateral ``last_raw``."""

    chunk_size = 4

    def __init__(self, keep_raw: bool = True) -> None:
        self.keep_raw = keep_raw
        self.last_raw: list[dict] = []

    def detect(self, frames):
        dets, raws = [], []
        for fr in frames:
            i = int(fr[0, 0, 0]) + 256 * int(fr[0, 1, 0])
            objs = [o for o in _objects(i) if o[2] >= 0.1]
            weak = [o for o in _objects(i) if 0.05 <= o[2] < 0.1]
            q = [o[0] for o in objs]
            xyxy = np.array([o[1] for o in objs], dtype=np.float32)
            conf = np.array([o[2] for o in objs], dtype=np.float32)
            roles = [ROLES[o[3]] for o in objs]
            d = sv.Detections(xyxy=xyxy.astype(float), confidence=conf.astype(float),
                              class_id=np.array([ROLE_TO_CLASS_ID[r] for r in roles]))
            dets.append(_with_role_data(d, roles, [o[4] for o in objs], q))
            r = np.random.default_rng(i)
            token = r.normal(size=(len(objs), 256)).astype(np.float16)
            jn = np.full((len(objs), 101), -5.0, dtype=np.float16)
            jn[np.arange(len(objs)), [o[4] for o in objs]] = 2.0
            role = np.full((len(objs), 6), -5.0, dtype=np.float16)
            role[np.arange(len(objs)), [o[3] for o in objs]] = 2.0
            raws.append({
                "query_idx": np.array(q, dtype=np.int16), "xyxy": xyxy, "conf": conf,
                "role_id": np.array([o[3] for o in objs], dtype=np.int8), "jn_id": np.array([o[4] for o in objs], dtype=np.int8),
                "class_id": np.asarray(d.class_id, dtype=np.int8), "role_logits": role, "jn_logits": jn,
                "dh_logits": np.zeros((len(objs), 10), np.float16), "dt_logits": np.zeros((len(objs), 11), np.float16),
                "token": token, "campo_pts": np.zeros((57, 3), np.float16), "campo_lin": np.zeros((23, 2, 3), np.float16),
                "weak_query_idx": np.array([o[0] for o in weak], dtype=np.int16),
                "weak_xyxy": np.array([o[1] for o in weak], dtype=np.float32).reshape(-1, 4),
                "weak_conf": np.array([o[2] for o in weak], dtype=np.float32),
            })
        if self.keep_raw:
            self.last_raw = raws
        return dets


class BallDetector:
    chunk_size = 4

    def detect(self, frames):
        out = []
        for fr in frames:
            i = int(fr[0, 0, 0])
            d = sv.Detections(xyxy=np.array([[200.0 + i, 50, 208 + i, 58]]), confidence=np.array([0.5]),
                              class_id=np.array([BALL_CLASS_ID]))
            out.append(_with_role_data(d, ["ball"], [None]))
        return out


class ColorEmbedder:
    """ReID de juguete (8 dimensiones): color medio y desviación del recorte, más un sesgo por posición."""

    embedding_dim = 8

    def embed_batch(self, crops):
        return np.stack([np.concatenate([c.reshape(-1, 3).mean(0), c.reshape(-1, 3).std(0), [c.shape[0], c.shape[1]]])
                         for c in crops]).astype(np.float32)


def _tracker(sink=None):
    det = HybridDetector(RawDetector(), BallDetector())
    return PlayerTracker(det, frame_rate=25, tracker="botsort", embedder=ColorEmbedder(), sink=sink)


def _run(tracker, frames: list[int]) -> list[dict]:
    out = []
    for a in range(0, len(frames), 4):
        idx = frames[a:a + 4]
        for r in tracker.process_batch([_frame(i) for i in idx], idx, [i / 25 for i in idx]):
            out.append(r.to_telemetry())
    return out


def _dump(tmp_path, frames, stride, name="v", **kw):
    w = det_dump.DumpWriter(tmp_path / name, stride=stride, reid_dim=8, part_frames=7, **kw)
    recs = _run(_tracker(w), frames)
    w.close()
    manifest = {"stride": stride, "video": {"fps": 25},
                "tracking": {"lost_track_buffer": 72, "frame_rate": 25, "reid": "osnet"},
                "class_maps": {"role": ROLES, "jersey": JN}}
    (tmp_path / name / "manifest.json").write_text(json.dumps(manifest))
    return recs


def test_sink_does_not_change_telemetry(tmp_path):
    plain = _run(_tracker(), list(range(N)))
    dumped = _dump(tmp_path, list(range(N)), 1)
    assert json.dumps(plain) == json.dumps(dumped)
    assert sum(len(r["tracks"]) for r in plain) > 5 * N


def test_every_emitted_row_is_in_the_dump_with_its_box(tmp_path):
    recs = _dump(tmp_path, list(range(N)), 1)
    d = det_dump.load(tmp_path / "v", "det")
    emitted = {(int(f), int(t)): tuple(b) for f, t, b, fl in zip(d["frame_idx"], d["tracker_id"], d["xyxy"], d["flags"])
               if fl & det_dump.EMITIDA}
    n = 0
    for r in recs:
        for t in r["tracks"]:
            assert emitted[(r["frame_idx"], t["tracker_id"])] == tuple(np.float32(t["xyxy"]))
            n += 1
    assert n == len(emitted)
    # La caja minúscula no pasa el filtro; el duplicado pasa el filtro pero no la NMS.
    q, fl = d["query_idx"], d["flags"]
    assert not np.any(fl[q == 70] & det_dump.PASA_FILTRO)
    assert np.all(fl[q == 60] & det_dump.PASA_FILTRO) and not np.any(fl[q == 60] & det_dump.CANDIDATA)
    cand = (fl & det_dump.CANDIDATA).astype(bool)
    assert np.all(d["reid_norm"][cand] > 0) and np.all(d["reid_norm"][~cand] == 0)
    assert np.allclose(np.linalg.norm(d["reid"][cand].astype(np.float32), axis=1), 1, atol=2e-3)
    weak = det_dump.load(tmp_path / "v", "weak")
    assert set(weak["query_idx"].tolist()) == {80}
    fr = det_dump.load(tmp_path / "v", "frame")
    assert fr["frame_idx"].tolist() == list(range(N))
    assert np.all(np.isfinite(fr["warp"])) and np.all(np.isfinite(fr["warp2"][fr["frame_idx"] % 2 == 0]))
    assert np.all(np.isnan(fr["warp2"][fr["frame_idx"] % 2 == 1]))
    assert len(det_dump.part_paths(tmp_path / "v")) == 4  # 24 fotogramas en partes de 7


def test_persons_and_ball_merge_with_query_idx():
    det = HybridDetector(RawDetector(), BallDetector())
    (d,) = det.detect([_frame(3)])
    assert "query_idx" in d.data and d.data["query_idx"][d.class_id == BALL_CLASS_ID].tolist() == [-1]
    assert set(d.data["query_idx"][d.class_id != BALL_CLASS_ID].tolist()) == {10, 11, 12, 13, 14, 15, 60, 70}
    assert len(det.last_raw) == 1


def test_replay_reproduces_the_online_records(tmp_path):
    recs = _dump(tmp_path, list(range(N)), 1)
    rep = det_dump.replay(tmp_path / "v", tmp_path / "rep.jsonl")
    assert json.dumps(rep) == json.dumps(recs)
    cmp = det_dump.comparar_particiones(recs, list(det_dump.iter_jsonl(tmp_path / "rep.jsonl")))
    assert cmp["frac"] == 1.0 and cmp["primera_divergencia"] is None


def test_replay_at_every_2_matches_a_real_stride_2_pass(tmp_path):
    _dump(tmp_path, list(range(N)), 1, name="p1")
    real2 = _dump(tmp_path, list(range(0, N, 2)), 2, name="p2")
    rep = det_dump.replay(tmp_path / "p1", every=2)
    fr1 = det_dump.load(tmp_path / "p1", "frame")
    fr2 = det_dump.load(tmp_path / "p2", "frame")
    assert np.array_equal(fr1["warp2"][fr1["frame_idx"] % 2 == 0], fr2["warp"])
    cmp = det_dump.comparar_particiones(rep, real2)
    assert cmp["frac"] == 1.0 and cmp["solo_a"] == cmp["solo_b"] == 0


def test_comparison_ignores_literal_ids():
    a = [{"frame_idx": 0, "tracks": [{"tracker_id": 1, "xyxy": [0, 0, 1, 1]}, {"tracker_id": 2, "xyxy": [5, 5, 6, 6]}]},
         {"frame_idx": 1, "tracks": [{"tracker_id": 1, "xyxy": [0, 0, 1, 1]}, {"tracker_id": 2, "xyxy": [5, 5, 6, 6]}]}]
    b = [{"frame_idx": 0, "tracks": [{"tracker_id": 7, "xyxy": [0, 0, 1, 1]}, {"tracker_id": 9, "xyxy": [5, 5, 6, 6]}]},
         {"frame_idx": 1, "tracks": [{"tracker_id": 7, "xyxy": [0, 0, 1, 1]}, {"tracker_id": 8, "xyxy": [5, 5, 6, 6]}]}]
    cmp = det_dump.comparar_particiones(a, b)
    assert cmp["coinciden"] == 3 and cmp["primera_divergencia"] == 1


def test_cut_and_resumed_pass_gives_the_same_dump(tmp_path):
    _dump(tmp_path, list(range(N)), 1, name="entera")
    # Cortada tras 2 partes (14 fotogramas); se reanuda calentando desde 2 fotogramas antes.
    w = det_dump.DumpWriter(tmp_path / "cortada", stride=1, reid_dim=8, part_frames=7)
    _run(_tracker(w), list(range(16)))  # la parte a medias (14-15) no llega a escribirse
    w2 = det_dump.DumpWriter(tmp_path / "cortada", stride=1, reid_dim=8, part_frames=7, min_frame=14, first_part=2)
    _run(_tracker(w2), list(range(12, N)))
    w2.close()
    a = det_dump.load(tmp_path / "entera", "det")
    b = det_dump.load(tmp_path / "cortada", "det")
    for k in a:
        if k == "tracker_id":
            continue
        m = np.uint8(0xFF ^ det_dump.EMITIDA)
        va, vb = (a[k] & m, b[k] & m) if k == "flags" else (a[k], b[k])
        assert np.array_equal(va, vb), k
    fa, fb = det_dump.load(tmp_path / "entera", "frame"), det_dump.load(tmp_path / "cortada", "frame")
    for k in ("frame_idx", "warp", "warp2", "diff", "n_det", "n_cand"):
        assert np.array_equal(fa[k], fb[k], equal_nan=True), k


def test_start_frame_keeps_absolute_frame_indices(tmp_path):
    video = tmp_path / "v.avi"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (160, 96))
    for i in range(20):
        vw.write(np.full((96, 160, 3), 10 * i, dtype=np.uint8))
    vw.release()

    class MeanDetector:
        chunk_size = 3

        def __init__(self):
            self.seen = []

        def detect(self, frames):
            self.seen += [float(f.mean()) for f in frames]
            return [_with_role_data(sv.Detections.empty(), [], []) for _ in frames]

    full, part = MeanDetector(), MeanDetector()
    a = list(PlayerTracker(full, tracker="bytetrack").process_video(video, stride=2))
    b = list(PlayerTracker(part, tracker="bytetrack").process_video(video, stride=2, start_frame=5, end_frame=15))
    assert [r.frame_idx for r in b] == [6, 8, 10, 12, 14]
    by_idx = dict(zip([r.frame_idx for r in a], full.seen))
    assert part.seen == pytest.approx([by_idx[i] for i in (6, 8, 10, 12, 14)])


def test_mixed_code_hashes_are_refused(tmp_path):
    w = det_dump.DumpWriter(tmp_path / "m", stride=1, reid_dim=8, part_frames=4, code="a")
    _run(_tracker(w), list(range(4)))
    w2 = det_dump.DumpWriter(tmp_path / "m", stride=1, reid_dim=8, part_frames=4, code="b", min_frame=4, first_part=1)
    _run(_tracker(w2), list(range(2, 8)))
    with pytest.raises(RuntimeError):
        det_dump.load(tmp_path / "m", "det")
    assert len(det_dump.load(tmp_path / "m", "det", allow_mixed_code=True)["frame_idx"]) > 0
