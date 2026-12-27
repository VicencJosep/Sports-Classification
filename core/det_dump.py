"""Volcado por detección de la pasada de GPU y repetición del tracker en CPU (docs/identidad/volcado.md).

La pasada de GPU cuesta horas por partido y hoy tira casi todo lo que calcula. Con ``PlayerTracker(sink=DumpWriter(...))``
se guarda, por cada consulta del detector con score >= 0,1, la caja, los logits crudos de rol y dorsal, el token de
256, el ReID que vio el tracker y su ``tracker_id``; y por fotograma, la afín de la GMC, los picos de las cabezas de
campo y el balón resuelto. Con eso:

- ``replay`` rehace ``tracks.jsonl`` sin vídeo ni GPU, con otro buffer, otros umbrales o paso 2 desde un volcado a
  paso 1 (la GMC a paso 2 se vuelca aparte, ``warp2``).
- ``comparar_particiones`` mide si dos pasadas parten igual en tracklets. Los ``tracker_id`` no se comparan
  literalmente: se emparejan uno a uno por co-ocurrencia (una pista de más desplaza todos los ids posteriores).

Formato: partes ``npz`` sin comprimir de ``PARTE_FOTOGRAMAS`` fotogramas procesados, escritas con tmp + rename (una
pasada cortada deja partes completas), con columnas ``det.*``, ``weak.*`` y ``frame.*``. Se leen por columnas con numpy.
``manifest.json`` lo escribe el lanzador (``scripts/identidad/volcar_partido.py``); cada parte lleva además el hash del
código con que se hizo, y el lector se niega a mezclar hashes distintos.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import replace
from pathlib import Path
from typing import Iterable, Iterator, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

ESQUEMA: int = 1
PARTE_FOTOGRAMAS: int = 750
REID_DIM: int = 512
DIFF_SIZE: tuple[int, int] = (64, 36)

# Bits de det.flags
PASA_FILTRO: int = 1   # entra al tracker (_filter_persons: no balón, score >= 0,1, área >= 300 px²)
CANDIDATA: int = 2     # sobrevive a la NMS: el tracker la ve y el codificador la embebe
EMITIDA: int = 4       # sale en tracks.jsonl con tracker_id

_LOGITS: tuple[tuple[str, int], ...] = (("role_logits", 6), ("jn_logits", 101), ("dh_logits", 10), ("dt_logits", 11))


# --------------------------------------------------------------------------- #
#  Identificación del código
# --------------------------------------------------------------------------- #

_CODE_EXT = {".py", ".yaml", ".yml", ".json", ".cfg"}


def code_hash(paths: Iterable[Path | str]) -> str:
    """sha256 del contenido de los ficheros de código (carpetas recorridas enteras, sin ``__pycache__``). El detector
    y la calibración viven en carpetas que git ignora: el commit solo no identifica el código."""
    h = hashlib.sha256()
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files += [f for f in p.rglob("*") if f.is_file() and f.suffix in _CODE_EXT and "__pycache__" not in f.parts]
        elif p.is_file():
            files.append(p)
    for f in sorted(set(files)):
        h.update(str(f).encode()); h.update(b"\0"); h.update(f.read_bytes()); h.update(b"\0")
    return h.hexdigest()


# --------------------------------------------------------------------------- #
#  Escritor (sumidero de PlayerTracker)
# --------------------------------------------------------------------------- #

def _gray_small(frame: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return cv2.resize(g, DIFF_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)


class DumpWriter:
    """Sumidero de ``PlayerTracker``: recibe cada fotograma procesado y escribe partes ``npz`` en ``out_dir``.

    Args:
        out_dir: carpeta del volcado.
        stride: paso de la pasada. A paso 1 se calcula además ``warp2`` en los pares con una segunda GMC alimentada
            solo con los pares: el paso 2 simulado recibe la misma afín que una pasada real a paso 2.
        code: hash del código (``code_hash``); va en cada parte.
        gmc_method: el de la GMC del tracker.
        part_frames: fotogramas procesados por parte.
        min_frame: los fotogramas anteriores se procesan (calientan GMC, ``diff`` y ``warp2``) pero no se escriben;
            para reanudar una pasada cortada sin dejar una afín identidad en el punto de corte.
        first_part: número de la primera parte que se escribe (al reanudar).
        reid_dim: dimensión del ReID del tracker (512 en OSNet).
    """

    def __init__(self, out_dir: Path | str, stride: int, code: str = "", gmc_method: str = "sparseOptFlow",
                 part_frames: int = PARTE_FOTOGRAMAS, min_frame: int = 0, first_part: int = 0,
                 reid_dim: int = REID_DIM) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.stride = stride
        self.code = code
        self.part_frames = part_frames
        self.min_frame = min_frame
        self.part = first_part
        self.reid_dim = reid_dim
        self._gmc2 = None
        if stride == 1 and gmc_method not in (None, "none", ""):
            from ultralytics.trackers.utils.gmc import GMC

            self._gmc2 = GMC(method=gmc_method)
        self._prev_gray: Optional[np.ndarray] = None
        self._reset_buffers()
        self.n_frames = 0
        self.n_det = 0
        self.parts_written: list[dict] = []

    def _reset_buffers(self) -> None:
        self._det: dict[str, list[np.ndarray]] = {}
        self._weak: dict[str, list[np.ndarray]] = {}
        self._frame: dict[str, list[np.ndarray]] = {}
        self._buffered = 0

    @staticmethod
    def _push(buf: dict[str, list[np.ndarray]], **cols: np.ndarray) -> None:
        for k, v in cols.items():
            buf.setdefault(k, []).append(v)

    def add_frame(self, frame_idx: int, ts: float, raw: Optional[dict], tap: Optional[dict], frame: np.ndarray,
                  result=None) -> None:
        gray = _gray_small(frame)
        diff = np.float32(np.nan) if self._prev_gray is None else np.float32(np.abs(gray - self._prev_gray).mean())
        self._prev_gray = gray
        warp2 = np.full((2, 3), np.nan, dtype=np.float32)
        if self._gmc2 is not None and frame_idx % 2 == 0:
            warp2 = np.asarray(self._gmc2.apply(frame), dtype=np.float32)
        if frame_idx < self.min_frame:
            return
        if raw is None or tap is None:
            raise RuntimeError("DumpWriter: falta last_raw del detector (¿keep_raw?) o last_tap del tracker (¿BoT-SORT?)")

        q = np.asarray(raw["query_idx"], dtype=np.int16)
        n = len(q)
        if len(np.unique(q)) != n:
            raise RuntimeError(f"fotograma {frame_idx}: query_idx repetido; la unión por consulta no es válida")
        pos = {int(v): i for i, v in enumerate(q)}
        flags = np.zeros(n, dtype=np.uint8)
        tid = np.full(n, -1, dtype=np.int32)
        reid = np.zeros((n, self.reid_dim), dtype=np.float16)
        reid_norm = np.zeros(n, dtype=np.float16)
        for v in np.asarray(tap["pre_query_idx"]):
            flags[pos[int(v)]] |= PASA_FILTRO
        for j, v in enumerate(np.asarray(tap["query_idx"])):
            if int(v) not in pos:
                raise RuntimeError(f"fotograma {frame_idx}: candidata con query_idx {int(v)} fuera del volcado")
            i = pos[int(v)]
            flags[i] |= CANDIDATA
            if tap["tracker_id"][j] >= 0:
                flags[i] |= EMITIDA
                tid[i] = tap["tracker_id"][j]
            f = tap["reid"][j]
            if f is not None:
                f = np.asarray(f, dtype=np.float32).reshape(-1)
                norm = float(np.linalg.norm(f))
                if norm > 0 and np.all(np.isfinite(f)):
                    reid[i] = (f / norm).astype(np.float16)
                    reid_norm[i] = norm
        cols = {
            "frame_idx": np.full(n, frame_idx, dtype=np.int32), "query_idx": q,
            "xyxy": np.asarray(raw["xyxy"], dtype=np.float32).reshape(n, 4),
            "conf": np.asarray(raw["conf"], dtype=np.float32), "class_id": np.asarray(raw["class_id"], dtype=np.int8),
            "role_id": _or_fill(raw.get("role_id"), n, np.int8), "jn_id": _or_fill(raw.get("jn_id"), n, np.int8),
            "flags": flags, "tracker_id": tid, "reid": reid, "reid_norm": reid_norm,
        }
        for name, dim in _LOGITS:
            cols[name] = _or_fill(raw.get(name), n, np.float16, (dim,))
        cols["token"] = _or_fill(raw.get("token"), n, np.float16, (256,))
        self._push(self._det, **cols)
        nw = len(raw.get("weak_query_idx", ()))
        self._push(self._weak, frame_idx=np.full(nw, frame_idx, dtype=np.int32),
                   query_idx=np.asarray(raw.get("weak_query_idx", np.zeros(0)), dtype=np.int16),
                   xyxy=np.asarray(raw.get("weak_xyxy", np.zeros((0, 4))), dtype=np.float32).reshape(nw, 4),
                   conf=np.asarray(raw.get("weak_conf", np.zeros(0)), dtype=np.float32))

        warp = tap.get("warp")
        ball_xyxy = np.full(4, np.nan, dtype=np.float32)
        ball_conf = np.float32(np.nan)
        if result is not None and getattr(result, "ball", None) is not None:
            ball_xyxy = np.asarray(result.ball.xyxy, dtype=np.float32)
            ball_conf = np.float32(result.ball.confidence)
        self._push(
            self._frame,
            frame_idx=np.array([frame_idx], dtype=np.int32), ts=np.array([ts], dtype=np.float64),
            warp=(np.full((1, 2, 3), np.nan, dtype=np.float32) if warp is None
                  else np.asarray(warp, dtype=np.float32).reshape(1, 2, 3)),
            warp2=warp2.reshape(1, 2, 3),
            n_det=np.array([n], dtype=np.uint16),
            n_cand=np.array([int((flags & CANDIDATA).astype(bool).sum())], dtype=np.uint16),
            n_emit=np.array([int((flags & EMITIDA).astype(bool).sum())], dtype=np.uint16),
            diff=np.array([diff], dtype=np.float32),
            campo_pts=_or_fill(raw.get("campo_pts"), 1, np.float16, (57, 3), nan=True, add_axis=True),
            campo_lin=_or_fill(raw.get("campo_lin"), 1, np.float16, (23, 2, 3), nan=True, add_axis=True),
            ball_xyxy=ball_xyxy.reshape(1, 4), ball_conf=np.array([ball_conf], dtype=np.float32),
        )
        self._buffered += 1
        self.n_frames += 1
        self.n_det += n
        if self._buffered >= self.part_frames:
            self.flush()

    def flush(self) -> None:
        if not self._buffered:
            return
        arrays: dict[str, np.ndarray] = {}
        for prefix, buf in (("det", self._det), ("weak", self._weak), ("frame", self._frame)):
            for k, parts in buf.items():
                arrays[f"{prefix}.{k}"] = np.concatenate(parts)
        fr = arrays["frame.frame_idx"]
        meta = {"esquema": ESQUEMA, "code": self.code, "stride": self.stride, "parte": self.part,
                "frames": [int(fr[0]), int(fr[-1])], "n_frames": int(len(fr)), "n_det": int(len(arrays["det.frame_idx"]))}
        arrays["meta"] = np.array(json.dumps(meta))
        path = self.out_dir / f"part_{self.part:05d}.npz"
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
        os.replace(tmp, path)
        self.parts_written.append(meta)
        logger.info("volcado: %s (fotogramas %d-%d, %d filas)", path.name, fr[0], fr[-1], meta["n_det"])
        self.part += 1
        self._reset_buffers()

    def close(self) -> None:
        self.flush()


def _or_fill(v, n: int, dtype, shape: tuple = (), nan: bool = False, add_axis: bool = False) -> np.ndarray:
    """``v`` como array de ``dtype`` o, si falta, relleno de ceros (o NaN) con la forma ``(n, *shape)``."""
    if v is None:
        return np.full((n, *shape), np.nan if nan else 0, dtype=dtype)
    a = np.asarray(v, dtype=dtype)
    return a.reshape(1, *a.shape) if add_axis else a.reshape(n, *shape)


# --------------------------------------------------------------------------- #
#  Lector
# --------------------------------------------------------------------------- #

def part_paths(dump_dir: Path | str) -> list[Path]:
    return sorted(Path(dump_dir).glob("part_*.npz"))


def read_manifest(dump_dir: Path | str) -> dict:
    p = Path(dump_dir) / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else {}


def part_meta(path: Path) -> dict:
    with np.load(path) as z:
        return json.loads(str(z["meta"]))


def load(dump_dir: Path | str, block: str = "det", columns: Optional[Iterable[str]] = None,
         allow_mixed_code: bool = False) -> dict[str, np.ndarray]:
    """Columnas de un bloque (``det``, ``weak``, ``frame``, ``team``) concatenadas en orden de parte. Solo lee del disco
    las columnas pedidas. Se niega a mezclar partes hechas con código distinto."""
    paths = part_paths(dump_dir) if block != "team" else sorted(Path(dump_dir).glob("team_*.npz"))
    if not paths:
        raise FileNotFoundError(f"no hay partes de '{block}' en {dump_dir}")
    out: dict[str, list[np.ndarray]] = {}
    codes = set()
    for p in paths:
        with np.load(p) as z:
            codes.add(json.loads(str(z["meta"])).get("code", ""))
            keys = [k[len(block) + 1:] for k in z.files if k.startswith(block + ".")]
            for k in (keys if columns is None else columns):
                out.setdefault(k, []).append(z[f"{block}.{k}"])
    if len(codes) > 1 and not allow_mixed_code:
        raise RuntimeError(f"{dump_dir}: partes hechas con código distinto ({len(codes)} hashes)")
    return {k: np.concatenate(v) for k, v in out.items()}


def frame_slices(frame_idx: np.ndarray) -> dict[int, slice]:
    """frame_idx (ordenado por fotograma, como en el volcado) -> rebanada de sus filas."""
    if len(frame_idx) == 0:
        return {}
    cut = np.flatnonzero(np.diff(frame_idx)) + 1
    starts = np.concatenate([[0], cut]); ends = np.concatenate([cut, [len(frame_idx)]])
    return {int(frame_idx[a]): slice(int(a), int(b)) for a, b in zip(starts, ends)}


# --------------------------------------------------------------------------- #
#  Repetición del tracker
# --------------------------------------------------------------------------- #

class _StoredFeatEncoder:
    """Codificador de BoT-SORT que devuelve los rasgos guardados. Con ``feats`` en ``update``, ultralytics le entrega
    en ``img`` el subconjunto de rasgos (``_input_for``); una fila de ceros es un recorte sin rasgo."""

    def __call__(self, img: np.ndarray, dets: np.ndarray) -> list[Optional[np.ndarray]]:
        return [f if np.any(f) else None for f in np.asarray(img, dtype=np.float32)]


class _StoredGMC:
    """GMC que devuelve la afín guardada del fotograma en curso."""

    method = "stored"

    def __init__(self) -> None:
        self.next = np.eye(2, 3)

    def apply(self, raw_frame, detections=None) -> np.ndarray:
        return self.next

    def reset_params(self) -> None:
        pass


def _tracking_config(manifest: dict, overrides: Optional[dict] = None):
    from config import TrackingConfig

    base = TrackingConfig()
    vals = {k: v for k, v in (manifest.get("tracking") or {}).items() if hasattr(base, k)}
    if "reid_osnet_weights_path" in vals:
        vals["reid_osnet_weights_path"] = Path(vals["reid_osnet_weights_path"])
    cfg = replace(base, **vals)
    return replace(cfg, **(overrides or {}))


def replay(dump_dir: Path | str, out_path: Optional[Path | str] = None, every: int = 1,
           lost_track_buffer: Optional[int] = None, overrides: Optional[dict] = None,
           fps: Optional[float] = None) -> list[dict]:
    """Rehace los registros de ``tracks.jsonl`` desde el volcado con un BoT-SORT cuyo codificador y cuya GMC devuelven
    lo guardado. Sin vídeo ni GPU.

    Args:
        every: 1 = los fotogramas del volcado; 2 = uno de cada dos (pares), con ``warp2``: solo desde un volcado a paso 1.
        lost_track_buffer / overrides: cambios sobre la configuración del tracker del manifiesto.
        fps: si el manifiesto no lo trae.

    El balón es el resuelto en línea (``StaticBallFilter`` depende solo de las detecciones de balón). Un proceso, un
    tracker a la vez: no se comparten objetos entre repeticiones.
    """
    import supervision as sv

    from core.tracking import PlayerTracker

    dump_dir = Path(dump_dir)
    m = read_manifest(dump_dir)
    ov = dict(overrides or {})
    if lost_track_buffer is not None:
        ov["lost_track_buffer"] = lost_track_buffer
    cfg = _tracking_config(m, ov)
    fps = fps or float(m.get("video", {}).get("fps") or 25.0)
    stride = int(m.get("stride", 1))
    if every not in (1, 2):
        raise ValueError("every: solo 1 o 2 (el paso 2 usa warp2, volcado a paso 1)")
    if every == 2 and stride != 1:
        raise ValueError("every=2 pide un volcado a paso 1 (warp2)")
    maps = m.get("class_maps", {})
    role_map = {int(k): v for k, v in maps.get("role", {}).items()}
    jn_map = {int(k): v for k, v in maps.get("jersey", {}).items()}
    with_reid = cfg.reid not in (None, "", "none")

    pt = PlayerTracker.from_config(None, replace(cfg, reid="none", frame_rate=cfg.frame_rate or round(fps)))
    bt = pt.tracker
    if with_reid:  # lo mismo que BotSortTracker.__init__ con embedder, pero con los rasgos guardados
        bt._impl.args.with_reid = True
        bt._impl.args.model = "external"
        bt._impl.encoder = _StoredFeatEncoder()
        bt.with_reid = True
    gmc = None
    if cfg.gmc_method not in (None, "", "none"):
        gmc = _StoredGMC()
        bt._impl.gmc = gmc

    cols = ["frame_idx", "xyxy", "conf", "class_id", "role_id", "jn_id"] + (["reid"] if with_reid else [])
    det = load(dump_dir, "det", cols)
    fr = load(dump_dir, "frame", ["frame_idx", "ts", "warp", "warp2", "ball_xyxy", "ball_conf"])
    rows = frame_slices(det["frame_idx"])
    dummy = np.zeros((2, 2, 3), dtype=np.uint8)  # la GMC guardada no mira la imagen; no puede ser None
    records: list[dict] = []
    for k in range(len(fr["frame_idx"])):
        f = int(fr["frame_idx"][k])
        if every == 2 and f % 2:
            continue
        if gmc is not None:
            w = fr["warp2" if every == 2 else "warp"][k]
            gmc.next = w.astype(np.float64) if np.all(np.isfinite(w)) else np.eye(2, 3)
        sl = rows.get(f, slice(0, 0))
        n = sl.stop - sl.start
        dets = sv.Detections(xyxy=det["xyxy"][sl].astype(np.float64).reshape(n, 4),
                             confidence=det["conf"][sl].astype(np.float64),
                             class_id=det["class_id"][sl].astype(int))
        dets.data["role"] = np.asarray([role_map.get(int(r), "other") for r in det["role_id"][sl]], dtype=object)
        dets.data["jersey"] = np.asarray([_jersey(jn_map, j) for j in det["jn_id"][sl]], dtype=object)
        if with_reid:
            dets.data["reid"] = det["reid"][sl].astype(np.float32)
        persons = pt._filter_persons(dets, pt.track_low_threshold)
        persons = bt.update(persons, dummy, feats_key="reid" if with_reid else None)
        tracks = []
        for i in range(len(persons)):
            jersey = persons.data["jersey"][i]
            tracks.append({
                "tracker_id": int(persons.tracker_id[i]),
                "xyxy": [float(v) for v in persons.xyxy[i]],
                "anchor_xy": list(PlayerTracker._bottom_center(persons.xyxy[i])),
                "confidence": float(persons.confidence[i]),
                "class_id": int(persons.class_id[i]),
                "role": str(persons.data["role"][i]),
                "jersey": int(jersey) if jersey is not None else None,
            })
        ball = None
        bx = fr["ball_xyxy"][k]
        if np.all(np.isfinite(bx)):
            x1, y1, x2, y2 = (float(v) for v in bx)
            ball = {"xyxy": [x1, y1, x2, y2], "center_xy": [(x1 + x2) / 2, (y1 + y2) / 2],
                    "confidence": float(fr["ball_conf"][k])}
        records.append({"frame_idx": f, "timestamp_s": round(float(fr["ts"][k]), 3), "tracks": tracks, "ball": ball})
    if out_path is not None:
        out_path = Path(out_path)
        tmp = out_path.with_name(out_path.name + ".tmp")
        with open(tmp, "w") as fh:
            for r in records:
                fh.write(json.dumps(r) + "\n")
        os.replace(tmp, out_path)
    return records


def _jersey(jn_map: dict[int, object], j) -> Optional[int]:
    v = jn_map.get(int(j))
    return int(v) if v is not None else None


# --------------------------------------------------------------------------- #
#  Comparación de dos pasadas
# --------------------------------------------------------------------------- #

def iter_jsonl(path: Path | str) -> Iterator[dict]:
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _rows(records: Iterable[dict], frames: Optional[set[int]] = None) -> dict[tuple, int]:
    """(frame_idx, caja redondeada a 0,01 px) -> tracker_id de las emitidas."""
    out: dict[tuple, int] = {}
    for r in records:
        f = int(r["frame_idx"])
        if frames is not None and f not in frames:
            continue
        for t in r["tracks"]:
            out[(f, *(round(float(v), 2) for v in t["xyxy"]))] = int(t["tracker_id"])
    return out


def comparar_particiones(a: Iterable[dict], b: Iterable[dict], frames: Optional[set[int]] = None) -> dict:
    """Coincidencia de la partición en tracklets entre dos pasadas (registros de ``tracks.jsonl``).

    Empareja las filas emitidas por (fotograma, caja) y los ids uno a uno por co-ocurrencia (voraz, de más a menos
    filas compartidas). Devuelve la fracción de filas de ``a`` con fila igual en ``b`` y el id emparejado, las filas
    que solo están en una pasada y el primer fotograma en que algo diverge."""
    ra, rb = _rows(a, frames), _rows(b, frames)
    common = ra.keys() & rb.keys()
    co: dict[tuple[int, int], int] = {}
    for k in common:
        co[(ra[k], rb[k])] = co.get((ra[k], rb[k]), 0) + 1
    used_a: set[int] = set(); used_b: set[int] = set(); match: dict[int, int] = {}
    for (ia, ib), _ in sorted(co.items(), key=lambda kv: -kv[1]):
        if ia not in used_a and ib not in used_b:
            match[ia] = ib; used_a.add(ia); used_b.add(ib)
    ok = [k for k in common if match.get(ra[k]) == rb[k]]
    bad = sorted({k[0] for k in common if match.get(ra[k]) != rb[k]}
                 | {k[0] for k in ra.keys() - rb.keys()} | {k[0] for k in rb.keys() - ra.keys()})
    n = max(len(ra), 1)
    return {"filas_a": len(ra), "filas_b": len(rb), "comunes": len(common), "coinciden": len(ok),
            "frac": len(ok) / n, "solo_a": len(ra.keys() - rb.keys()), "solo_b": len(rb.keys() - ra.keys()),
            "ids_a": len({v for v in ra.values()}), "ids_b": len({v for v in rb.values()}),
            "primera_divergencia": bad[0] if bad else None}
