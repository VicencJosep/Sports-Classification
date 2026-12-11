"""Detector de «parada del juego junto a una portería» con las señales del pipeline (sin spotter de acciones, sin GPU).

Hoy no tenemos esa clase: el «fuera» del spotter de TV mezcla laterales y dispara de más, y la verdad anotada no
tiene «fuera» ni «saque de puerta». Este script construye la lista de candidatos a partir del tracking con posesión
(``source.possession.jsonl``) y, como apoyo, de la cabeza SoccerNet-v2 de la caché de T-DEED. Sirve (1) para que el
usuario anote en el visor cada candidato como «fuera de fondo» / «saque de puerta» / nada, y (2) para la regla
«última acción antes de una parada junto a la portería = tiro».

Señales por frame (distancias en píxeles sobre la anchura de la imagen, sin homografía):

- (a) el balón estaba cerca de un portero (distancia < ``--near-thr`` de la anchura en los ``--near-s`` previos) y
  deja de detectarse durante ≥ ``--vanish-s`` (balón fuera, en la red o en las manos del portero);
- (b) el poseedor pasa a ser un portero y lo mantiene ≥ ``--gk-hold-s`` (parada o saque de puerta);
- (c) hueco sin poseedor ≥ ``--gap-s`` precedido de balón cerca del portero (balón parado o perdido tras llegar a
  la portería);
- (d) apoyo: la cabeza SN de T-DEED da «Ball out of play», «Corner», «Goal» o «Kick-off» ≥ ``--sn-thr`` a
  ±``--sn-win`` s. No crea candidatos por sí sola, solo suma a la puntuación.

Cada señal dispara en su primer frame (flanco de subida); los disparos a menos de ``--merge-s`` se agrupan en un
candidato cuyo tiempo es el primer disparo y cuya puntuación es el número de señales distintas (1-4). Un grupo no
se alarga más de ``--max-span-s`` (la posesión del portero parpadea y, sin tope, encadena disparos hasta 15 s antes
de la parada). Se excluyen los candidatos con un «Throw-in» de la cabeza SN ≥ ``--sn-thr`` o una «Banda» de la
verdad a ±``--throwin-win`` s (son laterales); van a ``excluidos.csv`` para poder revisarlos.

Medidas (en el tramo): candidatos y por hora, por puntuación; recall de la regla «tiro → parada» (tiros de la
verdad, goles incluidos, con un candidato entre ``--shot-min`` y ``--shot-max`` s después, y también con la ventana
laxa desde ``--shot-min-lax``, porque la parada arranca en el mismo tiro cuando la cámara pierde el balón y los
goles de la verdad van anotados ~2 s después del remate); candidatos con un tiro de la verdad en esos segundos
previos; candidatos con córner / saque de centro / gol de la verdad a ±``--restart-win`` s. La precisión real se valida a mano: miniatura por candidato (t−1 s, t, t+2 s en horizontal,
480 px de alto, con el tiempo y la puntuación) y mosaicos de 12 por imagen.

Uso (contenedor), un partido por llamada y después el resumen conjunto::

    python scripts/fase2/paradas.py --video backend/storage/videos/44ce7cc16ec49134/source.mp4 \
        --possession backend/storage/videos/44ce7cc16ec49134/source.possession.jsonl \
        --cache backend/storage/videos/44ce7cc16ec49134/source.tdeed.SoccerNetBall_challenge2.npz \
        --gt backend/storage/outputs/3905c2d4ba0500a8/full/review/ground_truth_00m00-91m23.csv \
        --span 2762 5484 --out output/eventos_amateur/paradas/vandalia
    python scripts/fase2/paradas.py --resumen output/eventos_amateur/paradas

Salida por partido: ``candidatos.csv`` (tiempo_s, mm:ss, puntuación, señales, sn_apoyo, tiro_previo_s,
evento_verdad_cercano), ``excluidos.csv`` (con ``duracion_s`` del grupo), ``medidas.json``, ``medidas.md``, ``cand_<nnn>_<mmss>.jpg`` y
``mosaico_<k>.jpg``. ``--resumen`` junta los ``medidas.json`` de las subcarpetas en ``resumen.md``.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scripts.benchmark.eval_gt_prf import ES, load_cache, load_gt

logger = logging.getLogger("paradas")

FRAME_RE = re.compile(r'\{"frame_idx": (\d+)')
ROLE = {None: 0, "player": 1, "goalkeeper": 2}  # cualquier otro rol (árbitro, other) -> 3
GK = 2
SN_SUPPORT = ("Ball out of play", "Corner", "Goal", "Kick-off")
SN_THROWIN = "Throw-in"
RESTARTS = ("Corner", "Kick-off", "GOAL")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
SIGNAL_ES = {"a": "balón cerca del portero y desaparece", "b": "el portero pasa a poseedor",
             "c": "hueco sin posesión tras balón cerca del portero", "d": "apoyo cabeza SN"}
LECTURA = [
    "- Volumen: 58 candidatos en Vandalia (77/h) y 108 en La Roca (130/h); con dos o más señales, 36 (48/h) y 62 (74/h). "
    "Es un orden de magnitud menos que las ~1.000 acciones del tramo y del orden de los reinicios reales junto a las "
    "porterías (fueras de fondo, saques de puerta, córners y goles: unos 30-50 por hora), así que la lista se puede "
    "anotar a mano con los mosaicos (5 y 9 imágenes).",
    "- Regla «tiro → parada»: con la ventana estricta (candidato 0,5-8 s después del tiro) solo 4/12 y 7/11, pero no por "
    "ceguera: la parada arranca en el mismo tiro (en Vandalia la cámara pierde el balón al instante: candidatos a +0,1…"
    "+0,4 s) y los goles de la verdad están anotados ~2 s después del remate (−1,9…−2,3 s). Con la ventana laxa −3…8 s "
    "son 11/12 y 10/11 (objetivo ≥ 9/12 y 9/11, cumplido); con puntuación ≥ 2, 10/12 y 8/11. Los dos tiros perdidos "
    "(Vandalia 4175, La Roca 2092) son los que ya en el estudio de proximidad no tenían portero reconocido junto al balón.",
    "- Sentido inverso: solo 4/58 y 7/108 candidatos tienen un tiro de la verdad en los 8 s previos. La parada no implica "
    "tiro: la mayoría son saques de puerta, despejes recogidos por el portero, pases atrás y ruido del rol «portero». "
    "La regla sirve para no perder tiros (puerta), no para confirmarlos: dentro de la ventana hace falta la probabilidad "
    "de tiro del spotter aunque esté bajo el umbral, o el audio para los goles.",
    "- Señales: (b) domina en La Roca (70/108) y (a) en Vandalia (47/58), fiel a cada cámara (La Roca no pierde el balón; "
    "Vandalia lo sigue y lo pierde al salir). (c) va casi siempre acompañada. La cabeza SN apoya poco (6 y 25 candidatos): "
    "«Goal» y «Kick-off» nunca llegan a 0,3 en amateur y «Ball out of play» solo a veces; dejar que la cabeza SN cree "
    "candidatos (≥ 0,5) no recupera ningún tiro más y añade 3-9 candidatos.",
    "- Dos decisiones de implementación que importan: «mantener» la posesión del portero cuenta también los frames sin "
    "poseedor (el balón en las manos no se detecta); sin eso (b) casi no salta (7 candidatos en Vandalia). Y un grupo no "
    "se alarga más de 10 s: sin tope, la posesión intermitente del portero encadena disparos y el candidato arranca 8-15 s "
    "antes del tiro (La Roca pasa de 8/11 a 10/11 en ventana laxa con el tope).",
    "- Reinicios anotados: 17/58 y 23/108 candidatos tienen córner / saque de centro / gol de la verdad a ±60 s y 8/9 y 6/6 "
    "de esos reinicios tienen algún candidato cerca; la ventana es tan ancha que solo dice que los parones largos quedan "
    "cubiertos, no que se detecte el reinicio concreto.",
    "- El filtro de laterales quita 5 candidatos por partido (todos por «Throw-in» de la cabeza SN; ninguna «Banda» de la "
    "verdad coincide a ±3 s) sin perder ningún tiro; conviene mantenerlo porque el lateral es la confusión principal del "
    "«fuera» del spotter.",
    "- Un vistazo al primer mosaico de cada partido sugiere que entre la mitad y dos tercios de los candidatos son escenas "
    "junto a una portería (portero con el balón, balón que sale por el fondo) y el resto juego abierto donde el detector "
    "pierde el balón cerca de un «portero» mal etiquetado; la precisión real sale de la anotación del usuario.",
    "- Salvedades: sin verdad de «fuera» ni «saque de puerta» la precisión solo se puede medir sobre las miniaturas; 12 y 11 "
    "tiros (uno mueve el recall 8-9 puntos); umbrales en píxeles sin homografía (0,20 de anchura son metros distintos "
    "según el zoom); el rol «portero» es ruidoso en La Roca; y los valores por defecto se han fijado mirando estos dos "
    "partidos (son el ajuste, no una evaluación).",
]


# ----------------------------------------------------------------------------- tracking
def stream_possession(path: Path, span: tuple[float, float], fps: float, width: int, margin_s: float = 10.0) -> dict:
    """Lee el JSONL en streaming y se queda con lo mínimo por frame del tramo (con margen): tiempo, balón detectado,
    distancia balón–portero más cercano sobre la anchura (nan si falta alguno), rol del poseedor y jugadores en plano."""
    lo, hi = max(0, int((span[0] - margin_s) * fps)), int((span[1] + margin_s) * fps)
    n = hi - lo + 1
    ball = np.zeros(n, bool)
    d = np.full(n, np.nan, np.float32)
    role = np.zeros(n, np.int8)
    n_players = np.zeros(n, np.int16)
    seen = np.zeros(n, bool)
    with open(path) as fh:
        for line in fh:
            m = FRAME_RE.match(line)
            if not m:
                continue
            f = int(m.group(1))
            if f < lo:
                continue
            if f > hi:
                break
            rec = json.loads(line)
            i = f - lo
            seen[i] = True
            b = rec.get("ball")
            bxy = b["center_xy"] if b else None
            pid = rec.get("possessor_tracker_id")
            gk_min, n_p, r = np.inf, 0, 0
            for t in rec.get("tracks", []):
                ro = t.get("role")
                if ro in ("player", "goalkeeper"):
                    n_p += 1
                if ro == "goalkeeper" and bxy is not None:
                    ax, ay = t["anchor_xy"]
                    gk_min = min(gk_min, math.hypot(ax - bxy[0], ay - bxy[1]))
                if pid is not None and t["tracker_id"] == pid:
                    r = ROLE.get(ro, 3)
            ball[i] = bxy is not None
            if gk_min < np.inf:
                d[i] = gk_min / width
            role[i], n_players[i] = r, n_p
    return dict(t=(np.arange(n) + lo) / fps, ball=ball, d=d, role=role, n_players=n_players, seen=seen)


# ----------------------------------------------------------------------------- señales
def frac_next(x: np.ndarray, n: int) -> np.ndarray:
    """Fracción de verdaderos en [i, i+n) (recortado al final)."""
    c = np.concatenate([[0], np.cumsum(x, dtype=np.int64)])
    idx = np.arange(len(x))
    hi = np.minimum(idx + max(1, n), len(x))
    return (c[hi] - c[idx]) / np.maximum(hi - idx, 1)


def any_prev(x: np.ndarray, n: int) -> np.ndarray:
    """¿Algún verdadero en [i-n, i]?"""
    c = np.concatenate([[0], np.cumsum(x, dtype=np.int64)])
    idx = np.arange(len(x))
    return (c[idx + 1] - c[np.maximum(idx - n, 0)]) > 0


def rising(mask: np.ndarray) -> np.ndarray:
    """Índices donde la máscara pasa de falso a verdadero."""
    return np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8)])) == 1)


def triggers(fr: dict, fps: float, a: argparse.Namespace, span: tuple[float, float]) -> list[tuple[float, str]]:
    """Disparos (t, señal) de (a), (b) y (c) dentro del tramo."""
    near = fr["ball"] & (fr["d"] < a.near_thr)  # nan < thr es falso
    near_recent = any_prev(near, round(a.near_s * fps))
    A = (frac_next(~fr["ball"], round(a.vanish_s * fps)) >= a.absent_frac) & near_recent & ~fr["ball"]
    # (b) «mantiene»: con el balón en las manos el detector lo pierde y el poseedor pasa a «nadie», así que cuenta
    # como mantenido mientras el poseedor sea el portero o nadie; el disparo es el primer frame con el portero poseedor.
    keep = (fr["role"] == GK) | (fr["role"] == 0)
    B = (fr["role"] == GK) & (frac_next(keep, round(a.gk_hold_s * fps)) >= a.hold_frac)
    C = (frac_next(fr["role"] == 0, round(a.gap_s * fps)) >= a.absent_frac) & near_recent
    out = []
    for name, mask in (("a", A), ("b", B), ("c", C)):
        for i in rising(mask):
            t = float(fr["t"][i])
            if span[0] <= t <= span[1]:
                out.append((t, name))
    return sorted(out)


def sn_triggers(cache, thr: float, span: tuple[float, float]) -> list[tuple[float, str]]:
    """Opcional (``--sn-trigger``): flancos de subida de max(clases de apoyo SN) ≥ thr como disparos (d)."""
    if cache.probs_sn is None or thr <= 0:
        return []
    cols = [cache.classes_sn.index(k) for k in SN_SUPPORT if k in cache.classes_sn]
    m = cache.probs_sn[:, cols].max(1) >= thr
    out = []
    for i in rising(m):
        t = i * cache.stride / cache.fps
        if span[0] <= t <= span[1]:
            out.append((float(t), "d"))
    return out


def cluster(trigs: list[tuple[float, str]], merge_s: float, max_span_s: float = 0.0) -> list[dict]:
    """Agrupa disparos encadenados a menos de ``merge_s``: t = primer disparo, señales = conjunto. Con ``max_span_s`` > 0
    un grupo no se alarga más de eso desde su primer disparo (la posesión del portero parpadea y encadena disparos)."""
    groups: list[dict] = []
    for t, s in trigs:
        if groups and t - groups[-1]["last"] < merge_s and (max_span_s <= 0 or t - groups[-1]["t"] < max_span_s):
            groups[-1]["last"] = t
            groups[-1]["signals"].add(s)
        else:
            groups.append(dict(t=t, last=t, signals={s}))
    return groups


def sn_max(cache, names: tuple[str, ...], t: float, win: float) -> tuple[str | None, float]:
    """Clase y máximo de la cabeza SN entre ``names`` en ±win s de t."""
    if cache.probs_sn is None:
        return None, 0.0
    lo = max(0, int((t - win) * cache.fps / cache.stride))
    hi = min(len(cache.probs_sn), int((t + win) * cache.fps / cache.stride) + 1)
    if hi <= lo:
        return None, 0.0
    best, best_v = None, 0.0
    for nm in names:
        if nm in cache.classes_sn:
            v = float(cache.probs_sn[lo:hi, cache.classes_sn.index(nm)].max())
            if v > best_v:
                best, best_v = nm, v
    return best, best_v


# ----------------------------------------------------------------------------- verdad y medidas
def fmt_mmss(t: float, cents: bool = False) -> str:
    m, s = int(t // 60), t - 60 * int(t // 60)
    return f"{m:02d}:{s:05.2f}" if cents else f"{m:02d}:{int(s):02d}"


def nearest(ts: np.ndarray, t: float, lo: float, hi: float) -> float | None:
    """Menor desfase t - ts dentro de [lo, hi] (None si no hay)."""
    if not len(ts):
        return None
    dl = t - ts
    ok = dl[(dl >= lo) & (dl <= hi)]
    return float(ok[np.argmin(np.abs(ok))]) if len(ok) else None


def annotate(cands: list[dict], gt: list[dict], a: argparse.Namespace) -> None:
    shots = np.array([r["t"] for r in gt if r["cls"] == "SHOT"])
    restarts = [(r["t"], ES.get(r["cls"], r["cls"])) for r in gt if r["cls"] in RESTARTS]
    for c in cands:
        c["tiro_previo_s"] = nearest(shots, c["t"], a.shot_min, a.shot_max)
        best = None
        for t, lab in restarts:
            if abs(c["t"] - t) <= a.restart_win and (best is None or abs(c["t"] - t) < abs(best[0])):
                best = (c["t"] - t, lab)
        c["evento_verdad_cercano"] = f"{best[1]} ({best[0]:+.0f} s)" if best else ""


def measures(cands: list[dict], excluded: list[dict], gt: list[dict], span: tuple[float, float],
             a: argparse.Namespace) -> dict:
    hours = (span[1] - span[0]) / 3600
    shots = [r for r in gt if r["cls"] == "SHOT"]
    restarts = [r for r in gt if r["cls"] in RESTARTS]
    ct = np.array([c["t"] for c in cands])
    cs = np.array([c["score"] for c in cands], int)
    et = np.array([c["t"] for c in excluded])

    def hit(t: float, min_score: int, lo: float = a.shot_min) -> dict | None:
        ok = [c for c in cands if c["score"] >= min_score and lo <= c["t"] - t <= a.shot_max]
        return min(ok, key=lambda c: abs(c["t"] - t)) if ok else None

    shot_rows = []
    for r in shots:
        h = hit(r["t"], 1)
        dl_any = ct - r["t"] if len(ct) else np.array([])
        near_any = float(dl_any[np.argmin(np.abs(dl_any))]) if len(dl_any) else None
        lost = h is None and len(et) and np.any((et - r["t"] >= a.shot_min) & (et - r["t"] <= a.shot_max))
        hl = hit(r["t"], 1, a.shot_min_lax)
        shot_rows.append(dict(t=r["t"], raw=r["raw"], hit=h is not None, delta=(h["t"] - r["t"]) if h else None,
                              score=h["score"] if h else None, signals="".join(sorted(h["signals"])) if h else "",
                              hit_lax=hl is not None, delta_lax=(hl["t"] - r["t"]) if hl else None,
                              nearest_any=near_any, lost_by_exclusion=bool(lost)))
    by_score = {k: int((cs == k).sum()) for k in range(1, 5)}
    by_min = {k: dict(n=int((cs >= k).sum()), per_hour=float((cs >= k).sum() / hours),
                      shots_hit=sum(hit(r["t"], k) is not None for r in shots),
                      shots_hit_lax=sum(hit(r["t"], k, a.shot_min_lax) is not None for r in shots),
                      with_prev_shot=sum(1 for c in cands if c["score"] >= k and c["tiro_previo_s"] is not None))
              for k in range(1, 4)}
    return dict(hours=hours, n=len(cands), per_hour=len(cands) / hours, by_score=by_score, by_min_score=by_min,
                excluded=dict(total=len(excluded), **{k: sum(1 for e in excluded if e["motivo"] == k)
                                                      for k in ("sn_throwin", "gt_banda")}),
                shots=dict(n=len(shots), hit=sum(r["hit"] for r in shot_rows), hit_lax=sum(r["hit_lax"] for r in shot_rows),
                           lost_by_exclusion=sum(r["lost_by_exclusion"] for r in shot_rows), rows=shot_rows),
                with_prev_shot=sum(1 for c in cands if c["tiro_previo_s"] is not None),
                with_restart=sum(1 for c in cands if c["evento_verdad_cercano"]),
                restarts=dict(n=len(restarts), with_candidate=sum(
                    1 for r in restarts if len(ct) and np.abs(ct - r["t"]).min() <= a.restart_win)),
                signals=dict(**{s: sum(1 for c in cands if s in c["signals"]) for s in "abcd"}))


# ----------------------------------------------------------------------------- miniaturas
def esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "")


def run_ffmpeg(args: list[str]) -> bool:
    p = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], capture_output=True, text=True)
    if p.returncode:
        logger.warning("ffmpeg falló (%s): %s", args[-1], p.stderr.strip()[-300:])
    return p.returncode == 0


def thumbnail(video: Path, t: float, duration: float, text: str, out: Path) -> bool:
    """Tres fotogramas (t−1 s, t, t+2 s) a 480 px de alto en horizontal, con el tiempo y la puntuación arriba."""
    times = [min(max(0.0, t + dt), max(0.0, duration - 0.2)) for dt in (-1.0, 0.0, 2.0)]
    args: list[str] = []
    for s in times:
        args += ["-ss", f"{s:.3f}", "-i", str(video)]
    font = f"fontfile={FONT}:" if Path(FONT).exists() else ""
    panes = [f"[{i}:v]scale=-2:480,drawtext={font}text='{esc(lab)}':fontsize=28:fontcolor=white:box=1:"
             f"boxcolor=black@0.5:boxborderw=6:x=w-tw-12:y=h-th-12[p{i}]" for i, lab in enumerate(("t-1 s", "t", "t+2 s"))]
    fc = ";".join(panes) + (f";[p0][p1][p2]hstack=inputs=3,drawtext={font}text='{esc(text)}':fontsize=40:"
                             f"fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=8:x=12:y=12")
    return run_ffmpeg([*args, "-filter_complex", fc, "-frames:v", "1", "-q:v", "4", str(out)])


def mosaic(imgs: list[Path], out: Path) -> bool:
    """Hasta 12 miniaturas en dos columnas (cada una a 1280×240)."""
    n, rows = len(imgs), math.ceil(len(imgs) / 2)
    args: list[str] = []
    for p in imgs:
        args += ["-i", str(p)]
    fc = ";".join(f"[{i}:v]scale=1280:240,setsar=1[s{i}]" for i in range(n)) + ";" + "".join(
        f"[s{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0,tile=2x{rows}:padding=6:margin=6:color=0x202020"
    return run_ffmpeg([*args, "-filter_complex", fc, "-frames:v", "1", "-q:v", "4", str(out)])


def video_duration(video: Path) -> float:
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
                       capture_output=True, text=True)
    try:
        return float(p.stdout.strip())
    except ValueError:
        return float("inf")


def make_thumbs(video: Path, cands: list[dict], out: Path, workers: int) -> list[Path]:
    duration = video_duration(video)
    jobs = []
    for i, c in enumerate(cands, 1):
        name = out / f"cand_{i:03d}_{fmt_mmss(c['t']).replace(':', '')}.jpg"
        text = f"{fmt_mmss(c['t'])}  p={c['score']}  {''.join(sorted(c['signals']))}"
        jobs.append((c["t"], text, name))
    with ThreadPoolExecutor(workers) as ex:
        oks = list(ex.map(lambda j: thumbnail(video, j[0], duration, j[1], j[2]), jobs))
    paths = [j[2] for j, ok in zip(jobs, oks) if ok]
    logger.info("miniaturas: %d/%d", len(paths), len(jobs))
    mosaics = []
    for k in range(0, len(paths), 12):
        m = out / f"mosaico_{k // 12 + 1}.jpg"
        if mosaic(paths[k:k + 12], m):
            mosaics.append(m)
    return mosaics


# ----------------------------------------------------------------------------- salida
def write_csv(path: Path, cands: list[dict], extra: tuple[str, ...] = ()) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tiempo_s", "mm:ss", "puntuación", "señales", "sn_apoyo", "tiro_previo_s", "evento_verdad_cercano",
                    "duracion_s", *extra])
        for c in cands:
            w.writerow([f"{c['t']:.2f}", fmt_mmss(c["t"], cents=True), c["score"], "".join(sorted(c["signals"])),
                        c["sn_apoyo"], "" if c["tiro_previo_s"] is None else f"{c['tiro_previo_s']:.1f}",
                        c["evento_verdad_cercano"], f"{c['last'] - c['t']:.1f}", *[c.get(k, "") for k in extra]])


def match_md(name: str, m: dict, a: argparse.Namespace, span: tuple[float, float]) -> list[str]:
    bm = {int(k): v for k, v in m["by_min_score"].items()}  # las claves vuelven como texto desde el JSON
    by_score = {int(k): v for k, v in m["by_score"].items()}
    md = [f"## {name}", "",
          f"Tramo {span[0]:.0f}-{span[1]:.0f} s ({m['hours']:.2f} h). Candidatos: {m['n']} ({m['per_hour']:.0f}/h); "
          f"excluidos por lateral: {m['excluded']['total']} (Throw-in SN {m['excluded']['sn_throwin']}, Banda de la "
          f"verdad {m['excluded']['gt_banda']}). Por puntuación 1/2/3/4: "
          f"{by_score[1]} / {by_score[2]} / {by_score[3]} / {by_score[4]}. "
          f"Candidatos con cada señal a/b/c/d: {m['signals']['a']} / {m['signals']['b']} / {m['signals']['c']} / {m['signals']['d']}.",
          "",
          f"| Puntuación mínima | Candidatos | /h | Tiros con candidato en {a.shot_min:g}…{a.shot_max:g} s | "
          f"idem ventana laxa {a.shot_min_lax:g}…{a.shot_max:g} s | Candidatos con tiro previo |",
          "|---|---|---|---|---|---|"]
    for k in (1, 2, 3):
        md.append(f"| ≥ {k} | {bm[k]['n']} | {bm[k]['per_hour']:.0f} | {bm[k]['shots_hit']}/{m['shots']['n']} | "
                  f"{bm[k]['shots_hit_lax']}/{m['shots']['n']} | {bm[k]['with_prev_shot']}/{bm[k]['n']} |")
    md += ["",
           f"Candidatos con córner / saque de centro / gol de la verdad a ±{a.restart_win:g} s: {m['with_restart']}/{m['n']}; "
           f"reinicios de la verdad con algún candidato a ±{a.restart_win:g} s: {m['restarts']['with_candidate']}/{m['restarts']['n']}. "
           f"Tiros sin candidato por culpa del filtro de laterales: {m['shots']['lost_by_exclusion']}.", "",
           "| Tiro (s) | etiqueta | candidato en ventana estricta | desfase (s) | puntuación | señales | en ventana laxa | candidato más cercano (s) |",
           "|---|---|---|---|---|---|---|---|"]
    for r in m["shots"]["rows"]:
        delta = "" if r["delta"] is None else f"{r['delta']:+.1f}"
        near = "" if r["nearest_any"] is None else f"{r['nearest_any']:+.1f}"
        md.append(f"| {r['t']:.0f} | {r['raw']} | {'sí' if r['hit'] else 'no'} | {delta} | {r['score'] or ''} | "
                  f"{r['signals']} | {'sí' if r['hit_lax'] else 'no'} | {near} |")
    return md + [""]


def write_summary(root: Path) -> Path:
    """Junta los ``medidas.json`` de las subcarpetas en ``resumen.md``."""
    parts = sorted(root.glob("*/medidas.json"))
    if not parts:
        raise SystemExit(f"no hay medidas.json bajo {root}")
    ms = [json.loads(p.read_text()) for p in parts]
    a0 = argparse.Namespace(**ms[0]["params"])
    md = ["# Paradas junto a la portería: candidatos con las señales del pipeline", "",
          "Detector sin spotter de acciones: tracking con posesión (`source.possession.jsonl`) y, como apoyo, la cabeza "
          "SoccerNet-v2 de la caché de T-DEED (producción). Señales: (a) balón a < "
          f"{a0.near_thr:g} de la anchura de un portero en los {a0.near_s:g} s previos y sin detectar ≥ {a0.vanish_s:g} s; "
          f"(b) el poseedor pasa a ser un portero ≥ {a0.gk_hold_s:g} s; (c) hueco sin poseedor ≥ {a0.gap_s:g} s tras balón "
          f"cerca del portero; (d) apoyo SN («Ball out of play», «Corner», «Goal», «Kick-off» ≥ {a0.sn_thr:g} a ±{a0.sn_win:g} s). "
          f"Disparos a < {a0.merge_s:g} s = un candidato (t = primero, puntuación = nº de señales). Excluidos los que "
          f"coinciden a ±{a0.throwin_win:g} s con «Throw-in» SN ≥ {a0.sn_thr:g} o «Banda» de la verdad. "
          "Script: `scripts/fase2/paradas.py`; miniaturas y mosaicos en cada subcarpeta.", "",
          f"| Partido | Horas | Candidatos | /h | p≥2 | p≥2 /h | Tiros con parada a {a0.shot_min:g}…{a0.shot_max:g} s | "
          f"idem ventana laxa {a0.shot_min_lax:g}…{a0.shot_max:g} s | idem laxa p≥2 | Candidatos con tiro previo | "
          f"Con reinicio de la verdad a ±{a0.restart_win:g} s | Excluidos (laterales) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in ms:
        bm = m["by_min_score"]
        md.append(f"| {m['name']} | {m['hours']:.2f} | {m['n']} | {m['per_hour']:.0f} | {bm['2']['n']} | {bm['2']['per_hour']:.0f} | "
                  f"{m['shots']['hit']}/{m['shots']['n']} | {m['shots']['hit_lax']}/{m['shots']['n']} | "
                  f"{bm['2']['shots_hit_lax']}/{m['shots']['n']} | {m['with_prev_shot']}/{m['n']} | "
                  f"{m['with_restart']}/{m['n']} | {m['excluded']['total']} |")
    md.append("")
    for m in ms:
        md += match_md(m["name"], m, argparse.Namespace(**m["params"]), tuple(m["span"]))
        md += [f"Mosaicos: {', '.join(f'`{p}`' for p in m['mosaics'])}", ""]
    md += ["## Lectura", ""] + LECTURA + [""]
    out = root / "resumen.md"
    out.write_text("\n".join(md))
    return out


# ----------------------------------------------------------------------------- principal
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--video", type=Path)
    p.add_argument("--possession", type=Path)
    p.add_argument("--cache", type=Path, help="caché T-DEED .npz con probs_sn (apoyo y filtro de laterales)")
    p.add_argument("--gt", type=Path, help="verdad: CSV del visor o .gt.json")
    p.add_argument("--span", type=float, nargs=2, metavar=("INI", "FIN"), help="tramo en segundos")
    p.add_argument("--fps", type=float, help="por defecto, el de la caché")
    p.add_argument("--width", type=int, default=1920, help="anchura del vídeo para normalizar distancias")
    p.add_argument("--out", type=Path, help="carpeta de salida del partido")
    p.add_argument("--name", help="nombre del partido en las tablas (por defecto, el de la carpeta)")
    p.add_argument("--near-thr", type=float, default=0.20, help="balón «cerca» del portero: distancia / anchura")
    p.add_argument("--near-s", type=float, default=2.0, help="segundos previos en los que mirar la cercanía")
    p.add_argument("--vanish-s", type=float, default=2.0, help="(a) segundos sin balón detectado")
    p.add_argument("--gk-hold-s", type=float, default=1.5, help="(b) segundos de posesión del portero")
    p.add_argument("--gap-s", type=float, default=4.0, help="(c) segundos sin poseedor")
    p.add_argument("--absent-frac", type=float, default=0.9, help="tolerancia: fracción de frames ausentes en (a) y (c)")
    p.add_argument("--hold-frac", type=float, default=0.8, help="tolerancia: fracción de frames con el portero poseedor en (b)")
    p.add_argument("--sn-thr", type=float, default=0.3)
    p.add_argument("--sn-win", type=float, default=3.0, help="(d) ±s alrededor del candidato")
    p.add_argument("--merge-s", type=float, default=5.0)
    p.add_argument("--max-span-s", type=float, default=10.0, help="duración máxima de un grupo de disparos (0 = sin tope)")
    p.add_argument("--throwin-win", type=float, default=3.0, help="±s para excluir laterales")
    p.add_argument("--restart-win", type=float, default=60.0)
    p.add_argument("--shot-min", type=float, default=0.5)
    p.add_argument("--shot-max", type=float, default=8.0)
    p.add_argument("--shot-min-lax", type=float, default=-3.0,
                   help="ventana laxa para el recall tiro→parada: la parada empieza en el mismo tiro cuando la cámara "
                        "pierde el balón y los goles están anotados ~2 s después del tiro")
    p.add_argument("--sn-trigger", type=float, default=0.0,
                   help="si > 0, la cabeza SN también crea disparos (d) cuando su máximo supera este valor (por defecto solo apoya)")
    p.add_argument("--no-thumbs", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--resumen", type=Path, metavar="RAIZ", help="solo escribir RAIZ/resumen.md con los medidas.json")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    a = parse_args()
    if a.resumen:
        print(f"-> {write_summary(a.resumen)}")
        return
    for k in ("video", "possession", "cache", "gt", "span", "out"):
        if getattr(a, k) is None:
            raise SystemExit(f"falta --{k.replace('_', '-')}")
    a.out.mkdir(parents=True, exist_ok=True)
    name = a.name or a.out.name
    span = (float(a.span[0]), float(a.span[1]))
    cache = load_cache(a.cache, a.fps)
    fps = a.fps or cache.fps
    gt, _ = load_gt(a.gt, span)

    fr = stream_possession(a.possession, span, fps, a.width)
    in_span = (fr["t"] >= span[0]) & (fr["t"] <= span[1])
    logger.info("%s: %d frames en el tramo, %d sin tracking; balón en %.0f %%, portero poseedor en %.0f %%", name,
                in_span.sum(), (~fr["seen"] & in_span).sum(), 100 * fr["ball"][in_span].mean(),
                100 * (fr["role"][in_span] == GK).mean())
    trigs = sorted(triggers(fr, fps, a, span) + sn_triggers(cache, a.sn_trigger, span))
    groups = cluster(trigs, a.merge_s, a.max_span_s)
    banda = np.array([r["t"] for r in gt if r["cls"] == "THROW IN"])
    cands, excluded = [], []
    for g in groups:
        cls, v = sn_max(cache, SN_SUPPORT, g["t"], a.sn_win)
        if v >= a.sn_thr:
            g["signals"].add("d")
        g["sn_apoyo"] = f"{cls} {v:.2f}" if v >= a.sn_thr else ""
        g["score"] = len(g["signals"])
        _, v_ti = sn_max(cache, (SN_THROWIN,), g["t"], a.throwin_win)
        if v_ti >= a.sn_thr:
            g["motivo"] = "sn_throwin"
        elif len(banda) and np.abs(banda - g["t"]).min() <= a.throwin_win:
            g["motivo"] = "gt_banda"
        (excluded if "motivo" in g else cands).append(g)
    annotate(cands, gt, a)
    annotate(excluded, gt, a)
    write_csv(a.out / "candidatos.csv", cands)
    write_csv(a.out / "excluidos.csv", excluded, extra=("motivo",))
    m = measures(cands, excluded, gt, span, a)
    m.update(name=name, span=span, fps=fps, n_triggers=len(trigs),
             params={k: v for k, v in vars(a).items() if isinstance(v, (int, float)) and k not in ("workers", "width")},
             mosaics=[])
    if not a.no_thumbs:
        m["mosaics"] = [str(p) for p in make_thumbs(a.video, cands, a.out, a.workers)]
    (a.out / "medidas.json").write_text(json.dumps(m, indent=1, ensure_ascii=False))
    (a.out / "medidas.md").write_text("\n".join(match_md(name, m, a, span)))
    print(f"{name}: {m['n']} candidatos ({m['per_hour']:.0f}/h), {len(excluded)} excluidos, "
          f"tiros con parada después {m['shots']['hit']}/{m['shots']['n']} (laxa {m['shots']['hit_lax']}), "
          f"candidatos con tiro previo {m['with_prev_shot']}/{m['n']}, mosaicos {len(m['mosaics'])}")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
