"""Banco de medida de nuestras posiciones frente a los datos tácticos de FOOTPASS (§7.44).

Empareja por IoU (≥ 0,5) las cajas de nuestro tracking (``tracks_2d.jsonl`` de ``tracking_val.py``) con las cajas de los
jugadores visibles del h5 táctico, fotograma a fotograma, y mide cada eslabón de la cadena:

- detección: recall de los jugadores con caja en FOOTPASS y precisión de nuestras cajas de jugador; cajas nuestras en los
  fotogramas en que FOOTPASS no ve a nadie (repeticiones y primeros planos);
- identidad: pureza de cada tracklet (fracción de sus emparejamientos con su jugador mayoritario), cambios de identidad,
  fragmentos por jugador y mitad, duración mediana de los tracklets;
- homografía: cobertura (fotogramas con H y jugadores emparejados con ``field_xy``) por origen de la H (modelo /
  propagada), orientación de los ejes respecto a FOOTPASS (la que minimiza el error) y error de posición en metros
  (mediana, p75, p90) por origen y por tamaño de la caja (lejos / cerca);
- velocidad: nuestra velocidad suavizada en el campo (mediana + media móvil de 0,5 s y diferencia a ±0,5 s, como
  ``core/kinematics.py``) frente a la de FOOTPASS pasada a m/s; y el suelo de ese estimador aplicado a las posiciones
  perfectas de FOOTPASS;
- equipo: acuerdo de ``teams.json`` con el equipo de FOOTPASS (mejor correspondencia de los dos grupos).

Uso (contenedor): python scripts/estado_juego/tracking_vs_footpass.py game_18 [--tracks RUTA] [--iou 0.5]
Escribe ``output/estado_juego/tracking/<partido>/benchmark.md`` y ``benchmark.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.estado_juego.preparar import H5  # noqa: E402

SALIDA = ROOT / "output/estado_juego/tracking"
CAMPO = (105.0, 68.0)
FPS = 25.0
ROLES_JUGADOR = {"player", "goalkeeper"}
ORIENTACIONES = {"xy": (False, False), "Xy": (True, False), "xY": (False, True), "XY": (True, True)}


# ---------------------------------------------------------------- lectura

def filas_footpass(game: str) -> tuple[np.ndarray, int]:
    """(N, 14) de las dos mitades y el primer fotograma de la segunda."""
    with h5py.File(H5["valid"], "r") as h:
        a1, a2 = h[f"{game}_H1"][:], h[f"{game}_H2"][:]
    return np.concatenate([a1, a2]), int(a2[:, 0].min())


def leer_tracks(path: Path) -> dict[int, dict]:
    """frame_idx → {"ok": bool, "tracks": [(tracker_id, xyxy, field_xy|None, role, conf)]}."""
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            ts = [(t["tracker_id"], np.array(t["xyxy"], float), t.get("field_xy"), t.get("role"), float(t.get("confidence", 0)))
                  for t in r["tracks"] if t.get("role") in ROLES_JUGADOR]
            out[int(r["frame_idx"])] = {"ok": bool(r.get("homography_ok", False)), "tracks": ts}
    return out


def origen_h(video: Path) -> dict[int, str]:
    """frame_idx de la caché propagada → "model" | "propagated" | "untrusted"; vacío si no hay caché. "untrusted" es
    la H del modelo no fiable que las cachés anteriores al arreglo de la fuga escribían con ``source`` nulo y que
    antes se contaba como "model" (docs/identidad/diseno.md §3.1)."""
    p = video.with_suffix(".homography_prop.jsonl")
    if not p.exists():
        p = video.with_suffix(".homography.jsonl")
        if not p.exists():
            return {}
    out = {}
    with open(p) as f:
        for line in f:
            r = json.loads(line)
            if r.get("homography") is not None:
                src = r.get("source", "model")
                out[int(r["frame_idx"])] = "untrusted" if src is None else src
    return out


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU entre (n, 4) y (m, 4) xyxy."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def emparejar(m: np.ndarray, umbral: float) -> list[tuple[int, int]]:
    """Emparejamiento voraz por IoU decreciente."""
    pares, usados_a, usados_b = [], set(), set()
    for i, j in zip(*np.unravel_index(np.argsort(-m, axis=None), m.shape)):
        if m[i, j] < umbral:
            break
        if i in usados_a or j in usados_b:
            continue
        pares.append((int(i), int(j))); usados_a.add(i); usados_b.add(j)
    return pares


# ---------------------------------------------------------------- velocidad (como core/kinematics.py, en vector)

def suavizar(xy: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(xy) < 3:
        return xy.copy()
    k = min(k if k % 2 else k + 1, len(xy) if len(xy) % 2 else len(xy) - 1)
    pad = k // 2
    w = np.lib.stride_tricks.sliding_window_view(np.pad(xy, ((pad, pad), (0, 0)), mode="edge"), k, axis=0)
    med = np.median(w, axis=2)
    return np.lib.stride_tricks.sliding_window_view(np.pad(med, ((pad, pad), (0, 0)), mode="edge"), k, axis=0).mean(axis=2)


def velocidad_serie(frames: np.ndarray, xy_m: np.ndarray, fps: float = FPS, suav_s: float = 0.5, medio_s: float = 0.5,
                    hueco_s: float = 1.0, min_s: float = 1.5, vmax: float = 12.0) -> np.ndarray:
    """Velocidad (n, 2) en m/s por muestra (nan donde no se puede) de una serie de posiciones en metros."""
    v = np.full((len(frames), 2), np.nan)
    if len(frames) < 3:
        return v
    cortes = np.flatnonzero(np.diff(frames) > hueco_s * fps) + 1
    for i, j in zip([0, *cortes], [*cortes, len(frames)]):
        f, p = frames[i:j], xy_m[i:j]
        if len(f) < 3 or (f[-1] - f[0]) / fps < min_s:
            continue
        grid = np.arange(f[0], f[-1] + 1)
        dense = np.column_stack([np.interp(grid, f, p[:, 0]), np.interp(grid, f, p[:, 1])])
        dense = suavizar(dense, int(round(suav_s * fps)))
        h = max(1, int(round(medio_s * fps)))
        lo = np.clip(np.arange(len(grid)) - h, 0, len(grid) - 1); hi = np.clip(np.arange(len(grid)) + h, 0, len(grid) - 1)
        vel = (dense[hi] - dense[lo]) / ((hi - lo) / fps)[:, None]
        vel[np.linalg.norm(vel, axis=1) > vmax] = np.nan
        v[i:j] = vel[np.rint(f - f[0]).astype(int)]  # los fotogramas llegan como flotantes
    return v


def factor_velocidad(a: np.ndarray) -> tuple[float, float]:
    """(kx, ky): speed_x ≈ kx · Δx / fotograma en campo 0-1 (unidades de FOOTPASS); m/s = speed · 105 · 25 / kx."""
    ks = []
    for c, cv in ((5, 7), (6, 8)):
        num = den = 0.0
        for pid in np.unique(a[:, 1]):
            s = a[a[:, 1] == pid]; s = s[np.argsort(s[:, 0])]
            ok = np.diff(s[:, 0]) == 1
            d = np.diff(s[:, c])[ok]; v = ((s[:-1, cv] + s[1:, cv]) / 2)[ok]
            num += float((v * d).sum()); den += float((d * d).sum())
        ks.append(num / den if den else float("nan"))
    return ks[0], ks[1]


# ---------------------------------------------------------------- medida

def pct(x: float) -> str:
    return f"{100 * x:.1f} %"


def principal(game: str, tracks_path: Path, umbral: float, video: Path, teams_path: Path | None) -> tuple[dict, str]:
    a, inicio_h2 = filas_footpass(game)
    vis = np.nan_to_num(a[:, 11]) > 0
    kx, ky = factor_velocidad(a)
    f_mps = (CAMPO[0] * FPS / kx, CAMPO[1] * FPS / ky)       # speed de FOOTPASS → m/s, por eje
    por_frame = defaultdict(list)
    for i in np.flatnonzero(vis):
        por_frame[int(a[i, 0])].append(i)
    nadie = {int(fr) for fr in np.unique(a[:, 0])} - set(por_frame)   # fotogramas del h5 sin ninguna caja

    tracks = leer_tracks(tracks_path)
    origen = origen_h(video)
    frames_h = np.array(sorted(origen)) if origen else None

    def origen_en(fr: int) -> str:
        if frames_h is None or not len(frames_h):
            return "sin caché"
        k = np.searchsorted(frames_h, fr)
        cands = [frames_h[j] for j in (k - 1, k) if 0 <= j < len(frames_h)]
        if not cands:
            return "ninguna"
        f0 = min(cands, key=lambda z: abs(z - fr))
        return origen[int(f0)] if abs(f0 - fr) <= 25 else "ninguna"

    equipo_de = {}
    if teams_path and teams_path.exists():
        equipo_de = {t["tracker_id"]: t["team_cluster"] for t in json.loads(teams_path.read_text())["teams"]}

    # emparejamiento
    n_fp = n_nuestras = n_pares = n_nuestras_nadie = n_frames_nadie_con_cajas = 0
    pares = []            # (frame, tracker_id, fila_h5, field_xy|None, alto_caja_px)
    por_tracklet = defaultdict(list)      # tracker_id → [(frame, pid)]
    frames_comunes = [fr for fr in tracks if fr in por_frame or fr in nadie]
    n_frames_ok = sum(tracks[fr]["ok"] for fr in frames_comunes)
    for fr in frames_comunes:
        ts = tracks[fr]["tracks"]
        if fr in nadie:
            if ts:
                n_frames_nadie_con_cajas += 1
            n_nuestras_nadie += len(ts)
            continue
        filas = por_frame[fr]
        n_fp += len(filas); n_nuestras += len(ts)
        if not ts:
            continue
        cajas_fp = np.array([[a[i, 9], a[i, 10], a[i, 9] + a[i, 11], a[i, 10] + a[i, 12]] for i in filas])
        cajas_n = np.stack([t[1] for t in ts])
        for i, j in emparejar(iou(cajas_n, cajas_fp), umbral):
            tid, _, fxy, _, _ = ts[i]
            pares.append((fr, tid, filas[j], fxy, float(cajas_n[i, 3] - cajas_n[i, 1])))
            por_tracklet[tid].append((fr, int(a[filas[j], 1])))
            n_pares += 1
    res: dict = {"game": game, "tracks": str(tracks_path), "iou": umbral, "frames_nuestros": len(tracks),
                 "frames_comunes": len(frames_comunes), "frames_h5_sin_cajas": sum(fr in nadie for fr in tracks),
                 "k_velocidad_footpass": [kx, ky], "factor_a_mps": list(f_mps)}
    res["deteccion"] = {"cajas_footpass": n_fp, "cajas_nuestras": n_nuestras, "emparejadas": n_pares,
                        "recall": n_pares / max(n_fp, 1), "precision": n_pares / max(n_nuestras, 1),
                        "cajas_nuestras_donde_footpass_no_ve_a_nadie": n_nuestras_nadie,
                        "frames_sin_nadie_con_cajas_nuestras": n_frames_nadie_con_cajas}

    # identidad
    purezas, cambios, duraciones = [], 0, []
    frag = defaultdict(set)      # (pid, mitad) → tracker_ids
    for tid, lst in por_tracklet.items():
        lst.sort()
        pids = [p for _, p in lst]
        c = Counter(pids); purezas.append((c.most_common(1)[0][1] / len(pids), len(pids)))
        # cambio estable: el jugador emparejado cambia y el nuevo se mantiene ≥ 3 registros seguidos (evita el parpadeo
        # del IoU en los apelotonamientos)
        actual = pids[0]
        for q in range(1, len(pids)):
            if pids[q] != actual and pids[q: q + 3] == [pids[q]] * min(3, len(pids) - q) and len(pids) - q >= 3:
                cambios += 1; actual = pids[q]
        duraciones.append((lst[-1][0] - lst[0][0]) / FPS)
        for fr, p in lst:
            frag[(p, int(fr >= inicio_h2))].add(tid)
    w = np.array([n for _, n in purezas], float); pz = np.array([p for p, _ in purezas])
    res["identidad"] = {"tracklets_emparejados": len(por_tracklet),
                        "pureza_media_ponderada": float((pz * w).sum() / max(w.sum(), 1)),
                        "tracklets_puros_90": float((pz >= 0.9).mean()) if len(pz) else float("nan"),
                        "cambios_de_identidad": cambios, "cambios_por_minuto": cambios / (len(tracks) * 2 / FPS / 60),
                        "fragmentos_por_jugador_y_mitad": float(np.mean([len(v) for v in frag.values()])) if frag else float("nan"),
                        "duracion_mediana_tracklet_s": float(np.median(duraciones)) if duraciones else float("nan")}

    # homografía y posición
    con_campo = [p for p in pares if p[3] is not None]
    res["homografia"] = {"frames_con_H": n_frames_ok / max(len(frames_comunes), 1),
                         "emparejados_con_field_xy": len(con_campo) / max(n_pares, 1)}
    if con_campo:
        fr_ = np.array([p[0] for p in con_campo]); ours = np.array([p[3] for p in con_campo], float)
        fp = np.stack([a[[p[2] for p in con_campo], 5] * CAMPO[0], a[[p[2] for p in con_campo], 6] * CAMPO[1]], 1)
        alto = np.array([p[4] for p in con_campo])
        errores = {}
        for nombre, (fx, fy) in ORIENTACIONES.items():
            o = ours.copy()
            if fx:
                o[:, 0] = CAMPO[0] - o[:, 0]
            if fy:
                o[:, 1] = CAMPO[1] - o[:, 1]
            errores[nombre] = np.linalg.norm(o - fp, axis=1)
        mejor = min(errores, key=lambda n: np.median(errores[n]))
        e = errores[mejor]
        por_mitad = {}
        for m, sel in (("H1", fr_ < inicio_h2), ("H2", fr_ >= inicio_h2)):
            if sel.any():
                por_mitad[m] = min(ORIENTACIONES, key=lambda n: np.median(errores[n][sel]))
        src = np.array([origen_en(int(f)) for f in fr_])
        res["homografia"].update({
            "orientacion": mejor, "orientacion_por_mitad": por_mitad,
            "error_m": {"mediana": float(np.median(e)), "p75": float(np.percentile(e, 75)), "p90": float(np.percentile(e, 90)),
                        "media": float(e.mean()), "fuera_del_campo_5m": float(((ours[:, 0] < -5) | (ours[:, 0] > CAMPO[0] + 5)
                                                                              | (ours[:, 1] < -5) | (ours[:, 1] > CAMPO[1] + 5)).mean())},
            "error_por_origen": {s: {"n": int((src == s).sum()), "mediana": float(np.median(e[src == s])),
                                     "p90": float(np.percentile(e[src == s], 90))} for s in np.unique(src)},
            "error_por_alto_caja": {f"{lo}-{hi}px": {"n": int(((alto >= lo) & (alto < hi)).sum()),
                                                       "mediana": float(np.median(e[(alto >= lo) & (alto < hi)]))}
                                    for lo, hi in ((0, 60), (60, 100), (100, 160), (160, 10000)) if ((alto >= lo) & (alto < hi)).any()},
            "orientaciones_mediana": {n: float(np.median(v)) for n, v in errores.items()}})
        res["_orientacion"] = ORIENTACIONES[mejor]

        # velocidad: nuestra (por tracklet, en metros con la orientación elegida) frente a FOOTPASS en m/s
        fx, fy = ORIENTACIONES[mejor]
        series = defaultdict(list)
        for fr in tracks:
            for tid, _, fxy, _, _ in tracks[fr]["tracks"]:
                if fxy is not None:
                    series[tid].append((fr, CAMPO[0] - fxy[0] if fx else fxy[0], CAMPO[1] - fxy[1] if fy else fxy[1]))
        vel_nuestra = {}
        for tid, lst in series.items():
            lst.sort(); arr = np.array(lst, float)
            v = velocidad_serie(arr[:, 0], arr[:, 1:3])
            for (f0, _, _), vv in zip(lst, v):
                vel_nuestra[(tid, int(f0))] = vv
        v_fp = np.stack([a[[p[2] for p in con_campo], 7] * f_mps[0], a[[p[2] for p in con_campo], 8] * f_mps[1]], 1)
        v_n = np.array([vel_nuestra.get((p[1], p[0]), (np.nan, np.nan)) for p in con_campo])
        ok = ~np.isnan(v_n).any(1)
        # suelo: el mismo estimador sobre las posiciones perfectas de FOOTPASS (cada jugador, sus fotogramas con caja)
        suelo = []
        for pid in np.unique(a[:, 1]):
            s = a[(a[:, 1] == pid) & vis]; s = s[np.argsort(s[:, 0])]
            v = velocidad_serie(s[:, 0], np.stack([s[:, 5] * CAMPO[0], s[:, 6] * CAMPO[1]], 1))
            ok_s = ~np.isnan(v).any(1)
            suelo.append(np.linalg.norm(v[ok_s] - np.stack([s[ok_s, 7] * f_mps[0], s[ok_s, 8] * f_mps[1]], 1), axis=1))
        suelo = np.concatenate(suelo) if suelo else np.array([np.nan])
        if ok.any():
            ev = np.linalg.norm(v_n[ok] - v_fp[ok], axis=1)
            mag_n, mag_fp = np.linalg.norm(v_n[ok], axis=1), np.linalg.norm(v_fp[ok], axis=1)
            res["velocidad"] = {"con_velocidad": float(ok.mean()), "mediana_footpass_mps": float(np.median(mag_fp)),
                                "mediana_nuestra_mps": float(np.median(mag_n)),
                                "error_vector_mps": {"mediana": float(np.median(ev)), "p90": float(np.percentile(ev, 90))},
                                "error_modulo_mps_mediana": float(np.median(np.abs(mag_n - mag_fp))),
                                "correlacion_modulo": float(np.corrcoef(mag_n, mag_fp)[0, 1]) if len(mag_n) > 2 else float("nan"),
                                "suelo_estimador_sobre_footpass_mediana": float(np.median(suelo)),
                                "suelo_estimador_sobre_footpass_p90": float(np.percentile(suelo, 90))}

    # equipo
    if equipo_de:
        pares_eq = [(equipo_de.get(p[1]), int(a[p[2], 1] // 100)) for p in pares]
        con = [(c, e) for c, e in pares_eq if c is not None]
        if con:
            cnt = Counter(con)
            acc = max(cnt[(0, 1)] + cnt[(1, 2)], cnt[(0, 2)] + cnt[(1, 1)]) / len(con)
            res["equipo"] = {"emparejados_con_equipo": len(con) / max(len(pares_eq), 1), "acuerdo": acc}

    # informe
    d, i_, h = res["deteccion"], res["identidad"], res["homografia"]
    L = [f"# {game}: nuestro tracking frente a FOOTPASS", "",
         f"Tracks: `{tracks_path}` · fotogramas nuestros {res['frames_nuestros']} (comunes con el h5 {res['frames_comunes']}, "
         f"de ellos {res['frames_h5_sin_cajas']} sin nadie en FOOTPASS) · IoU ≥ {umbral}", "",
         "| Eslabón | Medida | Valor |", "|---|---|---|",
         f"| Detección | recall de cajas de FOOTPASS | {pct(d['recall'])} ({d['emparejadas']} / {d['cajas_footpass']}) |",
         f"| Detección | precisión de nuestras cajas de jugador | {pct(d['precision'])} |",
         f"| Detección | cajas nuestras donde FOOTPASS no ve a nadie | {d['cajas_nuestras_donde_footpass_no_ve_a_nadie']} "
         f"en {d['frames_sin_nadie_con_cajas_nuestras']} fotogramas |",
         f"| Identidad | pureza media de los tracklets | {pct(i_['pureza_media_ponderada'])} (≥ 90 %: {pct(i_['tracklets_puros_90'])}) |",
         f"| Identidad | cambios de identidad | {i_['cambios_de_identidad']} ({i_['cambios_por_minuto']:.1f} / min) |",
         f"| Identidad | fragmentos por jugador y mitad | {i_['fragmentos_por_jugador_y_mitad']:.1f} |",
         f"| Identidad | duración mediana del tracklet | {i_['duracion_mediana_tracklet_s']:.1f} s |",
         f"| Homografía | fotogramas con H | {pct(h['frames_con_H'])} |",
         f"| Homografía | emparejados con posición de campo | {pct(h['emparejados_con_field_xy'])} |"]
    if "error_m" in h:
        e = h["error_m"]
        L += [f"| Posición | orientación elegida | `{h['orientacion']}` (por mitad {h['orientacion_por_mitad']}) |",
              f"| Posición | error (m) mediana / p75 / p90 | {e['mediana']:.2f} / {e['p75']:.2f} / {e['p90']:.2f} |",
              f"| Posición | fuera del campo (+5 m) | {pct(e['fuera_del_campo_5m'])} |"]
        for s, v in h["error_por_origen"].items():
            L.append(f"| Posición | error con H `{s}` (n = {v['n']}) mediana / p90 | {v['mediana']:.2f} / {v['p90']:.2f} |")
        for s, v in h["error_por_alto_caja"].items():
            L.append(f"| Posición | error con caja de {s} (n = {v['n']}) mediana | {v['mediana']:.2f} |")
    if "velocidad" in res:
        v = res["velocidad"]
        L += [f"| Velocidad | emparejados con velocidad nuestra | {pct(v['con_velocidad'])} |",
              f"| Velocidad | mediana FOOTPASS / nuestra (m/s) | {v['mediana_footpass_mps']:.2f} / {v['mediana_nuestra_mps']:.2f} |",
              f"| Velocidad | error vectorial (m/s) mediana / p90 | {v['error_vector_mps']['mediana']:.2f} / {v['error_vector_mps']['p90']:.2f} |",
              f"| Velocidad | error del módulo (m/s) mediana · correlación | {v['error_modulo_mps_mediana']:.2f} · {v['correlacion_modulo']:.2f} |",
              f"| Velocidad | suelo del estimador sobre FOOTPASS perfecto (m/s) mediana / p90 | "
              f"{v['suelo_estimador_sobre_footpass_mediana']:.2f} / {v['suelo_estimador_sobre_footpass_p90']:.2f} |"]
    if "equipo" in res:
        q = res["equipo"]
        L.append(f"| Equipo | acuerdo con FOOTPASS (emparejados con equipo {pct(q['emparejados_con_equipo'])}) | {pct(q['acuerdo'])} |")
    L += ["", f"Velocidad de FOOTPASS: speed ≈ k · Δpos(campo 0-1)/fotograma con k = {kx:.1f} / {ky:.1f}; a m/s × {f_mps[0]:.2f} / {f_mps[1]:.2f}."]
    return res, "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("game")
    ap.add_argument("--tracks", type=Path, default=None, help="por defecto output/estado_juego/tracking/<game>/tracks_2d.jsonl")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--salida", type=Path, default=None, help="prefijo de salida (por defecto <carpeta>/benchmark)")
    args = ap.parse_args()
    from scripts.estado_juego.tracking_val import video_de

    carpeta = SALIDA / args.game
    tracks = args.tracks or (carpeta / "tracks_2d.jsonl")
    if not tracks.exists():
        tracks = carpeta / "tracks.jsonl"
    res, md = principal(args.game, tracks, args.iou, video_de(args.game), carpeta / "teams.json")
    pref = args.salida or (carpeta / "benchmark")
    pref.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{pref}.md").write_text(md)
    Path(f"{pref}.json").write_text(json.dumps({k: v for k, v in res.items() if not k.startswith("_")}, indent=1, default=float))
    print(md)


if __name__ == "__main__":
    main()
