"""Puerta G1 (docs/identidad/volcado.md §4) en CPU, sobre las pasadas de J0 o J1. Escribe un JSON y una tabla.

    python scripts/identidad/puerta_g1.py --p1 output/identidad/volcado/humo_p1 --p2 output/identidad/volcado/humo_p2 \
        --ref output/identidad/volcado/humo_ref --atajo output/identidad/volcado/humo_atajo.json \
        --salida output/identidad/g1/humo

``--p1``: paso 1 con volcado (obligatorio). ``--p2``: paso 2 con volcado. ``--ref``: paso 1 sin volcado. ``--atajo``: el
JSON de ``atajo_detector.py``. Lo que falte sale como «sin datos». Los ``tracker_id`` de dos pasadas no se comparan
literalmente: se emparejan uno a uno (``det_dump.comparar_particiones``).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core import det_dump as dd  # noqa: E402

DET_CKPT = ROOT / "Soccer_Master/SoccerMaster/pretrained_models/SoccerMaster/SoccerNetGSR_Detection.pt"
HEADS = {"role_logits": "role_embed", "jn_logits": "jn_holistic_embed", "dh_logits": "digit_head_embed",
         "dt_logits": "digit_tail_embed"}


def _res(nombre: str, valor, criterio: str, pasa) -> dict:
    return {"comprobacion": nombre, "valor": valor, "criterio": criterio,
            "pasa": None if pasa is None else bool(pasa)}


def salida_intacta(p1: Path, ref: Path) -> dict:
    a = (p1 / "tracks.jsonl").read_text().splitlines()
    b = (ref / "tracks.jsonl").read_text().splitlines()
    iguales = sum(x == y for x, y in zip(a, b))
    return _res("Salida intacta", {"registros": [len(a), len(b)], "iguales": iguales},
                "tracks.jsonl con volcado = sin volcado", len(a) == len(b) == iguales)


def dorsal_rol(p1: Path) -> dict:
    m = dd.read_manifest(p1)
    det = dd.load(p1, "det", ["frame_idx", "tracker_id", "jn_logits", "role_logits"])
    jn = {int(k): v for k, v in m["class_maps"]["jersey"].items()}
    ro = {int(k): v for k, v in m["class_maps"]["role"].items()}
    key = {(int(f), int(t)): i for i, (f, t) in enumerate(zip(det["frame_idx"], det["tracker_id"])) if t >= 0}
    arg_jn = det["jn_logits"].astype(np.float32).argmax(1)
    arg_ro = det["role_logits"].astype(np.float32).argmax(1)
    ok = tot = falta = 0
    for r in dd.iter_jsonl(p1 / "tracks.jsonl"):
        for t in r["tracks"]:
            i = key.get((r["frame_idx"], t["tracker_id"]))
            tot += 1
            if i is None:
                falta += 1
                continue
            j = jn.get(int(arg_jn[i]))
            ok += (int(j) if j is not None else None) == t["jersey"] and ro.get(int(arg_ro[i])) == t["role"]
    return _res("Dorsal y rol", {"emitidas": tot, "coinciden": ok, "sin_fila": falta},
                "argmax de los logits = jersey y role de tracks.jsonl en el 100 %", tot > 0 and ok == tot)


def token(p1: Path) -> dict:
    import torch

    sd = torch.load(DET_CKPT, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
    det = dd.load(p1, "det", ["token", *HEADS])
    tok = det["token"].astype(np.float32)
    out = {}
    worst = 1.0
    for col, head in HEADS.items():
        idx = max(int(k.split(".")[1]) for k in sd if k.startswith(head + ".") and k.endswith(".weight"))
        W = sd[f"{head}.{idx}.weight"].float().numpy(); b = sd[f"{head}.{idx}.bias"].float().numpy()
        pred = tok @ W.T + b
        ref = det[col].astype(np.float32)
        same = float((pred.argmax(1) == ref.argmax(1)).mean()) if len(ref) else 0.0
        out[col] = {"argmax_igual": round(same, 5), "error_max": round(float(np.abs(pred - ref).max()), 4)}
        worst = min(worst, same)
    return _res("Token", out, "token·Wᵀ + b: mismo argmax en ≥ 99,9 %", worst >= 0.999)


def reid(p1: Path) -> dict:
    det = dd.load(p1, "det", ["flags", "reid", "reid_norm"])
    cand = (det["flags"] & dd.CANDIDATA) > 0
    v = det["reid"][cand].astype(np.float32)
    finitos = np.isfinite(v).all(1)
    deg = (det["reid_norm"][cand] == 0) | ~finitos
    frac = float(deg.mean()) if cand.any() else 1.0
    return _res("ReID", {"candidatas": int(cand.sum()), "degenerados": int(deg.sum()), "frac": round(frac, 5)},
                "finito y norma > 0 en toda candidata; degenerados < 0,1 %", frac < 0.001)


def tracker(p1: Path, out: Path) -> tuple[dict, dict]:
    online = list(dd.iter_jsonl(p1 / "tracks.jsonl"))
    rep = dd.replay(p1, out / "replay_p1.jsonl")
    cmp = dd.comparar_particiones(online, rep)
    literal = sum(json.dumps(a) == json.dumps(b) for a, b in zip(online, rep))
    cmp["registros_identicos"] = literal
    r1 = _res("Tracker", cmp, "replay = partición en línea en ≥ 99,5 % de las emitidas", cmp["frac"] >= 0.995)
    m = dd.read_manifest(p1)
    lb = m.get("tracking", {}).get("lost_track_buffer", 72)
    rep_b = dd.replay(p1, lost_track_buffer=2 * lb)  # buffer igualado en segundos a paso 1 (volcado.md §6)
    info = {"lost_track_buffer": 2 * lb, "ids": len({t["tracker_id"] for r in rep_b for t in r["tracks"]}),
            "ids_base": cmp["ids_b"]}
    return r1, _res("Buffer x2 (informativo)", info, "—", None)


def paso(p1: Path, p2: Path) -> list[dict]:
    a = dd.load(p1, "det", ["frame_idx", "query_idx", "xyxy"])
    b = dd.load(p2, "det", ["frame_idx", "query_idx", "xyxy"])
    fa = frame_set = set(np.unique(b["frame_idx"]).tolist())
    ka = {(int(f), int(q)): x for f, q, x in zip(a["frame_idx"], a["query_idx"], a["xyxy"]) if int(f) in frame_set}
    kb = {(int(f), int(q)): x for f, q, x in zip(b["frame_idx"], b["query_idx"], b["xyxy"])}
    common = ka.keys() & kb.keys()
    ious = np.array([_iou(ka[k], kb[k]) for k in common]) if common else np.zeros(0)
    frac = float((ious >= 0.99).mean()) * len(common) / max(len(ka.keys() | kb.keys()), 1) if len(ious) else 0.0
    r1 = _res("Paso: consultas", {"comunes": len(common), "solo_p1": len(ka.keys() - kb.keys()),
                                  "solo_p2": len(kb.keys() - ka.keys()), "frac_iou_099": round(frac, 5)},
              "pares de paso 1 = pasada real a paso 2 (IoU ≥ 0,99 en ≥ 99 %)", frac >= 0.99)
    rep2 = dd.replay(p1, every=2)
    real2 = list(dd.iter_jsonl(p2 / "tracks.jsonl"))
    cmp = dd.comparar_particiones(real2, rep2, frames=fa)
    r2 = _res("Paso: tracker", cmp, "replay a paso 2 desde paso 1 = pasada real a paso 2 (≥ 99 %)", cmp["frac"] >= 0.99)
    return [r1, r2]


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / u) if u > 0 else 0.0


def calib(p1: Path) -> dict:
    from core.homography import load_calib_raw

    if not (p1 / "calib").exists() or not (p1 / "homography_2_5.jsonl").exists():
        return _res("Calibración", "sin datos", "", None)
    raw, _ = load_calib_raw(p1 / "calib", ["frame_idx", "H"])
    online = {int(f): H for f, H in zip(raw["frame_idx"], raw["H"])}
    corners = np.array([[0, 0, 1], [105, 0, 1], [105, 68, 1], [0, 68, 1]], dtype=float).T
    n = mism_valid = 0
    peor = 0.0
    for r in dd.iter_jsonl(p1 / "homography_2_5.jsonl"):
        Ho = online[int(r["frame_idx"])]
        vo, vc = bool(np.all(np.isfinite(Ho))), r["homography"] is not None
        n += 1
        mism_valid += vo == vc
        if vo and vc:
            pa = np.linalg.inv(Ho) @ corners; pb = np.linalg.inv(np.asarray(r["homography"])) @ corners
            ok = (pa[2] > 0) & (pb[2] > 0)
            if ok.any():
                d = np.linalg.norm(pa[:2, ok] / pa[2, ok] - pb[:2, ok] / pb[2, ok], axis=0)
                peor = max(peor, float(d.max()))
    return _res("Calibración", {"fotogramas": n, "misma_validez": mism_valid, "esquinas_px_max": round(peor, 4)},
                "solve_from_raw = H en línea: misma validez y esquinas ≤ 0,5 px", n > 0 and mism_valid == n and peor <= 0.5)


def equipos(p1: Path) -> dict:
    from core.classification import TeamClusterer
    import config

    if not list(p1.glob("team_*.npz")) or not (p1 / "teams.json").exists():
        return _res("Equipos", "sin datos", "", None)
    ccfg = config.ClassificationConfig()
    team = dd.load(p1, "team")
    det = dd.load(p1, "det", ["frame_idx", "query_idx", "tracker_id", "flags"])
    tid = {(int(f), int(q)): int(t) for f, q, t, fl in zip(det["frame_idx"], det["query_idx"], det["tracker_id"],
                                                         det["flags"]) if fl & dd.EMITIDA}
    roles = {(r["frame_idx"], t["tracker_id"]): t["role"] for r in dd.iter_jsonl(p1 / "tracks.jsonl") for t in r["tracks"]}
    cl = TeamClusterer(n_clusters=ccfg.n_clusters, random_state=ccfg.random_state)
    for f, q, e in zip(team["frame_idx"], team["query_idx"], team["emb"]):
        t = tid.get((int(f), int(q)))
        if t is not None and roles.get((int(f), t)) == "player":
            cl.add_embedding(t, e.astype(np.float32))
    nuevo = cl.fit()
    ref = {a["tracker_id"]: a["team_cluster"] for a in json.loads((p1 / "teams.json").read_text())["teams"]}
    comunes = sorted(nuevo.keys() & ref.keys())
    igual = sum(nuevo[k] == ref[k] for k in comunes)
    acuerdo = max(igual, len(comunes) - igual) / max(len(comunes), 1)  # la etiqueta 0/1 es arbitraria
    return _res("Equipos", {"tracklets": [len(nuevo), len(ref)], "comunes": len(comunes), "acuerdo": round(acuerdo, 4)},
                "media por tracklet de lo volcado = teams.json de assign_teams", len(comunes) == len(ref) and acuerdo == 1.0)


def recursos(p1: Path, ref: Path | None) -> dict:
    s1 = dd.read_manifest(p1).get("sesiones", [{}])[-1]
    info = {"reg_por_s": s1.get("reg_por_s"), "pico_vram_gb": s1.get("gpu", {}).get("pico_vram_gb"),
            "kB_por_fila": s1.get("kB_por_fila"), "filas_por_emitida":
            round(s1.get("filas_volcado", 0) / max(s1.get("filas_emitidas", 1), 1), 3)}
    pasa = None
    if ref is not None:
        r = dd.read_manifest(ref).get("sesiones", [{}])[-1].get("reg_por_s")
        info["reg_por_s_sin_volcado"] = r
        if r:
            info["coste_ritmo"] = round(1 - s1["reg_por_s"] / r, 4)
            pasa = info["coste_ritmo"] <= 0.10
    return _res("Recursos", info, "el volcado no cuesta más de un 10 % de ritmo", pasa)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--p1", type=Path, required=True)
    ap.add_argument("--p2", type=Path)
    ap.add_argument("--ref", type=Path)
    ap.add_argument("--atajo", type=Path)
    ap.add_argument("--salida", type=Path, required=True)
    args = ap.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)

    res = [dorsal_rol(args.p1), token(args.p1), reid(args.p1)]
    res += list(tracker(args.p1, args.salida))
    res.append(salida_intacta(args.p1, args.ref) if args.ref else _res("Salida intacta", "sin datos", "", None))
    res += paso(args.p1, args.p2) if args.p2 else [_res("Paso", "sin datos", "", None)]
    res += [calib(args.p1), equipos(args.p1)]
    if args.atajo and args.atajo.exists():
        a = json.loads(args.atajo.read_text())
        res.append(_res("Atajo del detector", a, "mismas cajas y argmax; token a la tolerancia", a.get("pasa")))
    else:
        res.append(_res("Atajo del detector", "sin datos", "", None))
    res.append(recursos(args.p1, args.ref))
    (args.salida / "g1.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    filas = ["| Comprobación | Pasa | Valor |", "|---|---|---|"]
    for r in res:
        marca = {True: "sí", False: "**NO**", None: "—"}[r["pasa"]]
        filas.append(f"| {r['comprobacion']} | {marca} | `{json.dumps(r['valor'], ensure_ascii=False, default=str)}` |")
    (args.salida / "g1.md").write_text("\n".join(filas) + "\n")
    print("\n".join(filas))
    duras = [r for r in res if r["pasa"] is False]
    print(f"\nG1: {'PASA' if not duras and all(r['pasa'] is not None for r in res if r['criterio'] not in ('—', '')) else 'NO PASA o incompleta'}")


if __name__ == "__main__":
    main()
