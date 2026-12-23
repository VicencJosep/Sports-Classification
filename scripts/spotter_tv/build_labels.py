"""Etiquetas unificadas para entrenar el detector de la fase 1 con SN-BAS, SoccerNet-v2, FOOTPASS y SoccerTrack v2.

Vocabulario común: las 12 acciones de balón de SN-BAS. Regla: **cada dataset solo enseña lo que anota**. Cada fuente
declara sus clases «completas» (las anota todas: un instante sin etiqueta es negativo para ellas); en un instante sin
etiqueta, las clases no completas de esa fuente no se castigan (pérdida de conjunto: −log Σ p_c sobre {fondo} ∪ clases
no completas). Cada evento lleva su **conjunto de objetivos** («targets»): una o varias clases BAS aceptables (el
«pass» de FOOTPASS no distingue pase y pase alto: {PASS, HIGH PASS}; «ANY» = cualquier acción, solo enseña que hay
acción) y un peso. Los eventos de SoccerNet-v2 conservan además su etiqueta original para la cabeza de 17 eventos
(contexto de la fase 2: faltas, tarjetas, córners, saques de centro).

Mapeos y desfases (medidos en el proyecto: memoria event-model-recon-2026-11-17 y docs/comparativa_benchmark/7.03):
- SoccerNet-v2 → BAS: tiro a puerta, tiro fuera y penalti → SHOT (compatibles: desfase mediano −0,07/−0,05 s, 72-73 %
  a ±0,5 s); Goal → GOAL, +0,7 s (el GOAL de BAS va ~0,7 s después); Throw-in → THROW IN (85 %); Ball out of play → OUT
  (80 %); Direct free-kick → FREE KICK (75 %); Corner → CROSS (82 %, solo positivo: los centros en juego no se anotan);
  Indirect free-kick → {PASS, HIGH PASS}, Clearance → {HIGH PASS, PASS, HEADER}, Kick-off → PASS, con peso 0,5 (sin
  medir su instante). Faltas, tarjetas, fuera de juego y cambios: solo cabeza de eventos. «not shown» (fuera de plano o
  en repetición): zona «ignorar» de ±1 s, sin positivo ni negativo.
- FOOTPASS → BAS: pass → {PASS, HIGH PASS}, +0,17 s; shot → SHOT; throw-in → THROW IN; drive → DRIVE, cross → CROSS y
  header → HEADER con peso 0,5 (instante o definición distintos: coinciden < 50 % con BAS, salvo la conducción, que no
  tiene instante nítido); tackle y block → ANY (no coinciden con las entradas y bloqueos de BAS). No anota fuera, libre
  directo ni gol.
- SoccerTrack v2 → BAS: mismo vocabulario, +0,15 s (anota 0,12-0,21 s antes); su OUT es sintético y casi no tiene
  cabezazos (no completas); su GOAL sustituye al SHOT del gol (targets {GOAL, SHOT}).
- SN-BAS: identidad; todas completas.

Particiones: SN-BAS train = Blackburn, Brentford, Hull, Leeds; valid = Middlesbrough; test = Reading, Stoke (nunca se
entrena con ellos). SoccerNet-v2: las oficiales (`SoccerNet.utils.getListGames`); test fuera siempre. FOOTPASS: train
(48) y val (3, nunca se entrena con ellos). SoccerTrack v2: train 6 / val 117093, 132877 / eval 128057, 132831
(`docs/particion_datasets.md`).

Uso (contenedor): python -m scripts.spotter_tv.build_labels [--sources snbas snv2 footpass soccertrack]
Salida: datasets/spotter_tv/labels/<fuente>/<partido>.json y el resumen output/spotter_tv/etiquetas_resumen.md.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

BAS = ["PASS", "DRIVE", "HEADER", "HIGH PASS", "OUT", "CROSS", "THROW IN", "SHOT", "BALL PLAYER BLOCK",
       "PLAYER SUCCESSFUL TACKLE", "FREE KICK", "GOAL"]
ANY = ["ANY"]
OUT_DIR = Path("datasets/spotter_tv/labels")
SUMMARY = Path("output/spotter_tv/etiquetas_resumen.md")

# --------------------------------------------------------------------------------------------- definición por fuente
SNV2_MAP = {  # etiqueta SoccerNet-v2 -> (targets BAS, peso, desfase s)
    "Shots on target": (["SHOT"], 1.0, 0.0), "Shots off target": (["SHOT"], 1.0, 0.0), "Penalty": (["SHOT"], 1.0, 0.0),
    "Goal": (["GOAL"], 1.0, 0.7), "Throw-in": (["THROW IN"], 1.0, 0.0), "Ball out of play": (["OUT"], 1.0, 0.0),
    "Direct free-kick": (["FREE KICK"], 1.0, 0.0), "Corner": (["CROSS"], 1.0, 0.0),
    "Indirect free-kick": (["PASS", "HIGH PASS"], 0.5, 0.0), "Clearance": (["HIGH PASS", "PASS", "HEADER"], 0.5, 0.0),
    "Kick-off": (["PASS"], 0.5, 0.0),
}
SNV2_COMPLETE = ["SHOT", "GOAL", "THROW IN", "OUT", "FREE KICK"]
FOOTPASS_MAP = {1: ("drive", ["DRIVE"], 0.5, 0.0), 2: ("pass", ["PASS", "HIGH PASS"], 1.0, 0.17),
                3: ("cross", ["CROSS"], 0.5, 0.0), 4: ("throw-in", ["THROW IN"], 1.0, 0.0), 5: ("shot", ["SHOT"], 1.0, 0.0),
                6: ("header", ["HEADER"], 0.5, 0.0), 7: ("tackle", ANY, 1.0, 0.0), 8: ("block", ANY, 1.0, 0.0)}
FOOTPASS_COMPLETE = ["PASS", "HIGH PASS", "DRIVE", "HEADER", "CROSS", "THROW IN", "SHOT", "BALL PLAYER BLOCK",
                     "PLAYER SUCCESSFUL TACKLE"]
FOOTPASS_FPS = 25.0
# Anclas por fuente (s, se SUMAN al instante anotado para llevarlo a la ancla de SN-BAS). «7.03»: las de FOOTPASS_MAP y SoccerTrack
# +0,15, a ojo (§7.03). «7.30»: medidas en la radiografía (§7.30; FOOTPASS por clase = mediana del sesgo de los 4 modelos que
# nunca la vieron, cota inferior: el pase va +0,09 y no +0,17, el tiro al revés −0,08; entrada y bloqueo sin medida directa,
# se les da la del bloqueo) y SoccerTrack +0,24 (todos los modelos ganan al desplazar −0,24 s en SoccerTrack valid).
ANCHORS = {
    "7.03": {"footpass": {k: v[3] for k, v in FOOTPASS_MAP.items()}, "soccertrack": 0.15},
    "7.30": {"footpass": {1: 0.05, 2: 0.09, 3: 0.07, 4: 0.03, 5: -0.08, 6: 0.04, 7: 0.04, 8: 0.04}, "soccertrack": 0.24},
}
OFF = ANCHORS["7.03"]  # main() lo cambia con --anchors
# Receta de §7.38 (opciones de main): clases que FOOTPASS deja de declarar completas (--footpass-incompletas) y qué eventos
# de FOOTPASS sin el ejecutor en plano pasan de positivo a «ignorar» ±1 s (--footpass-invisibles: g2 = fotograma sin
# ninguna caja, repetición o primer plano; g2g3 = además el ejecutor sin caja con otros jugadores en plano).
FOOTPASS_INCOMPLETE: set[str] = set()
FOOTPASS_INVISIBLE = "none"
SOCCERTRACK_COMPLETE = [c for c in BAS if c not in ("OUT", "HEADER")]
SOCCERTRACK_SPLIT = {"117093": "valid", "132877": "valid", "128057": "test", "132831": "test"}
SNBAS_SPLIT = {"Middlesbrough": "valid", "Reading": "test", "Stoke": "test"}


def game_time_s(game_time: str, position: str | int | None) -> tuple[int, float]:
    """(parte, segundos desde el inicio de la parte); la posición en ms manda sobre «mm:ss»."""
    half = int(game_time.split(" - ")[0])
    if position not in (None, ""):
        return half, int(position) / 1000.0
    mm, ss = game_time.split(" - ")[1].split(":")
    return half, int(mm) * 60 + int(ss)


def event(t: float, half: int, src_label: str, targets: list[str], weight: float = 1.0, **extra) -> dict:
    return {"half": half, "t": round(t, 3), "source_label": src_label, "targets": targets, "weight": weight, **extra}


# --------------------------------------------------------------------------------------------- lectores
def snbas() -> list[dict]:
    out = []
    for d in sorted(Path("datasets/SoccerNet/england_efl/2019-2020").iterdir()):
        lab = json.loads((d / "Labels-ball.json").read_text())
        split = next((s for k, s in SNBAS_SPLIT.items() if k in d.name), "train")
        evs = []
        for a in lab["annotations"]:
            half, t = game_time_s(a["gameTime"], a.get("position"))
            if a["label"] not in BAS:
                continue
            targets = ["GOAL", "SHOT"] if a["label"] == "GOAL" else [a["label"]]
            evs.append(event(t, half, a["label"], targets, team=a.get("team")))
        out.append({"source": "snbas", "split": split, "match": d.name, "fps": 25.0,
                    "video": {h: str(d / "720p.mp4") for h in ("1", "2")}, "single_video": True,
                    "halftime": lab.get("halftime"), "complete": BAS, "events": evs})
    return out


def snv2() -> list[dict]:
    from SoccerNet.utils import getListGames
    split_of = {g: s for s in ("train", "valid", "test") for g in getListGames(s)}
    root = Path("datasets/SoccerNet/sn-labels")
    out = []
    for p in sorted(root.glob("*/*/*/Labels-v2.json")):
        game = str(p.parent.relative_to(root))
        lab = json.loads(p.read_text())
        evs, ignore = [], []
        for a in lab["annotations"]:
            half, t = game_time_s(a["gameTime"], a.get("position"))
            if a.get("visibility") == "not shown":
                ignore.append({"half": half, "t": round(t, 3), "radius_s": 1.0, "source_label": a["label"]})
                continue
            targets, w, off = SNV2_MAP.get(a["label"], ([], 0.0, 0.0))
            evs.append(event(t + off, half, a["label"], targets, w, sn_label=a["label"], team=a.get("team")))
        out.append({"source": "snv2", "split": split_of.get(game, "unknown"), "match": game, "fps": None,
                    "video": {"1": f"{game}/1_720p.mkv", "2": f"{game}/2_720p.mkv"}, "single_video": False,
                    "complete": SNV2_COMPLETE, "events": evs, "ignore": ignore})
    return out


def footpass() -> list[dict]:
    import h5py
    import numpy as np

    base = Path("datasets/SoccerNet/pcbas-2026")
    out = []
    for split, h5name, vdir in (("train", "train_tactical_data.h5", "videos_train"), ("valid", "val_tactical_data.h5", "videos")):
        f = h5py.File(base / "labels" / h5name, "r")
        games = defaultdict(list)
        for key in f.keys():
            m = re.match(r"(game_\d+)_H(\d)", key)
            games[m.group(1)].append((int(m.group(2)), key))
        for game, halves in sorted(games.items(), key=lambda kv: int(kv[0].split("_")[1])):
            evs, ignore = [], []
            for half, key in sorted(halves):
                d = f[key][()]            # la parte entera en memoria (~90 MB): leer fila a fila es lentísimo
                cls = d[:, 13].astype(int)
                box = ~np.isnan(d[:, 9]) & (np.nan_to_num(d[:, 11]) > 0)
                framed = set(d[box, 0].astype(int).tolist())          # fotogramas con alguna caja de jugador
                for i in np.nonzero(cls)[0]:
                    row = d[i]
                    name, targets, w, _ = FOOTPASS_MAP[int(row[13])]
                    off = OFF["footpass"][int(row[13])]
                    vis = "g1" if box[i] else ("g3" if int(row[0]) in framed else "g2")
                    if (FOOTPASS_INVISIBLE == "g2" and vis == "g2") or (FOOTPASS_INVISIBLE == "g2g3" and vis != "g1"):
                        ignore.append({"t": round(float(row[0]) / FOOTPASS_FPS + off, 3), "half": half, "radius_s": 1.0,
                                       "label": name, "visibilidad": vis})
                        continue
                    evs.append(event(float(row[0]) / FOOTPASS_FPS + off, half, name, targets, w,
                                     frame=int(row[0]), player_id=int(row[1]), shirt=int(row[3]), role=int(row[4]),
                                     x=round(float(row[5]), 2), y=round(float(row[6]), 2)))
            out.append({"source": "footpass", "split": split, "match": game, "fps": FOOTPASS_FPS,
                        "video": {"1": str(base / vdir / f"{game}.mp4"), "2": str(base / vdir / f"{game}.mp4")},
                        "single_video": True, "time_reference": "vídeo entero (frame continuo / 25)",
                        "complete": [c for c in FOOTPASS_COMPLETE if c not in FOOTPASS_INCOMPLETE], "events": evs,
                        "ignore": ignore})
    return out


def soccertrack() -> list[dict]:
    """Etiquetas BAS de SoccerTrack v2 (datasets/soccertrack-v2/bas/): mismo vocabulario que SN-BAS."""
    root = Path("datasets/soccertrack-v2/bas")
    out = []
    for p in sorted(root.rglob("*.json")):
        lab = json.loads(p.read_text())
        # <match>_12_class_events.json: {"match_id", "fps", "clock", "actions": [{gameTime, label, position (ms), frame, ...}]}
        anns = lab if isinstance(lab, list) else (lab.get("annotations") or lab.get("actions") or [])
        match = re.search(r"(\d{6})", str(p)).group(1)
        evs = []
        for a in anns:
            label = a.get("label", "").upper()
            if label not in BAS:
                continue
            half, t = game_time_s(a["gameTime"], a.get("position"))
            targets = ["GOAL", "SHOT"] if label == "GOAL" else [label]
            evs.append(event(t + OFF["soccertrack"], half, label, targets))
        out.append({"source": "soccertrack", "split": SOCCERTRACK_SPLIT.get(match, "train"), "match": match, "fps": 25.0,
                    "video": {"1": f"datasets/soccertrack-v2/views/{match}/1st_vcam796vl1.mp4",
                              "2": f"datasets/soccertrack-v2/views/{match}/2nd_vcam796vl1.mp4"},
                    "single_video": False, "complete": SOCCERTRACK_COMPLETE, "events": evs, "label_file": str(p)})
    return out


READERS = {"snbas": snbas, "snv2": snv2, "footpass": footpass, "soccertrack": soccertrack}


# --------------------------------------------------------------------------------------------- resumen
def summarize(all_matches: list[dict]) -> str:
    by = defaultdict(Counter)        # (fuente, split) -> clase BAS -> nº (peso 1) ; «ANY» aparte
    n_matches = Counter()
    sn_events = Counter()
    for m in all_matches:
        key = (m["source"], m["split"])
        n_matches[key] += 1
        for e in m["events"]:
            if e["targets"]:
                by[key]["/".join(e["targets"])] += 1
            if e.get("sn_label"):
                sn_events[e["sn_label"]] += 1
    cols = ["SHOT", "GOAL/SHOT", "GOAL", "PASS", "PASS/HIGH PASS", "HIGH PASS", "DRIVE", "HEADER", "CROSS", "THROW IN",
            "OUT", "FREE KICK", "BALL PLAYER BLOCK", "PLAYER SUCCESSFUL TACKLE", "ANY"]
    lines = ["# Etiquetas unificadas de la fase 1 (scripts/spotter_tv/build_labels.py)", "",
             "Eventos por fuente y partición, por conjunto de objetivos BAS (`A/B` = cualquiera de las dos; `ANY` = solo «hay "
             "acción»). Los de peso 0,5 se cuentan igual. Ver la docstring del script para mapeos y desfases.", "",
             "| Fuente | Partición | Partidos | " + " | ".join(cols) + " | Otros |", "|---|---|---:|" + "---:|" * (len(cols) + 1)]
    for key in sorted(by):
        c = by[key]
        other = sum(v for k, v in c.items() if k not in cols)
        lines.append(f"| {key[0]} | {key[1]} | {n_matches[key]} | " + " | ".join(str(c.get(k, 0)) for k in cols) + f" | {other} |")
    if sn_events:
        lines += ["", "Eventos de SoccerNet-v2 (cabeza de 17, visibles, todas las particiones): " +
                  ", ".join(f"{k} {v}" for k, v in sn_events.most_common()) + "."]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", nargs="+", default=list(READERS), choices=list(READERS))
    ap.add_argument("--anchors", default="7.03", choices=list(ANCHORS), help="desfases por fuente (ver ANCHORS)")
    ap.add_argument("--out", default=None, help="otra carpeta de salida (el entrenador la toma de SPOTTER_TV_LABELS); el "
                    "resumen va a output/spotter_tv/etiquetas_resumen_<carpeta>.md")
    ap.add_argument("--footpass-incompletas", nargs="*", default=[], choices=BAS,
                    help="clases BAS que FOOTPASS deja de declarar completas (§7.38: BALL PLAYER BLOCK, PLAYER SUCCESSFUL TACKLE)")
    ap.add_argument("--footpass-invisibles", default="none", choices=["none", "g2", "g2g3"],
                    help="eventos de FOOTPASS sin el ejecutor en plano que pasan a «ignorar» ±1 s (§7.38 §2.1b)")
    args = ap.parse_args()
    global OFF, OUT_DIR, SUMMARY, FOOTPASS_INCOMPLETE, FOOTPASS_INVISIBLE
    OFF = ANCHORS[args.anchors]
    FOOTPASS_INCOMPLETE, FOOTPASS_INVISIBLE = set(args.footpass_incompletas), args.footpass_invisibles
    if args.out:
        OUT_DIR = Path(args.out)
        SUMMARY = SUMMARY.with_name(f"etiquetas_resumen_{OUT_DIR.name}.md")
    print(f"anclas {args.anchors}: {OFF} -> {OUT_DIR}")
    all_matches = []
    for s in args.sources:
        try:
            ms = READERS[s]()
        except Exception as e:  # una fuente que aún no está en disco no para a las demás
            print(f"{s}: sin datos ({type(e).__name__}: {e})")
            continue
        (OUT_DIR / s).mkdir(parents=True, exist_ok=True)
        for m in ms:
            (OUT_DIR / s / (m["match"].replace("/", "__") + ".json")).write_text(json.dumps(m, ensure_ascii=False))
        print(f"{s}: {len(ms)} partidos, {sum(len(m['events']) for m in ms)} eventos")
        all_matches += ms
    # el resumen cuenta todo lo que hay en disco, no solo las fuentes de esta ejecución
    on_disk = [json.loads(q.read_text()) for q in sorted(OUT_DIR.glob("*/*.json"))]
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(summarize(on_disk))
    print(f"resumen: {SUMMARY}")


if __name__ == "__main__":
    main()
