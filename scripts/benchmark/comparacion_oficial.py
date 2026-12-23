"""Comparación con las tablas oficiales (§7.39 de docs/comparativa_benchmark.md): nuestros spotters al lado de las cifras
publicadas de T-DEED, AdaSpot, SoccerNet 2024/2025 (BAS, Team BAS) y SoccerNet 2026 (PCBAS / FOOTPASS), con el mismo
protocolo y una etiqueta de limpieza por modelo y conjunto.

No puntúa vídeo (sin GPU): lee lo que ya existe.
- SN-BAS test oficial (Stoke + Reading): ``output/benchmark/bas/<modelo>/test/summary.json`` de ``eval_bas.py``
  (``--metrics at1 at2 tight``). Nombres: el «mAP@1» de SoccerNet (ventana de 1 s = ±0,5 s) es el «δ = 0,5 s» de AdaSpot
  y la «tolerancia de 0,5 s» de T-DEED Revisited; el «δ = 1 s» de AdaSpot es nuestro ``at2`` (±1 s).
- FOOTPASS val (game_18/24/47, la validación de PAVE): predicciones de ``eval_bas.py --dataset pcbas --merge-high-pass``
  (``output/benchmark/bas_pcbas/<modelo>/val_merged/snms*/preds``) con la métrica del reto PCBAS 2026 SOLO DE CLASE:
  umbral 0,15, ±12 frames, emparejamiento 1 a 1 voraz por confianza (como ``utils/metric_utils.py`` de FOOTPASS), F1 por
  clase, macro sobre las 8 clases (reto) y micro (artículo de FOOTPASS). Además el F1 con el mejor umbral global
  (oráculo, optimista) para separar «ve la acción» de «calibra a 0,15».

Salida: ``output/comparacion_oficial/tablas.json`` y las tablas en Markdown por pantalla.

Uso (contenedor, sin GPU):
    python -m scripts.benchmark.comparacion_oficial
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.benchmark.eval_bas import OUT_ROOT, OUT_ROOT_PCBAS, ROOT
from scripts.benchmark.eval_f1_pcbas import CLASS_MAP, match

OUT = ROOT / "output" / "comparacion_oficial"

# ---------------------------------------------------------------------------------------------------------------------
# Cifras publicadas [P] con su fuente exacta.
# ---------------------------------------------------------------------------------------------------------------------
SNBAS_TEST_P = [  # (método, mAP@1 12 cl., mAP@1 10 cl. «δ=0,5 s», mAP@2 10 cl. «δ=1 s», fuente)
    ("T-DEED 200MF, solo SN-BAS", 51.43, None, None, "T-DEED Revisited, tabla 7 (columna BAS)"),
    ("T-DEED 200MF, SN-BAS + SN-AS (2 cabezas)", 58.91, None, None, "T-DEED Revisited, tabla 7 (columna BAS+AS); §4.7"),
    ("E2E-Spot 200MF (reimpl. AdaSpot, 398x224, solo BAS)", None, 51.46, 55.11, "AdaSpot, tabla 2"),
    ("E2E-Spot 800MF (reimpl. AdaSpot)", None, 54.49, 58.65, "AdaSpot, tabla 2"),
    ("T-DEED 200MF (reimpl. AdaSpot, 398x224, solo BAS)", None, 45.43, 48.41, "AdaSpot, tabla 2"),
    ("T-DEED 800MF (reimpl. AdaSpot, 398x224, solo BAS)", None, 49.39, 53.11, "AdaSpot, tabla 2"),
    ("Santra et al. (reimpl. AdaSpot)", None, 51.07, 55.13, "AdaSpot, tabla 2"),
    ("AdaSpot-s (media de 3 semillas)", None, 53.12, 56.82, "AdaSpot, tabla 2 (± 1,4 / 1,9)"),
    ("AdaSpot-b (media de 3 semillas)", None, 56.24, 59.82, "AdaSpot, tabla 2 (± 0,3 / 0,9)"),
]
ADASPOT_T11 = {  # AP@0,5 s por clase de AdaSpot (mejor versión), AdaSpot tabla 11
    "PASS": 85.94, "DRIVE": 81.77, "HIGH PASS": 78.68, "HEADER": 68.87, "OUT": 23.01, "THROW IN": 70.52,
    "CROSS": 69.66, "BALL PLAYER BLOCK": 24.98, "SHOT": 55.21, "PLAYER SUCCESSFUL TACKLE": 3.77}
TDEED_T7 = {  # AP por clase de T-DEED (BAS+AS), T-DEED Revisited tabla 7
    "PASS": 85.93, "DRIVE": 79.56, "HIGH PASS": 81.29, "HEADER": 67.05, "OUT": 29.19, "THROW IN": 83.54,
    "CROSS": 75.84, "BALL PLAYER BLOCK": 28.87, "SHOT": 70.07, "PLAYER SUCCESSFUL TACKLE": 1.21, "FREE KICK": 92.43,
    "GOAL": 11.94}
PAVE_VAL = {"drive": 83.9, "pass": 84.0, "cross": 76.4, "shot": 67.7, "header": 45.0, "throw-in": 82.8,
            "tackle": 12.3, "block": 35.4}  # PAVE ensemble, FOOTPASS val, con equipo y dorsal (arXiv 2606.28389)

# ---------------------------------------------------------------------------------------------------------------------
# Nuestros modelos: de dónde arrancan, con qué partidos de SN-BAS entrenaron y qué eligió el checkpoint.
# ---------------------------------------------------------------------------------------------------------------------
MODELOS = {
    "SoccerNetBall_test": ("T-DEED 200MF público (split train)", "SN-BAS train 4 + SN-v2 train/val; época por Middlesbrough",
                           "limpio", "limpio (nunca vio FOOTPASS)"),
    "SoccerNetBall_challenge2": ("T-DEED 800MF público (split train_challenge)",
                                 "SN-BAS train 4 + Stoke + Reading + SN-v2 train/val", "contaminado (entrenó con Stoke y Reading)",
                                 "limpio (nunca vio FOOTPASS)"),
    "AdaSpot_big": ("AdaSpot-b público (HF, 1 semilla)", "SN-BAS train 4; época por Middlesbrough", "limpio", "limpio"),
    "AdaSpot_small": ("AdaSpot-s público (HF, 1 semilla)", "SN-BAS train 4; época por Middlesbrough", "limpio", "limpio"),
    "SNTeam_baseline": ("sn-teamspotting 2025 (T-DEED 200MF + equipo)", "SN-BAS train; para en valid", "limpio", "—"),
    "OSL_E2E_snbas": ("E2E-Spot de OpenSportsLab (≈2 fps)", "SN-BAS-2025 (split no publicado)", "limpio [NV]", "—"),
    "SNB_tv4_clean": ("nuestro: receta SNB_tv3 desde SoccerNetBall_test (200MF)",
                      "+ SN-BAS train 4, FOOTPASS train 48, SoccerTrack train 6; val Middlesbrough + FOOTPASS val + ST2 val",
                      "limpio", "validación (FOOTPASS val elige checkpoint; FOOTPASS train en dominio)"),
    "SNB_tv3": ("nuestro: receta fase 1 desde challenge2 (800MF)", "hereda Stoke + Reading de challenge2",
                "contaminado (arranque)", "validación (FOOTPASS val elige checkpoint; FOOTPASS train en dominio)"),
    "SNB_tv3s": ("nuestro: SNB_tv3 con SequentialLR, 8×1000", "hereda Stoke + Reading de challenge2", "contaminado (arranque)",
                 "validación"),
    "SNB_tv3L": ("nuestro: SNB_tv3 6 épocas", "hereda Stoke + Reading", "contaminado (arranque)", "validación"),
    "SNB_tv3_s1": ("nuestro: SNB_tv3 semilla 1", "hereda Stoke + Reading", "contaminado (arranque)", "validación"),
    "AdaSpot_big_tv1": ("nuestro: AdaSpot-b + receta fase 1, 6 épocas", "SN-BAS train 4 (+ FOOTPASS, SoccerTrack)",
                        "limpio (sin puntuar en test)", "validación"),
    "AdaSpot_small_tv1": ("nuestro: AdaSpot-s + receta fase 1, 6 épocas", "SN-BAS train 4 (+ FOOTPASS, SoccerTrack)",
                          "limpio (sin puntuar en test)", "validación"),
    "ENSE9": ("nuestro: ensemble de 9 afinados desde challenge2 (§7.33)", "hereda Stoke + Reading", "contaminado",
              "validación"),
}
FOOTPASS_MODELOS = ["SoccerNetBall_test", "SoccerNetBall_challenge2", "AdaSpot_big", "AdaSpot_small", "SNB_tv4_clean",
                    "AdaSpot_big_tv1", "AdaSpot_small_tv1", "SNB_tv3", "SNB_tv3s", "SNB_tv3L", "SNB_tv3_s1", "ENSE9"]
UMBRALES = [round(x, 2) for x in np.arange(0.05, 0.951, 0.05)]


def snbas_test() -> dict:
    out = {}
    for m in MODELOS:
        f = OUT_ROOT / m / "test" / "summary.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())["results"]
        # Variante de NMS suave (snms12 a stride 2; otra ventana si la caché tiene otro stride, p. ej. OSL a 2 fps).
        r = {k.split("/")[1]: v for k, v in r.items() if k.startswith("snms")}
        g = lambda k, key="mAP": r.get(k, {}).get(key)  # noqa: E731
        out[m] = {"at1_12": g("at1"), "at1_10": g("at1", "mAP_10cls"), "at2_10": g("at2", "mAP_10cls"),
                  "tight_12": g("tight"), "per_class_at1": r.get("at1", {}).get("per_class")}
        fv = OUT_ROOT / m / "val" / "summary.json"  # Middlesbrough: validación de todos (elige época), nadie entrenó con él
        if fv.exists():
            rv = {k.split("/")[1]: v for k, v in json.loads(fv.read_text())["results"].items() if k.startswith("snms")}
            out[m]["val_at1_10"] = rv.get("at1", {}).get("mAP_10cls")
    return out


def footpass_f1(model: str) -> dict | None:
    base = OUT_ROOT_PCBAS / model / "val_merged"
    if not (base / "summary.json").exists():
        return None
    games = json.loads((base / "summary.json").read_text())["games"]
    preds_dir = next(base.glob("snms*")) / "preds"
    gts, prs = {}, {}
    for game in games:
        gt = json.loads((OUT_ROOT_PCBAS / "labels" / game / "Labels-ball.json").read_text())["annotations"]
        pr = json.loads((preds_dir / game / "results_spotting.json").read_text())["predictions"]
        for name, label in CLASS_MAP.items():
            gts.setdefault(name, []).append([float(a["position"]) for a in gt if a["label"] == label])
            prs.setdefault(name, []).append([(float(a["position"]), float(a["confidence"])) for a in pr
                                             if a["label"] == label])

    def counts(thr: float, name: str) -> tuple[int, int, int]:
        tot = np.zeros(3, int)
        for g, p in zip(gts[name], prs[name]):
            tot += match(g, [x for x in p if x[1] >= thr])
        return tuple(int(v) for v in tot)

    def f1(tp, fp, fn):
        return 200 * tp / (2 * tp + fp + fn) if tp else 0.0

    res = {}
    for thr in UMBRALES:
        c = {n: counts(thr, n) for n in CLASS_MAP}
        tp, fp, fn = (sum(v[k] for v in c.values()) for k in range(3))
        res[thr] = {"macro": float(np.mean([f1(*v) for v in c.values()])), "micro": f1(tp, fp, fn),
                    "per_class": {n: round(f1(*v), 1) for n, v in c.items()}}
    best = max(UMBRALES, key=lambda t: res[t]["macro"])
    return {"oficial_0.15": res[0.15], "mejor_umbral": best, "oraculo": res[best]}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    test = snbas_test()
    fp = {m: footpass_f1(m) for m in FOOTPASS_MODELOS}
    fp = {m: v for m, v in fp.items() if v}
    json.dump({"snbas_test": test, "footpass_val": fp, "modelos": MODELOS,
               "publicado": {"snbas_test": SNBAS_TEST_P, "adaspot_t11": ADASPOT_T11, "tdeed_t7": TDEED_T7,
                             "pave_val": PAVE_VAL}},
              open(OUT / "tablas.json", "w"), indent=1, ensure_ascii=False)

    f = lambda v: "—" if v is None else f"{v:.1f}"  # noqa: E731
    print("\n## SN-BAS test (Stoke + Reading)\n\n| Modelo | mAP@1 12 cl. | mAP@1 10 cl. (δ=0,5 s) | mAP@2 10 cl. (δ=1 s) "
          "| tight 12 cl. | Middlesbrough mAP@1 10 cl. | Limpieza |\n|---|---|---|---|---|---|---|")
    for m, v in test.items():
        print(f"| `{m}` | {f(v['at1_12'])} | {f(v['at1_10'])} | {f(v['at2_10'])} | {f(v['tight_12'])} | {f(v.get('val_at1_10'))} | {MODELOS[m][2]} |")
    if "AdaSpot_big" in test:
        pc = test["AdaSpot_big"]["per_class_at1"]
        print("\n## AdaSpot-b por clase, AP@0,5 s: medido frente a la tabla 11\n\n| Clase | Medido | Tabla 11 | Δ |\n|---|---|---|---|")
        for c, p in ADASPOT_T11.items():
            print(f"| {c} | {pc[c]:.1f} | {p:.1f} | {pc[c] - p:+.1f} |")
    if "SoccerNetBall_test" in test:
        pc = test["SoccerNetBall_test"]["per_class_at1"]
        print("\n## T-DEED `SoccerNetBall_test` por clase, AP@1: medido frente a Revisited tabla 7\n\n"
              "| Clase | Medido | Tabla 7 | Δ |\n|---|---|---|---|")
        for c, p in TDEED_T7.items():
            print(f"| {c} | {pc[c]:.1f} | {p:.1f} | {pc[c] - p:+.1f} |")
    cls = list(CLASS_MAP)
    print("\n## FOOTPASS val (game_18/24/47), solo clase, ±12 frames\n\n| Modelo | Macro-F1@0,15 | Micro-F1@0,15 | "
          + " | ".join(cls) + " | Macro oráculo (umbral) |\n|" + "---|" * (len(cls) + 4))
    print("| PAVE [P] (con equipo y dorsal) | 60,9 | — | " + " | ".join(f"{PAVE_VAL[c]:.1f}" for c in cls) + " | — |")
    for m, v in fp.items():
        o = v["oficial_0.15"]
        print(f"| `{m}` | {o['macro']:.1f} | {o['micro']:.1f} | " + " | ".join(f"{o['per_class'][c]:.1f}" for c in cls)
              + f" | {v['oraculo']['macro']:.1f} ({v['mejor_umbral']:.2f}) |")


if __name__ == "__main__":
    main()
