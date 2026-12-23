"""Evalúa modelos guardados de ``entrenar.py`` con las posiciones de nuestro tracking (npz de ``preparar_tracking.py``) en
los 3 partidos de val de FOOTPASS, frente al mismo modelo con las posiciones de FOOTPASS (su receta de entrenamiento) y
al control sin posiciones.

Uso (contenedor): python scripts/estado_juego/evaluar_tracking.py --variante base
                  --modelos t_plano_sinrol,t_plano_sinrol_der,d_todo,d_en_plano [--exportar] [--oficial] [--gpu 0]
Con ``--exportar`` escribe la caché ``<vídeo>.tdeed.EJ_<variante>_<modelo>.npz`` (formato del pipeline) y con
``--oficial`` corre ``eval_bas.py`` y ``oficial.py`` sobre ellas (Macro-F1@0,15 oficial de PCBAS).
Métrica interna = macro-F1@0,15 a ±6 pasos de ``entrenar.evaluar`` (la oficial sale de ``oficial.py``).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.estado_juego.entrenar import SALIDA, Partido, evaluar, exportar, particion  # noqa: E402
from scripts.estado_juego.preparar import CLASES  # noqa: E402
from scripts.estado_juego.preparar_tracking import DATOS_T  # noqa: E402
from scripts.estado_juego.sensibilidad import cargar  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variante", required=True, help="subcarpeta de datasets/.../estado_juego_tracking/")
    ap.add_argument("--modelos", required=True, help="nombres de output/estado_juego/ separados por comas")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--exportar", action="store_true")
    ap.add_argument("--oficial", action="store_true")
    ap.add_argument("--salida", type=Path, default=None, help="markdown de salida (por defecto output/estado_juego/tracking/eval_<variante>.md)")
    args = ap.parse_args()
    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    _, _, val = particion()
    datos = DATOS_T / args.variante
    faltan = [g for g in val if not (datos / f"{g}.npz").exists()]
    if faltan:
        raise SystemExit(f"faltan npz en {datos}: {faltan}")

    filas = [f"# Posiciones de nuestro tracking (`{args.variante}`) en los modelos de la segunda etapa", "",
             "Métrica interna macro-F1@0,15 (±6 pasos) en los 3 de val. «FOOTPASS» = el mismo modelo con las posiciones del h5 "
             "tratadas con su receta de entrenamiento; «nuestras» = con los npz de `preparar_tracking.py`.", "",
             "| Modelo | Receta de entrenamiento | FOOTPASS | Nuestras | Δ | " + " · ".join(CLASES) + " (nuestras) |",
             "|---|---|---|---|---|---|"]
    resumen = {}
    for nombre in [m.strip() for m in args.modelos.split(",") if m.strip()]:
        margs = json.load(open(SALIDA / nombre / "mejor.json"))["args"]
        modelo = cargar(nombre, dev)
        W, radio = margs["W"], margs["radio"]
        receta = margs.get("degradar", "") or ("sin posiciones" if margs.get("sin_posiciones") else "perfecta")
        p_fp = [Partido(g, radio, degradar=margs.get("degradar", ""), balon=margs.get("balon", False)) for g in val]
        p_tr = [Partido(g, radio, datos=datos) for g in val]
        m_fp, _, _ = evaluar(modelo, p_fp, W, dev)
        m_tr, f1_tr, _ = evaluar(modelo, p_tr, W, dev)
        resumen[nombre] = {"receta": receta, "footpass": m_fp, "nuestras": m_tr, "f1_nuestras": dict(zip(CLASES, f1_tr))}
        filas.append(f"| `{nombre}` | {receta} | {m_fp:.1f} | **{m_tr:.1f}** | {m_tr - m_fp:+.1f} | "
                     + " · ".join(f"{100 * f:.0f}" if f <= 1 else f"{f:.0f}" for f in f1_tr) + " |")
        print(filas[-1], flush=True)
        if args.exportar:
            exportar(modelo, p_tr, W, dev, f"{args.variante}_{nombre}")
    if args.oficial and args.exportar:
        nombres = [f"EJ_{args.variante}_{m}" for m in resumen]
        for n in nombres:
            subprocess.run([sys.executable, "scripts/benchmark/eval_bas.py", "--model", n, "--dataset", "pcbas", "--merge-high-pass"],
                           cwd=ROOT, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        r = subprocess.run([sys.executable, "scripts/estado_juego/oficial.py", *nombres], cwd=ROOT, capture_output=True, text=True)
        filas += ["", "## Oficial (Macro-F1@0,15 de PCBAS, `oficial.py`)", "", r.stdout.strip()]
        print(r.stdout)
    out = args.salida or (ROOT / "output/estado_juego/tracking" / f"eval_{args.variante}.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(filas) + "\n")
    out.with_suffix(".json").write_text(json.dumps(resumen, indent=1, default=float))
    print(f"→ {out}")


if __name__ == "__main__":
    main()
