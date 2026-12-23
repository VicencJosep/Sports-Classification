"""Cifra oficial de PCBAS (Macro-F1@0,15, ±12 fotogramas, solo clase) de los modelos del experimento, con el mismo código
que §7.39 (``comparacion_oficial.footpass_f1``), frente a ``SNB_tv3``, ``SNB_tv3L`` y PAVE.

Antes hay que generar las predicciones de cada modelo:
  python scripts/benchmark/eval_bas.py --model EJ_<nombre> --dataset pcbas --merge-high-pass
Uso: python scripts/estado_juego/oficial.py EJ_ambas EJ_solo_spot EJ_solo_pos
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.benchmark.comparacion_oficial import CLASS_MAP, PAVE_VAL, footpass_f1  # noqa: E402

REFERENCIAS = ["SNB_tv3", "SNB_tv3L"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("modelos", nargs="*")
    args = ap.parse_args()
    cols = list(CLASS_MAP)
    print("| Modelo | Macro-F1@0,15 | Micro | " + " | ".join(cols) + " | Macro oráculo (umbral) |")
    print("|---" * (len(cols) + 4) + "|")
    print("| PAVE [P] (con equipo y dorsal) | **60,9** | — | " + " | ".join(f"{PAVE_VAL.get(c, float('nan')):.1f}" for c in cols)
          + " | — |")
    for m in REFERENCIAS + args.modelos:
        r = footpass_f1(m)
        if r is None:
            print(f"| `{m}` | sin predicciones (`eval_bas.py --dataset pcbas --merge-high-pass`) |"); continue
        o = r["oficial_0.15"]
        print(f"| `{m}` | {o['macro']:.1f} | {o['micro']:.1f} | " + " | ".join(f"{o['per_class'][c]:.1f}" for c in cols)
              + f" | {r['oraculo']['macro']:.1f} ({r['mejor_umbral']}) |")


if __name__ == "__main__":
    main()
