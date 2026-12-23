"""Tabla de la comparativa de highlights con y sin audio (§7.17) a partir de los JSON de
``analytics.highlights.evaluate --json`` (uno por variante y brazo de VLM).

    python -m scripts.benchmark.highlights_audio_compare output/highlights_eval/metrics
    # ficheros: <variante>.<vlm|novlm>.json; cada uno con las claves de partido del GT
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

VARIANTS = ["sin_audio", "audio_fijo", "audio_relativo", "audio_fijo_grada", "audio_relativo_grada",
            "audio_corto", "audio_corto_relativo", "audio_corto_relativo_libre",
            "audio_fijo_grada_veto", "audio_corto_grada_veto", "audio_fijo_grada_veto5", "audio_corto_relativo_grada_veto5"]
NAMES = {"sin_audio": "Sin audio", "audio_fijo": "Audio fijo 6 dB (producción)", "audio_relativo": "Audio relativo 10/h",
         "audio_fijo_grada": "Audio fijo + grada AST", "audio_relativo_grada": "Audio relativo + grada AST",
         "audio_corto": "Audio corto 3 s / 8 dB", "audio_corto_relativo": "Audio corto 3 s relativo 10/h",
         "audio_corto_relativo_libre": "Audio corto 3 s relativo, sin exigir balón",
         "audio_fijo_grada_veto": "Audio fijo + grada AST como veto", "audio_corto_grada_veto": "Audio corto 3 s / 8 dB + grada AST como veto",
         "audio_fijo_grada_veto5": "Audio fijo + grada AST como veto, umbral 5",
         "audio_corto_relativo_grada_veto5": "Audio corto 3 s relativo + grada AST como veto, umbral 5"}


def n(x, total) -> str:
    return "–" if x is None or total is None else f"{round(x * total)}/{total}"


def row(m: dict) -> list[str]:
    cc = m["clip_content"]
    scored = m["n_clips"]
    return [
        str(m["n_candidates"]),
        n(m["cand_recall"], m["n_goals"]), n(m["judged_recall"], m["n_goals"]), n(m["clip_recall"], m["n_goals"]),
        f"{m['goal_labelled']}/{m['n_goals']}", str(m["false_goal_labels"]),
        n(m["chance_cand_recall"], m["n_chances"]), n(m["chance_clip_recall"], m["n_chances"]),
        f"{cc['gol']} / {cc['ocasión']} / {cc['otro']} / {cc['nada']}" + (f" (+{m['n_clips_outside_range']} fuera)" if m["n_clips_outside_range"] else ""),
        str(scored),
    ]


HEAD = ["Variante", "Cand.", "Goles cand.", "Goles al VLM", "Goles en clip", "Etiq. gol", "Gol falso", "Ocas. cand.",
        "Ocas. en clip", "Clips: gol / ocasión / otro / nada", "Clips"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("metrics_dir", type=Path)
    ap.add_argument("--arms", nargs="+", default=["novlm", "vlm"])
    args = ap.parse_args()
    data: dict[tuple[str, str], dict] = {}
    for p in sorted(args.metrics_dir.glob("*.json")):
        parts = p.stem.split(".")
        if len(parts) == 2 and parts[0] in VARIANTS and parts[1] in args.arms:
            data[(parts[0], parts[1])] = json.loads(p.read_text())
    matches = sorted({k for d in data.values() for k in d})
    for arm in args.arms:
        for match in matches:
            rows = [(v, data[(v, arm)][match]) for v in VARIANTS if (v, arm) in data and match in data[(v, arm)]]
            if not rows:
                continue
            m0 = rows[0][1]
            print(f"\n### {match} — {'con VLM' if arm == 'vlm' else 'solo reglas'} ({m0['n_goals']} goles, "
                  f"{m0['n_chances']} ocasiones anotadas)\n")
            print("| " + " | ".join(HEAD) + " |")
            print("|" + "---|" * len(HEAD))
            for v, m in rows:
                print("| " + " | ".join([NAMES[v]] + row(m)) + " |")
        # Totales por brazo
        print(f"\n### Total — {'con VLM' if arm == 'vlm' else 'solo reglas'}\n")
        print("| Variante | Goles en clip | Etiq. gol | Gol falso | Ocasiones en clip | Clips con jugada / clips |")
        print("|---|---|---|---|---|---|")
        for v in VARIANTS:
            if (v, arm) not in data:
                continue
            ms = [m for m in data[(v, arm)].values()]
            g = sum(m["n_goals"] for m in ms)
            ch = sum(m["n_chances"] for m in ms)
            clips = sum(m["n_clips"] for m in ms)
            with_play = sum(m["clip_content"]["gol"] + m["clip_content"]["ocasión"] for m in ms)
            print(f"| {NAMES[v]} | {sum(round(m['clip_recall'] * m['n_goals']) for m in ms if m['n_goals'])}/{g} | "
                  f"{sum(m['goal_labelled'] for m in ms)}/{g} | {sum(m['false_goal_labels'] for m in ms)} | "
                  f"{sum(round(m['chance_clip_recall'] * m['n_chances']) for m in ms if m['n_chances'])}/{ch} | "
                  f"{with_play}/{clips} |")


if __name__ == "__main__":
    main()
