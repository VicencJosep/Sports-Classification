"""Candidatos a gol por audio, sin modelos: envolvente RMS del audio por segundo (ffmpeg), picos de griterío separados
entre sí y hojas de contactos con fotogramas posteriores para comprobar a ojo el saque de centro.

Es la receta con la que se localizaron a mano los 6 goles de Vandalia–Colomera el 2026-11-28 (`output/vandalia_frames/`):
sirve para orientar una anotación a ciegas (qué parte anotar, dónde mirar) y es la base de una futura confirmación de gol
por audio + saque de centro en el pipeline. Ojo: también disparan los cambios, los finales de parte, la megafonía y las
ocasiones falladas; el saque de centro posterior (ambos equipos en su mitad, balón en el centro) es lo que confirma.

Uso (contenedor, desde /app):
    python -m scripts.audio_goal_candidates --video temp/vandalia/vandalia_colomera_1080p30.mp4 --out output/audio_goles/vandalia
Salidas en --out: rms.txt (dB por segundo), candidatos.json y candidatos.md (picos ordenados por tiempo) y sheet_N.jpg
(una fila por candidato, un fotograma por desplazamiento de --offsets). `--no-sheets` solo calcula los picos.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
from pathlib import Path


def rms_por_segundo(video: Path, out: Path, reuse: bool) -> list[float]:
    """Devuelve el nivel RMS (dB) de cada segundo de audio; -90 dB si ffmpeg da -inf (silencio)."""
    if not (reuse and out.exists()):
        af = ("aresample=8000,asetnsamples=8000,astats=metadata=1:reset=1,"
              f"ametadata=print:key=lavfi.astats.Overall.RMS_level:file={out}")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(video), "-vn", "-af", af, "-f", "null", "-"],
                       check=True)
    vals = []
    for line in out.read_text().splitlines():
        m = re.search(r"RMS_level=(-?[\d.]+|-inf)", line)
        if m:
            vals.append(-90.0 if m.group(1) == "-inf" else float(m.group(1)))
    return vals


def picos(vals: list[float], ventana: int, top: int, sep_min: int) -> tuple[list[dict], float]:
    """Picos de la envolvente suavizada (media móvil de `ventana` s), de mayor a menor, separados ≥ `sep_min` s."""
    n = len(vals)
    mediana = statistics.median(vals)
    suav = [sum(vals[i:i + ventana]) / ventana for i in range(max(n - ventana, 1))]
    elegidos: list[tuple[int, float]] = []
    for i in sorted(range(len(suav)), key=lambda k: -suav[k]):
        if all(abs(i - j) >= sep_min for j, _ in elegidos):
            elegidos.append((i, suav[i]))
        if len(elegidos) >= top:
            break
    elegidos.sort()
    return [{"t": t, "mmss": f"{t // 60}:{t % 60:02d}", "db": round(v, 1), "sobre_mediana_db": round(v - mediana, 1)}
            for t, v in elegidos], mediana


def hojas(video: Path, cands: list[dict], offsets: list[int], out_dir: Path, dur: int, filas: int = 8,
          w: int = 480, h: int = 270) -> list[Path]:
    """Una hoja de contactos por cada `filas` candidatos: fila = candidato, columna = fotograma en t + offset."""
    from PIL import Image, ImageDraw  # solo hace falta con hojas

    rutas = []
    for k in range(0, len(cands), filas):
        grupo = cands[k:k + filas]
        hoja = Image.new("RGB", (w * len(offsets), h * len(grupo)), "black")
        dib = ImageDraw.Draw(hoja)
        for r, c in enumerate(grupo):
            for col, o in enumerate(offsets):
                t = min(max(c["t"] + o, 0), max(dur - 2, 0))
                tmp = out_dir / "_frame.jpg"
                subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(t), "-i", str(video), "-frames:v", "1",
                                "-vf", f"scale={w}:{h}", str(tmp)], check=True)
                hoja.paste(Image.open(tmp), (col * w, r * h))
                dib.rectangle([col * w, r * h, col * w + 150, r * h + 18], fill="black")
                dib.text((col * w + 3, r * h + 3), f"{c['mmss']} {o:+d}s = {t // 60}:{t % 60:02d}", fill="yellow")
        ruta = out_dir / f"sheet_{k // filas + 1}.jpg"
        hoja.save(ruta, quality=80)
        rutas.append(ruta)
    (out_dir / "_frame.jpg").unlink(missing_ok=True)
    return rutas


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="carpeta de salida")
    ap.add_argument("--top", type=int, default=16, help="número de picos (por defecto 16)")
    ap.add_argument("--min-sep", type=int, default=120, help="separación mínima entre picos en s (120)")
    ap.add_argument("--window", type=int, default=8, help="ventana de suavizado en s (8)")
    ap.add_argument("--offsets", default="-5,20,45,70", help="desplazamientos en s de los fotogramas de cada fila")
    ap.add_argument("--no-sheets", action="store_true", help="solo picos, sin hojas de contactos")
    ap.add_argument("--reuse", action="store_true", help="reutilizar rms.txt si ya existe")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    vals = rms_por_segundo(args.video, args.out / "rms.txt", args.reuse)
    cands, mediana = picos(vals, args.window, args.top, args.min_sep)
    offsets = [int(x) for x in args.offsets.split(",")]
    rutas = [] if args.no_sheets else hojas(args.video, cands, offsets, args.out, len(vals))

    (args.out / "candidatos.json").write_text(json.dumps(
        {"video": str(args.video), "duracion_s": len(vals), "mediana_db": round(mediana, 1), "window_s": args.window,
         "min_sep_s": args.min_sep, "offsets_s": offsets, "candidatos": cands, "hojas": [str(r) for r in rutas]},
        indent=1, ensure_ascii=False))
    lineas = [f"# Candidatos a gol por audio: `{args.video.name}`", "",
              f"Duración {len(vals) // 60}:{len(vals) % 60:02d}, mediana {mediana:.1f} dB, suavizado {args.window} s, "
              f"separación ≥ {args.min_sep} s. Comprobar el saque de centro en las hojas (`sheet_N.jpg`, fila = candidato).", "",
              "| Vídeo | dB | Sobre la mediana | Veredicto |", "|---|---:|---:|---|"]
    lineas += [f"| {c['mmss']} | {c['db']} | +{c['sobre_mediana_db']} | |" for c in cands]
    (args.out / "candidatos.md").write_text("\n".join(lineas) + "\n")
    for c in cands:
        print(f"{c['mmss']:>6}  {c['db']:6.1f} dB  (+{c['sobre_mediana_db']:.1f})")
    print(f"{len(cands)} candidatos -> {args.out}/candidatos.md" + (f", {len(rutas)} hojas" if rutas else ""))


if __name__ == "__main__":
    main()
