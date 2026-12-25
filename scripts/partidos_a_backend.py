"""Da de alta en el backend los partidos ya analizados por ``scripts/partidos_youtube.sh``, para verlos en el frontend.

Por cada carpeta de ``output/partidos/`` con ``video.mp4`` y ``analisis/eventos.csv``: sube el vídeo por la API, crea el
partido, copia las cachés (T-DEED y audio) y el análisis, y lo marca como completado. No repite el análisis ni usa la
GPU. Los que ya están completados en el backend (mismo nombre) se saltan. El backend tiene que estar en marcha.

    docker exec -w /app Sports-Classification python -m scripts.partidos_a_backend                  # todos
    docker exec -w /app Sports-Classification python -m scripts.partidos_a_backend betis_c_sevilla_c # solo ese

El vídeo se copia a ``backend/storage`` (ocupa lo mismo que ``video.mp4``).
"""
from __future__ import annotations

import argparse
import datetime
import json
import shutil
import sys
import urllib.request
from pathlib import Path


def api(url: str, cuerpo: dict | None = None, metodo: str | None = None):
    datos = json.dumps(cuerpo).encode() if cuerpo is not None else None
    req = urllib.request.Request(url, data=datos, method=metodo, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def sube_video(url: str, video: Path) -> str:
    """Formulario multipart enviado por trozos: el vídeo (varios GB) no se carga en memoria."""
    marca = "----partidosabackend7f3a"
    cabeza = (f'--{marca}\r\nContent-Disposition: form-data; name="file"; filename="{video.name}"\r\n'
              "Content-Type: video/mp4\r\n\r\n").encode()
    cola = f"\r\n--{marca}--\r\n".encode()

    def trozos():
        yield cabeza
        with open(video, "rb") as f:
            while b := f.read(4 << 20):
                yield b
        yield cola

    req = urllib.request.Request(f"{url}/videos/upload", data=trozos(), method="POST", headers={
        "Content-Type": f"multipart/form-data; boundary={marca}",
        "Content-Length": str(len(cabeza) + video.stat().st_size + len(cola))})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)["id"]


def alta(carpeta: Path, url: str, storage: Path, existentes: dict) -> str:
    nombre = carpeta.name
    partido = existentes.get(nombre)
    if partido and partido["status"] == "completed":
        return "ya estaba"
    if partido is None:  # si una ejecución anterior se cortó tras crear el partido, se aprovecha
        video_id = sube_video(url, carpeta / "video.mp4")
        partido = api(f"{url}/matches", {"name": nombre, "parts": [{"kind": "full", "video_id": video_id}]})
    parte = partido["parts"][0]
    video_id = parte["video"]["id"]
    dir_video = storage / "videos" / video_id
    if not dir_video.is_dir():
        raise RuntimeError(f"el backend no guarda los vídeos en {storage}: indica su carpeta con --storage")

    for cache in carpeta.glob("video.*.npz"):  # el backend guarda el vídeo como source.mp4
        shutil.copy2(cache, dir_video / ("source" + cache.name[len("video"):]))
    dir_parte = storage / "outputs" / partido["id"] / parte["id"]
    shutil.copytree(carpeta / "analisis", dir_parte / "output", dirs_exist_ok=True)
    ahora = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (dir_parte / "run.json").write_text(json.dumps({
        "match_id": partido["id"], "part_id": parte["id"], "video_id": video_id, "mode": "full-match",
        "status": "completed", "stage": None, "created_at": ahora, "started_at": ahora, "finished_at": ahora,
        "error": None, "exit_code": 0, "pid": None, "pipeline_commit": None,
        "command": ["python", "-m", "scripts.partidos_a_backend", nombre]}, indent=2))
    analisis = api(f"{url}/matches/{partido['id']}/parts/{parte['id']}/reingest", metodo="POST")
    return f"hecho, {len(analisis['events'])} eventos (partido {partido['id']})"


def main() -> None:
    ap = argparse.ArgumentParser(description="Da de alta en el backend los partidos analizados de output/partidos")
    ap.add_argument("nombres", nargs="*", help="carpetas de output/partidos (por defecto, todas las analizadas)")
    ap.add_argument("--carpeta", type=Path, default=Path("output/partidos"))
    ap.add_argument("--api", default="http://localhost:8100/api")
    ap.add_argument("--storage", type=Path, default=Path("backend/storage"))
    a = ap.parse_args()
    carpetas = [a.carpeta / n for n in a.nombres] or sorted(p.parent.parent for p in a.carpeta.glob("*/analisis/eventos.csv"))
    if not carpetas:
        sys.exit(f"no hay partidos analizados en {a.carpeta}")
    try:
        existentes = {m["name"]: m for m in api(f"{a.api}/matches")}
    except OSError as e:
        sys.exit(f"el backend no responde en {a.api}: {e}")
    fallos = 0
    for c in carpetas:
        try:
            if not (c / "video.mp4").is_file() or not (c / "analisis" / "eventos.csv").is_file():
                raise RuntimeError("falta video.mp4 o analisis/eventos.csv")
            print(f"{c.name}: {alta(c, a.api, a.storage, existentes)}", flush=True)
        except Exception as e:
            fallos += 1
            detalle = e.read().decode(errors="replace")[:300] if hasattr(e, "read") else ""
            print(f"{c.name}: FALLÓ: {e} {detalle}", flush=True)
    print("FIN con fallos" if fallos else "FIN: todo correcto")
    sys.exit(bool(fallos))


if __name__ == "__main__":
    main()
