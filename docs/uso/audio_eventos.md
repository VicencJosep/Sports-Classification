# Eventos por audio (`analytics/audio_events.py`)

Etapa del partido completo que corre después de confirmar los goles (`main.py`): añade a `telemetry.json` los tiros y
goles que el griterío delata y el spotter no emitió, con `source="audio"` (y `goal_source="audio"` en los goles). El
frontend pinta en la tarjeta del evento la etiqueta naranja «🔊 audio». La evidencia está en
`docs/comparativa_benchmark/7.36_audio_eventos_amateur.md`; los umbrales se eligieron sobre los 4 partidos amateur
anotados y están en `config.AudioEventsConfig`.

## Cadena

1. **Rasgos de audio** (`analytics/audio_features.py`, caché `<vídeo>.audio.npz` junto al vídeo): RMS cada 0,25 s sobre la
   mediana móvil de 5 min, silbato propio (racha tonal en 2-4,5 kHz) y AST (AudioSet, 527 clases) cada 1 s; unos 5 min de
   GPU por partido la primera vez.
2. **Candidatos**: los `peaks_per_hour` (20) picos más altos de la media de 3 s del RMS, ≥ `peak_min_db` (4 dB), separados
   20 s y con balón en juego (≥ 3 acciones de balón en [−90, +30] s: fuera quedan descanso, megafonía y calentamiento;
   la ventana es ancha porque la celebración de un gol deja 30-60 s sin acciones).
3. **Tiro**: en [pico − 12, pico + 2] s el SHOT del spotter de producción o del compañero `SNB_pano1` (caché
   `<vídeo>.tdeed.SNB_pano1.npz`, se calcula si falta: una pasada de T-DEED) ≥ 0,10 y sin silbato antes (racha < 0,25).
4. **Gol**: además, grada de AST (cheering / crowd / applause relativa) ≥ 4, silbato ≤ 0,10 y la clase GOAL de `SNB_pano1`
   ≥ 0,03 en la ventana (responde en 8 de los 9 goles medidos y no en las ocasiones muy celebradas).
5. **Marcador**: si el rótulo del marcador se leyó de forma fiable (≥ 80 % de lecturas válidas) y no cambia en [t − 5, t + 60] s,
   el gol de audio se queda en tiro (en Mallorca quita los dos goles falsos que son ocasiones muy celebradas).
6. **Sin duplicar**: si el pipeline ya tenía un tiro o gol a ≤ 5 s no se añade; un tiro del pipeline junto a un gol de audio
   pasa a gol (`source="audio"`); con un gol a ≤ 30 s no se añade otro.

`output/audio_events.json` (en la carpeta de salida del análisis) lista todos los candidatos con pico, grada, silbato,
SHOT y la decisión («gol», «tiro», «ya había tiro», «silbato antes (parada)», «sin tiro del spotter»).

## Uso

- Automático en `python -m main --mode full-match` (y por tanto en el backend). Apagar: `--skip-audio-events` o
  `AudioEventsConfig.enabled = False`.
- Prueba en seco sobre un análisis ya hecho (no toca `telemetry.json`; deja `telemetry.audio.json` y `audio_events.json`):

```bash
docker exec -w /app -e PYTHONPATH=/app Sports-Classification python -m analytics.audio_events \
    --source backend/storage/videos/<vídeo>/source.mp4 --output-dir backend/storage/outputs/<partido>/full/output --dry-run
```

- Solo acciones y audio, sin tracking (~35 min por parte en una GPU; el tracking completo tarda 3-4 h por parte):
  `CUDA_VISIBLE_DEVICES=1 python -m scripts.acciones_audio <partido>:<parte> ...`. Calcula las cachés de T-DEED y de audio,
  escribe la telemetría (acciones sin jugador, eventos, goles por marcador y eventos de audio), deja la parte como completada y
  la reingiere en el backend. El análisis normal posterior reutiliza esas cachés.
- Partidos nuevos sin backend, de la URL al resultado: `scripts/partidos_youtube.sh` (host; necesita ffmpeg, curl, docker y
  nvidia-smi). Lee `output/partidos/partidos.txt` (`nombre | URL o fichero | inicio | fin`), baja cada vídeo con yt-dlp y deno
  propios (`output/partidos/bin/`), recorta el tramo indicado, pasa a la mitad los de 50-60 fps, espera a que la GPU tenga
  memoria y lanza `scripts.acciones_audio --video`. Deja `output/partidos/<nombre>/analisis/{eventos.csv,telemetry.json,audio_events.json}`.
  - `eventos.csv`: tiempos del `video.mp4` recortado (no del original); `origen` = `spotter`, `scoreboard`, `kickoff` o `audio`;
    la confianza es el pico del spotter, 1 en los goles por marcador y el SHOT del spotter en los de audio; `estimado` = `si`
    en las clases sin verdad medida (faltas).
  - Reanudable. Variables: `GPU`, `VRAM_MB`, `COOKIES`, `MARCADOR=0` (no lee el rótulo con el VLM). Si Ollama no responde, el
    partido queda hecho con un aviso «sin marcador»; al acabar cada partido descarga el VLM de la GPU.
  - Parar: `kill <PID>` (sale al principio del log); para también el análisis de dentro del contenedor.
  - Cambiar inicio o fin: editar la lista y borrar `video.mp4`; el análisis anterior se aparta y las cachés se recalculan.
  - Si el contenedor tiene `/dev/shm` de 64 MB usa uno temporal de la misma imagen con 8 GB.
- Tests sin modelos: `docker exec -w /app Sports-Classification python -m pytest tests/test_audio_events.py -q`.
- Subir un partido al backend y encolar el análisis: `scripts/backend_add_match.sh "<nombre>" "<local>" "<visitante>" <1.ª.mp4>
  [<2.ª.mp4>]` (una parte `full` o dos). Para recortar previa, descanso y entrevistas de un directo: `scripts/recorte_partido.py`
  (fracción de césped por fotograma y hojas de contactos) y el reloj del rótulo; ejemplo en `temp/youtube/cortes.sh`.

## Precisión esperada (§7.36, 4 partidos, 65 picos)

- Goles: 9 de 9 entre los candidatos; con la regla de gol, 7 de 9 (los dos que faltan salen como «tiro» y en Mallorca los
  confirma el marcador) y 0-1 falsos en 3,2 h; sin la condición de GOAL del compañero, 8 de 9 con 4 falsos. Sin rótulo de marcador es la única fuente de goles en amateur (los spotters de TV dan GOAL < 0,05).
- Tiros: de los candidatos que quedan, poco más de la mitad son gol o tiro de la verdad; el resto son córners, libres y
  acciones cercanas a la grada. Por eso van marcados.
- No medido en grabaciones con narrador (retransmisión tipo TV): ahí la sonoridad es la voz y la grada de AST pierde
  sentido; revisar los eventos de audio con más cuidado.
