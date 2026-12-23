# Uso — mejores jugadas (`analytics/highlights`)

> Sección sacada del README el 2026-11-09, sin cambios de contenido.

Tras analizar un partido, selecciona 3-6 jugadas (goles, ocasiones, carreras, rachas de tiros) y las recorta en
clips con la jugada entera: arranque de la posesión, momento clave y celebración/repeticiones. No es "gol ± 5 s":
los candidatos salen de reglas sobre lo que ya calculó el pipeline, y un VLM decide cuáles valen y dónde cortar.

```bash
# Partido analizado por el backend (rutas resueltas desde backend/storage):
docker exec -w /app Sports-Classification python -m analytics.highlights \
    --backend-match 433f62c92b727870 --out output/highlights/mallorca
# Rutas explícitas (lo que deja `python -m main --mode full-match`):
docker exec -w /app Sports-Classification python -m analytics.highlights \
    --video partido.mp4 --pipeline-output output/mipartido --out output/mipartido/highlights
# --no-vlm: solo reglas (19 s/partido).  --no-cut: sin clips.  --force: rehacer señales y veredictos.
```

Salida en `--out`: `highlights.json` (clips con inicio/fin, etiqueta, título y descripción en castellano,
puntuaciones y candidatos), `clip_NN.mp4` (resolución original, recodificado para corte exacto, fundidos de
0,4 s) y las cachés `signals.npz` / `candidates.json` / `vlm_cache.json`.

**Cómo funciona** (`config.HighlightsConfig` tiene todos los umbrales y pesos):

1. **Señales** (`signals.py`, rejilla de 0,5 s): curvas de T-DEED de las dos cabezas SIN umbral (un gol de
   juvenil puntúa SHOT 0,1-0,2 y no llega a `telemetry.json`), excitación del audio (RMS sobre la mediana móvil
   de 5 min, sostenida 15 s: una celebración dura, un silbato no), poseedor/equipo y posiciones en metros.
2. **Candidatos** (`candidates.py`): anclas = picos de tiro/gol, picos de audio con el balón en juego y eventos
   emitidos; la jugada crece hacia atrás por la cadena de acciones del equipo atacante hasta el balón parado
   anterior. Puntuación por reglas (tiro, gol, audio, pases, metros de conducción, tiros en 60 s, cercanía a
   portería, saque de centro después).
3. **VLM** (`vlm.py`, Qwen3.5 con visión; por defecto el Ollama de `localhost:11434`, también vLLM u otro
   servidor OpenAI-compatible con `vlm_api="openai"`): juicio por jugada con frames densos (1/s) en el
   momento clave, **ranking relativo** de todos los candidatos en una sola llamada de texto, y clasificación
   de los frames posteriores (acción / celebración / grada / repetición / vuelta / juego) para fijar el fin.
4. **Gol = VLM + contexto**: el modelo confunde gol con parada; lo fiable es lo que pasa después (saque de
   centro = gol; córner o banda = no) y el griterío. Sin audio, un gol que solo afirma el VLM se queda en
   "ocasión". Dos jugadas casi seguidas (parada → córner → gol) van en un mismo clip.

**Audio** (`docs/comparativa_benchmark.md` §7.15-7.17): `audio_enabled=false` lo ignora del todo (anclas, rasgos,
cola del clip y decisión de gol). `audio_anchor_mode="relative"` sustituye el umbral fijo de 6 dB por los
`audio_peaks_per_hour` picos más altos de cada partido (el nivel depende del micrófono). `audio_crowd_enabled=true`
calcula la grada de AST (AudioSet: *cheering* / *crowd* / *applause* sobre la mediana móvil; ~4 min de GPU por
partido, cacheada en `signals.npz`), que no sube con las protestas de una falta: da anclas (`crowd`), el rasgo
`crowd` de reglas (`w_crowd`), la red de seguridad del VLM y el voto de gol probable (`goal_crowd_min`); con
`audio_crowd_veto=true`, un griterío con grada por debajo de `goal_crowd_min` no cuenta para la decisión de gol
(protestas por una falta; en §7.17 el veto con umbral 5 quita los goles falsos de Vandalia sin perder ninguno).
`audio_window_s` es la ventana de la media hacia delante del audio (15 s mide el griterío de un estadio; 3 s la
celebración corta de un campo amateur, que en 15 s se diluye a 2-3 dB; §7.17). Los rasgos de audio de un candidato
y el fin provisional de su clip cubren todo el grupo de anclas fusionadas, no solo el ancla (el griterío puede
quedar 10-15 s después del tiro que da el ancla). Para probar variantes:
`python -m analytics.highlights.evaluate --rerun --set audio_anchor_mode=relative ...`; con `--restrict-range`
(→ `time_range_s`) solo hay anclas en el tramo anotado del partido (`annotated_range_s`). En partidos sin tracking,
`scripts/benchmark/telemetry_lite.py` fabrica la telemetría a partir de la caché de T-DEED.

Medido (2026-10-16): Mallorca–Barcelona juvenil, los 2 goles seleccionados (ninguno estaba en la telemetría)
y ningún gol falso; Espanyol–Damm (0 goles) y Middlesbrough (20 min, sin audio) sin goles falsos. Con VLM
tarda ~2 min por partido (3-4 s por consulta con la GPU libre; Ollama y el pipeline no caben a la vez en la
4090, por eso el backend los serializa).

Desde el backend: casilla "Generate highlights automatically" al subir el vídeo (`POST /api/matches/{id}/analysis`
con `{"highlights": true}`) o pestaña *Highlights* del partido (`POST .../parts/{part}/highlights`); los clips se
reproducen y descargan desde ahí. Subirlos a YouTube con `automation/molmo_publisher.py` queda como siguiente paso.
