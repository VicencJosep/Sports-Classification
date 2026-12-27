# Identidad persistente: volcado, repetición, identidad v0 y banco

Plan y diseño en [docs/identidad/](../identidad/plan.md). Todo escribe en `output/identidad/`; nada toca `tracks.jsonl`
ni las salidas de §7.44. Comandos dentro del contenedor (`docker exec -w /app -e PYTHONPATH=/app Sports-Classification ...`)
salvo la cola, que va en el host.

| Paso | Comando | Sale |
|---|---|---|
| Cola de GPU (host, desacoplada) | `setsid nohup bash scripts/identidad/cola_gpu.sh J0 1 > output/identidad/logs/cola_J0.log 2>&1 < /dev/null &` | J0, J1, J2 `game_10`/`game_21`, J3 (pide `CONFIGURACION_CONGELADA=1`) |
| Pasada con volcado | `python scripts/identidad/volcar_partido.py game_10 --stride 1 [--end-frame N] [--etapas tracking,equipos,equipos_ref,calib] [--sin-volcado] [--spatial-only]` | `output/identidad/volcado/<nombre>/`: `manifest.json`, `part_*.npz`, `tracks.jsonl`, `team_*.npz`, `calib/`, `homography_2_5.jsonl` |
| Tracker repetido en CPU | `python scripts/identidad/reproducir.py VOLCADO [--stride 2] [--lost-track-buffer 144] [--set campo=valor] --salida X.jsonl --comparar OTRO/tracks.jsonl` | `tracks.jsonl` nuevo y coincidencia de la partición |
| Puerta G1 | `python scripts/identidad/puerta_g1.py --p1 ... --p2 ... --ref ... --atajo ... --salida output/identidad/g1/<n>` | `g1.md` y `g1.json` |
| Atajo del detector | `python scripts/identidad/atajo_detector.py --video V --frames 300 --salida X.json` | Forward completo frente a las 16 capas espaciales |
| Verdad de FOOTPASS | `python scripts/identidad/h5_identidad.py game_10 game_21` | `output/identidad/verdad/<partido>.json` (semántica de la nota 15 §8.1, rachas R, sustituciones) |
| Identidad v0 | `python scripts/identidad/enlazar.py VOLCADO --teams VOLCADO/teams.json [--plantilla p.json] --salida output/identidad/identidad/<n>` | `identity.json` (contrato de diseno.md §6) |
| Banco | `python scripts/identidad/banco.py game_10 --tracks VOLCADO/tracks.jsonl --teams ... [--identidad identity.json] [--homografia ...] --salida output/identidad/banco/<n>` | `pares.npz`, `banco.json` |

- **Volcado** (`core/det_dump.py`): por consulta del detector con score ≥ 0,1, caja, logits crudos de rol y dorsal,
  token de 256, ReID del tracker (normalizado en float16 y la norma aparte) y `flags` (filtro, candidata, emitida); por
  fotograma, afín de la GMC (`warp`, y `warp2` en los pares de un paso 1), `diff`, picos de las cabezas de campo y balón
  resuelto. Partes de 750 fotogramas, atómicas; ≈ 1,8 kB por fila (medido en CPU). Se lee con `det_dump.load(dir, bloque, columnas)`.
- **Enganches** en `core/tracking.py`, apagados por defecto: `query_idx` en `Detections.data`,
  `SoccerMasterDetector(keep_raw=True, spatial_only=False)`, `BotSortTracker(tap=True)`, `PlayerTracker(sink=...)` y
  `process_video(start_frame, end_frame)`. Calibración cruda: `ensure_calib_raw` y `solve_from_raw` en `core/homography.py`.
- **Fuga de H** arreglada: `propagate` anula la H no fiable sin ancla (`source: "untrusted"`) y `HomographySequence.load`
  descarta `source` nulo o `"untrusted"`, así que las cachés viejas se corrigen al leerlas. `tracking_vs_footpass.origen_h`
  la cuenta aparte.
- **Trampas**: los `tracker_id` de dos pasadas no se comparan literalmente (`det_dump.comparar_particiones`); una pasada
  reanudada deja `tracks_sesionN.jsonl` con ids que vuelven a empezar: regenerarlos con `reproducir.py`. `banco.py` y
  `h5_identidad.py` se niegan a abrir `game_18`, `game_24` y `game_47`.
