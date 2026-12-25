# Volcado: qué guarda la pasada de GPU para no tener que repetirla

Anexo de [plan.md](plan.md). La pasada de GPU cuesta horas por partido y hoy tira casi todo lo que calcula: del dorsal
solo guarda el `argmax`, del ReID del tracker nada, de la calibración solo la H ya resuelta. La regla es **volcar una
vez lo que depende de las redes y decidir en CPU todo lo demás**. Marcas: **[C]** leído en el código, **[M]** medido
(nota 14 = `docs/investigacion/research_notes/Estado del arte identidad persistente y posiciones/14_codigo_local_identidad.md`,
con sus guiones y salidas en `output/plan_identidad/`), **[I]** estimación.

Un prototipo ya lo ha probado en CPU sobre un plano de televisión de 2,4 s (30 fotogramas a paso 2) con SoccerMaster,
BoT-SORT y OSNet reales [M nota 14]: con el enganche puesto la salida es idéntica byte a byte; BoT-SORT, alimentado
solo con lo guardado y una imagen vacía, repite los 30 registros a 2,5 ms por fotograma; y la detección de un
fotograma no depende de los otros 29 del lote. **Nada de eso está comprobado en GPU, con media precisión ni en un
partido entero**: es lo que mide la puerta G1 (§4).

## 1. Qué se vuelca

Unidad: la **consulta** del detector con puntuación de persona ≥ 0,1 (el umbral de `_to_sv` y el umbral bajo de
BoT-SORT), llegue o no a emitirse. La clave es `(frame_idx, query_idx)`: `PostProcess` devuelve el índice de consulta
de cada caja (`topk_boxes`) y con una sola clase cada consulta sale como mucho una vez [C
`Soccer_Master/SoccerMaster/models/deformable_detr/deformable_detr.py:991`]. Una de cada cinco candidatas no llega hoy
a `tracks.jsonl` [M nota 14]; con ellas el tracker se puede repetir en CPU con otro buffer, otros umbrales u otro
paso.

**`det`**, una fila por consulta con puntuación ≥ 0,1 (≈ 1,8 kB):

| Campo | Tipo | Nota |
|---|---|---|
| `frame_idx`, `query_idx` | int32, int16 | El mismo `frame_idx` que en `tracks.jsonl`; consulta 0-299 |
| `xyxy`, `conf` | float32 ×4, float32 | Caja en píxeles del fotograma original (la que se emite, no la del filtro de Kalman) y sigmoide del logit de persona. En float32: por encima de 1.024 px float16 pierde el píxel, y la repetición del tracker debe ser exacta |
| `flags` | uint8 | Bit 0: pasa `_filter_persons` (área ≥ 300 px²). Bit 1: sobrevive a la NMS (candidata del tracker). Bit 2: emitida |
| `tracker_id` | int32 | El de esta pasada; −1 si no se emite |
| `role_logits`, `jn_logits`, `dh_logits`, `dt_logits` | float16 ×6, ×101, ×10, ×11 | Logits crudos de rol, dorsal holístico (la clase 100 es «no legible en este fotograma»), decena y unidad. Se guardan logits y no probabilidades: las cabezas se entrenaron con focal sigmoide [C `Soccer_Master/SoccerMaster/configs/default.yaml:177`] y la normalización se decide después con datos |
| `token` | float16 ×256 | Estado oculto de la consulta (`out["outputs"]`). Todos los logits son una función lineal exacta de él [M nota 14]: permite ajustar cabezas nuevas en CPU |
| `reid`, `reid_norm` | float16 ×512, float16 | OSNet de la candidata. Sale **sin normalizar** del codificador (norma 16-19 [M revisión de viabilidad]); se guarda normalizado y la norma aparte. Ceros si no es candidata |

**`weak`** (opcional, 26 B): consultas con puntuación entre 0,05 y 0,1, solo `frame_idx`, `query_idx`, `xyxy` y
`conf`. Seguro barato por si una detección débil ayuda a rellenar un hueco.

**`frame`**, una fila por fotograma procesado:

| Campo | Tipo | Nota |
|---|---|---|
| `frame_idx` | int32 | |
| `warp` | float32 2×3 | Afín de la compensación de movimiento de cámara (GMC) respecto al fotograma procesado anterior |
| `warp2` | float32 2×3 | Solo en fotogramas pares de una pasada a paso 1: afín respecto al fotograma −2, calculada con una segunda instancia de la GMC alimentada solo con los pares. La GMC depende únicamente de los dos fotogramas [C `ultralytics/trackers/utils/gmc.py`, `apply_sparseoptflow`], así que el paso 2 simulado recibe la misma afín que una pasada real a paso 2 |
| `n_det`, `n_cand`, `n_emit` | uint16 | Para comprobar la coherencia al leer |
| `diff` | float32 | Diferencia media de gris a 64 × 36 con el fotograma anterior: detector de corte de plano casi gratis |
| `campo_pts`, `campo_lin` | float16 (57, 3) y (23, 2, 3) | Picos de las cabezas de campo de SoccerMaster, que el forward ya ejecuta y hoy nadie lee [C `Soccer_Master/SoccerMaster/models/multi_task.py:109-116`]. Segunda opinión de calibración en todos los fotogramas |

**`team`**: PRTReID (256, float16) y su visibilidad de **toda candidata** (bit 1), sea cual sea su rol, con
`frame_idx` y `query_idx`. Hoy `assign_teams` solo embebe las detecciones emitidas de rol `player` y guarda la media
por tracklet [C `core/classification.py:622-633`]; como el rol falla y un tracker repetido emite otras cajas, lo
único del volcado que dependería de decisiones que luego se quieren corregir sería esto. Coste: ≈ +25 % de esa etapa
[I].

**`calib`** (PnLCalib): picos **antes del umbral**, puntos (57, 3) y líneas (23, 2, 3) en float16 (son enteros pares
≤ 958 en la rejilla de 960 × 540: caben exactos, y la H reconstruida es idéntica bit a bit [M nota 13]); y lo que hoy
se calcula y se tira: H en float64, número de puntos, inliers, error de reproyección y cámara de `from_homography`.
En los fotogramas **múltiplos de 2 o de 5** (60 %): el paso 5 de hoy no está contenido en el paso 2, y con la unión se
reproduce la línea base actual y se simulan después los pasos 2, 4, 5, 6 y 10.

**`manifest.json`**: versión del esquema; vídeo (ruta, tamaño, fps, resolución y fotogramas **realmente
decodificados**); paso; umbrales (puntuación 0,1; alto 0,25 y bajo 0,1 de BoT-SORT; NMS 0,7; área mínima 300;
`lost_track_buffer`); media precisión sí o no; nombres y tamaños de los pesos; mapas de clases; lista de partes con
sus rangos de fotogramas; identificador de la imagen; versiones de `torch`, `ultralytics` y `lap`; modelo de GPU y
carga media de la máquina; commit y `git status --porcelain` **leídos en el host** (dentro del contenedor `git` falla
por propiedad del directorio [M revisión de viabilidad]) y pasados por variable de entorno; y un **hash del
contenido** de `config.py`, `core/{tracking,osnet,classification,homography,camera_motion}.py`, el lanzador,
`Soccer_Master/SoccerMaster/{models,configs}` y `models/homography/PnLCalib`. El detector y la calibración viven en
carpetas que git ignora: el commit solo no identifica el código. La capa de identidad compara ese hash y se niega a
mezclar volcados con hashes distintos.

Formato: partes `npz` sin comprimir, una cada 750 fotogramas procesados (≈ 40 MB), escritas con tmp + rename. Cada
parte es atómica: una pasada cortada deja partes completas. Se leen por columnas solo con numpy. Los vectores en
float16 casi no comprimen (−24 % con gzip) [M nota 14]. No hay `pyarrow` ni `zarr` en el contenedor; `h5py` y `polars`
sí, y HDF5 vale como formato consolidado, no para escribir durante la pasada.

## 2. Tamaño

| Bloque | Por partido a paso 2 [I] | A paso 1 [I] |
|---|---|---|
| `det` (≈ 1,6 M de filas a paso 2: 1,44 por cada emitida [M nota 14, un plano]) | ≈ 2,9 GB | ≈ 5,8 GB |
| `team` (toda candidata) | ≈ 0,7 GB | ≈ 1,3 GB |
| `calib` + `frame` | ≈ 0,15 GB | ≈ 0,25 GB |
| `tracks.jsonl`, `tracks_2d.jsonl` | ≈ 0,4 GB | ≈ 0,8 GB |
| **Total** | **≈ 4 GB** | **≈ 8 GB** |

Los cocientes salen de un solo plano: el error puede ser del ± 30 %. Desarrollo a paso 1 y val a paso 2 son ≈ 28 GB;
todo a paso 1, ≈ 40 GB. En `mint2` hay 294 GB libres en el disco de datos (al 92 %): cabe, con una parada si baja de
150 GB. Regla del usuario: nada de copiar ni descargar mientras se calcula (disco mecánico).

## 3. Dónde se engancha

Todo son parámetros opcionales con el valor actual por defecto: sin ellos, las salidas de hoy no cambian. Las líneas
sin fichero son de `core/tracking.py` [C, comprobadas en el prototipo de la nota 14].

1. `_with_role_data` (`:242-250`) añade `data["query_idx"]` (int16; −1 si no se pasa). Tiene que ser ahí porque
   `sv.Detections.merge` (`:538`) exige las mismas claves en personas y balón, y esa función la usan todos los
   detectores y los dobles de `tests/test_tracking_botsort.py`.
2. `SoccerMasterDetector._to_sv` (`:471-505`) pasa `res["topk_boxes"][keep]` a `_with_role_data`.
3. `SoccerMasterDetector.detect` (`:415-456`), con `keep_raw=True`: deja en `self.last_raw[i]`, para cada fotograma
   real del lote, `query_idx`, `token` y los cuatro logits de las consultas con puntuación ≥ 0,1, y los picos de las
   dos cabezas de campo, en CPU y float16. Los arrays pesados **no** viajan en `Detections.data`: se quedan en este
   canal lateral y se unen por `query_idx`, nunca por posición (`HybridDetector` quita filas en `:536`).
4. `HybridDetector` (`:508-539`): propiedad `last_raw` que delega en el detector de personas.
5. `_EmbedderEncoder(embedder, keep=False)` (`:626-649`) recuerda lo que devuelve en sus dos llamadas por fotograma
   (candidatas de confianza alta y baja). `BotSortTracker(tap=False)` (`:721-783`) envuelve `gmc.apply` y, al final de
   `update`, deja en `self.last_tap` el `query_idx`, el rasgo y el `tracker_id` de cada candidata y la afín.
   `_build_tracker` (`:928-949`) propaga el parámetro. No se lee `track.curr_feat` al final: con un recorte inválido
   el track conserva el rasgo de otro fotograma.
6. `PlayerTracker.process_batch` (`:955-972`): con `self.sink` (por defecto `None`), tras cada `_track_frame` llama a
   `sink.add_frame(frame_idx, ts, last_raw[k], last_tap, frame)`. Es el único punto donde coinciden el índice dentro
   del lote, `frame_idx` y el tracker.
7. `core/det_dump.py` (nuevo, ≈ 250 líneas): escritor por partes, lector por columnas y `replay`, que rehace
   `tracks.jsonl` desde el volcado con un BoT-SORT cuyo codificador y cuya GMC devuelven lo guardado. Un tracker por
   proceso: el contador de ids de ultralytics es de clase y dos trackers vivos se pisan [C
   `ultralytics/trackers/basetrack.py`].
8. Calibración: separar `ensure_calib_raw` (GPU, escribe `calib`) de `solve_from_raw` (CPU, 1,1 ms por fotograma [M
   nota 13], escribe el `.homography.jsonl` con los umbrales que se le pasen). El `jsonl` pasa a ser un derivado.
   `FieldCalibrator.estimate_batch` y `_solve` (`core/homography.py:245-303`) devuelven lo que hoy muere al salir.
9. Equipos: función nueva junto a `assign_teams` que recorta las candidatas del volcado (no las de `tracks.jsonl`) y
   entrega a un sumidero el vector y la visibilidad que hoy se tira (`core/classification.py:297-299`).
10. `PlayerTracker.process_video` (`:1018`) gana `start_frame` y `end_frame`, **leyendo y descartando** hasta el
    inicio: un salto con OpenCV puede caer en otro fotograma y desalinear el volcado con la verdad sin que nada lo
    note [C `core/classification.py:576-577`].
11. Lanzador `scripts/identidad/volcar_partido.py` (`game` o `--video RUTA`, `--stride`, `--etapas`, `--start-frame`,
    `--end-frame`, `--lost-track-buffer`, `--salida`): escribe **todo** en `output/identidad/volcado/<partido>/`,
    incluidas las cachés de homografía, que hoy viven junto al vídeo. Aborta si un partido de FOOTPASS no es
    1920 × 1080 a 25 fps (train se extrajo primero a 352 × 640 [C `docs/archivo/hoja_de_ruta_bitacora.md:377`]).
12. `scripts/identidad/reproducir.py` (CPU): línea de órdenes de `replay`, con `--stride` y `--lost-track-buffer`.

Reanudar una pasada cortada: se relanza desde la última parte completa (la detección no depende de los fotogramas
vecinos); después los `tracker_id` del partido se regeneran con `replay` sobre el volcado completo y los equipos se
agrupan una sola vez por partido. `models/` y casi todo `Soccer_Master/` están fuera de git [C `.gitignore:8`,
`:39`]: nada de lo anterior parchea esas carpetas; se envuelve desde `core/`.

Variante para más adelante [I]: que la GPU no ejecute el tracker (detector, OSNet de todas las personas y GMC al
volcado; el tracker siempre repetido en CPU, ≈ 3 min por partido). No se adopta hasta que la repetición se haya
comparado con la salida en línea en un partido entero.

## 4. Comprobaciones antes de cualquier trabajo largo (puerta G1)

Única definición de G1. Se pasa en el ensayo de humo (J0) y se repite en televisión (J1), que es la primera vez que
la calibración se ejercita de verdad: en el clip amateur de humo solo hay 26 H válidas.

| Comprobación | Criterio |
|---|---|
| Tests (en el contenedor fijo, con `docker exec`: la imagen no trae `pytest`) | Los 78 de hoy en verde, más los nuevos: telemetría idéntica con y sin sumidero; cada `(frame_idx, tracker_id)` emitido está en el volcado con la misma caja; personas y balón se funden con la clave nueva; una pasada cortada y reanudada da el mismo volcado; `start_frame` conserva los `frame_idx` |
| Salida intacta | `tracks.jsonl` de la pasada con volcado = el de la pasada sin volcado |
| Dorsal y rol | `argmax(jn_logits)` y `argmax(role_logits)` reproducen `jersey` y `role` de `tracks.jsonl` en el 100 % de las emitidas |
| Token | `token · Wᵀ + b` reproduce los logits de dorsal (mismo `argmax` en ≥ 99,9 %) |
| ReID | Vector finito y de norma > 0 en toda candidata con recorte válido; los degenerados se cuentan aparte y deben ser < 0,1 % |
| Tracker | `replay` reproduce la **partición en tracklets**: tras emparejar los ids de las dos pasadas uno a uno por co-ocurrencia, ≥ 99,5 % de las emitidas coinciden; se anota el fotograma de la primera divergencia. La igualdad literal de `tracker_id` no sirve: el id sale de un contador global y una sola pista de más desplaza todos los posteriores |
| Paso | Las consultas de los fotogramas pares de la pasada a paso 1 coinciden con las de una pasada real a paso 2 (IoU ≥ 0,99 en ≥ 99 %), y el tracker repetido a paso 2 desde el volcado a paso 1 da la misma partición que esa pasada real (≥ 99 %) |
| Calibración | La H que `solve_from_raw` saca de los picos crudos coincide con la H en línea de la misma pasada: misma validez y esquinas del campo a ≤ 0,5 px, en todos los fotogramas calibrados |
| Equipos | La media por tracklet de los vectores volcados da el mismo `teams.json` que `assign_teams` |
| Atajo del detector | Con media precisión, la salida de las 16 capas espaciales más la cabeza de detección coincide con el forward completo (mismas cajas, `argmax` y token a la tolerancia de arriba) y se anota la ganancia de ritmo. En CPU coincide a 3·10⁻⁶ y cuesta la mitad [M nota 14]. Si pasa, las 8 capas temporales, que no alimentan nada de lo que usamos, se saltan |
| Recursos | Registros por segundo, pico de VRAM y kB por fila anotados; el volcado no debe costar más de un 10 % de ritmo frente a la pasada sin volcado |

J0 son por eso tres pasadas del clip (paso 1 con volcado, paso 2 con volcado y paso 1 sin volcado) más la prueba del
atajo sobre 300 fotogramas: 30-45 min [I].

## 5. Lo que no se vuelca

| Qué | Por qué |
|---|---|
| Recortes de imagen | Se regeneran en CPU con el vídeo y las cajas del volcado (minutos por partido). `scripts/identidad/recortes.py` los extrae después, solo si la puerta P1 pide un segundo lector |
| Flujo óptico denso | CPU sobre el vídeo; ya lo calcula `core/camera_motion.py` |
| Mapas de calor completos de calibración | 58 × 270 × 480 por fotograma: inabarcable |
| Consultas por debajo de 0,05 | Más de 100 por fotograma; por debajo de 0,1 el tracker nunca las ve |

## 6. Trampas

- **Cachés que se reutilizan sin avisar**: `tracks.jsonl` [C `scripts/estado_juego/tracking_val.py:45-47`],
  `<vídeo>.homography.jsonl` [C `core/homography.py:451-454`, sin mirar el paso], `<vídeo>.homography_prop.jsonl` [C
  `main.py:161-162`] y `teams.json`. Por eso el lanzador escribe todo en su carpeta, y J0 trabaja sobre una copia del
  clip en `output/identidad/humo/` (junto al original hay cachés a paso 5 del 29-11).
- **Dos pasadas no dan los mismos `tracker_id`**: nunca se cruza un volcado con el `tracks.jsonl` de otra pasada.
- **El buffer del tracker son 60 actualizaciones**, no segundos: 4,8 s a paso 2 y 2,4 s a paso 1 [C `config.py:51`,
  `core/tracking.py:762`]. Toda comparación de paso prueba el buffer igualado en segundos (`--lost-track-buffer 144`
  a paso 1) y el original; a paso 1 lo validado en §7.10 es 60.
- **La imagen de Docker no trae `lap`**, que BoT-SORT necesita: en el contenedor fijo se instaló a mano y un
  contenedor temporal lo descarga de PyPI en cada arranque, sin fijar versión, o muere si no hay red [M revisión de
  viabilidad]. Se guarda la rueda una vez (`pip download lap==0.5.14 -d models/wheels`) y la cola la instala sin red,
  con `YOLO_AUTOINSTALL=false`.
- **Lo que escribe el contenedor es de `root`**: las carpetas de log se crean antes en el host (`mkdir -p
  output/identidad/logs`), o la redirección del siguiente comando falla con «Permission denied» sin llegar a arrancar
  Docker; la cola termina con un `chown` desde un contenedor.
- **`/dev/shm` del contenedor fijo son 64 MB**: los trabajos de GPU van en un contenedor temporal de la misma imagen
  con `--shm-size 8g`.
- **La GTX 1080 Ti de `mint2` no sirve** con el PyTorch del contenedor: solo debe verse la RTX 4060 Ti. **Ollama**
  ocupa 13,8 GB de VRAM si está cargado: descargarlo antes de lanzar.
- **El clip de humo** anuncia 3.700 fotogramas en la cabecera y decodifica 3.597, y va a 29,97 fps: ninguna
  comprobación puede suponer «registros = fotogramas / paso» ni 25 fps.
- Si cambian el detector, sus umbrales o la NMS, el volcado deja de valer (lo dice el hash del manifiesto). El
  tracker, los umbrales de calibración y todo lo demás se pueden cambiar sin repetir la GPU.
