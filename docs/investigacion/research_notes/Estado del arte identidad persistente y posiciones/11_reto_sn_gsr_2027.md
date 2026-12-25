# 11 · Reto SoccerNet 2027 «Long Form Game State Reconstruction» y su línea base: verificación

Fecha de lectura: 2026-12-23 (noche) y 2026-12-24. Verifica y corrige lo que las notas 04 y 08 describían tras una
lectura rápida. No se ha ejecutado nada de los repositorios clonados.

Marcas: **[P]** fuente primaria leída ahora (con URL) · **[S]** secundaria · **[C]** código leído en un clon local
(`fichero:línea`) · **[M]** medido ahora en `mint2` · **[I]** inferencia mía.

Clones y paquetes leídos (las citas `fichero:línea` sin prefijo son del primero):

| Prefijo | Qué | Versión |
|---|---|---|
| (ninguno) | `SoccerNet/sn-gsr-2027`, en `/tmp/claude-1000/s/820946171749/scratchpad/inv/repos/sn-gsr-2027` | `d928b97`, 2026-11-25 |
| `trackeval:` | `SoccerNet/sn-trackeval` (el commit que fija el kit, `evaluation/README.md:24`) | `9c25232f`, 2025-07-22 |
| `pip:` | paquete `SoccerNet` de PyPI, rueda descomprimida | 0.2.0, 2026-09-07 |
| `sn-gamestate:` | `SoccerNet/sn-gamestate` (edición anterior) | `1c95834`, 2026-05-02 |
| `b2p:` | `yinmayoo185/SoccernetGSR` (Broadcast2Pitch, origen de la línea base) | `dbfb65c`, 2026-06-02 |

## 0. Resumen

1. La mitad de reto es la secuencia **`SNGS-201`**: la mitad entera que SoccerNet-Tracking anotó en 2022 y reservó
   para retos futuros. Cámara principal única (sin cortes ni repeticiones), Super Liga suiza 2019, 1080p, 25 fps,
   ≈ 74.000 fotogramas (≈ 49 min), 49,4 GB. Etiquetas ocultas. [P] + [I] (§3)
2. La clasificación de Codabench **sí se puede leer** (por su API). A 2026-12-23 hay tres equipos entre 82,6 y 85,8 de
   GS-HOTA y un cuarto en 69,9; 42 inscritos y 49 envíos. La línea base no figura y su nota no está publicada. [P] (§4)
3. El servidor admite **1 envío al día y 10 en total por participante**; una sola fase, hasta 2027-04-26 12:00 UTC.
   Premio y patrocinador: «TBD». [P] (§4)
4. El evaluador exige igualdad estricta de rol, equipo y dorsal; el dorsal **solo cuenta para el rol `player`** (el del
   portero se ignora) y solo puntúan los fotogramas con las tres marcas `has_labeled_*`. [C] (§2, §4)
5. El dorsal hay que escribirlo como **cadena**: la verdad pública lo guarda como cadena o `null` y con un entero no
   empareja nunca, aunque el README diga «string or integer». [M] + [C] (§2.3, §3.4)
6. Las reglas permiten cualquier dato, modelo o API externos si son públicos, con licencia abierta, reproducibles y
   declarados; prohíben datos privados, anotación manual, ajuste manual por mitad, metadatos del partido (alineaciones)
   y fotogramas de otras mitades. FOOTPASS queda en zona gris: hay que preguntarlo. [C] (§5)
7. La línea base es Broadcast2Pitch sin LLaMA, más una verificación de dorsal por track con Qwen3-VL-8B y un IDATR
   indexado. Su IDATR no tiene límite de hueco ni restricción espacial efectiva, y un tracklet sin dorsal leído no
   puede fusionarse con uno que sí lo tiene. [C] (§6)
8. Comprobado en 24 etiquetas públicas de SN-GSR-2025: los splits no comparten partido, el 94 % de los fotogramas es
   evaluable, el 79 % de los tracks `player` lleva dorsal y ningún portero, y el eje y crece hacia la cámara. [M] (§3.4)
9. Para nosotros: sirve tal cual el evaluador (con sus opciones) y la receta de verificación con VLM; IDATR solo como
   referencia. Recomendación: **no ir a ganar; sí usarlo como control externo** con 2-4 de los 10 envíos, después de
   validar el exportador en los clips públicos de SN-GSR-2025. [I] (§8, §9)

## 1. Qué cambia respecto a las notas 04 y 08

| Punto | Notas 04 y 08 | Verificado ahora |
|---|---|---|
| Origen de la mitad | «sin verificar» | Es la mitad entera de SoccerNet-Tracking, secuencia 201 [P] + [I] |
| Tipo de vídeo | «una mitad entera de TV» | Cámara principal única [P]: sin cortes de plano ni repeticiones [I] |
| Duración | «unos 49 min [I]»; 75.375 fotogramas en el artículo | 74.003 ficheros en el zip (≈ 74.000 fotogramas, 49 min 20 s a 25 fps) [P] + [I]; el artículo de 2022 dice 75.375 [P] |
| Clips de desarrollo | «200 clips de 12 partidos» | 200 clips de 11 partidos; el 12.º es el de la mitad de reto [P] |
| Envíos | «un envío al día» | Además, tope de 10 en total por participante [P] |
| Codabench | «no se pudo leer» | Se lee por la API pública; clasificación en §4.3 [P] |
| Nota de la línea base | no publicada | Sigue sin publicarse, ni en el repositorio ni en su historial [C] |
| Datos externos | «prohíben datos privados y metadatos» | Permitidos si son públicos, con licencia abierta y declarados (§5) [C] |
| IDATR, criterio de corte | «rol, dorsal o color» | Rol, dorsal o **equipo**; con Qwen activo el dorsal es constante por track y ese criterio queda inerte [C] |
| Dorsal en el JSON | — | Cadena obligatoria; el del portero no puntúa [M] + [C] |
| Dorsal en la verdad | «96 % de jugadores y porteros» (artículo de tracking) | En SN-GSR 1.3, 79 % de los tracks `player` y ningún portero, en 24 clips de muestra [M] |
| Reparto de clips | 57/58/49 frente a 57/59/50 de la web | 57/58/49 más 36 de reto 2025: comprobado en `sequences_info.json` [M] |
| Partidos entre splits | «no consta» (nota 08) | Los splits van por partido: no comparten ninguno en la muestra [M] |

## 2. La tarea

### 2.1 Entrada y salida

- Entrada: los fotogramas de **una mitad anotada de forma continua, con el añadido**; hay que reconstruir el estado
  del juego fotograma a fotograma. [C] `README.md:12`
- Salida por atleta y fotograma: posición en el campo, `track_id` coherente, rol (`player`, `goalkeeper`, `referee`,
  `other`) y, para jugadores y porteros, equipo y dorsal «when visible». [C] `README.md:12`, `RULES.md:5`
- «Keep each athlete's `track_id` coherent across the full sequence». [C] `RULES.md:5`
- La mitad se trata como **una sola secuencia**. [C] `data/README.md:30`
- Se permite el procesado offline: «A method may use every frame of the half, in any order». [C] `RULES.md:21`
- La mitad se publica con un `Labels-GameState.json` que solo lista `images`; las predicciones tienen que usar esos
  `image_id`. [C] `data/README.md:13`. Si no coinciden, la evaluación las ignora sin avisar. [C] `baselines/sngsr/export.py:311-313`,
  `trackeval:trackeval/datasets/soccernet_gs.py:232-243`

### 2.2 Fichero de envío

Un ZIP con un `<secuencia>.json` (el evaluador usa solo el nombre base del fichero). [C] `RULES.md:9`,
`evaluation/README.md:7-12`, `pip:SoccerNet/Evaluation/GameStateReconstruction.py:25-40`. La secuencia se llama
`SNGS-201` según Codabench [P] https://www.codabench.org/api/competitions/18628/.

```json
{"predictions": [
  {"image_id": "4201000001", "track_id": 7, "supercategory": "object", "category_id": 1.0,
   "attributes": {"role": "player", "team": "left", "jersey": "10"},
   "bbox_pitch": {"x_bottom_left": -3.2, "y_bottom_left": 11.9, "x_bottom_middle": -3.0,
                  "y_bottom_middle": 12.0, "x_bottom_right": -2.8, "y_bottom_right": 12.1},
   "confidence": 1.0}
]}
```

- Campos: `image_id`, `track_id`, `category_id` (1.0), `supercategory` (`object`), `attributes` (`role`, `team`,
  `jersey`), `bbox_pitch` con seis claves en metros; `confidence` es opcional (vale 1 si falta). [C] `evaluation/README.md:14`
- `team`: `left` o `right` «with respect to the camera viewpoint»; `null` para árbitros y otros. [C] `evaluation/README.md:17`
- `jersey`: `null` «when it is not visible in the video» y para árbitros y otros. [C] `evaluation/README.md:18`
- El `image_id` del ejemplo es deducido: código de split (challenge = 4) + número de secuencia + fotograma con seis
  cifras. [I] a partir de [C] `baselines/sngsr/export.py:25`, `:323-325` y `trackeval:…/soccernet_gs.py:236-239`. En
  las etiquetas públicas es una cadena de 10 caracteres con ese patrón (`"2021000001"` = valid, secuencia 021,
  `000001.jpg`) y `track_id` es entero. [M] (§3.4)
- Coordenadas: metros, origen en el centro del campo, x en ±52,5 e y en ±34, con x negativa hacia la portería
  izquierda e y positiva hacia la banda cercana a la cámara. [C] `baselines/sngsr/export.py:299-306`,
  `baselines/sngsr/idatr/project_to_pitch.py:56-58`, `:128-133` y `baselines/sngsr/calibration.py:1018-1019`
  (plantilla de 125 × 78 px a 1 px por metro; banda «bottom» en y = 73, «top» en y = 5). Comprobado en las etiquetas
  públicas. [M] (§3.4)
- El `track_id` no puede repetirse dentro de un fotograma (el evaluador aborta). [C] `trackeval:…/soccernet_gs.py:427`,
  `trackeval:trackeval/datasets/_base_dataset.py:300-326`

### 2.3 Qué identidad se exige de verdad (código del evaluador)

| Atributo | Cuándo se compara | Dónde |
|---|---|---|
| `role` | siempre; igualdad estricta entre los cuatro roles | `trackeval:…/soccernet_gs.py:279`, `:484` |
| `team` | solo si el rol es `player` o `goalkeeper`; en otro caso se pone a `None` | `:281` |
| `jersey` | solo si el rol es **`player`**; el del portero se pone a `None` | `:283` |
| posición | solo el punto `bottom_middle`; las otras cuatro claves se leen pero no entran en la similitud | `:257-262`, `:518-530` |

- La similitud se pone a cero si rol, equipo o dorsal no coinciden. [C] `trackeval:…/soccernet_gs.py:484-489`. `None`
  frente a `None` empareja; `None` frente a un número no empareja, en ninguno de los dos sentidos. [M] (prueba de abajo)
- La descripción oficial dice lo mismo: «Attributes not provided in G are ignored, e.g. jersey numbers for referees» y
  hay que dar dorsal `null` «when it is not visible in the video»; fallar un atributo convierte la detección en falso
  positivo. [C] `sn-gamestate:README.md:127-130`
- La página de Codabench pide el dorsal «for each player and goalkeeper», pero el del portero dejó de evaluarse en
  2024 (commit `ed2a2a9`, «Remove JN evaluation for goalkeepers»). [P] API de Codabench (§4.3); [C] `git log` de `trackeval:`
- **El dorsal tiene que ser cadena.** En las etiquetas públicas es siempre cadena o `null`, nunca entero. [M] (§3.4).
  TrackLab le aplica `.isdigit()`. [P]
  https://raw.githubusercontent.com/TrackingLaboratory/tracklab/main/tracklab/wrappers/dataset/soccernet/soccernet_game_state.py
  (líneas 142-143). He reproducido la comparación de la línea 484 con numpy 2.5.4: `"10"` frente a `10` da `False`
  en todos los casos. [M] (`/tmp/claude-1000/s/820946171749/scratchpad/inv/gsr2027/prueba_tipos.py`). La frase
  «string or integer» de `evaluation/README.md:18` no es fiable con este evaluador. La línea base escribe cadena. [C]
  `baselines/sngsr/export.py:162`
- **Cuándo es `null` el dorsal de la verdad.** El artículo de tracking dice que se anota «when visible at least once
  in the video» y que lo lleva el 96 % de jugadores y porteros. [P] https://arxiv.org/html/2204.06918. En las
  etiquetas de SN-GSR 1.3 la proporción es menor: en 24 clips de muestra lleva dorsal el 79 % de los tracks `player`
  (83 % de sus cajas) y ningún portero. [M] (§3.4)
- Consecuencia: en clips de 30 s hay que abstenerse (`null`) en uno de cada cinco jugadores para acertar. En una
  mitad entera casi todos enseñan el número alguna vez, así que **abstenerse será casi siempre un fallo** para el rol
  `player`. [I] No se puede comprobar: las etiquetas de la mitad están ocultas.
- Los atributos son por track: en la muestra ningún track cambia de rol, equipo ni dorsal. [M] (§3.4)
- El protocolo de anotación conserva el mismo id cuando un jugador sale del plano y vuelve. [P]
  https://arxiv.org/html/2204.06918 (párrafo «Novelty»)
- El balón se ignora. [C] `trackeval:…/soccernet_gs.py:29`, `:244`

### 2.4 Cortes de plano y repeticiones

- Las secuencias de SoccerNet-Tracking son de **cámara principal única**; el artículo las contrapone al vídeo de
  emisión «where camera changes and replays break the continuity of the tracks». [P] https://arxiv.org/html/2204.06918
- Codabench lo repite: clips «from the main camera available at 1080p», y la tarea es seguir a los jugadores «from a
  single moving camera». [P] https://www.codabench.org/api/competitions/18628/
- Por tanto en la mitad de reto no se esperan cortes ni repeticiones. [I] El giro y el zoom del operador sí existen.
- Las reglas finales no dicen nada de cortes, repeticiones ni sustituciones. El borrador decía que su tratamiento «will
  be frozen with the data specification»; la frase se quitó en `70c9c2b` sin sustituirla. [C] historial, `git show
  bfa4dd5:RULES.md` (línea 5) frente a `RULES.md`
- El evaluador solo puntúa los fotogramas con `has_labeled_pitch`, `has_labeled_camera` y `has_labeled_person`; lo que
  se prediga en los demás se descarta. [C] `trackeval:…/soccernet_gs.py:208`, `:232-243`. En los clips públicos de
  muestra cumple las tres marcas el 94,3 % de los fotogramas (de 374 a 750 por clip). [M] (§3.4)

## 3. Los datos

### 3.1 Qué hay en el repositorio de datos

Ficha y ficheros de `SoccerNet/SN-GSR-2027` [P] https://huggingface.co/api/datasets/SoccerNet/SN-GSR-2027?blobs=true y
https://huggingface.co/datasets/SoccerNet/SN-GSR-2027 (última modificación 2026-12-02):

| Fichero | Ficheros dentro | Tamaño |
|---|---|---|
| `challenge.zip` | 74.003 | 49.366.768.156 B (49,4 GB) |
| `train.zip` | 42.809 | 9,78 GB |
| `valid.zip` | 43.560 | 11,20 GB |
| `test.zip` | 36.803 | 8,88 GB |
| `baseline/checkpoints/` (4 pesos) | — | 1,91 GB (CLIP 937 MB, YOLOX 793 MB, calibración 149 MB, OSNet 30 MB) |
| Total | — | 81,1 GB |

- Para desarrollar se usan `train`, `valid` y `test` de SN-GSR-2025, «unchanged». [C] `README.md:16`, `RULES.md:7`,
  `data/README.md:15-19`, `:30`. Están también, sin NDA, en `SoccerNet/SN-GSR-2025` (público, etiqueta GPL-3.0). [P]
  https://huggingface.co/api/datasets/SoccerNet/SN-GSR-2025?blobs=true
- Son 57 + 58 + 49 clips de 30 s. [P] https://www.codabench.org/api/competitions/18628/. Comprobado en el índice de
  los tres zip públicos: 57, 58 y 49 secuencias de 750 fotogramas, un `Labels-GameState.json` por secuencia y un
  `sequences_info.json`. [M] (§3.4). Los zip de 2027 traen 1-3 ficheros más que esa cuenta.
- No hay train, valid ni test nuevos de 2027. [C] `data/README.md:30`
- Versión de anotación publicada: 1.3. [C] `data/README.md:30`; [M] (`info.version` de las etiquetas)

### 3.2 La mitad de reto

- «The challenge set for 2027 is composed of 1 clip of 45 minutes»; «one full 45-min half (sequence SNGS-201)». [P]
  https://www.codabench.org/api/competitions/18628/
- SoccerNet-Tracking: 12 partidos de cámara principal de la **Super Liga suiza 2019**, 1080p y 25 fps; se anotó una
  mitad entera (75.375 fotogramas) y, «among the remaining 11 games», 200 clips de 30 s. El reparto fue 57 train, 49
  test, 58 primer reto y 37 «for our second challenge, including the entire half-time video in the latter» (36 clips
  más la mitad: 57 + 49 + 58 + 37 = 201). [P] https://arxiv.org/html/2204.06918. El README del kit de tracking dice
  «for our future challenges». [P] https://raw.githubusercontent.com/SoccerNet/sn-tracking/main/README.md (líneas 7-12)
- El historial del kit lo confirma: «The long-half annotation was created at that time and is now intended as the 2027
  benchmark». [C] `git show c55dfb9:docs/task.md` (línea 5)
- Conclusión: la mitad de reto es esa mitad (la secuencia 201 tras los 200 clips). [I], apoyada en los tres puntos
  anteriores; ningún documento final lo dice con esas palabras.
- La mitad se eligió por ser «the one containing the most challenging action spots» (córners, tarjetas, jugadores
  agrupados). [P] https://arxiv.org/html/2204.06918
- Consecuencia: el partido de la mitad **no está** en los clips de desarrollo, pero es de la misma liga y temporada,
  así que equipaciones y jugadores se repiten casi seguro. [I]
- Duración: 74.003 ficheros en el zip, es decir ≈ 74.000 fotogramas, 49 min 20 s a 25 fps. [I] sobre [P]. El artículo
  de 2022 dice 75.375 (50 min 15 s). La diferencia no está explicada.
- Tamaño: «roughly 40–50 GB of JPEG frames at 1080p»; conviene disco local rápido porque cada etapa relee los
  fotogramas. [C] `data/README.md:11`. Media ≈ 667 kB por fotograma [I], frente a 253 kB en los clips de 2025 [M]
  (índice de `valid.zip`): JPEG menos comprimido, coherente con el `-q:v 2` del extractor del kit
  (`baselines/tools/extract_frames.py:20`).
- La línea base calcula «a full half holds ~1M boxes». [C] `baselines/sngsr/export.py:422`. Cuadra con las 16
  personas por fotograma de los clips (§3.4): 74.000 × 16 ≈ 1,2 millones. [I]
- El fichero de referencia del servidor ocupa 115,5 MB. [P] https://www.codabench.org/api/competitions/18628/

### 3.3 Acceso

- Repositorio restringido con aprobación manual; licencia `other` / `soccernet-nda`. El formulario pide nombre
  completo, afiliación y para qué se quieren los datos, y hay que marcar: uso de investigación y no comercial, material
  con derechos de autor, no compartir, y firma electrónica del NDA. [P]
  https://huggingface.co/api/datasets/SoccerNet/SN-GSR-2027. Solo lo puede pedir el usuario.
- El NDA es con KAUST. Usos permitidos: «Use only for non-commercial research purposes and do not distribute to
  tiers». No concede ninguna licencia implícita. Las obligaciones caducan a los dos años. [P]
  https://docs.google.com/document/d/1Efz8yP-baa8CtcMB7SYIID7Bn5sH7sGTB4-u1YdVRf4/export?format=txt
- FOOTPASS (`SoccerNet/SN-PCBAS-2026`) usa el mismo documento de NDA. [P] https://huggingface.co/api/datasets/SoccerNet/SN-PCBAS-2026
- Los datos se pudieron descargar hacia el 2 de diciembre [I]: el repositorio de datos se modificó por última vez el
  2026-12-02 y la única incidencia del kit («Hugging Face dataset link returning 404») se abrió el 2026-12-01 y se
  cerró el 2026-12-06. [P] https://github.com/SoccerNet/sn-gsr-2027/issues?q=is%3Aissue (incidencia n.º 2)

### 3.4 Comprobado en las etiquetas públicas (muestra de 24 clips)

Para no depender de inferencias he leído por rangos HTTP el índice de `train.zip`, `valid.zip` y `test.zip` de
`SoccerNet/SN-GSR-2025` (público; de `challenge.zip` solo el índice) y he bajado solo `sequences_info.json` y 24
`Labels-GameState.json` (7 de train, 10 de valid, 7 de test; unos 100 MB en total). [M] sobre [P]
https://huggingface.co/datasets/SoccerNet/SN-GSR-2025. Guiones y ficheros en
`/tmp/claude-1000/s/820946171749/scratchpad/inv/gsr2027_scripts/` y
`/tmp/claude-1000/s/820946171749/scratchpad/inv/gsr2027/etiquetas_{train,valid,test}/`.

| Qué | Resultado |
|---|---|
| Numeración | 200 clips `SNGS-001` a `SNGS-200`: reto 2025 = 001-020 y 171-186 (36); valid = 021-059 y 078-096; train = 060-077, 097-115 y 151-170; test = 116-150 y 187-200. La mitad de 2027 es la 201 |
| Partidos por split | Los bloques van por partido (`info.game_id`): valid 2, 3 y 5; train 4, 6 y 9; test 7, 8 y 11 en la muestra. Ningún partido aparece en dos splits. Por descarte, el reto de 2025 son los partidos 1 y 10 [I] |
| `images` | `image_id` cadena de 10 caracteres (split + secuencia + fotograma), `file_name` `000001.jpg`, 1920 × 1080, `is_labeled` y las tres marcas `has_labeled_*` |
| Fotogramas evaluables | 16.975 de 18.000 (94,3 %); por clip, de 374 a 750 de 750 |
| Anotación de objeto | `id` (cadena), `image_id`, `track_id` (entero), `category_id` (entero), `attributes` {`role`, `jersey`, `team`}, `bbox_image` {`x`, `y`, `x_center`, `y_center`, `w`, `h`}, `bbox_pitch` (6 claves) y `bbox_pitch_raw` |
| `jersey` | cadena (`"17"`) o `null`; nunca entero (202.911 y 92.151 cajas) |
| Dorsal en `player` | 369 de 466 tracks (79,2 %); 83,3 % de las cajas |
| Dorsal en `goalkeeper` | 0 de 28 tracks: siempre `null` |
| `team` | `left`, `right` o `null`. En 24 de 24 clips la x media de `left` es menor que la de `right`; el 100 % de las cajas de portero está en su lado (x < 0 para `left`) |
| Eje y | correlación entre el pie de la caja en la imagen y la y del campo: de +0,49 a +0,89 en los 24 clips (y crece hacia la cámara) |
| Atributos por track | ningún track cambia de rol, equipo ni dorsal dentro del clip |
| Personas por fotograma evaluable | mediana 16 (p10 10, p90 21). Jugadores 87,7 %, árbitros 8,8 %, porteros 3,6 %; ningún `other` en la muestra |
| `bbox_pitch` | nulo en 6.335 de 295.062 objetos. En fotogramas evaluables ninguna posición sale del margen que filtra la línea base (±62,5 m en x, ±39 m en y) |
| Origen de los fotogramas | Los 150.000 JPG de los cuatro zip públicos (incluido `challenge.zip` de 2025: 27.000 JPG de 36 clips, sin etiquetas) llevan fecha **2022-01-24** en el índice; las etiquetas, 2024-05-09. `info` trae los datos de clip del tracking (`game_id`, `action_position`, `action_class`, `clip_start`, `game_time_start`). Son los ficheros de SoccerNet-Tracking [I]. JPG sin comprimir: 9,58 GB en train (42.750) y 8,72 GB en test (36.750) |

Para comparar con una copia local de SoccerNet-Tracking sin descargar nada (`unzip -lv` y mirar tamaño y CRC-32) [M]:
`SNGS-060/img1/000001.jpg` = 322.540 B, `742e5cad`; `SNGS-060/img1/000750.jpg` = 168.839 B, `b18189be`;
`SNGS-116/img1/000001.jpg` = 354.473 B, `ff340a65`; `SNGS-116/img1/000750.jpg` = 187.286 B, `dac577a9`.

Lo que esto no dice: nada de la mitad de reto, cuyas etiquetas siguen ocultas.

## 4. Métrica y servidor

### 4.1 GS-HOTA exacto

- `Sim = LocSim × IdSim`; `LocSim = exp(ln 0,05 · d² / τ²)` con τ = 5 m; `IdSim` = 1 solo si coinciden todos los
  atributos. [C] `sn-gamestate:README.md:101-132` («About GS-HOTA»)
- En el código: σ = √(τ² / (−2 ln 0,05)) = 2,04 m y `sim = exp(−½ (d/σ)²)`. [C] `trackeval:…/soccernet_gs.py:627-632`, `:518-530`
- HOTA promedia 19 umbrales α de 0,05 a 0,95 y vale √(DetA · AssA) en cada uno. [C] `trackeval:trackeval/metrics/hota.py:17`, `:172-173`
- Distancia máxima para ser acierto en cada umbral [I] (despejando d de la fórmula):

| α | 0,05 | 0,25 | 0,50 | 0,75 | 0,90 | 0,95 |
|---|---|---|---|---|---|---|
| d máxima | 5,00 m | 3,40 m | 2,40 m | 1,55 m | 0,94 m | 0,65 m |

- La asociación se calcula sobre la secuencia entera, así que en una mitad cada cambio de identidad se paga en todos
  los fotogramas del jugador. [C] `trackeval:trackeval/metrics/hota.py:48-108`
- El evaluador no filtra coordenadas no finitas. [C] (ningún `isfinite` en `soccernet_gs.py` ni `hota.py`)

### 4.2 Opciones del evaluador

Valores por defecto [C] `trackeval:…/soccernet_gs.py:16-43`: `EVAL_MODE: distance`, `EVAL_SPACE: pitch`,
`EVAL_SIMILARITY_METRIC: gaussian`, `EVAL_DIST_TOL: 5`, `USE_ROLES`, `USE_TEAMS` y `USE_JERSEY_NUMBERS` a `True`,
`IGNORE_BALL: True`.

- La función oficial `evaluate(gt_zip, pred_zip, split)` usa esos valores sin tocarlos, calcula `HOTA` e `Identity` y
  devuelve `GS-HOTA`, `GS-DetA` y `GS-AssA` como fracciones. [C] `pip:SoccerNet/Evaluation/GameStateReconstruction.py:102-156`
- Crea y borra `./temp`; por eso el adaptador del kit la lanza en un directorio temporal. [C] `evaluation/scoring.py:1-5`, `:30-36`
- Para cambiar opciones hay que llamar al guion del evaluador, que las expone todas por línea de órdenes. [C]
  `trackeval:scripts/run_soccernet_gs.py:19-52`
- `EVAL_SPACE: image` puntúa con IoU de `bbox_image` en vez de con la posición en el campo. [C] `trackeval:…/soccernet_gs.py:264-266`, `:508-509`

### 4.3 Servidor (Codabench 18628)

Todo [P] https://www.codabench.org/api/competitions/18628/ y https://www.codabench.org/api/phases/31425/get_leaderboard/
(leídos el 2026-12-23 hacia las 22:50 UTC; la web pide prueba de trabajo a los navegadores, la API responde a un
cliente normal):

- Una sola fase, «Challenge Phase», del 2026-11-15 23:00 UTC al **2027-04-26 12:00 UTC**; es la fase final. No hay
  servidor de test: test tiene etiquetas públicas.
- `max_submissions_per_day: 1` y `max_submissions_per_person: 10`. En la documentación de Codabench el segundo es
  «Total submissions allowed per participant for the entire phase». [P]
  https://docs.codabench.org/latest/Organizers/Benchmark_Creation/Yaml-Structure/ ([I]: que el campo de la API sea ese)
- Límite de ejecución del evaluador: 600 s. Inscripción con aprobación automática. 42 participantes y 49 envíos.
- Clasificación (mejor envío de cada participante):

| Usuario | GS-HOTA | GS-DetA | GS-AssA | Fecha |
|---|---|---|---|---|
| mphillipsio | 85,78 | 84,17 | 87,42 | 2026-12-18 |
| ihebe | 84,66 | 83,38 | 85,96 | 2026-12-23 |
| sadeeg | 82,61 | 80,30 | 84,99 | 2026-12-22 |
| saptarshi_sinha | 69,86 | 70,59 | 69,14 | 2026-12-21 |
| (dos envíos más) | 0,00 | 0,00 | 0,00 | 2026-12-06 y 12-08 |

- Ninguna fila se identifica como línea base. No hay informes de método.
- La misma lectura repetida a las 23:16 y a las 23:51 UTC da las mismas seis filas. [P]
- Lectura [I]: el ganador de 2025 tenía DetA 51,36 en clips de 30 s [S] (nota 04, §2.1). Ahí hay que leer el dorsal
  en el 79 % de los jugadores y abstenerse en el resto, con 30 s de vídeo (§3.4). En una mitad cada dorsal se acaba
  viendo, y quien resuelve una plantilla cerrada acierta los atributos de todos los fotogramas a la vez.
- Qué exige un DetA de 84 [I]: con un modelo simple (error de posición gaussiano en 2D, una predicción por jugador,
  los 19 umbrales de §4.1), DetA 84-86 equivale a un error radial mediano de ≈ 0,9 m con todos los atributos bien, de
  ≈ 0,6 m con el 95 % de las detecciones bien etiquetadas, o de ≈ 0,35 m con el 92 %. Con el 90 % no se llega ni con
  posición perfecta (tope 81,8). Es decir: atributos correctos en más del 91 % de las detecciones **y** posición
  claramente por debajo del metro.

### 4.4 Fechas y premios

| Hito | Fecha | Origen |
|---|---|---|
| Apertura de la fase | 2026-11-15 | [P] API de Codabench |
| Plazo de envíos | 2027-04-25 23:59 AoE (UTC−12) | [C] `README.md:5`, `RULES.md:3`; [P] https://www.soccer-net.org/challenges/2027 |
| Datos nuevos compartidos en Discord | al menos un mes antes del plazo | [C] `RULES.md:35` |
| Informe, anuncio y taller | no constan para 2027 | en 2025: informe el 1 de mayo y entrega en el taller CVSports de CVPR [C] `sn-gamestate:ChallengeRules.md:51-58` |
| Patrocinador y premio | «TBD» | [P] https://www.soccer-net.org/challenges/2027 |

- Responsables: Anthony Cioppa y Cedric Gavage. [C] `README.md:6`
- Para optar a ganar: informe de 2 páginas (formato CVPR) con método, datos, modelos y **cómputo por mitad**; vídeo de
  demostración sobre la mitad; código, pesos y configuración. Los organizadores revisan la inferencia completa. [C]
  `RULES.md:41-47`

## 5. Reglas

| Tema | Regla | Línea |
|---|---|---|
| Entradas | Solo los fotogramas de esa mitad, todos y en cualquier orden | `RULES.md:21` |
| Otras mitades | Prohibido usar, «to make a prediction», anotaciones, predicciones o fotogramas de otras mitades, incluida la otra del mismo partido | `RULES.md:23` |
| Metadatos | Prohibido usar «team names, line-ups, rosters, kit descriptions, event data» o buscar el partido en fuentes externas | `RULES.md:23` |
| Automatismo | Sin anotación, corrección ni selección manual sobre la mitad, «including the manual tuning of parameters per half» | `RULES.md:27` |
| Datos y modelos externos | «Any external training data, pretrained model, and local or remote model/API service may be used», si todo se declara | `RULES.md:31` |
| Condición | Tienen que ser «publicly available under open licenses», con código y configuración para reproducir; hay que dar URL, licencia, versión, checkpoints, prompts y ajustes | `RULES.md:31` |
| Sistemas cerrados | «Closed-source or API-only systems that cannot be independently reproduced are not eligible» | `RULES.md:31` |
| Datos privados | Prohibidos; privado = no accesible a todos en las mismas condiciones. «Older SoccerNet data are not private» | `RULES.md:33` |
| Anotación manual | Prohibida también sobre datos públicos, salvo compartirla con un mes de antelación | `RULES.md:33`, `:35` |
| Uso automático | Derivar etiquetas o rasgos con algoritmos sobre datos públicos está permitido si se describe | `RULES.md:37` |
| Equipos | Un equipo, una cuenta; los organizadores no participan | `RULES.md:15-17` |
| Redistribución | No redistribuir fotogramas ni anotaciones | `RULES.md:49` |

Consecuencias:

- **Alineaciones**: no se pueden traer de fuera. Inferir la plantilla desde el propio vídeo (los pares equipo-dorsal
  que aparecen) usa solo fotogramas de la mitad, así que cabe en `RULES.md:21`. [I]
- **Modelos preentrenados**: SoccerMaster, PnLCalib, OSNet, YOLO y Qwen son públicos; habría que declarar versión y
  licencia de cada uno. Un Qwen servido por Ollama vale si el modelo es público y se documenta. [I]
- Punto débil para optar a premio: «under open licenses». El código de SoccerMaster no tiene licencia en GitHub
  (sus pesos llevan etiqueta Apache-2.0 en Hugging Face) y PRTReID usa la Licencia Hipocrática. [S] (nota 12). La
  propia línea base lleva código sin licencia «with the authors' permission». [C] `baselines/THIRD_PARTY_NOTICES.md:5`
- **FOOTPASS**: no está escrito. A favor: lo distribuye SoccerNet con el mismo NDA que la mitad de reto, luego es
  accesible a todos en las mismas condiciones, y «older SoccerNet data are not private» (`RULES.md:33`). En contra: la
  frase «publicly available under open licenses» (`RULES.md:31`), porque su vídeo está bajo NDA y sus anotaciones son
  CC BY-NC 4.0 [S] (nota 08, §2.1). Lectura más probable: permitido si se declara. [I]
- Usar FOOTPASS solo para **medir** no afecta al envío. Ajustar umbrales con su reserva de train ya es usar datos
  externos y habría que declararlo. Para un envío con opción a premio, lo limpio es fijar los parámetros con los
  clips de SN-GSR-2025 o preguntar antes en Discord. [I]
- **Ajuste con el marcador**: elegir parámetros mirando la nota de la mitad choca con `RULES.md:27`. [I]
- Diferencias con 2025: entonces solo se decía «only use the video stream as input» y «private datasets not allowed».
  [C] `sn-gamestate:ChallengeRules.md:41-42`. Lo nuevo es el permiso expreso de modelos y API externos, el veto a
  metadatos y a otras mitades, el automatismo y la exigencia de código y pesos.

## 6. Línea base, paso a paso

Ocho procesos encadenados y reanudables; cada uno libera la GPU al acabar y deja su estado en `status.json`. [C]
`baselines/run_baseline.py:34-43`, `:73-93`. Configuración en `baselines/configs/baseline.yaml`. Parte de
Broadcast2Pitch (ganador de 2025). [C] `baselines/README.md:3`

| # | Paso | Fichero | Qué hace |
|---|---|---|---|
| 1 | Calibración | `baselines/sngsr/calibration.py` | U-Net con EfficientNetV2-S a 384×384: 97 puntos y 21 canales de líneas (`:251`, `baseline.yaml:12-19`). Puntos con confianza ≥ 0,4 y separados ≥ 30 px (`:1002`, `:1137`); líneas con confianza ≥ 0,8 (`:1170`); veto del lado minoritario (`:1187-1188`). Levenberg-Marquardt sobre líneas, cónica del círculo central y puntos (`:887-969`); si falla, RANSAC con ≥ 4 puntos (`:1435-1440`) |
| | | | Una H por fotograma, de uno en uno (`:1598`). «Válida» = determinante distinto de cero (`:1407`, `:1441`). Si no hay, reutiliza la última válida y rellena hacia atrás el comienzo (`:1450-1469`). `FRAME_STRIDE` > 1 la calcula cada N fotogramas y la copia sin interpolar a los siguientes (`:989-991`, `:1513-1523`, `:1614`) |
| 2 | Detección, tracking y atributos | `baselines/sngsr/tracking.py` | YOLOX-X de una clase a 800×1440, confianza 0,1, NMS 0,7 (`baselines/exp/yolox_x_soccernet.py:7-13`). Deep-EIoU con OSNet x1.0 (`sports_model.pth.tar-60`, 256×128): umbrales 0,6 / 0,05 / 0,7, `MATCH_THRESH` 0,8, apariencia 0,25 (`baseline.yaml:22-45`). El buffer son 50 fotogramas, 2 s (`baselines/yolox/EIoU_tracker/Deep_EIoU.py:231`) |
| | | | CLIP ViT-L/14 congelado con cabezas de rol (5), decenas, unidades y color, sobre cada caja (`baselines/sngsr/jersey/clip_model.py:8-54`, `tracking.py:88-125`). 100 = dorsal no visible (`:52`) |
| | | | Equipo para toda la mitad: los dos colores de `player` más frecuentes son los equipos 0 y 1; el resto va al centroide OSNet más cercano; un equipo por track por mayoría (`:132-190`) |
| 3 | Verificación de dorsal | `baselines/sngsr/jersey/verify.py`, `qwen.py` | Qwen3-VL por track (§6.1). Se salta con `QWEN.ENABLED=false` (`run_baseline.py:66-68`) |
| 4 | Duplicados | `baselines/sngsr/idatr/remove_duplicates.py` | En cada fotograma, de dos cajas del mismo color con IoU > 0,15 y centros a menos de 3 px en vertical, borra la segunda (`:44`, `:81-84`) |
| 5 | Tracklets | `baselines/sngsr/idatr/generate_tracklets.py` | Relee los fotogramas y guarda un rasgo OSNet normalizado por detección (`:18-60`) |
| 6 | IDATR | `baselines/sngsr/idatr/refine_tracklets.py` | Partir y fusionar (§6.2) |
| 7 | Proyección | `baselines/sngsr/idatr/project_to_pitch.py` | Proyecta las tres esquinas inferiores con la H del fotograma y resta el centro de la plantilla: metros desde el centro (`:104-133`). Sin H, la detección se descarta (`:96-98`) |
| 8 | Exportación | `baselines/sngsr/export.py` | Voto por track de rol, dorsal y color; el dorsal solo es `null` si ≥ 97 % de las filas dicen 100 (`:49-74`). Izquierda o derecha por la x media de cada equipo en la mitad (`:91-112`); porteros por el signo de x (`:131-133`) |
| | | | Filtros: fuera las cajas `other` (`:392`), los tracks de jugador o árbitro con < 20 detecciones (`:396-406`) y lo que caiga a más de 10 m (x) o 5 m (y) del campo (`:299-306`, `:412-414`). JSON compacto y `submission.zip` (`:422-425`, `run_baseline.py:97-102`) |

No hay ningún paso para cortes de plano, ni reinicio del tracker, ni filtro de plausibilidad de la homografía. [C]

### 6.1 Verificación de dorsal con VLM: receta exacta

- **Qué tracks**: todos los que tienen alguna fila con rol `player` o `goalkeeper`; solo se usan esas filas. Se saltan
  los de menos de 3 filas. [C] `verify.py:35`, `:140`, `:147`, `:151-153`
- **Muestreo** (`dichotomic_indices`, `verify.py:38-64`): si el track tiene ≤ 96 filas, empieza en la del medio y
  alterna hacia fuera hasta recorrerlas todas. Si tiene más, bisección: 1/2; 1/4 y 3/4; octavos impares; y así hasta
  96 índices.
- **Recorte**: la caja entera del fotograma, sin recorte de torso ni reescalado. [C] `verify.py:67-77`
- **Lotes** de 4 recortes; la parada se comprueba entre lotes. [C] `verify.py:91-105`, `baseline.yaml:58`
- **Voto**: cada respuesta es un par (dorsal, color). El 100 nunca vota. [C] `verify.py:97-103`
- **Parada**: en cuanto un par reúne `MIN_AGREEMENT` = 3 votos. [C] `verify.py:102-105`, `baseline.yaml:57`
- **Si no hay acuerdo** tras `MAX_ATTEMPTS` = 96 recortes: se queda el par más votado, **aunque tenga un solo voto**.
  Sin ningún voto, el track no se toca. [C] `verify.py:107-110`, `baseline.yaml:56`
- **Escritura**: todas las filas del track reciben ese dorsal y ese color; si el color es `unknown` se conserva el de
  CLIP; si cambia y pertenece a un equipo, las filas `player` cambian de equipo. [C] `verify.py:159-167`
- **Generación**: una imagen más el prompt por muestra, `max_new_tokens=24`, sin muestreo, atención `eager`,
  relleno por la izquierda. [C] `qwen.py:87-121`
- **Prompt** [C] `qwen.py:15-36` (texto literal; en el original cada regla es una sola línea y aquí está partida):

```text
Look at this football player's jersey.

STRICT RULES — follow them exactly:
- The player MUST be seen either directly from behind (full back visible) OR directly from the front
  (front torso/thigh visible). If the player is seen from the side or at a 3/4 angle (digits could be
  distorted, e.g. an 8 looking like a 3, or an 84 looking like a 34), return: 100,Unknown
- Every digit of the number MUST be fully visible, sharp, and unambiguous. If any digit is cropped, folded,
  hidden by an arm/another player/the image border, or ambiguous, return: 100,Unknown
- Do NOT guess. When in doubt, return 100,Unknown — it is better to refuse than to predict a wrong number.

Otherwise, answer with EXACTLY two values separated by a comma and nothing else:
1) the jersey number as an integer
2) the jersey color, chosen STRICTLY from this list: Red, Blue, Green, Yellow, White, Black, Orange,
   Purple, Pink, Brown, Grey, Charcoal, Neon yellow
Format: <number>,<color>
Example: 10,Red
```

- **Lectura de la respuesta**: primera línea, partida por la coma; sin coma o sin número equivale a «no visible». El
  color se ajusta a la lista y, si no encaja, queda `Unknown`. [C] `qwen.py:39-58`
- **Modelo y VRAM**: `Qwen/Qwen3-VL-8B-Instruct-FP8`; pide capacidad de cómputo ≥ 8.9 y ≥ 16 GB. Sin FP8 cae a la
  versión BF16 («~17 GB instead of ~10 GB»); alternativa `Qwen3-VL-2B-Instruct`. [C] `baseline.yaml:54`,
  `baselines/README.md:5`, `qwen.py:61-81`. El comprobador pide pesos + 4 GB libres: 14, 22 y 10 GB. [C]
  `baselines/tools/check_env.py:94-95`
- Pesos reales: 10,59 GB (FP8), 17,53 GB (BF16) y 4,26 GB (2B); los tres Apache-2.0. [P]
  https://huggingface.co/api/models/Qwen/Qwen3-VL-8B-Instruct-FP8?blobs=true (y los otros dos)
- `transformers` fijado a 4.57.6: «5.x needs the extra `kernels` package for FP8». [C] `baselines/requirements.txt:12`

### 6.2 IDATR: algoritmo y umbrales

Valores [C] `baseline.yaml:61-66`: `GAP_LEN: 25`, `USE_JN: True`, `SPATIAL_FACTOR: 1`, `MERGE_DIST_THRES: 0.4`. Son
los mismos del repositorio de Broadcast2Pitch. [C] `b2p:configs/config.yaml:47-52`

1. **Partir** (`refine_tracklets.py:374-451`): se buscan los huecos de más de 25 fotogramas dentro del tracklet. En
   cada hueco se compara el voto mayoritario de **rol, dorsal y equipo** del tramo anterior con el del siguiente, y se
   corta solo si alguno difiere. El voto de dorsal ignora el 100 salvo que no haya otra cosa (`:180-191`).
2. **Distancia** entre dos tracklets (`:193-253`): vale 1 si comparten algún fotograma, o si difiere el voto de rol,
   de equipo o (con `USE_JN`) de dorsal. Si no, es la media del coseno entre **todos** los pares de rasgos.
3. **Fusión** aglomerativa (`:303-371`): se toma el par de menor distancia; si es < 0,4 y pasa la restricción
   espacial, se concatenan y se recalcula su fila. Si no la pasa, ese par se fija en el umbral y no se vuelve a mirar.
4. **Restricción espacial** (`:124-155`, `:256-300`): el salto en píxeles entre la última caja de un tramo y la
   primera del siguiente no puede superar el rango de todos los centros de caja de la mitad multiplicado por
   `SPATIAL_FACTOR`. Con factor 1 no descarta nada.
5. Los ids se renumeran desde 1 (`:454-496`).

Lo que se deduce del código [I]:

- No hay límite de hueco temporal ni comprobación de velocidad en el campo: dos tracklets del mismo equipo a 30 min de
  distancia se fusionan si su coseno medio baja de 0,4.
- Un tracklet sin dorsal (voto 100) y otro con dorsal tienen distancia 1 (`:230-236`): **nunca se fusionan**. Los
  fragmentos sin lectura quedan como identidades sueltas con dorsal `null`.
- Con Qwen activo todas las filas de un track verificado llevan el mismo dorsal (`verify.py:163-165`) y las filas
  `player` de cada track ya llevan un único equipo (`tracking.py:183-190`). El corte del paso 1 solo puede saltar
  entonces por un cambio del rol mayoritario: un cambio de identidad entre dos compañeros dentro del mismo track no
  se detecta.
- El tracker ya tolera huecos de 50 fotogramas y el corte solo mira huecos de más de 25: un track sin huecos largos
  nunca se revisa, aunque haya cambiado de jugador en un cruce.
- La matriz de distancias es cuadrática y en bucles de Python, con una ida a la GPU por par (`:158-178`, `:239-252`).

### 6.3 Tiempo, disco y nota

- «about 32 h on an NVIDIA GB10 before the speed-ups of this release»; se reduce con `SFR.FRAME_STRIDE` > 1 y un
  `QWEN.MAX_ATTEMPTS` menor. [C] `baselines/README.md:52`. La GB10 es la del DGX Spark. [C] `baselines/Dockerfile:1`
- No hay tiempo declarado después de las optimizaciones ni desglose por paso.
- Orden de magnitud coherente con la otra línea base de GSR a mitad entera: SoccerTrack v2 declara ≈ 37 h por mitad en
  una GPU de 16 GB. [S] (nota 04, §2.4)
- Disco: unos 50 GB de fotogramas y unos 10 GB de salidas por mitad. [C] `baselines/README.md:5`,
  `baselines/tools/check_env.py:137`
- Entorno: imagen NGC PyTorch 25.08 (CUDA 13, PyTorch 2.8), driver ≥ 580, `--ipc=host`, `numpy<2`. [C]
  `baselines/Dockerfile:1-6`, `baselines/README.md:7-18`, `baselines/requirements.txt:22`
- **La nota de la línea base no está publicada.** No hay ninguna cifra de GS-HOTA en el repositorio ni en su
  historial; los borradores preveían anotar «baseline score» y «expected scores» y no se hizo. [C] `git show
  3c76172:evaluation/README.md` (línea 15), `git show 3c76172:baselines/README.md` (línea 7)

## 7. Licencias y actividad

- El repositorio **no tiene fichero de licencia** en la raíz. [C] (85 ficheros; solo hay licencias de terceros)
- Tabla del propio kit [C] `baselines/THIRD_PARTY_NOTICES.md:5-14`, con las cabeceras de licencia comprobadas:

| Componente | Dónde | Licencia |
|---|---|---|
| Broadcast2Pitch (calibración, tracking, CLIP, IDATR, exportación y los 4 pesos) | `baselines/sngsr/`, `exp/`, `assets/` | Sin licencia en origen; «reused with the authors' permission». Confirmado: `b2p:` no tiene LICENSE [C] |
| YOLOX | `baselines/yolox/` | Apache-2.0 (`baselines/yolox/LICENSE`) |
| Deep-EIoU | `baselines/yolox/EIoU_tracker/` | Sin licencia en origen |
| ByteTrack y BoT-SORT (base de Deep-EIoU) | ídem | MIT (`LICENSE-ByteTrack`, `LICENSE-BoT-SORT`) |
| GTA-Link (base de IDATR) | `baselines/sngsr/idatr/` | MIT (`LICENSE-GTA-Link`) |
| Torchreid / OSNet, CLIP | instalados de GitHub con commit fijo (`requirements-git.txt:5-6`) | MIT |
| Qwen3-VL | Hugging Face | Apache-2.0 [P] |
| sn-trackeval | dependencia de evaluación | MIT [C] `trackeval:LICENSE` |
| Paquete `SoccerNet` | PyPI | MIT [P] https://pypi.org/pypi/SoccerNet/json |
| `sn-gamestate` (edición anterior) | — | GPL-3.0 [C] `sn-gamestate:LICENSE` |
| Datos de la mitad y pesos de la línea base | Hugging Face | NDA de SoccerNet, solo investigación no comercial [P] |

- Actividad [C] `git log`: 12 commits entre el 2026-10-06 y el 2026-11-25. Los diez primeros (6-8 de octubre) son
  documentación y el adaptador de evaluación (`bfa4dd5`); el 2026-11-24 entran las reglas completas (`e4e1aed`) y la
  línea base (`e2999bc`, 79 ficheros); fusión el 2026-11-25 (`d928b97`).
- Ramas `main` (`d928b97`) y `long-form-v1` (`e2999bc`), sin etiquetas: desde el 2026-11-25 no hay commits. [M] (`git
  ls-remote`, 2026-12-23 23:17 UTC). Una incidencia, resuelta en cinco días. [P]
  https://github.com/SoccerNet/sn-gsr-2027/issues?q=is%3Aissue
- Hasta el 2026-11-24 la línea base prevista era la de TrackLab (`sn-gamestate`); ese día se sustituyó por
  Broadcast2Pitch. [C] `git show e4e1aed:baselines/README.md` (línea 3) frente a `e2999bc`
- El commit de `sn-trackeval` que fija el kit es la cabeza de ese repositorio (paquete `sn-trackeval` 0.4.0). [C]
  `trackeval:pyproject.toml:2-3`
- Detalle de licencias de todo el material del estudio: nota 12.
- `sn-gamestate` anota el 2026-05-01 «Update to Tracklab 1.3.24 to fix broken GS-HOTA evaluation». [C]
  `sn-gamestate:README.md:68`. Los commits de TrackLab de esos días arreglan rutas y claves del envoltorio, no la
  métrica. [P] https://github.com/TrackingLaboratory/tracklab/commits/main.atom ([I] por los títulos)

## 8. Qué nos sirve para nuestra cadena

Estado medido en `mint2` [M]: RTX 4060 Ti de 16 GB con capacidad de cómputo 8.9 y driver 580.196.07 (8,9 GB ocupados
por otro trabajo al medir). En el contenedor: `transformers` 5.14.1 con `Qwen3VLForConditionalGeneration`, numpy 2.5.4,
`SoccerNet` 0.1.62 (su `GameStateReconstruction.py` es idéntico al de 0.2.0); **faltan** `trackeval`, `kernels`,
`bitsandbytes`, `clip`, `cython_bbox`. Qwen2.5-VL-7B en disco: 16 GB en BF16
(`Soccer_Master/sn-gamestate/pretrained_models/jn/Qwen2.5-VL-7B-Instruct`).

| Pieza | Veredicto | Detalle |
|---|---|---|
| Evaluador (`sn-trackeval` fijado + `evaluate`) | **Tal cual** | Solo falta el paquete `trackeval`: sus dependencias (`tabulate`, `skimage`, `matplotlib`, `pycocotools`, `cv2`, `scipy`) ya están en el contenedor [M]. Instalarlo con `pip --no-deps` en el commit `9c25232f` (si no, arrastra `opencv_python`). Los módulos que usa GS-HOTA no tienen alias antiguos de numpy [C]; no lo he ejecutado |
| | | Trampa: hay que instalarlo con `pip`, no copiarlo al repo. Su código está en `trackeval/datasets/` y git ignora aquí cualquier carpeta `datasets/` (por eso el `trackeval` vendorizado de `Soccer_Master/tracklab` está incompleto en `mint2`) [S] (BRIEF §4) |
| | | No comprueba coordenadas no finitas: el exportador tiene que quitar los NaN antes de puntuar [C] |
| Opciones `USE_ROLES`, `USE_TEAMS`, `USE_JERSEY_NUMBERS` | **Tal cual**, por `scripts/run_soccernet_gs.py` | Tres pasadas sobre la misma predicción separan lo que cuesta cada atributo. `evaluate()` no deja cambiarlas (`pip:…/GameStateReconstruction.py:102-105`). Ojo: con `USE_ROLES False` el equipo y el dorsal se comparan sin filtrar por rol (`trackeval:…/soccernet_gs.py:281-283`) |
| `EVAL_SPACE: image` | **Tal cual** | FOOTPASS trae cajas de los visibles: IoU en imagen aísla detección y asociación del error de homografía. Exige `bbox_image` (x, y, w, h) en verdad y predicción (`:264-266`) |
| Verdad de FOOTPASS en formato `Labels-GameState.json` | Hay que escribir el conversor | Necesita `categories`, `images` con las tres marcas `has_labeled_*` y un `image_id` de cadena numérica (convención: split + secuencia + fotograma de seis cifras), y `annotations` con `supercategory: object` y `bbox_pitch` no nulo (`trackeval:…/soccernet_gs.py:205-258`). Dorsal como cadena. Solo filas con caja |
| Formato de envío y exportador | **Tal cual** como contrato | Nuestro `jersey` es entero o `null` [S] (informe R1): convertir a cadena. Falta decidir izquierda o derecha (basta la x media por equipo en la mitad, `export.py:91-112`) y comprobar el signo de y. Una predicción con `bbox_pitch` nulo aborta la evaluación (`trackeval:…/soccernet_gs.py:258`) |
| Verificación de dorsal por track con VLM | **Receta sí; código reescrito** | `verify.py` y `qwen.py` son 300 líneas sin dependencias del resto, pero el repositorio no tiene licencia: se reimplementa la receta de §6.1 sobre nuestros tracklets. Ver abajo |
| IDATR | **Solo como referencia** | Ya tenemos GTA-Link portado (`scripts/benchmark/gta_link.py`) [S] (BRIEF §4). Aprovechable: el veto por rol, equipo y dorsal en la distancia y el corte por cambio de atributo en huecos. No copiar: la falta de límite temporal y espacial, ni el veto entre «sin dorsal» y «con dorsal» |
| Calibración de Broadcast2Pitch | No ahora | Sin licencia, pesos tras el NDA y sin comparación con PnLCalib; no tiene filtro de plausibilidad |
| Detector, tracker y cabezas CLIP | No | Tenemos equivalentes (SoccerMaster da rol y dorsal en el mismo forward) |
| Asignación de equipo por color dominante | Idea útil | Dos colores dominantes por mitad y el resto al centroide más cercano; barato de comparar con nuestro K-Means |
| `tools/extract_frames.py`, `tools/make_subset.py` | Solo la convención | Fotogramas a 25 fps en `img1/%06d.jpg` desde 000001, con `ffmpeg -q:v 2`; extracto de 750 fotogramas para pruebas. Se reproduce con una orden de ffmpeg, sin su código |
| Línea base completa sobre una mitad de FOOTPASS | Opcional y caro | Necesita su imagen Docker (`numpy<2`, `--ipc=host`) y los pesos con NDA; trabajo de fin de semana |

Sobre la verificación con VLM en nuestra máquina:

- Qwen3-VL-8B FP8 (10,6 GB) cabe en la 4060 Ti **solo con la GPU libre**. En nuestro contenedor hace falta el paquete
  `kernels` (transformers 5.x); la alternativa es ejecutar ese paso en la imagen del kit. [C] + [M]
- Qwen2.5-VL-7B en BF16 no cabe en 16 GB y no hay `bitsandbytes` para cuantizarlo. [M] + [I]
- El Qwen de Ollama (`config.py:428`, `qwen3.5:9b-q8_0`) ocupa 13,8 GB [S] (memoria del proyecto). Sirve para una
  prueba de calidad con el mismo prompt; para 100.000 recortes no lo veo, sin haberlo medido. [I]
- Qwen3-VL-2B (4,3 GB) cabe junto a otros modelos; el kit avisa de que cambia las notas. [C] `baselines/README.md:5`
- La receta aplicada a todos nuestros tracklets sería cara: con 122-153 fragmentos por jugador y mitad salen unos
  3.000 tracklets de jugador, y hasta 96 recortes cada uno son hasta ≈ 290.000 consultas. [I] sobre [S] (BRIEF §3,
  cifras de §7.44)
- Versión selectiva propuesta [I]: preguntar al VLM solo en los fotogramas donde la cabeza de dorsal de SoccerMaster
  da un número con probabilidad alta, y solo en tracklets que superen una duración mínima. Mantener el centinela que
  no vota y el acuerdo de 3. **No** copiar el respaldo de «un solo voto basta».
- Antes de nada, medir recortes por segundo con 200 recortes. No tengo ninguna cifra de velocidad.

## 9. Valoración: ¿merece la pena apuntar al reto?

**Para ganar o quedar arriba, no.** [I]

- El listón ya está en 82-86 de GS-HOTA tres semanas después de abrirse los datos, y quedan cuatro meses. [P]
- Nuestra cadena no tiene todavía identidad de partido. Con fragmentos puros, la asociación de un jugador vale
  AssA ≈ Σ pᵢ² (pᵢ = parte de sus detecciones que cae en el fragmento i): con 122-153 fragmentos por jugador y mitad
  [S] (BRIEF §3) son unos pocos puntos como mucho, y GS-HOTA = √(DetA · AssA) quedaría entre 5 y 12 aunque DetA fuese
  30-60. [I] Cuadra con la única cifra publicada a longitud de mitad: 12,25 (SoccerTrack v2). [S] (nota 04, §1)
- Y DetA hoy sería bajo: el dorsal es un `argmax` por detección sin voto, y en la única caché local (clip amateur,
  orden de magnitud) solo el 4,2 % de las detecciones lleva dorsal. [S] (informe R1 del encargo, §1.1). Cada `player`
  sin el dorsal de la verdad cuenta como fallo.
- Para un DetA de 80 hace falta, además de los atributos, un error radial mediano claramente por debajo de 1 m en
  todos los fotogramas (§4.3). Nuestra mediana es 0,56-0,74 m, pero solo hay homografía en el 69-75 % de los
  fotogramas, la propagada tiene un p90 de 13-15 m y la referencia es FOOTPASS, que no es verdad manual. [S] (BRIEF §3)
- Los de arriba casi seguro afinan detector, ReID, dorsal y calibración con los 164 clips públicos, que son de la
  misma liga y temporada. Eso son días de GPU que no tenemos en una 4060 Ti compartida. [I]
- El dominio (cámara principal profesional, sin cortes) no es el del producto (cámara amateur) ni el de FOOTPASS (TV
  con cortes). Lo que se gane sobreajustando ahí se traslada poco. [I]
- Solo hay 10 envíos: no sirve como banco de desarrollo. [P]

**Como control externo, sí.** [I]

- Es la única medida de identidad a mitad entera con etiquetas manuales, independiente de la cadena comercial que
  generó FOOTPASS.
- La métrica castiga exactamente lo que queremos arreglar (fragmentación e identidad).
- El coste es bajo si el exportador se hace de todos modos para medir GS-HOTA en FOOTPASS.
- Límite del control: al no haber cortes ni primeros planos, no dice nada del reinicio tras un corte ni de la
  cobertura de homografía en TV. Esas dos cosas solo se miden en FOOTPASS.

Coste estimado de una pasada con nuestra cadena:

| Concepto | Estimación | Origen |
|---|---|---|
| Descarga y extracción | 49,4 GB + otros ≈ 50 GB extraídos. `dd2` tiene 294 GB libres (92 % lleno); `dd1` y `dd3` tienen más sitio, pero el contenedor solo monta el repo y haría falta otro montaje | [P] + [S] (BRIEF §5) |
| Adaptación | 2-3 días: entrada desde carpeta de fotogramas (o recodificar a vídeo con ffmpeg), exportador, salida a 25 Hz, validación en clips públicos | [I] |
| GPU a paso 2 (12,5 Hz) + interpolar el fotograma intermedio | 2,2-2,8 h al ritmo medido en la «5060 Ti» (la mitad de un partido de §7.44); algo más en la 4060 Ti | [I] sobre [S] (BRIEF §3) |
| GPU a paso 1 (25 Hz) | 4,3-5,5 h a ese mismo ritmo | [I] sobre [S] (BRIEF §3) |
| Capa de identidad offline | CPU | [I] |
| Verificación con VLM | desconocido; de menos de 1 h (selectiva) a muchas horas (receta completa) | [I], sin medir |
| Envíos | 2-4 de los 10: uno antes de la capa de identidad y el resto en hitos | [I] |

La salida tiene que cubrir los 25 fotogramas por segundo: el evaluador puntúa todos los fotogramas anotados y cada
uno sin predicción es un fallo. [C] `trackeval:…/soccernet_gs.py:208-218`

Orden propuesto [I]:

1. Exportador + conversor de FOOTPASS + evaluador local (sirve al plan aunque no se vaya al reto).
2. Validar el exportador con clips públicos de SN-GSR-2025 (sin NDA y sin tope de envíos): detecta el dorsal como
   entero, el signo de y, izquierda o derecha y los `image_id` antes de gastar un envío. No hace falta un split
   entero (`valid.zip` son 11,2 GB): leyendo el zip por rangos se bajan clips sueltos, unos 170-190 MB cada uno
   (750 JPG de 224-253 kB de media) [M]. En el servidor principal ni eso: ya tiene `train.zip` y `test.zip` de
   SoccerNet-Tracking (57 + 49 secuencias) [S] (BRIEF §5, `docs/datasets.md:65`), que son casi seguro los mismos
   fotogramas que `train` y `test` de SN-GSR [I] (§3.4); basta comprobar un CRC y bajar las etiquetas (unos 4 MB
   comprimidos por clip, 22-27 MB al descomprimir). Lo que salga de ahí valida el formato, no mide: los modelos
   preentrenados de la cadena pueden haber visto esos clips. [I]
3. Pedir acceso a `SN-GSR-2027` solo si el usuario acepta el NDA; la solicitud lleva su nombre y afiliación.
4. Primer envío cuando exista la capa de identidad; no antes.

Riesgos:

- **NDA de uso no comercial**: los datos del reto solo pueden usarse para investigación no comercial. Es la misma
  condición que ya rige para FOOTPASS; decide el usuario. [P]
- **Ganar exige publicar** código, pesos y configuración, y que todo sea público con licencia abierta. Aparecer en la
  clasificación no lo exige. [C] `RULES.md:41-47` ([I] en la segunda frase)
- **Un error de formato vale un envío**: predicciones con `image_id` distinto se ignoran sin aviso y dan 0,00 (hay dos
  filas así en la clasificación). [C] + [P]
- **Disco mecánico**: la mitad son 74.000 JPEG y cada etapa los relee. No descargar y calcular a la vez. [C]
  `data/README.md:11` + regla del usuario
- **GPU compartida**: la línea base completa (≈ 32 h en una GB10 antes de optimizar) es trabajo de fin de semana; una
  pasada de nuestra cadena cabe en una tarde. [C] + [I]
- **Las reglas vetan el ajuste manual por mitad**: no se puede usar el marcador para elegir umbrales. [C] `RULES.md:27`
- **La estrategia que puntúa no es la del producto**: en la mitad conviene dar un dorsal a cada jugador (abstenerse
  será casi siempre fallo); en los clips de 30 s hay que abstenerse en uno de cada cinco (§3.4); en el producto
  queremos marcar lo dudoso. El exportador del reto debe ser una vista distinta de la misma salida, y un ajuste hecho
  en clips no vale tal cual para la mitad. [I]

## 10. Sin verificar

- El contenido real de `challenge.zip` (exige acceso con NDA): número exacto de fotogramas, fps, nombre de la
  carpeta, formato de `image_id` y si la lista `images` trae las marcas `has_labeled_*`.
- Que la mitad sea exactamente la de SoccerNet-Tracking: inferencia fuerte, no afirmación literal de los documentos
  finales. Tampoco la liga ni el partido, heredados de esa inferencia. La diferencia entre 74.003 ficheros y los
  75.375 fotogramas del artículo no está explicada.
- La nota de la línea base en la mitad de reto: no está publicada en ningún sitio que haya podido abrir.
- Cómo consiguen 82-86 los tres primeros: no hay informes; mi explicación de §4.3 es una hipótesis.
- El foro de la competición en Codabench (pide sesión) y Discord: no leídos. Puede haber aclaraciones sobre cortes,
  FOOTPASS o la línea base.
- Fechas de informe, anuncio y taller de 2027; premio y patrocinador (la web dice «TBD»).
- Si los envíos fallidos cuentan para el tope de 10, y si `max_submissions_per_person` es exactamente el
  `max_submissions` de la documentación.
- El programa de puntuación desplegado en Codabench: la clasificación da porcentajes y el adaptador del repositorio
  escribe fracciones, así que no son idénticos.
- Tiempo de la línea base tras sus optimizaciones, y tiempo y VRAM reales de cualquier paso en una 4060 Ti. Velocidad
  de Qwen3-VL por recorte.
- Que `sn-trackeval` funcione con numpy 2.5 y que FP8 funcione con `transformers` 5.14 más `kernels`: no ejecutado.
- Cuántos jugadores de la mitad llevan dorsal en la verdad y cuántos `null`: decide si conviene abstenerse o
  arriesgar. En clips es el 79 % (§3.4); para la mitad solo tengo la inferencia de §2.3.
- Si las etiquetas de la mitad siguen el mismo formato y convenciones que las 24 públicas que he leído (lo doy por
  hecho: mismo evaluador y misma versión 1.3).
- El reparto por partido de los 176 clips que no he abierto: lo deduzco de los bloques de numeración y de 24 clips.
- Que los fotogramas de la copia de SoccerNet-Tracking del servidor principal sean byte a byte los de SN-GSR: las
  fechas del zip y los tamaños lo apuntan (§3.4), pero esa copia no está en `mint2` y no he podido comparar el CRC.
- Con qué clips de SN-GSR se entrenaron PRTReID, SoccerMaster y PnLCalib: no lo he mirado; por eso una cifra medida
  en esos clips no la daría como medida de generalización.
- Si FOOTPASS cuenta como «older SoccerNet data» a efectos de las reglas.
- Cuánto rinde una GB10 frente a la 4060 Ti: las «32 h» no se pueden trasladar a nuestra máquina.
- Qué arreglaba exactamente TrackLab 1.3.24: solo he leído los títulos de los commits.
- El artículo de Broadcast2Pitch (WACV 2026) no lo he releído aquí; lo que digo de él viene de la nota 04.

## 11. Fuentes

1. Kit del reto: https://github.com/SoccerNet/sn-gsr-2027 (clon completo, 12 commits) · incidencias:
   https://github.com/SoccerNet/sn-gsr-2027/issues?q=is%3Aissue
2. Página del reto: https://www.soccer-net.org/challenges/2027
3. Datos: https://huggingface.co/datasets/SoccerNet/SN-GSR-2027 · https://huggingface.co/api/datasets/SoccerNet/SN-GSR-2027?blobs=true
4. NDA de SoccerNet: https://docs.google.com/document/d/1Efz8yP-baa8CtcMB7SYIID7Bn5sH7sGTB4-u1YdVRf4/export?format=txt
5. Codabench: https://www.codabench.org/api/competitions/18628/ · https://www.codabench.org/api/phases/31425/get_leaderboard/
   · documentación de límites: https://docs.codabench.org/latest/Organizers/Benchmark_Creation/Yaml-Structure/
6. Evaluador: https://github.com/SoccerNet/sn-trackeval (commit `9c25232f`) · paquete https://pypi.org/pypi/SoccerNet/json (0.2.0)
7. Edición anterior: https://github.com/SoccerNet/sn-gamestate · datos https://huggingface.co/datasets/SoccerNet/SN-GSR-2025
   (índice de los tres zip y 24 etiquetas, §3.4)
8. SoccerNet-Tracking: https://arxiv.org/html/2204.06918 · https://raw.githubusercontent.com/SoccerNet/sn-tracking/main/README.md
9. Broadcast2Pitch: https://github.com/yinmayoo185/SoccernetGSR
10. Qwen3-VL: https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-FP8 · https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct ·
    https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct
11. FOOTPASS en Hugging Face: https://huggingface.co/api/datasets/SoccerNet/SN-PCBAS-2026
12. TrackLab: https://raw.githubusercontent.com/TrackingLaboratory/tracklab/main/tracklab/wrappers/dataset/soccernet/soccernet_game_state.py
    · https://github.com/TrackingLaboratory/tracklab/commits/main.atom
