# 13 — Código local de calibración: qué volcar y qué se puede reutilizar (2026-12-24)

Encargo sin web: lectura del código local y pruebas en CPU dentro del contenedor (`CUDA_VISIBLE_DEVICES` vacío; la GPU
no se tocó). Rama `exp/camara-amateur`, commit `2ce6b19`; PnLCalib vendorizado en su commit `8c87391` (2026-03-17).
Completa a `R2_homografia.md` y a la nota 05 sin repetirlas; lo que corrige de ellas está en §8.

Marcas: **[C]** código leído (`fichero:línea`), **[M]** medido ahora, **[S]** nota previa sin reabrir la fuente,
**[I]** inferencia mía. Rutas relativas a la raíz del repositorio; `PnL/` = `models/homography/PnLCalib/`,
`SM/` = `Soccer_Master/SoccerMaster/`.

Pruebas [M]: 20 fotogramas consecutivos a paso 2 (7500-7538, 1,5 s de un paneo lento de la cámara principal) de
`datasets/partidos_tv/mallorca_barcelona_juvenil_j28.mp4` (1280×720, 25 fps, 149 382 fotogramas). No fue una sola
prueba de menos de 5 min sino siete ejecuciones cortas (la más larga, 3,4 min; unos 8 min en total, a 2-3 hilos y con
la máquina cargada); las cuatro baratas se repitieron al final con registro. Guiones, registros y salidas en
`output/plan_identidad/` (§6).

**Límites**: es un solo plano y no hay verdad de terreno. Las cifras en metros comparan dos soluciones, no miden
error: por fotograma se proyectan al campo 15 puntos de imagen (rejilla de 5 × 3 en la mitad inferior) con las dos H y
se toma la mediana de la distancia; «mediana» y «máx.» son sobre fotogramas.

## 0. Lo esencial

1. Lo único que necesita GPU son los picos de los mapas de calor: `(57, 3)` + `(23, 2, 3)` por fotograma. Con ellos la
   H que hoy va a la caché se reproduce **bit a bit** en CPU a 1,1 ms por fotograma, también desde float16 [M].
2. Cambiar solo los umbrales (0,3434 / 0,7867 → 0,1611 / 0,3434, los de `sn-gamestate`) mueve la H 1,0 m de mediana
   (máx. 3,8 m) sin que el error de reproyección lo note (2,56 frente a 2,54 px) [M]. Los umbrales son un parámetro
   libre que hoy queda congelado dentro de la pasada de GPU.
3. Las cabezas `KeypointsDetection` y `LinesDetection` de SoccerMaster predicen **los mismos 57 puntos y 23 líneas**
   (sus objetivos se generan con las utilidades de PnLCalib) [C], ya se ejecutan en cada forward [C] y dan puntos
   utilizables: 11-12 por fotograma con confianza > 0,5, a 5,1 px de mediana de los de PnLCalib en el mismo canal
   [M, 6 fotogramas]. Volcarlas es gratis. Si pueden sustituir a la pasada de PnLCalib no se decide aquí: las dos H
   difieren 0,7-1,9 m.
4. `SequentialCalib` **no es un atajo**. Tal cual, casi no usa el fotograma anterior (flujo en 3 de 20) porque su rama
   habitual sale sin guardar estado; forzándolo, rechaza 8 de 20 fotogramas con su umbral de 5 px; deja libre el centro
   de cámara y `k1` le sale entre −1,3 y 3,7. Cuesta 0,3 s por fotograma [M].
5. La cámara calculada fotograma a fotograma es inestable aunque la H sea buena: en 1,5 s, `from_homography` da focales
   de 2 544 a 5 271 px y un centro que se mueve 31 m a lo ancho y 72 m en profundidad; `heuristic_voting` deja el pan
   en ±1,2° pero la profundidad sigue bailando 49 m [M]. Es la ambigüedad focal-distancia de un teleobjetivo.
6. Un prototipo de 30 líneas con **centro compartido y solo pan, tilt y focal por fotograma** ajusta igual (RMS
   mediano 5,1 px frente a 5,0 de la cámara libre), da un pan suave (−2,88° → −3,27°) y una focal estable
   (3 145-3 199 px) a 0,9 ms por fotograma, y con solo 2-3 puntos queda a 0,10-0,24 m de mediana de la solución con
   todos [M].
7. La fuga de H no fiables se corrige con tres cambios pequeños (escritor, lector y banco); probado en memoria [M].
   Solo `origen_h()` lee el campo `source` [C]. No hay ningún test de `propagate`.
8. Hallazgo lateral: el detector y las cabezas de campo de SoccerMaster leen las características de la capa 16,
   **anteriores a las capas temporales**; las 8 capas temporales se calculan y no las usa nada de nuestro forward [C].
   No es de este encargo, pero afecta al coste de la pasada (§2.5).

## 1. Volcado bruto de calibración por fotograma

### 1.1 Qué existe en cada punto del código

| Objeto | Dónde | Forma, dtype y unidades |
|---|---|---|
| Mapas de calor de puntos | `core/homography.py:240` | `(B, 58, 270, 480)` float32 (float16 con autocast); softmax entre canales, el 58 es fondo [M; C `PnL/model/cls_hrnet.py:296-310`] |
| Mapas de calor de líneas | `core/homography.py:241` | `(B, 24, 270, 480)`; sigmoide; el último canal se descarta [M; C `PnL/model/cls_hrnet_l.py:310`] |
| `kp_coords` | `core/homography.py:245` | tensor `(B, 57, 1, 3)` float32: x, y en píxeles de la entrada 960×540, **siempre pares** (rejilla de 2 px, 4 px en 1080p; sin subpíxel), y confianza del pico; un pico por canal [M; C `PnL/utils/utils_heatmap.py:229-297`] |
| `line_coords` | `core/homography.py:246` | tensor `(B, 23, 2, 3)` float32: los dos picos de cada canal (extremos del tramo visible), el de más confianza primero [M; C `utils_heatmap.py:300-364`] |
| `kp_dict`, `lines_dict` | `core/homography.py:247-248`, `261-263` | diccionarios tras el umbral. `complete_keypoints` añade por intersección de líneas los ids 1-30 que falten y los auxiliares 58-72 (15 de 16 pares: el bucle se queda corto) con `p = 1.0`, y normaliza a [0, 1] [C `utils_heatmap.py:446-480`] |
| `cam.homography` | `PnL/utils/utils_calib.py:657` | `(3, 3)` float64, campo centrado (m) → imagen (px originales). A la caché va la inversa, normalizada y trasladada a la esquina [C `utils_calib.py:672-674`, `core/homography.py:298`] |
| Inliers | `utils_calib.py:200-203`, `652` | Hay dos RANSAC. Los ids que pasan el primero quedan en `cam.key_pts` (`:215`); la máscara del segundo (`mask`, `(n, 1)` uint8) es una variable local que se pierde |
| `rep_err` | `utils_calib.py:659`, `263-273` | float64, RMS en px sobre los puntos que pasaron el primer RANSAC |
| Cámara de `from_homography` | `utils_calib.py:538-570` | `cam.calibration (3, 3)` con fx = fy y punto principal en (W/2, H/2); `cam.rotation (3, 3)`; `cam.position (3,)` en metros, origen en el centro del campo, z negativa hacia arriba. Devuelve un booleano (falla si falla Cholesky, `:516-520`) que el llamador ignora (`:658`) |
| `heuristic_voting()` | `utils_calib.py:683-702` | dict con `mode`, `use_ransac`, `rep_err`, `calib_plane` (0 suelo; 1 y 2, planos de portería) y `cam_params`: `pan_degrees`, `tilt_degrees`, `roll_degrees`, `x_focal_length` = `y_focal_length`, `principal_point` [(W−1)/2, (H−1)/2], `position_meters` [3], `rotation_matrix` 3×3 y 12 ceros de distorsión [C `utils_calib.py:456-468`; M] |

- `num_keypoints` de la caché es `len(kp_dict)` tras completar (`core/homography.py:264`); las correspondencias de suelo
  y los inliers no se guardan. En la prueba: 10-12 puntos, 7-10 de suelo tras el primer RANSAC, 6-9 inliers [M].
- `heuristic_voting` no se llama en `core/`, `scripts/`, `backend/` ni `main.py` [M `grep`]. En CPU cuesta 20 ms por
  fotograma (3 modos × 6 umbrales de RANSAC) y 95 ms con `refine_lines=True` [M].

### 1.2 Tres niveles: qué exige GPU, qué sale gratis y qué se deriva después

| Nivel | Contenido | Por qué |
|---|---|---|
| A. Imprescindible | `kp (57, 3)` y `lines (23, 2, 3)` **antes del umbral**, `frame_idx`, metadatos | Es lo único que depende de los HRNet. Todo lo demás se rehace en CPU |
| B. Gratis en la pasada | H actual, `n_kp`, puntos de suelo, inliers y su máscara, `rep_err`, cámara de `from_homography` y su bandera de éxito | Ya se calcula (0,9-1,0 ms por fotograma [M]); solo hay que no tirarlo. Sirve de control de que el volcado reproduce la caché |
| C. Offline | `heuristic_voting`, umbrales alternativos, `pnl_refine`, cámara con centro compartido, suavizado | 20 ms por fotograma en CPU [M] = 25 min por partido a paso 2 en un núcleo. Dentro de la pasada solo la alargaría |

La cámara de `from_homography` vale como diagnóstico, **no como filtro fino de plausibilidad**: en 20 fotogramas
seguidos con H buena da focal 2 544-5 271 px, posición con desviación típica de 7,2 / 18,4 / 4,5 m por eje, pan entre
−11,8° y +5,1° y roll entre −3,6° y +3,8° [M]. Solo delataría disparates (cámara bajo el césped, roll de decenas de
grados) [I].

### 1.3 Esquema recomendado

Un fichero por vídeo, `<vídeo>.calib_raw.npz`, con N = fotogramas calibrados:

| Array | dtype y forma | Contenido |
|---|---|---|
| `frame_idx` | int32 `(N,)` | índice de fotograma del vídeo |
| `kp` | float16 `(N, 57, 3)` | x, y (rejilla 960×540) y confianza |
| `lines` | float16 `(N, 23, 2, 3)` | dos extremos por línea: x, y, confianza |
| `H` | float64 `(N, 3, 3)` | la H de hoy (imagen → campo con origen en la esquina); NaN si no hay |
| `n_kp`, `n_ground`, `n_inliers` | uint8 `(N,)` | puntos tras completar, puntos de suelo tras el primer RANSAC, inliers del segundo |
| `inliers` | uint8 `(N, 10)` | máscara de 73 bits (ids 1-73) con `np.packbits` |
| `rep_err` | float32 `(N,)` | NaN si no hay H |
| `fh_ok`, `fh_focal`, `fh_R`, `fh_pos` | bool, float32 `(N,)`, `(N, 3, 3)`, `(N, 3)` | cámara de `from_homography` |
| `meta` | cadena JSON | vídeo, fps, ancho, alto, nº de fotogramas, paso, tamaño de entrada, umbrales, `use_ransac`, nombre y tamaño de los pesos, commit de PnLCalib, `half`, versión del esquema |
| `kp_nb`, `lines_nb` (opcional) | float16 `(N, 57, 9)`, `(N, 23, 2, 9)` | vecindad 3×3 del mapa de calor alrededor de cada pico, para afinar a subpíxel después (§7) |

- float16 no pierde nada: las coordenadas son enteros pares ≤ 958 (exactos) y el error máximo de confianza es
  2,4 · 10⁻⁴; la H reconstruida desde float16 es idéntica [M]. Con fp16 en GPU la confianza ya nace en float16 [I].
- `meta` como cadena se lee con `np.load` sin `allow_pickle` [M].
- Los metadatos permiten invalidar la caché; hoy un `.homography.jsonl` existente se reutiliza aunque cambie el paso
  [C `core/homography.py:451-454`].

### 1.4 Tamaño por partido (100 min a 25 fps = 150 000 fotogramas)

| Bloque | B por fotograma | Paso 5 (30 000) | Paso 2 (75 000) | Paso 1 (150 000) |
|---|---|---|---|---|
| A en float16 (342 + 276 + 4) | 622 | 18,7 MB | 46,7 MB | 93,3 MB |
| A en float32 | 1 240 | 37,2 MB | 93,0 MB | 186,0 MB |
| B (H, recuentos, máscara, error, cámara) | 142 | 4,3 MB | 10,7 MB | 21,3 MB |
| Vecindades 3×3 (opcional) | 1 854 | 55,6 MB | 139,1 MB | 278,1 MB |
| Cabezas de campo de SoccerMaster, float16 (van al paso del tracking) | 622 | — | 46,7 MB | 93,3 MB |

- Medido en el `npz` de 20 fotogramas, cabeceras incluidas: 1 336 B por fotograma en float32 y 718 en float16;
  `np.savez_compressed` lo deja en 682 y 458 (el 51 % y el 64 %) [M; todos los fotogramas tienen campo a la vista].
- A + B de PnLCalib más los picos de SoccerMaster, a paso 2: unos 104 MB por partido, 0,3 GB los tres de val. Con las
  vecindades de los dos modelos, unos 380 MB. No es un problema de disco.
- GPU de la pasada [I]: `config.py:244-246` anota 26 ms por fotograma (fp16, lote 4) en una RTX 4090 [C] → 13, 33 y
  65 min a paso 5, 2 y 1. En una «5060 Ti» la etapa entera de §7.44 costó 1,0 h a paso 5 [S, brief]: como mucho
  120 ms por fotograma calibrado, contando la decodificación del vídeo y el flujo en CPU. Con un supuesto de 60 ms
  salen 0,5, 1,25 y 2,5 h; con la cota de 120 ms, el doble. **Sin medir en la 4060 Ti**: es lo primero que debe dar
  el ensayo de humo (§7).

### 1.5 Formato

**`npz` de arrays de forma fija**, acumulado en memoria (≤ 0,4 GB con todo a paso 1) y escrito al final con el patrón
tmp + rename que ya usa `ensure_homography`. Se lee solo con numpy y respeta la norma del módulo (una caché a medias no
debe parecer completa). `h5py` (3.16 instalado [M]) solo compensa si el volcado por detección del tracking (R1) va a
HDF5 y se quiere un único fichero con grupos `/calib_pnl` y `/calib_sm`; los nombres y formas de arriba valen igual.
No hay `pyarrow` ni `zarr`.

### 1.6 Punto de enganche y cambio mínimo

1. `FieldCalibrator.estimate_batch`, `core/homography.py:245-246`: `kp_coords[:, :, 0, :]` y `line_coords` existen
   justo antes de `coords_to_dict`. Pasarlos a `_solve` y devolverlos en `CalibrationResult` (`:102-113`).
2. `_solve` (`:259-303`): `cam` es local y muere al salir. Añadir al resultado `cam.homography`, `cam.calibration`,
   `cam.rotation`, `cam.position`, el éxito de `from_homography` y los inliers. Para los inliers hay que repetir
   `cv2.findHomography` sobre `cam.get_correspondences('ground_plane')` (así lo hizo la prueba, sin tocar el código
   vendorizado).
3. `iter_calibration._flush` (`:413-424`) y `ensure_homography` (`:461-467`): acumular los arrays y escribir el `npz`
   **antes** de renombrar el `jsonl`, para que la existencia del `jsonl` implique la del volcado.
4. Mejor: separar `ensure_calib_raw` (GPU, escribe solo el `npz`) de `solve_from_raw` (CPU, 1,1 ms por fotograma,
   escribe `.homography.jsonl` con los umbrales que se le pasen). El `jsonl` pasa a ser un derivado y cambiar umbrales
   o solver no vuelve a pedir GPU.
5. Trampa: `ensure_homography` no hace nada si el `jsonl` existe (`:451-454`). En el servidor principal las cachés de
   §7.44 existen: el volcado obliga a apartarlas o a usar otro sufijo.
6. Calibración y tracking usan la misma condición de paso (`frame_idx % stride == 0`, `core/homography.py:431` y
   `core/tracking.py:1069`): a paso 2 los dos volcados caen en los mismos fotogramas.

### 1.7 Lo que demuestra la prueba sobre el volcado [M]

- Reconstruir los diccionarios desde numpy y llamar a `_solve` da la misma H, el mismo `num_keypoints` y el mismo
  error que el camino actual (`coords_to_dict` de torch): 20 de 20 idénticas, en float32 y en float16.
- Con el umbral actual las líneas no aportan nada en este vídeo: **0 líneas** sobre 0,7867 en 26 fotogramas (la
  confianza máxima de línea en los 20 seguidos es 0,72); 0,5 de media sobre 0,5 y 1,6 sobre 0,3. Puntos: 11,1 de
  media sobre 0,3434 y 13,7 sobre 0,1.
- Nuestros umbrales son los de la demo (`PnL/inference.py:208-209`). Los guiones de evaluación de los mismos autores
  usan otros más bajos con los mismos pesos `SV`: 0,0966 / 0,3441 en SN22 y 0,0056 / 0,146 en WC14-3D
  [C `PnL/scripts/run_pipeline_sn22.sh:12-13`, `run_pipeline_wc14_3D.sh:12-13`]; `sn-gamestate` usa 0,1611 / 0,3434
  [C `Soccer_Master/sn-gamestate/sn_gamestate/calibration/pnlcalib.py:126-127`].
- Efecto de cambiar solo los umbrales, frente a la H por defecto:

| Umbral puntos / líneas | Puntos por fotograma | Error medio (px) | Diferencia en el campo: mediana / máx. |
|---|---|---|---|
| 0,3434 / 0,7867 (actual) | 11,1 | 2,54 | — |
| 0,3434 / 0,3434 | 11,4 | 2,76 | 0,00 m / 1,52 m |
| 0,1611 / 0,7867 | 13,4 | 2,62 | 1,22 m / 3,83 m |
| 0,1611 / 0,3434 | 13,6 | 2,56 | 1,02 m / 3,83 m |
| 0,05 / 0,3 | 14,1 | 2,89 | 0,94 m / 3,34 m |

  El error de reproyección no distingue entre dos H que se separan un metro. Cuál es mejor solo lo dirá FOOTPASS.
- Bajar el umbral de líneas a 0,3 **y** activar `refine_lines` en `heuristic_voting` empeora: reproyección de más de
  10 px en 9 de 20 fotogramas (hasta 16,3) y roll de −2,5° a −2,8° en 8 [M]. Las líneas de baja confianza no se
  pueden meter sin pesos ni pérdida robusta.

## 2. Cabezas de campo de SoccerMaster

### 2.1 Qué devuelven

- `outputs["KeypointsDetection"]["pred_keypoints_heatmap"]`: `(1, T, 58, 256, 256)`; softmax entre canales (suman 1;
  el 58 es fondo) [C `SM/models/keypoints_detection.py:24-47`, `92`; M].
- `outputs["LinesDetection"]["pred_lines_heatmap"]`: `(1, T, 24, 256, 256)`; sigmoide [C
  `SM/models/lines_detection.py:50-86`, `199`; M].
- Resolución: mapa de 256×256 sobre la imagen **aplastada** a 512×512 (`core/tracking.py:464-466`, igual que en el
  entrenamiento: `KEEP_ASPECT_RATIO: False`, `SM/configs/default.yaml:76`). En 1920×1080 cada celda mide 7,5 × 4,2 px
  (PnLCalib: 4 × 4 px). Con el decodificador de PnLCalib (`scale=2`) los picos salen en píxeles de 512×512, pares; a
  la imagen original: `x · W / 512`, `y · H / 512` [M].
- Confianza: el valor del pico. Aquí es más alta que la de PnLCalib: 11-12 puntos por fotograma sobre 0,5 frente a
  8-10; máximo 0,92 frente a 0,79 [M]. Las métricas de SoccerMaster usan umbral 0,1 [C `keypoints_detection.py:248`,
  `lines_detection.py:322`].
- Con T = 30 son clips de 30 fotogramas procesados; del último clip, relleno por repetición, solo valen los `n_real`
  primeros (`core/tracking.py:418-425`).

### 2.2 ¿Equivalen a los 57 puntos + 23 líneas de PnLCalib?

Sí en definición. SoccerMaster trae una copia de las utilidades de PnLCalib (`SM/data/pnlcalib_utils/`) y genera sus
objetivos con `KeypointsDB` y `LineKeypointsDB` [C `SM/data/soccernet_gsr_detection.py:13-14`, `941-978`];
`utils_keypoints.py` difiere en 12 líneas de la nuestra y `utils_lines.py` en 4 [M `diff`]; `NUM_KEYPOINTS: 58` y
`NUM_LINES: 24` [C `SM/configs/default.yaml:184-185`]. Comprobado en 6 fotogramas [M]:

| Medida | Resultado |
|---|---|
| Puntos sobre 0,3434 por fotograma | SoccerMaster 12; PnLCalib 10-12 |
| Pares (fotograma, canal) sobre 0,3434 en los dos modelos | 63, de 72 de SoccerMaster y 67 de PnLCalib |
| Distancia entre los dos picos del mismo canal (px de 1280×720) | mediana 5,1; p90 11,5; máx. 71,2; < 10 px en 56 de 63 |
| Solo SoccerMaster / solo PnLCalib | canales 2, 32 y 51 (9 casos) / canal 42 (4 casos) |
| Líneas con los dos extremos sobre 0,5 | SoccerMaster 1-2; PnLCalib 0-1 (sobre 0,7867, cero los dos) |
| H de producción con cada juego de puntos | error 1,3-2,9 px (SM) y 1,7-4,1 px (PnL); **diferencia en el campo 0,69-1,92 m** |

Los canales significan lo mismo; el decodificador, `complete_keypoints` y `FramebyFrameCalib` sirven sin cambios (con
`w = h = 512`). Publicado: FS 75,8 a 512×512 frente a 78,6 de PnLCalib nativo [S nota 05 §2, 2512.11016].

### 2.3 Coste y enganche

- GPU: nada añadido. `forward` ejecuta las tres cabezas de `DATASETS_TO_HEADS["SoccerNetGSR_Detection"]`
  [C `SM/models/multi_task.py:109-116`, `SM/configs/pretrain.yaml:44`] y `detect` solo lee la de detección
  (`core/tracking.py:439`). Los pesos están en disco y se cargan (`KeypointsDetection.pt` 33,5 MB, `LinesDetection.pt`
  33,4 MB) [M].
- Decodificar: un `max_pool2d` 3×3 y un `topk` sobre `(T, 57 + 23, 256, 256)`. En CPU, 0,3 s por fotograma con las
  funciones de PnLCalib [M]; en GPU y vectorizado debería ser despreciable [I, sin medir]. Conviene un decodificador
  propio de 10 líneas que devuelva `(T, 57, 3)` y `(T, 23, 2, 3)` en float16.
- Enganche: `SoccerMasterDetector.detect`, tras `core/tracking.py:439`. Son datos **por fotograma**, no por detección:
  no caben en `Detections.data` ni deben pasar por `sv.Detections.merge` (`:538`). Lo simple: el detector los deja en
  un atributo (`last_field`) y `PlayerTracker.process_batch`, que conoce `frame_indices` (`:955-966`), los pasa al
  sumidero de R1. Con `--detector hybrid` el objeto es `detector.person_detector` (`:531-539`).
- Las métricas de SoccerMaster decodifican las líneas con radio de no-máximos 10 y PnLCalib con 1
  [C `lines_detection.py:260`, `utils_heatmap.py:304`]; en la prueba dan los mismos recuentos [M].
- Con celdas de 7,5 px, la vecindad 3×3 del pico (§1.3) importa más aquí que en PnLCalib [I].

### 2.4 ¿Permiten calibrar cada fotograma procesado sin la pasada de PnLCalib?

Técnicamente sí: en los 6 fotogramas hay H con las dos fuentes [M]. Pero:

- Las dos H difieren 0,7-1,9 m (mediana 1,2 m), más que dos solvers con los mismos puntos (0,42 m, §3.5) [M]. Sin
  verdad no se sabe cuál acierta.
- La rejilla horizontal es casi el doble de gruesa y el dato publicado las deja algo por debajo [S].
- Propuesta [I]: en la primera pasada (los 3 de val) **volcar las dos** y decidir en CPU contra FOOTPASS. Si empatan,
  los partidos siguientes se ahorran la pasada de PnLCalib. Si no, los dos detectores sirven juntos: exigir que
  coincidan a menos de 10 px es un filtro de puntos barato (aquí descarta 7 de 63, entre ellos el de 71 px).

### 2.5 Hallazgo lateral: las capas temporales no alimentan nada de lo que usamos

`VisionBackbone.forward` devuelve como `local_features` la salida de las 16 primeras capas, solo espaciales, y sigue
con las 8 temporales para producir `global_features` [C `SM/models/soccer_master.py:116-145`,
`TEMPORAL_START_LAYER: 16` en `pretrain.yaml:9`]. La cabeza de detección y las dos de campo solo usan `local_features`;
`global_features` se lee y no se usa [C `SM/models/deformable_detr/deformable_detr.py:187-200`,
`keypoints_detection.py:25-41`].

- Cajas, rol, dorsal y puntos de campo de un fotograma **no dependen de los otros 29 del clip** [I sobre C].
- En la prueba ejecuté solo esas 16 capas más las dos cabezas (2,0 s por fotograma en CPU) y la salida es coherente
  con PnLCalib [M]. No la comparé con el forward completo.
- Cortar el backbone ahí ahorraría del orden de un tercio de su forward [I, sin medir]. Antes hay que comprobar en
  GPU que las cajas salen idénticas.

## 3. `SequentialCalib` (`PnL/utils/utils_calib_seq.py`)

Ningún guion del repositorio vendorizado la usa y el README no la menciona [M `grep`]; la nota 05 la daba por no
ejecutada.

### 3.1 Qué hace, paso a paso [C]

1. `update(frame, bboxes, kp_dict, lines_dict)` guarda el fotograma, las cajas y los diccionarios, los desnormaliza y
   forma los subconjuntos `full`, `main` y `ground_plane` (`:175-212`).
2. `heuristic_voting(refine=False, max_reproj_err=5., th=5.)` prueba solo el modo `full` con RANSAC 0, 5 y 10
   (`:618-626`); `FramebyFrameCalib` prueba 3 modos × 6 umbrales.
3. Cada intento (`get_cam_params`, `:471-598`): reparte los puntos en tres planos (suelo y los dos de portería), filtra
   con RANSAC solo el suelo (`:269-270`) y llama a `cv2.calibrateCamera` con el punto principal y la relación de
   aspecto fijos y **`k1` libre** (`:472-477`, falta `CALIB_FIX_K1`). Con menos de 6 puntos usa la K anterior como
   arranque de los intrínsecos (`:486-496`); con 6 o más, `initCameraMatrix2D` (`:499`).
4. Con `refine=True`: se queda con las líneas a ≤ 200 px de su proyección (`lines_consensus`, `:345-372`), monta el
   vector `[fx, fy, k1, posición (3), rotación de Rodrigues (3)]` y, si hay fotograma anterior, calcula el «flujo
   semántico» y minimiza con `least_squares` (`trf`, sin cotas ni pérdida robusta) los residuos de flujo, puntos y
   líneas, sin pesos (`:549-563`, `375-424`).
5. Flujo semántico (`PnL/utils/utils_optimize.py:354-419`): muestrea las 23 líneas del modelo cada 2 m, las proyecta
   con la **cámara anterior**, descarta las que caen en cajas de jugador ampliadas al doble, las sigue con Lucas-Kanade
   (ventana 10×10) y devuelve pares punto 3D del modelo ↔ punto 2D actual.
6. Selección (`:628-642`): si el intento sin RANSAC tiene error ≤ 5 px lo devuelve **sin guardar estado**; si no, y el
   mejor baja de `max_reproj_err`, guarda estado y lo devuelve; si no, borra el estado y devuelve `None`.

### 3.2 Qué necesita, qué estado guarda y cuándo reinicia

| Aspecto | Detalle |
|---|---|
| Imagen | La del fotograma, en la resolución de `iwidth × iheight` (la K va en esos píxeles). BGR o gris: las dos funcionan [M] |
| Máscara de jugadores | Lista de `(x, y, ancho, alto)` con origen arriba a la izquierda [C `utils_optimize.py:253-271`]. **Obligatoria y no vacía**: con `None` o `[]` salta `UnboundLocalError` en el primer fotograma con flujo [C `utils_optimize.py:400-405`; M] |
| Puntos y líneas | Los mismos diccionarios que `FramebyFrameCalib` |
| Estado | Fotograma, cajas, K, rotación, posición y distorsión anteriores (`:165-170`, `600-608`). `reinit_prev` no borra ni la K ni la rotación (`:611-615`) |
| Reinicio | Solo si ningún intento baja de `max_reproj_err`. No detecta cortes, no mira cuántos puntos de flujo quedan ni limita el salto de parámetros |
| Dependencias | `cv2`, `scipy.optimize.least_squares`, `numpy`; importa `matplotlib` y `shapely` sin usarlos. Todo está en el contenedor (cv2 5.0.0, scipy 1.18.1) [M] |
| ¿CPU desde el volcado + vídeo? | **Sí** [M]: la prueba usó solo el `npz` de picos y los fotogramas |

### 3.3 Parametrización de cámara

Nueve grados de libertad por fotograma: `fx` y `fy` **independientes** en el refinado (salen hasta 19 px distintas
[M]), `k1`, posición (3) y rotación como vector de Rodrigues (3); punto principal fijo en el centro. Pan, tilt y roll
solo se derivan al final para el diccionario de salida (`:576-580`) [C `:319-333`, `utils_optimize.py:101-107`].

**El centro de cámara no se puede fijar** con el código tal cual: no hay cotas, regularización ni parámetro para ello.
Sin tocar el fichero vendorizado se podría envolver `optimizer_seq` con un vector reducido (focal y rotación libres,
posición y `k1` constantes) y llamar a `least_squares` desde fuera [I sobre C `:375-424`].

### 3.4 Defectos encontrados

1. La rama habitual de `heuristic_voting` no guarda estado (`:630-632`): es secuencial solo cuando la solución sin
   RANSAC falla, y el «anterior» puede quedarse viejo varios fotogramas [C; M: estado guardado tras 4 de 20 llamadas].
2. `bbox_mask` queda sin definir cuando no hay cajas (`utils_optimize.py:400-405`) [C; M].
3. El residuo del flujo es una distancia entre puntos (`:409-415`), pero los puntos seguidos están sobre líneas
   rectas: Lucas-Kanade no fija la posición a lo largo de la línea (problema de apertura) [I].
4. `lines_consensus` compara una distancia **con signo** contra el umbral: todo lo negativo pasa
   [C `:368-371`, `utils_optimize.py:162-173`]. `FramebyFrameCalib` tiene el mismo defecto (`utils_calib.py:311-314`).
5. `k1` libre por fotograma con 10-12 puntos no es identificable: de −1,27 a 1,71 tal cual y de 0,79 a 3,72 forzado
   [M].
6. Si la matriz de proyección tiene NaN, el residuo devuelve infinitos y con otra longitud (`:420-424`) [C].
7. `heuristic_voting()` por defecto (`refine=False`) nunca calcula el flujo (`:540-551`) [C].

### 3.5 Medida en CPU (20 fotogramas, 1280×720) [M]

| Variante | Con cámara | Flujo en | ms por fotograma | Desv. típica del centro (x / y / z, m) | Focal (px) |
|---|---|---|---|---|---|
| `from_homography` (producción) | 20 | — | 1,0 | 7,21 / 18,43 / 4,51 | 2 544-5 271 |
| `FramebyFrameCalib.heuristic_voting` | 20 | — | 20 | 0,93 / 12,53 / 2,49 | 2 659-4 759 |
| `SequentialCalib` tal cual | 18 | 3 | 60-62 | 0,43 / 6,51 / 1,30 | 2 801-4 103 |
| Ídem forzando `save_to_prev` tras cada acierto | 12 | 12 | 295-325 | 0,67 / 11,59 / 2,28 | 2 801-4 791 |
| Ídem con `max_reproj_err=25` (el umbral de nuestro módulo) | 19 | 18 | 356 | 0,35 / 4,14 / 0,77 | 2 829-3 528 |
| Prototipo de centro compartido (§4.3) | 20 | — | 0,9 | 0 (fijado) | 3 145-3 199 |

- Con cajas reales (YOLO11n en CPU, 19-23 por fotograma) o con una caja ficticia sale lo mismo: la máscara no es lo
  que falla. Puntos de flujo: 51-61 de mediana; unos 10 ms por llamada y tres llamadas por fotograma.
- Forzado y con su umbral de 5 px rechaza los fotogramas 3, 6, 8, 10, 12, 14, 16 y 19: casi uno sí y uno no. El
  término de flujo sube el error de los puntos y cada rechazo borra el estado.
- Con el umbral relajado sí estabiliza (y: 12,5 → 4,1 m; error 3,5-8,1 px), pero el pan sigue a saltos (−2,08° a
  −3,00°) y `k1` cambia de signo (−0,54 a 1,71).
- Dos solvers con los mismos puntos ya difieren: H de producción frente a la cámara de `heuristic_voting`, 0,42 m de
  mediana y 2,21 m de máximo; frente a `SequentialCalib` forzado (sin deshacer su distorsión), 0,42 y 0,89 m.
- Coste extrapolado [I]: 0,32 s × 75 000 fotogramas = 6,7 h por partido a paso 2 en un proceso (los planos son
  independientes y se pueden repartir entre núcleos).

### 3.6 Veredicto

No integrarla. Vale como línea base (una ejecución offline en FOOTPASS, forzada y con umbral 25) y como cantera de
piezas: los residuos de puntos + líneas + flujo con `k1` (`optimizer_seq`), la idea de seguir puntos de las líneas del
modelo y `project()` para pintar el campo con distorsión (`:49-103`). Con estos defectos no es el «atajo de 1-2 días»
de la nota 05 (§9, candidato 8).

## 4. Modelo con centro compartido por plano y solo pan, tilt y focal por fotograma

### 4.1 Qué hay ya en el código

| Pieza | Dónde | Sirve para |
|---|---|---|
| Pan, tilt, roll ↔ matriz de rotación | `PnL/utils/utils_calib.py:45-92`; copias en `utils_calib_seq.py:105-150` y `PnL/sn_calibration/src/camera.py:7-55` | Parametrizar la rotación con roll ≈ 0 |
| Coordenadas de mundo de los 57 + 16 puntos y las 23 líneas | `utils_calib.py:14-43` | Correspondencias 3D |
| Clase `Camera` (proyección con distorsión, JSON de SoccerNet, cambio de resolución, pintar el campo) | `PnL/sn_calibration/src/camera.py:73-340` | Entrada y salida, validación visual |
| `SoccerPitch.sample_field_points` (líneas y círculos muestreados en 3D) | `PnL/sn_calibration/src/soccerpitch.py:420-510` | Residuos de círculo, solape con la plantilla |
| Residuo punto-recta y recorte de la línea 3D al semiespacio de la cámara | `PnL/utils/utils_optimize.py:162-173`, `57-93`, `12-30` | Residuos de líneas |
| Funciones de residuo completas | `utils_calib.py:317-361` (6 GdL, K fija, peso α = 0,7); `utils_calib_seq.py:375-468` (9 GdL, con flujo) | Plantilla del residuo propio |
| Calibración con intrínsecos dados | `PnL/utils/utils_calib_wp.py:103-106`, `373-391` | Patrón «parte de la cámara conocida». Ojo: ejes distintos (`:40-43`) y no optimiza la distorsión (§8) |
| Optimizadores | `scipy.optimize.least_squares` (cotas, `loss='soft_l1'`, `jac_sparsity`), `cv2.calibrateCamera`, `cv2.solvePnPRefineLM` | Solo scipy permite fijar el centro: los de OpenCV fijan intrínsecos, no la posición |
| Flujo entre fotogramas | `core/camera_motion.py:40-76` (W de 8 GdL); `utils_optimize.py:354-419` | Correspondencias para la restricción temporal |
| Proyección y cachés | `FieldCalibrator.project_points`, `HomographySequence`, `_corner_origin_shift` (`core/homography.py`) | El resultado puede escribirse como una caché de H más y el resto de la cadena no cambia |

No hay en el contenedor `tvcalib`, `kornia`, `lmfit`, `filterpy`, `pykalman`, `scenedetect` ni `transnetv2` [M].

### 4.2 Qué habría que escribir

1. **Reconstrucción desde el volcado** con los umbrales como parámetros (hecha en la prueba: 15 líneas).
2. **Segmentación en planos** (cortes): no existe (R2 §4).
3. **Centro por plano o por cámara**: ajuste conjunto de K fotogramas con pan distinto y posición compartida
   (3 + 4·K parámetros, `jac_sparsity`). La mediana de las posiciones por fotograma no basta: llevan 12,5 m de
   desviación a lo largo del eje óptico [M]; hacen falta pans distintos para romper la ambigüedad [S nota 05: Theiner
   2026 usa 5 fotogramas].
4. **Ajuste por fotograma** de pan, tilt y focal (roll y `k1` compartidos por plano) con pérdida robusta, puntos y
   residuo punto-recta de las líneas, arrancando del fotograma anterior. El núcleo son 30 líneas (§4.3).
5. **Arranque con 2 puntos** cuando no hay fotograma anterior (forma cerrada de Chen et al. [S]) o búsqueda en rejilla.
6. **Restricción temporal**: W como homografía de rotación pura `K₂·R₂·R₁ᵀ·K₁⁻¹` (3-4 GdL) en vez de 8, y suavizador
   RTS sobre (pan, tilt, log f).
7. **Filtro de plausibilidad** y **salida**: H por fotograma procesado con `source` e incertidumbre, en el esquema de
   `.homography_prop.jsonl`.
8. **Tests con cámara sintética**: proyectar el modelo con una cámara conocida, añadir ruido y recuperar pan, tilt y
   focal.

### 4.3 Prototipo medido [M]

Centro C₀ = mediana de las posiciones de `heuristic_voting` en los 20 fotogramas ((0,53; 71,50; −12,76) m), roll fijo
a su mediana (0,09°), tres incógnitas por fotograma, `least_squares` con `lm`, sin distorsión ni pérdida robusta,
arrancando del fotograma anterior:

| Medida | Cámara libre por fotograma | Centro compartido, 3 GdL |
|---|---|---|
| RMS de reproyección sobre **todos** los puntos, mediana de 20 (px) | 4,96 | 5,14 |
| Ídem en los 5 fotogramas con un punto atípico (px) | 13,3-23,8 | 12,4-20,6 |
| Ídem en otros 4 en que la cámara libre flojea (px) | 6,8-9,7 | 5,4-6,1 |
| Pan en 1,5 s | −1,64° a −4,01°, a saltos | −2,88° → −3,27°, con pasos ≤ 0,08° |
| Focal (px) | 2 659-4 759 | 3 145-3 199 |
| Tiempo por fotograma | 20 ms | 0,8-0,9 ms |

- Con solo los 2 puntos de más confianza la H queda a 0,24 m de mediana (p90 0,54; máx. 0,70) de la obtenida con
  todos; con 3 puntos, a 0,10 m (p90 0,49; máx. 0,53).
- Frente a la H de producción: 0,74 m de mediana, 2,56 m de máximo. No se sabe cuál acierta.
- Límites: C₀ sale de un solo plano con pan casi constante, así que **no es de fiar**: un C₀ desplazado a lo largo del
  eje óptico lo compensa la focal y el ajuste cierra igual. Los 2-3 puntos se eligieron en fotogramas que tenían 10 o
  más. La prueba demuestra que el ajuste de 3 GdL es estable, rápido y cabe en el volcado; no su exactitud.

## 5. Corrección mínima de la fuga de H no fiables

Reproducida con 201 registros sintéticos (H en 0 y 500, `trusted={0}`, W identidad, 5 s): el fotograma 500 conserva
su H con `source: None` y `HomographySequence.at(500)` y `at(520)` la devuelven [M `f_fuga.py`].

### 5.1 Tres cambios

1. **Escritor**, `core/camera_motion.py:165`. Al entrar en `if t not in model_h:` y antes de buscar anclas:

   ```python
   if rec.get("homography") is not None:      # H del modelo no fiable: no puede llegar a project_tracks
       rec["homography"] = None; rec["source"] = "untrusted"
       summary["untrusted"] = summary.get("untrusted", 0) + 1
   ```

   Si después se propaga, `rec.update(...)` pone la H propagada y `source="propagated"` como hoy. La H original no se
   pierde: sigue en `<vídeo>.homography.jsonl`.
2. **Lector**, `core/homography.py:389`:

   ```python
   if rec.get("homography") is None or rec.get("source", "model") in (None, "untrusted"):
   ```

   Arregla también las cachés **ya escritas** con la fuga (las de §7.44) sin recalcular el flujo: basta repetir
   `project_tracks` y la cinemática. La caché del modelo, que no lleva `source`, se sigue leyendo entera.
3. **Banco**, `scripts/estado_juego/tracking_vs_footpass.py:76`:

   ```python
   src = r.get("source", "model")
   out[int(r["frame_idx"])] = src if src in ("model", "propagated") else "no fiable"
   ```

   Con solo este cambio y los `tracks_2d.jsonl` viejos de §7.44 se mide cuánto pesaba la fuga: el banco separa «modelo
   fiable», «propagada» y «no fiable» sin tocar nada más (CPU, en el servidor que tiene las salidas).

Probado en memoria, sin tocar el repositorio [M]: con (1), el fotograma 500 queda sin H y con `source: "untrusted"`,
el cargador pasa de 27 a 26 H y el resumen da 1 del modelo, 25 propagadas y 1 no fiable; con (2) sobre la caché vieja,
26 H y `at(500)` devuelve `None`; la caché del modelo sin `source` carga sus 2 H.

Efecto esperado: baja la cobertura (hoy 69-75 %) y cambia la cifra de «H del modelo» de §7.44. Cuánto, sin medir.

### 5.2 Quién consume `source`

Solo `origen_h()` (`tracking_vs_footpass.py:64-77`, usado en `:166-177`). `HomographySequence.load` lo ignora,
`project_tracks` solo escribe `homography_ok`, `core/kinematics.py` no lo lee, y `anchor_frame` y `anchor_gap_s` no los
lee nadie [M `grep` en `core/`, `scripts/`, `backend/`, `main.py`, `tests/`].

### 5.3 Pruebas

- Existe una sola: `tests/test_kinematics.py:82-89` (`_chain`). Nada cubre `propagate`, `trusted_frames`,
  `HomographySequence`, `project_tracks` ni `origen_h` [M `grep`].
- Faltan, todas sintéticas y sin vídeo:
  1. `propagate` con `pair_warps` y `video_fps` sustituidos (el caso de arriba): la H no fiable fuera de alcance queda
     en `None`; dentro de alcance queda propagada con su `anchor_frame` y `anchor_gap_s`.
  2. `HomographySequence.load` ignora `source` `None` o `"untrusted"` con H y respeta `max_gap_frames`.
  3. `trusted_frames` con un `tracks_2d` de juguete (3 jugadores, 90 %).
  4. `origen_h` etiqueta los tres casos.
  5. Volcado: el `jsonl` derivado del `npz` es idéntico al del camino actual (la prueba E convertida en test).

## 6. La prueba en CPU, resumida

| Guion | Qué hace | Tiempo | Resultado |
|---|---|---|---|
| `a1_scan.py` | Carga PnLCalib en CPU y mira 6 instantes del partido | ≈ 45 s | Carga 6,9 s; 5,3-6,7 s por fotograma los dos HRNet; formas y dtypes de §1.1 |
| `a2_volcado.py` | Sustituto de la pasada de GPU: 20 fotogramas, vuelca picos | 204 s | `prueba_calib_raw_*.npz`; tamaños de §1.4 |
| `b_solvers.py` | Desde el volcado y el vídeo: producción, `heuristic_voting`, `SequentialCalib`, prototipo | 24 s al repetir | §3.5 y §4.3; `b_solvers.log`, `prueba_calib_solvers.json` |
| `c_seq_cajas.py` | `SequentialCalib` con cajas reales | 28 s al repetir | §3.5; `c_seq_cajas.log` |
| `d_sm_cabezas.py` | Cabezas de campo de SoccerMaster en 6 fotogramas | ≈ 80 s (carga 47 s) | §2; `prueba_sm_campo_raw.npz` |
| `e_equivalencia.py` | El volcado reproduce la caché; umbrales | 5 s al repetir | §1.7; `e_equivalencia.log` |
| `f_fuga.py` | Fuga y parche | 2 s al repetir | §5; `f_fuga.log` |

`FramebyFrameCalib` y `SequentialCalib` se instancian y se ejecutan en CPU con el OpenCV 5.0.0 del contenedor sin
tocar el código vendorizado [M]. Los `npz` y el `json` son de `root` (los escribe el contenedor).

## 7. Qué implementar ANTES de la pasada de GPU, por prioridad

| # | Qué | Dónde | Coste [I] | Si no se hace |
|---|---|---|---|---|
| 1 | Volcar los picos crudos de PnLCalib antes del umbral, con metadatos, a `<vídeo>.calib_raw.npz` (niveles A y B) | `core/homography.py:245-246`, `259-303`, `413-424`, `461-467` | 0,5 d | Cada cambio de umbral, de solver o de modelo de cámara obliga a repetir los HRNet |
| 2 | Volcar los picos de las cabezas de campo de SoccerMaster en la pasada de tracking | `core/tracking.py:439`, `955-966` | 0,5 d (con el sumidero de R1) | Se pierde la única ocasión gratuita de compararlas; después habría que repetir el tracking (2,5-3,6 h por partido) |
| 3 | Lanzar PnLCalib **a paso 2**, no a 5, en los partidos que se vayan a medir | `config.HomographyConfig.stride` | 0 d; +0,75 h de GPU por partido con 60 ms por fotograma, +1,5 h con la cota | Submuestrear a 5 después es gratis; lo contrario exige otra pasada. A paso 2 cada fotograma del tracking tiene su propia calibración |
| 4 | Apartar las cachés `.homography.jsonl` existentes, o separar `ensure_calib_raw` de `solve_from_raw` | `core/homography.py:442-477` | 0,5 d | `ensure_homography` no recalcula si la caché existe: la pasada no volcaría nada |
| 5 | Ensayo de humo de 2-3 min en la GPU antes de lanzar: 500 fotogramas, el `npz` se relee, el `jsonl` derivado coincide con el actual, los picos de SoccerMaster caen cerca de los de PnLCalib; apuntar los ms por fotograma a paso 2 | guion nuevo | 0,25 d | Un volcado mal formado no se descubre hasta después de las horas de GPU |
| 6 | Corregir la fuga (§5.1) con sus tests | `core/camera_motion.py:165`, `core/homography.py:389`, `tracking_vs_footpass.py:76` | 0,25 d | No bloquea la GPU, pero toda cifra de H medida antes está contaminada |
| 7 | (Opcional) Vecindad 3×3 de cada pico en los dos volcados | mismos puntos que 1 y 2 | 0,25 d; +0,28 GB por partido | Afinar a subpíxel exigiría los mapas de calor, es decir, otra pasada |
| 8 | (Opcional) Comprobar en el ensayo que SoccerMaster cortado en la capa 16 da las mismas cajas | `SM/models/soccer_master.py:116-145` | 0,25 d | Solo se pierde un posible ahorro de GPU (§2.5) |

Sobre el punto 7 [I]: la rejilla de 4 px en 1080p equivale a 1,2 px de desviación típica por coordenada, frente a
1,6-5,7 px de error de reproyección medidos aquí en 720p; en SoccerMaster la celda es de 7,5 px. No sé si la vecindad
aporta: el mapa sale de un sobremuestreo ×2 por vecino más cercano más una conexión a media resolución
(`PnL/model/cls_hrnet.py:296-310`). Mirarlo en el ensayo de humo antes de gastar el disco.

Después de la pasada, todo en CPU y en este orden: `solve_from_raw` con barrido de umbrales contra FOOTPASS;
`heuristic_voting` offline; PnLCalib frente a SoccerMaster; cortes; centro compartido y ajuste de 3 GdL; restricción
temporal. No hace falta volcar W ni señales de corte: salen del vídeo en CPU.

## 8. Lo que esta nota corrige o matiza de lo anterior

- R2 §1.1 y nota 05 (§1, punto 5): `SequentialCalib` no parte de la cámara del fotograma anterior. Arranca de la
  calibración del fotograma actual; la anterior solo entra como arranque de la K con menos de 6 puntos y para generar
  el flujo, y el estado casi nunca se guarda (§3.1, §3.4).
- R2 §5 propone la cámara de `from_homography` como primer filtro de plausibilidad. Es demasiado ruidosa (§1.2);
  mejor la de `heuristic_voting` offline o el ajuste con centro compartido.
- Nota 05 §9, candidato 1: no hace falta calcular `heuristic_voting` dentro de la pasada; se rehace del volcado.
- Nota 05 §9, candidato 8 (`SequentialCalib`, 1-2 días): descartado como integración (§3.6).
- Nota 05 §9, candidato 9 (`pnl_refine=True`, «una pasada de GPU por variante»): con el volcado no pide GPU. En este
  plano no mejora: con el umbral actual no hay líneas que refinar y con líneas de baja confianza empeora (§1.7).
- `PnL/README.md:19` dice que `utils_calib_wp.py` optimiza la distorsión; el código la recibe como dato y fija todos
  los coeficientes [C `utils_calib_wp.py:103-106`, `373-376`].
- En disco solo están los pesos `SV_kp` (264 964 645 B) y `SV_lines` (264 857 893 B); no están los de WorldPose, WC14,
  TSWC ni `MV` [M `ls`]. Probar otros pesos exige descargarlos y otra pasada de GPU.
- El solve de producción medido aquí cuesta 0,9-1,1 ms por fotograma, no los 0,5 ms que anota `config.py:248-249`
  (otra máquina).

## Sin verificar

- Nada se ha contrastado con verdad de terreno: en esta máquina no está FOOTPASS. Todas las cifras en metros son
  diferencias entre soluciones en **un plano de 1,5 s** de un partido juvenil a 720p.
- No se ejecutó nada en GPU: los tiempos de la pasada a paso 2 y 1 son extrapolaciones con un supuesto de 60 ms por
  fotograma, y la decodificación de las cabezas de SoccerMaster en GPU no está medida.
- Las cabezas de campo de SoccerMaster se probaron en 6 fotogramas, en fp32 y ejecutando solo las 16 primeras capas;
  no se compararon con el forward completo en fp16 que usa `core/tracking.py`.
- Que el detector no dependa de las capas temporales sale de leer el código; no se comprobó que las cajas coincidan.
- El ahorro de GPU por cortar el backbone y el coste de `SequentialCalib` por partido son estimaciones.
- La utilidad de la vecindad 3×3 para afinar picos no se ha probado.
- La compresión del `npz` se midió con 20 fotogramas, todos con campo a la vista.
- `SequentialCalib` no se probó a través de un corte de plano, ni en cámara amateur, ni con más de 20 fotogramas.
- La fuga se reprodujo con datos sintéticos; cuánto pesa en los tres partidos de val sigue sin medir.
- Las cifras [S] de SoccerMaster frente a PnLCalib (FS 75,8 y 78,6) vienen de la nota 05 y no se reabrieron.
- No leí `PnL/utils/utils_keypoints.py` ni `utils_lines.py` (generación de objetivos) ni los guiones `eval_*.py`. No
  sé si PnLCalib ha cambiado después del commit `8c87391` (encargo sin web).
