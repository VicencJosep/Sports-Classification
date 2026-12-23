# Comparativa técnica con el estado del arte y plan de benchmarking

Fecha: 2026-11-01. Rama analizada: `main` (HEAD 9234c43). No se ha tocado código.

Estructura (2026-11-09): este fichero es el resumen, el plan y el índice; los resultados de §7 (medidos del
2026-11-02 al 2026-11-09) están uno por fichero en `docs/comparativa_benchmark/`.

Convenciones: **[M]** medido por nosotros (con fichero de origen), **[P]** publicado por terceros (con URL),
**[NV]** no verificado. Ninguna cifra [P] es comparable con otra salvo que se diga explícitamente: cada una
sale de un dataset, split, detector o tolerancia distintos.

---

## 0. Resumen

- **Tracking, medido después de escribir este resumen** (§7.2, §7.4, §7.10): con nuestro detector híbrido, ByteTrack
  daba 56,4 HOTA / 66,0 IDF1; `main` usa desde el 2026-11-06 BoT-SORT + GMC + ReID OSNet (59,4 / 70,5). Deep-EIoU
  (62,4 / 76,8) y Deep-EIoU + GTA-Link (64,3 / 81,3) siguen por encima. El punto siguiente es el estado a 2026-11-01.
- **Tracking**: nuestro tracker es ByteTrack puro (`supervision`), sin ReID, sin compensación de cámara y sin
  tracking de balón. **No existe ninguna medida de tracking de nuestro pipeline** (ni HOTA, ni MOTA, ni IDF1, ni
  GS-HOTA). Es el hueco principal: sin ella no se puede comparar con nada de la lista.
- **Eventos**: T-DEED, que ya usamos, es la familia ganadora de Ball Action Spotting 2024 y la base del baseline de 2025.
  CALF y NetVLAD++ son baselines de 2020-21 a 2 fps con tolerancias de segundos. FOOTPASS es un dataset sin pesos.
  Ninguno se ha evaluado en panorámica ni en fisheye.
- **Merece la pena ejecutar** contra lo nuestro:
  - tracking: Deep-EIoU (+GTA-Link), BoT-SORT, sn-gamestate/TrackLab, FutTraffic y el detector YOLOv8x6 de
    SoccerMaster;
  - eventos: el baseline de equipo de sn-teamspotting (tras verificar sus pesos), y nuestro T-DEED limpio medido con
    la métrica oficial.
- **Spotters con pesos públicos, tabla única (§7.11, 2026-11-08)**: en TV (test oficial de SN-BAS, 2 partidos) T-DEED
  `SoccerNetBall_test` da 61,2 mAP@1 frente a 55,5 de sn-teamspotting, 54,9 de AdaSpot-b (10 clases) y 34,5 del E2E-Spot a
  2 fps. En panorámica (eval de SoccerTrack v2) la cámara virtual "ideal" que sigue el balón anotado da lo mismo que la nuestra
  (±2 puntos; `SNB_pano1` 38,4 frente a 38,3): el hueco con TV es de dominio, salvo en tiros (+15 AP en 128057 con la cámara
  ideal). Coste con GPU libre: todos los modelos a 796x448 van a 12-14× tiempo real de punta a punta (manda la
  decodificación). Ningún otro proyecto con pesos hace spotting con instante (SoccerMaster y UniSoccer clasifican clips;
  sn-gamestate no tiene eventos; los ganadores de 2025-26 no publican pesos).
- **Punto de trabajo y metraje nuevo (§7.12, 2026-11-09)**: con `eval_prf.py` (P/R/FP al umbral óptimo de cada modelo, ±0,5 s)
  en TV, panorámica y **SN-PCBAS-2026 val** (3 partidos de 2023/24, nuevos para todos los modelos). En PCBAS T-DEED 200MF
  mantiene el mejor mAP (50,0 frente a 41,1 de AdaSpot-b, por tiro/banda/centro) pero emite 2,3× más falsos positivos
  (2.600 frente a 1.121) y su F1 cae de 80,5 a 64,0 (AdaSpot-b 78,2 → 71,5): ordena mejor, calibra peor fuera de la EFL.
- **Cabeza de 17 eventos de SoccerNet-v2 (§7.13, 2026-11-09)**: en 20 partidos limpios del test oficial, el 200MF da 21,4 de
  Average-mAP tight y el 800MF de producción 25,3 (dedicados: 62-73). Córner (P 81 / R 74), banda, balón fuera y libre
  directo son utilizables; tarjeta, cambio, fuera de juego y saque inicial no (AP < 11). En PCBAS el modelo de producción
  da 53,1 de mAP@1 y F1 65,2 con 2.136 falsos positivos: mismo problema de calibración que el 200MF fuera de la EFL.
- **Qué frena a los spotters y fusión (§7.14 y §7.15, 2026-11-11)**: a AdaSpot no lo frena dónde cae su recorte (la RoI
  anotada no mejora a la saliencia). T-DEED y AdaSpot-b ven casi todos los eventos y fallan por confianza baja y, en las
  clases raras, por falta de ejemplos (34 entradas y 100 tiros en el entrenamiento). Fusionarlos frame a frame con pesos
  iguales da 64,0 de mAP en SN-BAS test (T-DEED solo 62,5) y, en FOOTPASS, 54,3 de mAP y F1 75,4 con la mitad de falsos
  positivos (T-DEED solo 50,1 / 64,6); no mejora tiro, saque de banda, bloqueo ni entrada.
- **No merece la pena**: CALF, NetVLAD++, FOOTPASS como modelo, el tracker MOTIP de SoccerMaster y el detector de
  GTATrack. Los tres últimos no publican pesos.

---

## 1. Qué usa nuestro pipeline (`main`)

| Módulo | Modelo / algoritmo | Dónde |
|---|---|---|
| Detección de personas | SoccerMaster `SoccerNetGSR_Detection`: Deformable-DETR sobre SigLIP2, clips de 30 frames a 512x512, umbral 0,1. Da rol y dorsal. | `core/tracking.py:317-490` |
| Detección de balón | YOLO11x COCO (clase 32) a 1280 px, conf 0,1. El `yolo11s_snt_ball.pt` afinado existe pero no está por defecto. | `core/tracking.py:242-314`, `config.py:46` |
| Tracking | **Desde el 6-nov-2026**: BoT-SORT de ultralytics (Kalman + GMC sparseOptFlow + ReID OSNet x1.0 "sports") con NMS previo 0,7, entrada conf ≥ 0,1 y área ≥ 300 px²; emite la caja detectada. Antes (y aún como opción `tracker="bytetrack"`): `supervision.ByteTrack`, activación 0,25, buffer 30, matching 0,8, prefiltro conf ≥ 0,3, sin ReID ni GMC. Medido en §7.10. | `core/tracking.py` (`BotSortTracker`, `PlayerTracker`), `core/osnet.py` |
| Balón | Sin tracking: mejor detección por frame (≥ 0,15) más `StaticBallFilter` contra logos | `core/tracking.py:531-587,798-826` |
| Equipos | PRTReId (BPBReID + HRNet-W32, 256-d) por tracklet y KMeans k=2. Es un port de sn-gamestate. | `core/classification.py` |
| Dorsal | Solo la cabeza de SoccerMaster, por detección, sin votación por tracklet | `core/tracking.py:179,693` |
| Homografía | PnLCalib (HRNet kp+líneas) cada 5 frames. Calibra 34-71 % de los frames de TV [M] y aguas abajo no se usa. | `core/homography.py`, `docs/hoja_de_ruta.md:42` |
| Eventos | T-DEED `SoccerNetBall_challenge2` (RegNetY-800MF, 796x448, 12,5 fps). Cabeza BAS de 12 clases más cabeza SN-v2 de 17 clases. Umbrales automáticos por partido. | `core/ball_spotting.py`, `config.py:111-209` |
| Etiqueta de acciones | R3D-18 combinado con T-DEED | `core/ball_actions.py` |
| Panorámica | Solo scripts experimentales: cámara virtual Viterbi+L1, `SNB_pano1`, `yolo11s_pano` (balón). Nada desde `main.py`. | `scripts/shot_benchmark/`, `docs/hoja_de_ruta.md:41` |
| Fisheye | No hay código | — |

Herramientas de evaluación actuales:

- `scripts/evaluate_match.py`: acciones ±1 s, eventos ±3 s, equipo y jugador.
- `scripts/evaluate_spotting.py` y `scripts/shot_benchmark/`: AP de detección clásico a ±1/3/5 s. **No** es la mAP
  oficial de SoccerNet.
- `Soccer_Master/tracklab` incluye una copia de TrackEval, pero no se usa.

Cifras internas de referencia [M]:

- Tiros, T-DEED `SoccerNetBall_test` en 3 partidos EFL limpios: AP ±3 s 75,6 % y AP ±1 s 70,0 %
  (`docs/archivo/estudio_deteccion_tiros.md:48,58`).
- Acciones en Middlesbrough (20 min): F1 88,4, equipo 68,1 % (`docs/hoja_de_ruta.md:24`).
- Panorámica, eval de SoccerTrack v2: tiros AP ±3 s 41,6 → 55,2 % con `SNB_pano1` (`docs/archivo/estudio_deteccion_tiros.md:218-245`).

**Ojo con la contaminación**: el checkpoint de producción `challenge2` se entrenó con todos los splits de SN-BAS.
Las medidas limpias en EFL deben hacerse con `SoccerNetBall_test`. T-DEED preentrenó con los splits `train` + `val` de
SoccerNet-v2 (400 partidos); el `test` oficial (100 partidos) está limpio para su cabeza de eventos (§7.11, corregido el 2026-11-08).

---

## 2. Proyectos de tracking

| Proyecto | Tipo | ¿Fútbol? | Pesos verificados | Licencia | Cámara | Cifra publicada [P] |
|---|---|---|---|---|---|---|
| **FutTraffic** ([repo](https://github.com/danrublop/futtraffic)) | Sistema completo (motor + API + UI) | Sí, fútbol base | N/A: usa RF-DETR COCO de stock y no publica pesos propios | Apache-2.0 | Panorámica fija | HOTA 0,3836 / IDF1 0,4022 en ST2 128057, GT cada 2 frames, medida propia ([benchmarks.md](https://github.com/danrublop/futtraffic/blob/main/docs/benchmarks.md)) |
| **SoccerMaster** ([repo](https://github.com/haolinyang-hlyang/SoccerMaster), [arXiv 2512.11016](https://arxiv.org/html/2512.11016)) | Modelo base con cabezas por tarea, más el pipeline de datos SoccerFactory sobre TrackLab | Sí | Parcial, en [HF xleprime/SoccerMaster](https://huggingface.co/xleprime/SoccerMaster): backbone, detección GSR, keypoints, líneas y YOLOv8x6 (ya en disco). **Sin pesos de la cabeza MOT (MOTIP).** | Ambigua: el repo no tiene licencia, HF dice apache-2.0 e incluye GPL | TV | MOT en SoccerNet-Tracking: HOTA 59,1 (split no indicado [NV]). SoccerFactory: GS-HOTA 64,1 en el test de SN-GSR. |
| **GTATrack** ([repo](https://github.com/ron941/GTATrack-STC2025), [arXiv 2602.00484](https://arxiv.org/html/2602.00484)) | Pipeline de concurso: YOLOv11x afinado + Deep-EIoU + GTA-Link (offline) | Sí | Parcial: el OSNet deportivo está en el repo. **El YOLOv11x afinado no está publicado.** | Sin licencia (todos los derechos reservados) | Panorámica 4096x1080 (ST2; el paper la llama «fisheye») | HOTA 0,60, 1.º del SoccerTrack Challenge 2025 sobre 128057+132831 |
| **sn-gamestate / TrackLab** ([sn-gamestate](https://github.com/SoccerNet/sn-gamestate), [tracklab](https://github.com/TrackingLaboratory/tracklab)) | Sistema GSR completo más framework modular | Sí / genérico | **Sí**, en Zenodo con descarga automática y comprobado con 200 OK (PRTReId, NBJW, PnLCalib, HRNet) | GPL-3.0 / MIT | TV | Baseline GS-HOTA 29,01, ganador 2025 63,90, ambos en el set *challenge* ([arXiv 2508.19182](https://arxiv.org/html/2508.19182v1)). Nuestro `docs/datasets.md:248` da 22,26 para el baseline, quizá de otra edición [NV]. |
| **Deep-EIoU** ([repo](https://github.com/hsiangwei0903/Deep-EIoU), [arXiv 2306.13074](https://arxiv.org/html/2306.13074)) | Algoritmo de tracking para deporte: IoU expandida iterativa + OSNet, sin Kalman | Deportes | **Sí**, [Drive](https://drive.google.com/drive/folders/1wItcb0yeGaxOS08_G9yRWBTnpVf0vZ2w) con tamaños listados: YOLOX-X de 756 MB y OSNet `sports_model.pth.tar-60` de 29 MB | Sin licencia | TV | HOTA 77,2 en el test de SportsMOT. 85,4 en SoccerNet-Tracking **con detecciones oráculo**. |
| **BoT-SORT** ([repo](https://github.com/NirAharon/BoT-SORT)) | Tracker genérico: Kalman + GMC + ReID opcional | No | Sí (MOT17/20, no de deporte). Viene integrado en ultralytics. | MIT | Peatones | HOTA 65,0 en el test de MOT17. 76,999 en SoccerNet con oráculo, según el paper de Deep-EIoU. |
| **ByteTrack** ([repo](https://github.com/ifzhang/ByteTrack)) | Asociación genérica en dos pasadas | No | Sí (YOLOX MOT17). Lo usamos vía `supervision`. | MIT | Peatones | HOTA 63,1 en el test de MOT17. 62,8 en el test de SportsMOT. 71,5 en SoccerNet con oráculo. |

### Notas importantes

- **Corrección a `docs/hoja_de_ruta.md:115`.** El «ByteTrack 0,42» no es una línea base medida en 128057. Es
  ByteTrack sobre el detector afinado de GTATrack, en *su* validación (tabla 3 de GTATrack). Por eso
  «FutTraffic 0,38 frente a ByteTrack 0,42» compara conjuntos distintos.
  - El propio FutTraffic mide en 128057, con su arnés: su sistema 0,3836, su tracker sobre detecciones del ganador
    0,5149 y el pipeline del ganador 0,5583.
  - Su conclusión es que alrededor del 75 % del hueco es el detector.
- **Las medidas con oráculo** (Deep-EIoU 85,4, BoT-SORT 77,0, ByteTrack 71,5 en SoccerNet) aíslan la asociación.
  Son las únicas cifras de tracking de TV algo comparables entre sí, porque salen de la misma tabla y el mismo split.
- **GTATrack tiene incoherencias internas**: el texto da 0,52→0,55 y la tabla 0,42→0,54. Usar solo la tabla del
  leaderboard (0,60).
- **El OSNet deportivo** `sports_model.pth.tar-60` está en Deep-EIoU y en GTATrack, ambos sin licencia. Vale para
  benchmark interno, no para producto.

---

## 3. Proyectos de detección de eventos

### 3.1 Qué métricas son comparables

| Familia | Clases | Métrica | Tolerancia |
|---|---|---|---|
| SoccerNet-v2 Action Spotting | 17 | Average-mAP *loose* (5-60 s) o *tight* (1-5 s) | segundos |
| Ball Action Spotting 2024 | 12 | mAP@1 | ventana total de 1 s (±0,5 s) |
| Team BAS 2025 | 12 × equipo | Team-mAP@1 | ±0,5 s |
| FOOTPASS / PCBAS 2026 | 8 + equipo + dorsal | Macro-F1 @ conf 0,15 | ±12 frames (±0,48 s) |

Nuestro AP de tiros «±3» está en **segundos** (`scripts/shot_benchmark/common.py:15`) y es un AP de detección
agrupado, no la mAP oficial. Lo más cercano a la Shot AP 70,07 publicada de T-DEED en el test de SN-BAS (±0,5 s) es
nuestro AP ±1 s = 70,0 % [M], que sigue sin ser comparable: otra tolerancia y otros partidos.

### 3.2 Tabla

| Proyecto | Tipo | Entrada | Pesos verificados | Licencia | Cifra publicada [P] |
|---|---|---|---|---|---|
| **T-DEED** ([repo](https://github.com/arturxe2/T-DEED), [arXiv 2404.05392](https://arxiv.org/abs/2404.05392)) | Modelo E2E especializado | Frames crudos; BAS a 796x448 y 12,5 fps | Sí, [Drive](https://drive.google.com/drive/folders/1sxZalU_hCwL8ITZCU9VqSWE8dB94lJty) (subcarpetas listadas). Ya en disco. | GPL-3.0 | BAS 2024 challenge mAP@1 73,39 (1.º, ensemble). Test de SN-BAS mAP 58,91 con Shot 70,07 y Goal 11,94. SN-AS test tight 63,42 ([T-DEED Revisited](https://arturxe2.github.io/files/TDEED_Revisited.pdf)). |
| **sn-teamspotting** ([repo](https://github.com/SoccerNet/sn-teamspotting)) | Baseline T-DEED con cabeza de equipo | Igual que T-DEED | URL en el README ([Drive](https://drive.google.com/drive/folders/16IqSkctIGp76ZYKKvJvMB_ggHcQsessM)) **[NV]** | GPL-3.0 | Test 47,18 Team-mAP@1 / 53,59 mAP@1. Ganador de TBAS 2025 (dude.k): 60,03, sin pesos publicados ([arXiv 2508.19182](https://arxiv.org/html/2508.19182v1)). |
| **FOOTPASS** ([repo](https://github.com/JeremieOchin/FOOTPASS), [arXiv 2511.16183](https://arxiv.org/abs/2511.16183)) | Dataset + 3 baselines | Vídeo 352x640 **más tracklets e identidades** | **No**: solo código. Datos en HF con NDA, 236 GB (28,5 GB con los vídeos a 352x640). | Anotaciones y baselines CC BY-NC 4.0 (README); fichero LICENSE Apache-2.0; paper CVIU CC BY 4.0 | F1 micro 67,5 en su test (TAAD+DST), que en Macro-F1 son 46,4: el 46,41 del baseline del reto, mismo conjunto. Ganador de PCBAS 2026: 58,94. |
| **SoccerNet Action Spotting** ([sn-spotting](https://github.com/SoccerNet/sn-spotting)) | Benchmark | Features o frames | — | MIT | 2023 tight 71,31 (MEDet). Test tight 73,10 (COMEDIAN, con features de Baidu). |
| **CALF** ([arXiv 1912.01326](https://arxiv.org/abs/1912.01326)) | Baseline | Features ResNet-152 con PCA512 a 2 fps. Extractor disponible (TF 2.3 / CUDA 10.1). | Sí, dentro de sn-spotting, con script de inferencia sobre vídeo | MIT / Apache-2.0 | SN-v2 test: 40,7 loose / 14,10 tight |
| **NetVLAD++** ([arXiv 2104.06779](https://arxiv.org/abs/2104.06779)) | Baseline | Igual que CALF. Sin script para vídeo arbitrario. | Sí, dentro de sn-spotting | MIT | SN-v2 test: 53,4 loose / 11,51 tight |

Ninguno se ha evaluado en panorámica ni en fisheye. Para panorámica, nuestra cifra con `SNB_pano1` es la única que conocemos.

---

## 4. Qué merece la pena ejecutar

| Prioridad | Candidato | Contra qué | Por qué | Coste estimado |
|---|---|---|---|---|
| 0 | **Arnés de tracking (TrackEval)** | — | Requisito previo: hoy no podemos medir tracking | 1 d |
| 1 | **Deep-EIoU** y **BoT-SORT** (con GMC y ReID) vs nuestro ByteTrack, con las **mismas** detecciones | `core/tracking.py` | Mejora barata de asociación; con oráculo publicado van +5,5 / +14 HOTA sobre ByteTrack | 1-2 d |
| 2 | **GTA-Link** como post-proceso offline sobre nuestros tracklets | ídem | En ST2 aporta +0,06 HOTA [P]. Encaja con el modo partido completo. | 1 d |
| 3 | **sn-gamestate** (baseline de TrackLab) vs nuestra cadena completa en SN-GSR | tracking, equipo, dorsal y homografía | Es el único benchmark que mide **toda** nuestra cadena (GS-HOTA). Pesos verificados. | 2-3 d |
| 4 | **Detector YOLOv8x6 de SoccerMaster** (ya en disco) vs nuestro híbrido | detección de personas | Mismo autor y sin coste de descarga; aísla DetA | 0,5 d |
| 5 | **FutTraffic** completo en ST2 eval | rama panorámica (que hoy no tiene tracking de personas) | Único sistema abierto para panorámica fija, Apache-2.0 | 1-2 d |
| 6 | **T-DEED limpio con mAP@1 oficial** en Stoke+Reading | nuestros scripts de spotting | Situar nuestro modelo en la escala publicada | 0,5 d |
| 7 | **sn-teamspotting** (si los pesos se verifican) | atribución de equipo de las acciones (68 % [M]) | Mide equipo por acción frente a nuestro PRTReId+KMeans | 1 d |
| — | CALF, NetVLAD++ | — | **No ejecutar.** Granularidad de segundos (tight 11-15) y SN-v2 contaminado para T-DEED. | — |
| — | FOOTPASS | — | **No ejecutar.** No hay pesos y necesita tracklets e identidades. Interesa como dataset futuro. | — |
| — | SoccerMaster MOTIP, detector de GTATrack | — | Sin pesos publicados. Sus cifras solo sirven de techo de referencia. | — |

---

## 5. Plan de benchmarking

### 5.1 Reglas comunes (para que sea justo)

1. **Mismos vídeos y mismos frames.**
   - Cada vídeo se decodifica una sola vez a JPG a la resolución nativa (formato MOT `img1/`).
   - Todos los métodos leen esos frames y aplican su propio preprocesado; se anota cuál es.
   - Mismo fps: 25 en origen. Si un método submuestrea, el GT se evalúa al mismo stride para todos.
2. **Mismo GT y mismo evaluador.**
   - Tracking: TrackEval (copia en `Soccer_Master/tracklab`, versión fijada) con HOTA, DetA, AssA, MOTA e IDF1.
   - GSR: GS-HOTA de tracklab ≥ 1.3.24, que corrige la evaluación.
   - Eventos: mAP@1 oficial (paquete `SoccerNet`) más nuestras AP ±1/±3 s.
3. **Dos regímenes de tracking:**
   - (a) **detecciones comunes**: el mismo fichero `det.txt` para todos los trackers, para aislar la asociación;
   - (b) **sistema completo**: cada uno con su detector.

   Sin esta separación, el detector se come la comparación; en panorámica es el 75 % del hueco según FutTraffic.
4. **Particiones fijas** (`docs/particion_datasets.md`). Umbrales e hiperparámetros solo en val; una única pasada en eval.
   - Nada de afinar sobre 128057/132831.
   - Nada de usar `challenge2` en EFL, porque está contaminado.
5. **Coste**: se registran fps, VRAM pico y tiempo por minuto de vídeo en la misma GPU, con la GPU libre (sin vLLM ni Ollama cargados).
6. **Clases**: el HOTA de jugadores se calcula **sin balón**; el balón se evalúa aparte (recall y precisión a ≤ N px).
7. **Resultados** en un JSON por método y escenario bajo `output/benchmark/`, más una tabla en este documento.

### 5.2 Escenarios

| Escenario | Cámara | Datos (en disco) | Métodos | Métrica |
|---|---|---|---|---|
| **T1. Tracking TV** | Broadcast | SoccerNet-Tracking test, 49 secuencias de 30 s (`datasets/SoccerNet/tracking/`) | Régimen (a): ByteTrack-nuestro, BoT-SORT, Deep-EIoU, Deep-EIoU+GTA-Link, más el oráculo para cuadrar con las cifras [P]. Régimen (b): nuestro híbrido, YOLOv8x6 de SoccerMaster + ByteTrack, y YOLOX de Deep-EIoU. | HOTA, DetA, AssA, MOTA, IDF1 |
| **T2. Game state TV** | Broadcast | SN-GSR-2025, etiquetas públicas en HF (`snapshot_download`). Split valid para ajustar y test para medir. | Nuestro pipeline exportado a formato SNGS vs baseline de sn-gamestate | GS-HOTA más sus componentes |
| **T3. Tracking panorámica** | Panorámica fija 4K | SoccerTrack v2: val 117093/132877, eval 128057/132831 (`datasets/soccertrack-v2/mot`) | Régimen (a): detecciones RF-DETR por tiles (las de FutTraffic) para ByteTrack, Deep-EIoU+GTA-Link y C-BIoU. Régimen (b): FutTraffic completo frente a yolo11x COCO por tiles con nuestro tracker. GTATrack 0,60 solo como referencia [P]. | HOTA, DetA, AssA, IDF1. GT cada 2 frames, como FutTraffic. |
| **T4. Fisheye** (opcional) | Ojo de pez 8K | TeamTrack (no está en disco; descarga de Kaggle) | ByteTrack frente al mejor de T1/T3 | HOTA. ByteTrack publicado: 59,3 [P, `docs/datasets.md:263`]. |
| **E1. Eventos TV** | Broadcast | EFL Stoke + Reading (eval limpio) | T-DEED `SoccerNetBall_test` (limpio) frente a sn-teamspotting | mAP@1 oficial de 12 clases, Team-mAP@1, AP de tiros ±1/±3 s |
| **E2. Eventos panorámica** | Panorámica (cámara virtual) | ST2 eval, `bas/` | T-DEED base frente a `SNB_pano1` (ya medido [M]); añadir la mAP@1 oficial | mAP@1, AP de tiros |
| **E3. Dominio propio** | TV juvenil | Espanyol 25-30 (CSV del usuario), Mallorca | Mismos que E1 | `evaluate_match.py`. Solo indicativo: la anotación es parcial. |

### 5.3 Orden de ejecución

1. **Arnés.**
   - Script nuevo `scripts/benchmark/export_mot.py` que vuelque nuestros tracks a MOT txt y SNGS.
   - Wrapper de TrackEval.
   - Validación: con el GT como predicción, HOTA = 1.
   - Esto **no cambia el pipeline**: solo lee sus salidas.
2. **T1, régimen (a) con oráculo.** Reproducir ByteTrack 71,5, BoT-SORT 77,0 y Deep-EIoU 85,4 dentro de unos
   puntos. Si cuadra, el arnés es fiable. Después, nuestro ByteTrack con sus parámetros.
3. **T1, régimen (b)** y **T2**: aquí sale la primera cifra real de nuestro pipeline.
4. **T3** (requiere decidir el detector de personas para panorámica, que hoy no existe en `main`).
5. **E1/E2**: añadir la mAP@1 oficial a `evaluate_spotting.py` o usar el paquete `SoccerNet`.
6. T4 y E3 si queda tiempo.

Cada paso tiene un criterio de parada: si un candidato no supera a lo nuestro en val por ≥ 2 HOTA o ≥ 2 mAP, no
pasa a eval.

### 5.4 Riesgos

- **Licencias:**
  - Deep-EIoU y GTATrack no tienen licencia; sn-gamestate y T-DEED son GPL-3.0. Vale para benchmark interno.
  - Para producto hay que revisar. Ya usamos T-DEED (GPL) en producción.
- **Entornos antiguos:** Deep-EIoU (torch 1.13, Python 3.7) y CALF (TF 2.3). Hay que ejecutarlos en contenedores
  aparte y no tocar el de `Sports-Classification`.
- **GPU compartida:** hubo OOM en octubre. Las pasadas se lanzan con la GPU libre.
- **Test contaminado:** el test de SoccerNet-Tracking ya se usó para elegir la época del detector de *balón*. No
  afecta al HOTA de jugadores, pero sí a cualquier métrica de balón en T1.

---

## 6. No verificado

- Que los ficheros `.pt` de las carpetas de Drive de T-DEED, sn-teamspotting, BoT-SORT y ByteTrack descarguen de
  verdad. Solo se comprobó que la página responde o que la carpeta lista los ficheros.
- El split de la tabla MOT de SoccerMaster (HOTA 59,1) y su consumo de VRAM.
- ~~La licencia real de FOOTPASS y su publicación en CVIU.~~ Resuelto el 2026-11-06: CVIU vol. 269, art. 104790,
  acceso abierto CC BY 4.0; anotaciones y baselines CC BY-NC 4.0; detalle en `docs/datasets.md` §4B.
- Si los pesos del ganador de TBAS 2025 (dude.k) son públicos.
- El valor por defecto del tile de FutTraffic (1024 sale de un docstring) y la hoja del leaderboard que cita.
- El baseline GS-HOTA: 22,26 (nuestro `docs/datasets.md`) frente a 29,01 (informe del challenge 2025).
  Probablemente sean ediciones distintas.
- ~~Si Stoke y Reading pertenecen al split *test* oficial de SN-BAS, condición para comparar con el 58,91 publicado.~~ Resuelto en §7.3: son exactamente el `test` oficial.
- Con qué splits de SN-BAS-2025 se entrenó el E2E-Spot de OpenSportsLab (su model card solo dice "SN-BAS-2025"; el dataset HF tiene train/valid/test). Se supone train (+ valid) y por tanto test limpio.

---

## 7. Resultados

Cada resultado está en su fichero de `docs/comparativa_benchmark/` (abrir solo el que haga falta). Un resultado nuevo
es un fichero `7.NN_*.md` nuevo más una fila aquí; las citas «§7.N» del código y de otros documentos apuntan a esta tabla.

| § | Fecha | Qué mide | Titular [M] | Fichero |
|---|---|---|---|---|
| 7.1 | 2026-11-02 | Tracking TV con detecciones oráculo | ByteTrack nuestro 82,3 HOTA; BoT-SORT 83,8 y −67 % de cambios de identidad. Arnés calibrado. | `docs/comparativa_benchmark/7.01_tracking_tv_oraculo.md` |
| 7.2 | 2026-11-02 | Tracking TV con nuestro detector híbrido | ByteTrack 56,4 HOTA / 66,0 IDF1; BoT-SORT sin ReID 57,7 / 67,1. | `docs/comparativa_benchmark/7.02_tracking_tv_detector_hibrido.md` |
| 7.3 | 2026-11-03 | Eventos TV: test oficial de SN-BAS (Stoke + Reading), mAP@1 | T-DEED `SoccerNetBall_test` 61,2; sn-teamspotting 55,5; AdaSpot-b 54,9 (10 clases); E2E-Spot de OSL 34,5. `challenge2` está contaminado ahí. | `docs/comparativa_benchmark/7.03_eventos_tv_bas_test.md` |
| 7.4 | 2026-11-03 | Tracking TV: Deep-EIoU y GTA-Link | Deep-EIoU `rgb` 62,4 HOTA / 76,8 IDF1; con GTA-Link (offline) 64,3 / 81,3: +7,9 HOTA sobre nuestro ByteTrack. Repos sin licencia. | `docs/comparativa_benchmark/7.04_tracking_deep_eiou_gta_link.md` |
| 7.5 | 2026-11-03 | Eventos TV con Average-mAP *tight* | T-DEED 65,9; el orden entre modelos no cambia. | `docs/comparativa_benchmark/7.05_eventos_tv_map_tight.md` |
| 7.6 | 2026-11-04 | Eventos en panorámica (eval de SoccerTrack v2) | `SNB_pano1` 38,3 mAP@1; `challenge2` 25,4; sn-teamspotting 19,5; AdaSpot-b 4,4 (colapsa). | `docs/comparativa_benchmark/7.06_eventos_panoramica_soccertrack.md` |
| 7.7 | 2026-11-06 | AdaSpot frente a PAVE (ganador de PCBAS 2026) | PAVE no se puede ejecutar: sin código ni pesos, y su entrada son tracklets, no vídeo. | `docs/comparativa_benchmark/7.07_adaspot_vs_pave.md` |
| 7.8 | 2026-11-06 | T-DEED frente a AdaSpot: precisión y coste | En las 10 clases comunes, T-DEED 200MF 62,5 mAP@1 frente a 54,9 de AdaSpot-b; coste en el fichero. | `docs/comparativa_benchmark/7.08_tdeed_vs_adaspot_precision_coste.md` |
| 7.9 | 2026-11-06 | Servicios comerciales: Scoutiqo y «STREET» | Qué ofrecen y cómo probarlos con SoccerTrack v2 (único vídeo que se puede subir). Pruebas pendientes del usuario. | `docs/comparativa_benchmark/7.09_servicios_comerciales_scoutiqo_street.md` |
| 7.10 | 2026-11-06 | BoT-SORT (GMC + ReID) en `core/tracking.py` | Valor por defecto actual: 59,4 HOTA / 70,5 IDF1 / 4.199 IDSW (ByteTrack 56,4 / 66,0 / 4.892). Las reentradas siguen sin resolverse. | `docs/comparativa_benchmark/7.10_tracking_botsort_gmc_reid.md` |
| 7.11 | 2026-11-08 | Tabla única de spotters con pesos públicos | TV: T-DEED 61,2 > sn-teamspotting 55,5 > AdaSpot-b 54,9 > OSL 34,5. Panorámica: la cámara ideal da lo mismo que la nuestra (±2 pt). Coste 12-14× tiempo real. | `docs/comparativa_benchmark/7.11_tabla_unica_spotters.md` |
| 7.12 | 2026-11-09 | Punto de trabajo (P/R/FP) y metraje nuevo (SN-PCBAS-2026 val) | En PCBAS, T-DEED 200MF mAP 50,0 / F1 64,0 / 2.600 FP frente a AdaSpot-b 41,1 / 71,5 / 1.121; `challenge2` 53,1 / 65,2 / 2.136. | `docs/comparativa_benchmark/7.12_punto_de_trabajo_prf_pcbas.md` |
| 7.13 | 2026-11-09 | Cabeza de 17 eventos de SoccerNet-v2 (20 partidos limpios) | Average-mAP tight: 200MF 21,4, producción 25,3 (dedicados 62-73). Córner utilizable (P 81 / R 74); tarjeta, cambio, fuera de juego y saque inicial no. | `docs/comparativa_benchmark/7.13_cabeza_17_eventos_snv2.md` |
| 7.14 | 2026-11-09 | AdaSpot: RoI del selector de saliencia frente a RoI anotada (GT), pesos congelados | La RoI anotada no mejora a la saliencia en ningún dataset ni con AdaSpot-b ni con AdaSpot-s (FOOTPASS, AdaSpot-b: 41,2 de mAP frente a 39,8 con RoI GT y 36,2 con recorte central). El selector deja fuera al ejecutor en el 23-34 % de los eventos en TV, pero darle la RoI correcta no los recupera. Fase 2 (reentrenar) descartada. | `docs/comparativa_benchmark/7.14_adaspot_roi_gt.md` |
| 7.15 | 2026-11-11 | Anatomía de errores de T-DEED y AdaSpot-b, y fusión de los dos (sin GPU) | Fallan por confianza baja (13-17 % de los eventos) y por falta de ejemplos en las clases raras, no por ceguera (1-2 % sin respuesta). Fusión 0,5 / 0,5: SN-BAS test 62,5 → 64,0 de mAP; FOOTPASS 50,1 → 54,3 y F1 64,6 → 75,4 con la mitad de falsos positivos (producción: 53,2 → 56,1, F1 65,9 → 77,2). No sube tiro, banda, bloqueo ni entrada. Detectar está casi resuelto (AP 92 sin clase); con la etiqueta perfecta el mAP sería 87 (SN-BAS) y 78,5 (FOOTPASS). Segunda etapa aprendida sobre las curvas: F1 79,4 y 969 FP en FOOTPASS con producción + AdaSpot-b; necesita ~100 ejemplos por clase. | `docs/comparativa_benchmark/7.15_errores_y_fusion_spotters.md` |
| 7.16 | 2026-11-13 | T-DEED (200MF, producción, SNB_pano1) frente a AdaSpot-b/-s en verdad propia: Middlesbrough 0-20 min y Mallorca juvenil 2.ª parte (anotada desde el visor) | Middlesbrough: producción 88 / 87 de P / R, 200MF 82 / 72, AdaSpot-b 78 / 70; fusionar con AdaSpot-b resta 3 F1. Mallorca: producción 79 / 81 al umbral automático (0,27 ≈ óptimo 0,25) pero solo 2 % de recall en las 47 acciones añadidas a mano (la verdad nace del pipeline) y tiros 60 / 30; AdaSpot-b se apaga (40 / 3; prob. media de acción 0,005 frente a 0,051 en EFL) y la fusión solo reescala a T-DEED (F1 79,9 → 77,3): descartada para amateur. SNB_pano1 ve el 30 % de las añadidas y 7/10 tiros pero pierde el cabezazo. AdaSpot puntuable en CPU (0,997 de correlación con GPU). | `docs/comparativa_benchmark/7.16_spotters_en_verdad_propia.md` |
| 7.17 | 2026-11-14 | Por qué se apaga AdaSpot-b y cómo se reflota (BatchNorm por vídeo, AdaSpot-s); 1.ª parte del Espanyol anotada | AdaSpot-b no se apaga por ser amateur sino por el punto de vista: Espanyol (cámara elevada) 60 / 48 y 53 % de lo añadido a mano; Mallorca (cámara baja tras cristal, sol) prob. media de acción 0,005. BatchNorm recalculada sobre el vídeo: Mallorca 3 → 36 % de recall, Espanyol 48 → 55 %; AdaSpot-s no se apaga (40 / 53 y 54 / 56). Donde responde recoge el 26-68 % de lo que producción no ve (producción 2-11 %), pero la media simple pierde precisión: hace falta la combinación aprendida. Espanyol producción 76 / 77; dos pasadas del anotador discrepan 8 % en etiqueta y 10 % en presencia. | `docs/comparativa_benchmark/7.17_adaspot_reflote_y_espanyol.md` |
| 7.18 | 2026-11-14 | Posesión de equipo H/A/D por fotograma (reto MTAH 2027) en IDSSE con el balón borrado al 41 % | Línea base del reto 0,26 de spellF1 (0,24 en el reto real: simulación calibrada); reglas + Viterbi 0,45; clasificador por fotograma con contexto temporal + Viterbi **0,66** (macroF1 0,91); en Metrica 0,58 frente a 0,43. El decodificador manda. | `docs/comparativa_benchmark/7.18_posesion_equipo_mtah.md` |
| 7.19 | 2026-11-26 | Siete spotters contra la primera verdad anotada a ciegas: La Roca–Montmeló, 1.ª parte (3.ª Catalana) | Todos empatan en F1 43-47 a umbral fijo 0,25 (producción 44, AdaSpot-s + AdaBN 47, `SNB_pano1` 43), frente a 76-80 en los juveniles anotados desde el visor. Fallan por confianza, no por instante ni por etiqueta. Tres tramos de juego sin anotar: la precisión es una cota inferior. | `docs/comparativa_benchmark/7.19_la_roca_verdad_a_ciegas.md` |
| 7.20 | 2026-11-26 | Resumen: umbral óptimo, precisión y recall de todos los spotters en todos los conjuntos (recopilación de §7.11-§7.19) | El umbral óptimo no se traslada (0,50-0,70 en TV de la EFL; 0,20-0,25 en FOOTPASS y amateur). En TV limpia los modelos van juntos (F1 77-81). En amateur la ventaja de producción depende de quién hizo la verdad (76-80 con el visor, 44 a ciegas). | `docs/comparativa_benchmark/7.20_resumen_spotters.md` |
| 7.21 | 2026-11-28 | Pseudoetiquetas por consenso de tres spotters, umbral trasladado por minutos alternos y minutos de juego, en Mallorca 2.ª y Espanyol 1.ª (sin GPU) | Dentro de un partido el umbral es estable: el cruzado por minutos da lo mismo que el oráculo (producción 79 / 81 y 76 / 77). El consenso solo vale si coinciden los 3 modelos (precisión 81-85 %, recall 20-32 %); producción + `SNB_pano1` se corroboran los falsos positivos (26 % en el Espanyol) y lo que se pierde cae en «ignorar». `active_minutes` cuenta 50 y 49 min de juego donde hay 30,5 y 37,2: por eso el umbral automático cae al suelo. | `docs/comparativa_benchmark/7.21_pseudoetiquetas_umbral_y_juego.md` |
| 7.22 | 2026-11-29 | El audio como candidato a gol: picos de la envolvente RMS contra la 2.ª parte de Vandalia anotada a ciegas (4 goles, 9 tiros), sin modelos | Los 4 goles tienen pico ≥ +12 dB a ≤ 10 s (rangos 1-8 de 33 picos en 91 min); ningún tiro sin gol lo tiene; entre los 12 más fuertes hay 3 faltas y un cambio. Vale como generador de 8-12 candidatos por partido; la confirmación tiene que ser geométrica (saque de centro), no a ojo (3 fallos en 6 con miniaturas). | `docs/comparativa_benchmark/7.22_goles_por_audio_vandalia.md` |
| 7.23 | 2026-11-30 | Vandalia a ciegas, umbral trasladado a La Roca, AdaBN en T-DEED y qué parte de cada modelo importa | Vandalia: producción gana (F1 55); su umbral no se traslada a La Roca (44 → 30), AdaSpot-s + AdaBN sí (45). Producción ciego a tiros en Vandalia (0/13); `SNB_pano1` 6/13. AdaBN en T-DEED no lo arregla. Consenso 3 de 3: 61-67 % en verdad ciega. En AdaSpot pesa la rama de alta resolución sobre el balón; en T-DEED, los datos. | `docs/comparativa_benchmark/7.23_vandalia_y_afinado.md` |
| 7.24 | 2026-12-01 | Decisor de la fase 2 (v0) en FOOTPASS val: árboles sobre la ficha de evidencias de cada candidato (producción + AdaSpot-b, contexto, ritmo, audio), entrenado en 21 partidos de FOOTPASS train; ablación por señales y techo del agente | F1 51 → 72 sin GPU, descompuesto con líneas base sin entrenar (entrada y bloqueo fuera): umbral por clase +4, media producción + AdaSpot-b +11, decisor aprendido +6 micro / +9 macro (72 / 65,7); el contexto dentro del decisor vale +1,8. Tiro: precisión 29 → 63 con recall 85 → 55. Resolver sin fallo ~270 dudas por partido daría +4 micro y +8 macro (tiro +14): el agente rinde en clases raras. Con los 48 partidos de train, 73 / 66,5 (+1: saturado). Estado del juego con las posiciones anotadas de FOOTPASS (sin balón): +0,3 micro / +1,2 macro / tiro +3 → la fase 2 toca techo en 72 / 67; la palanca pasa a la fase 1 | `docs/comparativa_benchmark/7.24_decisor_fase2_v0.md` |
| 7.25 | 2026-12-02 | Fase 1: `challenge2` afinado con SN-BAS + SoccerNet-v2 + FOOTPASS + SoccerTrack v2 (`SNB_tv1`), evaluado sobre vídeo entero en FOOTPASS val, EFL val/test y SoccerTrack valid; variantes de la noche (media con producción, backbone congelado, lr bajo y más SN-BAS) | FOOTPASS val mAP 38,5 → 42,4 y F1 65,9 → 78,7 (falsos positivos −60 %); pero Middlesbrough F1 87,5 → 82,2 y macro 78,9 → 65,2 (tiro, centro, pase alto y entrada): incumple la no-regresión en TV. Sobreajusta desde la época 2; congelar el backbone o bajar el lr no lo arreglan (Middlesbrough 82-83). **La media `SNB_tv1` + producción gana o empata en todo**: FOOTPASS F1 80,8, Middlesbrough mAP 86,9 / F1 87,6, SoccerTrack F1 69,0 | `docs/comparativa_benchmark/7.25_fase1_snb_tv1.md` |
| 7.26 | 2026-12-04 | `SNB_tv3` (fase 1 afinada en TV) en las verdades amateur, protocolo de §7.23: Vandalia (ajuste), La Roca (evaluación, umbral trasladado) y juveniles (sesgados) | Mejora, pero poco en la cifra válida: La Roca con el umbral de Vandalia 44 (media con producción 46) frente a 45 de AdaSpot-s + AdaBN y 30 de producción; dentro de cada partido es el mejor (La Roca 52 frente a 44-46; Vandalia 56 frente a 55). En los juveniles (verdad sesgada) producción manda con oráculo (80 / 78) pero la media `SNB_tv3` + producción gana con umbral trasladado (74 / 66 frente a 68 / 63). El umbral sigue sin trasladarse (0,60 → recall 36) y los tiros siguen a 0 / 12 en Vandalia | `docs/comparativa_benchmark/7.26_fase1_en_amateur.md` |
| 7.27 | 2026-12-05 | AdaSpot-b afinado con la receta de la fase 1 (`AdaSpot_big_tv1`, 6 épocas, DDP) en FOOTPASS val y Middlesbrough; fusión con `SNB_tv3`; `SNB_tv3L` (6 épocas) frente a `SNB_tv3` | La receta ayuda poco a AdaSpot-b: FOOTPASS val F1 72,9 → 76,4 (T-DEED 65,9 → 82,3), EFL sin regresión (71,4), 6 puntos bajo `SNB_tv3`. La media `SNB_tv3` + `AdaSpot_big_tv1` no suma: FOOTPASS 82,2 (= 82,3; macro +2 solo al umbral global) y Middlesbrough 84,2 (−2,1); el ajuste de pesos en Middlesbrough da 0 a AdaSpot. `SNB_tv3L` empata con `SNB_tv3` en TV (82,2 / 86,2) y en amateur (§7.26): las épocas no son la palanca, la receta de datos sí | `docs/comparativa_benchmark/7.27_adaspot_afinado_fase1.md` |
| 7.28 | 2026-12-06 | Tiros perdidos en Vandalia y La Roca: confianza o ceguera por modelo (6 modelos, cachés existentes, CPU) y carga de candidatos/h para un agente revisor | Dos problemas según la cámara: Vandalia = ceguera de los modelos de TV (`SNB_tv3` SHOT < 0,05 en 9/12, producción y `SNB_tv3L` 12/12; solo `SNB_pano1` ve 5+4/12, a 42-119 candidatos/h); La Roca = confianza (`SNB_tv3` SHOT ≥ 0,05 en 8/11 pero gana en 3/11; producción a 0,10 recupera 8/11 con 15 candidatos). La clase tiro es inestable entre entrenamientos (`SNB_tv3L` ciego en ambos). Agente revisor: viable en La Roca con señales baratas (listón: producción + AdaBN 70 / 64), inútil en Vandalia sin cambiar la fase 1; VLM como juez sigue cerrado (AUC 0,49-0,63 en TV) | `docs/comparativa_benchmark/7.28_tiros_amateur_candidatos.md` |
| 7.29 | 2026-12-06 | Tiros amateur con las herramientas del pipeline (idea del usuario): regla «salida de fondo / gol → la acción previa es tiro», cercanía del portero en la imagen y posiciones por homografía, en Vandalia y La Roca (CPU) | La geometría funciona cuando existe (tiros a 9 m de portería, portero a 100 px del balón) pero las piezas fallan: homografía válida en 6-24 % (0/12 tiros con posición en Vandalia), detector de «fuera» de TV con 140-490 salidas/h y la verdad no anota las salidas → la regla tal cual da ≤ 10 % de precisión. Sirve como puerta: portero < 0,20 de anchura y (coge el balón o el balón desaparece) = 10/12 tiros con 41 falsos/h en Vandalia, 7/11 con 92/h en La Roca. Siguiente: anotar «fuera de fondo», detector de salida con el tracking, capa de reglas, calibración para cámaras amateur | `docs/comparativa_benchmark/7.29_tiros_amateur_herramientas_pipeline.md` |
| 7.30 | 2026-12-07 | Decisor de tiro aprendido sobre 98 señales del pipeline (4 spotters, tracking en imagen, paradas, audio, ritmo) en los 4 partidos amateur, dejando un partido fuera, umbral aprendido | No gana al spotter: en La Roca (a ciegas) 7/10 tiros al 15 % frente a 6/10 al 60 % de la probabilidad de SHOT de producción con umbral aprendido en otros partidos; en Vandalia nada entrenado fuera funciona (2/10): las señales que allí ven el tiro son las que fallan en La Roca. Solo spotters es la mejor ablación; audio y p_SHOT mandan en importancia. Palanca para la cámara ciega: el spotter (receta, modelo mayor) | `docs/comparativa_benchmark/7.30_decisor_tiro_senales_pipeline.md` |
| 7.30 | 2026-12-06 | Radiografía de los spotters sobre las cachés (`scripts/benchmark/radiografia.py`, CPU): por qué se pierde cada evento (otra clase · fundido · a destiempo · bajo el umbral · sin respuesta) y qué son los sobrantes, detectar frente a clasificar, confusión cruda, sesgo temporal, calibración, densidad, eventos que no ve nadie; 8 conjuntos (EFL val/test, FOOTPASS val, SoccerTrack, Vandalia, La Roca, Mallorca, Espanyol) y 9-11 modelos | TV en dominio: sin ceguera (96 % visto), 60-64 % de los fallos bajo el umbral, detección F1 88 y clase 96 %. FOOTPASS: producción pierde separabilidad (det. 74, 425 FP/h, umbral 0,15-0,45 según el partido) y `SNB_tv3` la recupera (det. 85, 147 FP/h, umbral 0,50-0,55); queda el tiempo (|Δt| 120 ms, pases +125 ms: ancla de FOOTPASS) y las clases raras. Amateur: el fallo es **detectar** (det. F1 58-61, 290-500 FP/h, 35-55 % fantasmas), no clasificar (88-92 % bien); los tiros de Vandalia siguen ciegos. AdaSpot-b se apaga por BatchNorm, no por la RoI (`adaspot_roi_dinamica.py`). `SNB_pano1` va 0,24 s adelantado (+2,9 F1 al desplazarlo). | `docs/comparativa_benchmark/7.30_radiografia_spotters.md` |
| 7.31 | 2026-12-06 → 11 | Arquitectura: backbone 3D X3D-M (Kinetics-400) con la parte temporal de T-DEED, misma receta que `SNB_tv3`, frente al control RegNetY-800MF de ImageNet con el mismo entrenador (`scripts/arquitectura/`, `docs/uso/arquitectura.md`) | A igual arranque genérico y receta, X3D-M gana al control por 1,6 / 0,5 en TV (67,2 / 74,2 frente a 65,6 / 73,7) y por 6 / 13 en amateur; a 25 fps pierde 3,5 en TV (63,5 / 70,7), sobreajusta antes y cuesta el doble, aunque sube en amateur (49 / 53). Ninguno se acerca a `SNB_tv3` (86,3 / 82,3): los ~20 puntos son el preentreno en SN-BAS de `challenge2`. Queda solo, si el TFG lo pide, X3D-M preentrenado en todo SN-BAS | `docs/comparativa_benchmark/7.31_arquitectura_x3d.md` |
| 7.32 | 2026-12-09 → 10 | Receta de datos sobre `SNB_tv3`: 9 afinados de 2 épocas con un solo cambio cada uno (semilla 1, anclas medidas de §7.30, más SN-BAS, sin SoccerTrack, más SoccerTrack, 200MF limpio desde `SoccerNetBall_test`), 21,7 h (`cola_receta.sh`, [7.32](comparativa_benchmark/7.32_receta_datos_y_anclas.md)) | Ninguno sale del ruido entre semillas (0,8 Middlesbrough / 1,2 FOOTPASS): Middlesbrough 85,4-86,8 y FOOTPASS 81,1-82,7 frente a 86,3 / 82,3; las anclas medidas empatan (86,4 / 82,2); la receta de datos está saturada con este modelo; `SNB_tv4_clean` 74,8 / 78,7 (test limpio 81,2) |
| 7.33 | 2026-12-10 → 11 | Lo que PAVE deja (informe arXiv 2606.28389): ensemble por eventos con filtro de acuerdo frente a media, con las 9 variantes de §7.32 y con miembros heterogéneos (AdaSpot-b afinado, producción, 200MF limpio, X3D-M), en TV y amateur; fondo 0,05 en la pérdida (`SNB_tv5_bg05`); tiro exento con máximo (`scripts/benchmark/ensemble_eventos.py`, `pave_ensemble*.sh`, `cola_pave.sh`) | En TV nada sale del ruido: mejor ensemble 86,9 / 82,5 frente a 86,3 / 82,3 (las 9 variantes coinciden en 44 706 de 88 542 grupos; solo 508 de un modelo); fondo 0,05 pierde 1,1 (85,2 / 81,2). En amateur el F1 por partido no cambia (56-58 / 52-54) pero el umbral que viaja sí: La Roca con umbral de Vandalia 44 → 49-51 (ensemble o fondo 0,05 solo); el tiro por máximo une spotters: La Roca 8 / 11 al 50 % (producción 5 / 11, `SNB_tv3` 2 / 11) | `docs/comparativa_benchmark/7.33_pave_ensemble_y_fondo.md` |
| 7.34 | 2026-12-11 | Cámaras amateur vistas de verdad (las dos siguen el balón con zoom, no hay cámara fija), homografía automática en ellas (6-10 % de fotogramas, 54 % de H falsas en La Roca), anclas fiables por coherencia con el tracking, propagación con el movimiento de cámara (`core/camera_motion.py`) y velocidades por jugador y balón (`core/kinematics.py`) hasta el backend y el frontend | Cámara virtual cerrada sin GPU (nada que recortar). Propagación: error mediano 1,3 m a 0-2 s y 2,3 m a 2-5 s desde anclas fiables; cobertura de La Roca 10 % → 34 % (5 s). Velocidades máximas por tracklet plausibles (mediana 6-7 m/s); el balón no sale (tope 40 m/s). Capas Speed y Minimap en el frontend sin verificar con tsc/vitest | `docs/comparativa_benchmark/7.34_camaras_amateur_homografia_velocidades.md` |
| 7.35 | 2026-12-12 | `AdaSpot_big_tv1` y AdaSpot-s/-b (con y sin AdaBN) en Vandalia y La Roca a ciegas (CPU, cachés existentes) y estudio de la vía «entrenar AdaSpot» | El afinado de la fase 1 cura la ceguera de AdaSpot-b en amateur sin AdaBN: La Roca válida 18 → 45 (= `SNB_tv3` 44 y -s + AdaBN 45), Vandalia 34 → 44 (`SNB_tv3` 56); umbral estable 0,15; tiros casi ciego. Tres afinados (13-12): -s, `--radi 2` y + SoccerNet-v2; ninguno cumple el criterio (La Roca válida máx. 48 con AdaBN frente a 44 de `SNB_tv3`, Vandalia 53 frente a 56, TV a 5-14 de T-DEED); solo `--radi 2` mejora algo en TV (+1 F1); SN-v2 no aporta; vía cerrada | `docs/comparativa_benchmark/7.35_adaspot_en_amateur_y_estudio.md` |
| 7.36 | 2026-12-14 | Audio frente a los eventos de las 4 verdades amateur (RMS, grada de AST, silbato propio; `scripts/audio_eventos/`) y top-1/2/3 de los spotters en esos instantes; fusión para tiros, goles y orden de highlights | 9/9 goles entre los 20 picos de audio/h (AUC 0,97-0,99), tiros 11/32, faltas con silbato (AUC 0,75-0,87); en los picos el spotter distingue ocasión de parada (SHOT ≥ 0,10 de `SNB_tv3`: 7/9 goles, 5/7 tiros, 0/9 faltas; `SNB_pano1` 9/9, 6/7, 2/9) aunque el top-1 nunca sea «tiro»; audio y spotter fallan en jugadas distintas (unión 33/41; 9 solo por audio). Tiros: sin ganancia robusta (umbral doble no viaja, decisor aprendido empata). Goles: grada + GOAL de `pano1` − silbato deja 0 falsos en los dos partidos a ciegas (Mallorca 7); orden de highlights: AUC 0,47-0,87 → 0,75-0,87 y 9/9 goles en el top-10. Embedding de AST no aporta; silbato solo como veto | `docs/comparativa_benchmark/7.36_audio_eventos_amateur.md` |
| 7.37 | 2026-12-15 | Scheduler de lr de los afinados (`ChainedScheduler` heredado de T-DEED: calentamiento y coseno a la vez) y `SNB_tv3s` = receta de `SNB_tv3` con `SequentialLR`, 8 × 1000 clips y TensorBoard | Con 2 épocas el lr acababa en el máximo (todos los `SNB_tv1*`-`tv5*`; `SNB_tv3L` y AdaSpot leve). Arreglado en `train_fase1.py`: `SNB_tv3s` empata (FOOTPASS 81,8 / Middlesbrough 85,7 frente a 82,3 / 86,3); la validación sobreajusta desde 2000 clips (2,200 → 2,281) | `docs/comparativa_benchmark/7.37_scheduler_lr_snb_tv3s.md` |
| 7.38 | 2026-12-15 | Dónde falla cada modelo, clase a clase (T-DEED, AdaSpot-b/-s, `SNB_tv3`, `SNB_pano1` y variantes de AdaSpot), en FOOTPASS val y Middlesbrough: cinco cajas (acierto · confianza · tipo · instante · detección) absolutas y relativas al fondo, AUC sin umbral, visibilidad del ejecutor, ramas de AdaSpot evento a evento, puntos fuertes y débiles con los artículos y dos verificadores, y verdad amateur auditada (`radiografia_clases.py`, `adaspot_ramas.py`, `auditoria_gt*.py`; cola `cola_radiografia5.sh`) | Umbral oráculo. Con el ejecutor en plano casi nadie está ciego: falla el tipo en centro y entrada (en el bloqueo, buena parte es la acción vecina anotada a ≤ 1 s) y, fuera de dominio, separar «hay acción» del fondo (T-DEED AUC 0,74-0,75 en 2 de 3 partidos); el instante pesa 3-5 % salvo el fuera (ancla: ±1 s, recall 53 → 75). El 17,5 % de FOOTPASS val no se ve (+3,5-4,4 F1 sin G2). Lo fuerte de T-DEED apunta a lo que aprendió con SoccerNet-v2 + SN-BAS más que a la red, y la estabilidad de AdaSpot-b a sus pesos más que al diseño (causa probable, un control imperfecto); `SNB_tv3` pierde clases raras por umbral y receta; `SNB_pano1` da tiros amateur por escala y apagó el cabezazo. Palancas: umbral por clase (macro 56,8 → 63,5), receta de bloqueo/entrada y eventos invisibles; arquitectura y PAVE sin cota salvo posición para centro ↔ tiro (+6,1) | `docs/comparativa_benchmark/7.38_radiografia_por_clase_y_modelo.md` (+ `7.38_radiografia_anexo.md`; resumen en llano por dominio: `7.38_resumen_por_dominio.md`) |
| 7.39 | 2026-12-15 | Nuestros spotters frente a las tablas oficiales (T-DEED Revisited, AdaSpot, retos SoccerNet 2024-2026, FOOTPASS) con el mismo protocolo y etiqueta de limpieza por modelo (CPU, `scripts/benchmark/comparacion_oficial.py`) | Evaluador validado a ±2,3 pt (AdaSpot-b 55,0 frente a 56,24). Única cifra limpia nuestra en el test de SN-BAS: `SNB_tv4_clean` 61,9 / 63,0 (10 cl.), sobre T-DEED 58,91 y AdaSpot-b 56,24; producción (`SNB_tv3` 81,1) contaminada, y `challenge2` probablemente vio también Middlesbrough (entrada AP 57 frente a ≤ 6; en FOOTPASS el 800MF solo gana +3). FOOTPASS val, Macro-F1@0,15 solo clase: `SNB_tv3` 54,7, `SNB_tv3L` 57,5 frente a PAVE 60,9 con jugador. Falta un 800MF limpio (J3, ≈ 20 h con 2 GPU). | `docs/comparativa_benchmark/7.39_comparacion_benchmarks_oficiales.md` |
| 7.40 | 2026-12-16/17 | Afinado con las etiquetas arregladas de §7.38 §8 (R2 bloqueo y entrada fuera de las completas, R3 G2 a «ignorar»; r23 = ambas) sobre `SNB_tv3s` y, sobre r23, pesos por clase, pseudoetiquetas amateur, zoom, cabeza por familias, EMA, 1120×630 y clip de 50; vara común `evaluar_iteracion.py` | Nada gana a `SNB_tv3` en todo. r23: macro de Middlesbrough 72,8 → 78,5 (2 sem.), FOOTPASS macro 63,0 → 61,6. Zoom: mejor amateur (La Roca 66,4 con el umbral de Vandalia, 1 sem.). Pseudoetiquetas: tiros de La Roca 8,5/11 (2 sem.) a costa de −2-3 de F1. Pesos, EMA, familias: no suman; 1120×630 y clip de 50 peores | `docs/comparativa_benchmark/7.40_iteraciones_etiquetas_r2_r3.md` |
| 7.41 | 2026-12-17 → 18 | Estado del juego: segunda etapa aprendida (atención entre los 22 jugadores por instante + transformer temporal de 30 s) sobre las curvas de `SNB_tv3` congelado y las posiciones tácticas de FOOTPASS; tres variantes (solo curvas, solo posiciones, ambas), 42 partidos de train, 6 de reserva para parar, val solo mide; 2 semillas (`scripts/estado_juego/`) | **Las posiciones valen +5,4 oficiales**: Macro-F1@0,15 66,7 (67,2 / 66,2) frente a 61,3 del control sin posiciones (61,9 / 60,6), 54,7 de producción y 60,9 de PAVE (con equipo y dorsal); al umbral óptimo F1 87,1-87,5 frente a 82,3. Suman en banda (57 → 90), pase (74 → 88), conducción, centro y cabezazo; nada en tiro. El control gana solo por calibración (empata con `SNB_tv3` al umbral óptimo). Solo posiciones = 54,7 sin imagen. Techo con posiciones perfectas: paso 2 = degradarlas como nuestro tracking | `docs/comparativa_benchmark/7.41_estado_juego_footpass.md` |
| 7.42 | 2026-12-18 → 19 | Estado del juego, paso 2: diez degradaciones de las posiciones (solo con caja, sin rol, equipo 15 / 30 %, ruido 1 / 3 m, huecos 15 %, sin campo, todo), balón de nuestro YOLO como token 23, sensibilidad del modelo entrenado canal a canal, reparto de la ganancia por visibilidad del ejecutor (G1 / G2 / G3) y por duración del tramo sin cajas, y reentrenos sin la fuga (`scripts/estado_juego/{degradar,balon,sensibilidad}.py`, `cola_paso2.sh`, `cola_balon.sh`, `cola_fuga.sh`) | Rol, equipo y huecos no importan (67,0-67,4); solo con caja, ruido y sin campo caen al control (61-62,6); balón nada (67,5). **Por qué valen tanto las posiciones**: el modelo lee velocidades (sin ellas 10; ruido de 1-3 m en la posición con velocidad exacta −0,5; el «ruido» del paso 2 destrozaba la velocidad al derivarla); la ganancia está en los eventos sin ninguna caja (G2: recall 48 → 82, +210 de +301 netos; > 8 s sin nadie en plano 23 → 77) y allí las trayectorias son interpolación con codos en los eventos (aceleración ×5) y la fila del ejecutor coincide con la posición anotada (74-79 %): **fuga de la etiqueta en la imputación de FOOTPASS**, que PAVE también aprovecha. Con el ejecutor en plano +1,7 de recall y −27 % de FP. Sin la fuga (nuestra interpolación lineal sin anclas, dos semillas): 62,3 / 63,6 frente a 61,9 / 60,6 del control (+1,7, al borde del ruido), nada al umbral óptimo, −10 % de FP (§6); vaciar solo los tramos sin cajas (65,0) sigue contaminado por el contexto de 30 s. Lección: el tracking necesita velocidades suaves, no precisión de metro; la palanca real y gratis es la segunda etapa sobre las curvas (54,7 → 61,9) | `docs/comparativa_benchmark/7.42_estado_juego_fuga.md` |
| 7.43 | 2026-12-19 | La segunda etapa solo sobre las curvas de `SNB_tv3` (`EJ_solo_spot`, 54,7 → 61,9 en FOOTPASS) aplicada a Middlesbrough, Vandalia y La Roca con `scripts/estado_juego/aplicar.py` (remuestreo a 12,5 Hz, reparto PASS / HIGH PASS, cabeza SN copiada) y medida con la vara de §7.40; dos semillas y su media | **No viaja**: FOOTPASS +1,5-2,1 de F1 (en dominio), Middlesbrough −1,1-1,6 de F1, −3 de macro y −5 de mAP@1 (caen centro 93 → 79 y entrada 57 → 25: definiciones de etiqueta de FOOTPASS), amateur −10-20 (Vandalia 72 → 56-64, La Roca 66 → 45-56; no es el remuestreo). No va al pipeline. Cierre de la vía «estado del juego» (§7.41-7.43): nada que llevar al producto | `docs/comparativa_benchmark/7.43_segunda_etapa_curvas_fuera_footpass.md` |
| 7.44 | 2026-12-19 → 20 | Posiciones de nuestro tracking (detector híbrido + BoT-SORT + equipos + PnLCalib con propagación + cinemática, stride 2) frente a FOOTPASS en los 3 de val y en la segunda etapa. Banco eslabón a eslabón: recall 90-97 %, precisión 77-91 %, pureza 95-96 %, tracklets de 4,8-6,9 s de mediana con 122-153 fragmentos por jugador y mitad, H en el 69-75 % de los fotogramas, error de posición 0,56-0,74 m de mediana (H propagada 1,1-2,6 m, p90 13-15 m), velocidad con 0,47-0,71 m/s de error (suelo 0,2-0,26), equipo 96 %. En la segunda etapa (`t_plano_sinrol`) nuestras posiciones dan 62,0 interno frente a 61,5 del control y 63,7 con FOOTPASS; oficial 61,9 = 61,9 del control (micro 81,3 frente a 79,1; tackle 17 → 9). El oráculo cuesta 0,3: la pérdida es identidad y H propagada, no velocidad; interpolar huecos no ayuda (sin huecos 62,9). Coste real 4,3-5,5 h por partido. Empate con el control: decisión pendiente (trackear los 48 de train ≈ 9 días de una GPU, o mejorar identidad y H con el banco) | `docs/comparativa_benchmark/7.44_posiciones_tracking_footpass.md` |
| 7.45 | 2026-12-21 → | Amateur sin etiquetas. Noche 1 de 2, con dos semillas y revisada por dos escépticos. El zoom sube La Roca ≈ +2-3 de F1 sobre r23 (67,0 frente a 63,7 con el umbral de Vandalia; sus semillas quedan 1.ª y 3.ª de 18 variantes) sin coste en TV; es probable, no demostrado (un partido; la réplica no elegida da +1,6 al oráculo). No cambia los tiros: el 6/11 → 0/11 es la semilla. Las pseudoetiquetas ordenan mejor los tiros de La Roca (AP 0,55 → 0,79) a cambio de −2-3 de F1 (pierden conducciones; no tienen tiros ni negativos); con zoom se suman más o menos. Vandalia no se mueve. **Fallo del cargador**: con `persistent_workers`, cada época repite los clips de la época 0 en todas las carreras de fase 1 («8 × 1000» = 1000 clips; mejor época, la 1-2). Arreglado el 22-12; la noche 2 (`cola_epoca.sh`) mide el zoom con el cargador arreglado y la prueba de 25 fps; la cámara simulada pasa a otra noche. Pendiente | `docs/comparativa_benchmark/7.45_camara_amateur_zoom_camsim_25fps.md` |
