# Hoja de ruta — Sports-Classification

Documento vivo. Última actualización: **2026-12-01**. Al final de cada sesión se actualizan las casillas (☐ → ☑), se
añade la entrada completa a `docs/archivo/hoja_de_ruta_bitacora.md` y una línea en la bitácora (§7). Cada cifra lleva su fuente; **[M]** = medido, **[H]** = hipótesis.
Los commits los hace el usuario.

## 0. Por dónde empezar

**Objetivo (fijado por el usuario el 2026-11-30).** El sistema de eventos más potente posible, **primero en TV** (base
del TFG, medido con benchmarks públicos: SN-BAS test y FOOTPASS val) y **después en amateur** con la misma metodología.
Sin restricción comercial ni de GPU por ahora (FOOTPASS NC y SoccerNet-v2 valen). **No un único modelo, sino dos fases**:
- **Fase 1, detector de «aquí hay una acción»**: T-DEED / AdaSpot afinados con SN-BAS, FOOTPASS y SoccerTrack v2 con etiquetas unificadas (**sin SoccerNet-v2**: `challenge2` ya vio sus splits train y val, y sin entrenar la cabeza de 17 eventos, que se toma siempre de `challenge2`; decisión del usuario, 2026-12-04, confirmada por la ablación de §7.25; excepción aprobada el 2026-12-12 para AdaSpot, que nunca lo ha visto: `SoccerNetBall_big_tv2sn`, §7.35) (`scripts/spotter_tv/build_labels.py`: cada dataset solo enseña lo que anota).
- **Fase 2, agente que decide la clase** sobre esos candidatos con varias señales: contexto de eventos, ritmo, audio,
  estado del juego del tracking, memoria del partido y comprensión de vídeo en los casos dudosos (como señal, no como juez:
  el VLM con pregunta sí/no sobre tiros ya dio AUC 0,50-0,65). Motivo medido: los tiros se detectan como acción pero salen
  etiquetados como conducción o pase (§7.23 §3).

Orden aprobado: **primero medir cuánto ayuda el decisor de la fase 2** (barato, CPU) y después la fase 1.

**Estado el 2026-12-04, todo en el mismo protocolo** (`eval_prf`: F1 micro a ±0,5 s, 1 a 1; FOOTPASS val = 3 partidos en
dominio; Middlesbrough = no-regresión en TV, limpio para todos; §7.25):

| Sistema | FOOTPASS val | Middlesbrough |
|---|---|---|
| Producción (`challenge2`) sola, post-proceso estándar | 65,9 | 87,5 |
| Producción → candidatos → decisor de árboles (fase 2 v0, umbrales de train) | 73,2 | — |
| **`SNB_tv3`** (T-DEED afinado en FOOTPASS + SN-BAS + SoccerTrack, signo corregido) | **82,3** | 86,3 |
| Media `SNB_tv3` + producción (`ENS_tv3_c2`): −1 micro, +2 macro | 81,3 | 87,2 |
| `SNB_tv3L` (misma receta, 6 épocas): empata → las épocas no son la palanca (§7.25) | 82,2 | 86,2 |
| AdaSpot-b afinado con la misma receta (`AdaSpot_big_tv1`, §7.27): +3,5 frente a su base 72,9 | 76,4 | 71,4 |
| Media `SNB_tv3` + `AdaSpot_big_tv1` (§7.27): no suma; pesos ajustados en Middlesbrough → AdaSpot 0 | 82,2 | 84,2 |
| PAVE (ganador PCBAS 2026; macro en 6 clases, exige jugador) | ≈ 73,3 macro; **`SNB_tv3` 73,5, media 75,3** con umbrales por clase cruzados por partidos (`eval_prf --cv-games`) | — |

Lectura: la palanca es la evidencia por fotograma en dominio (afinar los detectores en FOOTPASS); el decisor va **encima** del
post-proceso estándar, no en su lugar (su etapa de candidatos pierde 7-9 puntos). Fallo del entrenador corregido el 04-12
(signo del desplazamiento): todos los `SNB_tv1*`/`SNB_tv2*` están lastrados por él.

| # | Paso | Estado | Dónde |
|---|---|---|---|
| 1 | Datos: SN-BAS ☑, FOOTPASS train (48) y val ☑, vistas `vcam796vl1` de SoccerTrack v2 de los 10 partidos ☑ (2026-12-01), SoccerNet-v2 720p ☑ (2026-12-02, 1000/1000 desde el espejo de HF `tartotarto/soccernet-500-videos`; **pedir el acceso oficial a `SoccerNet/SoccerNet_raw_HQ`** para citar en el TFG) | hecho | `output/descargas/snv2_720p.sh` |
| 2 | Cachés de producción, AdaSpot-b y T-DEED 200MF: FOOTPASS val ☑, FOOTPASS train 48 ☑, SN-BAS (7 EFL) ☑, vistas de SoccerTrack ☑ (2026-12-01, 160 trabajos, 1 fallo de memoria reintentado) | hecho | `output/noche_1130/` (`worker.sh`, `trabajos2.txt`, `STATUS`) |
| 3 | **Fase 2 v0**: ficha de evidencias por candidato + decisor de árboles; entrena en FOOTPASS train, evalúa en FOOTPASS val. ☑ 2026-12-01 (21 partidos): F1 51 → 71, casi todo por recalibrar y combinar producción + AdaSpot-b; el contexto suma +1,8; techo del agente +14 macro con 362 consultas por partido | hecho; con los 48 partidos (02-12): 73 / 66,5, +1 | `scripts/fase2/{ficha,decisor}.py` → §7.24 |
| 4 | Fase 2 v1. ☑ Línea base justa (umbral por clase +4, media con AdaSpot-b +11, decisor +6 micro / +9 macro). ☑ Estado del juego con las posiciones anotadas de FOOTPASS, sin balón (techo de un tracking perfecto): +0,3 / +1,2 / tiro +3 → **la fase 2 toca techo en 72 / 67; no producir posiciones con el tracking para esto**. ☐ Repetir con los 48 partidos (en curso); medir en SN-BAS test y SoccerTrack | casi cerrado | `scripts/fase2/estado.py`, §7.24 |
| 5 | Comprensión de vídeo solo en la zona de duda; comparar con el techo del paso 3 | ☐ GPU, horas | |
| 6 | **Fase 1 (siguiente palanca)**: ☑ entrenador `train_fase1.py` (clips al vuelo con PyAV, pérdida de conjunto, DDP) y prueba de humo el 2026-12-02: 12 GB de VRAM por GPU con checkpointing de gradiente, ~0,6 s/clip con las dos GPU → 4000 clips/época ≈ 40 min, 12 épocas ≈ 8,5 h. ☑ `SNB_tv1`…`SNB_tv2*` (§7.25): ganaban en FOOTPASS y perdían en EFL por un **fallo del entrenador** (signo del desplazamiento invertido respecto a T-DEED; corregido el 04-12). ☑ `SNB_tv3` (signo bien, sin SoccerNet-v2): FOOTPASS F1 65,9 → **82,3**, Middlesbrough 87,5 → 86,3 (regla cumplida); control solo-SN-BAS 87,7. ☑ Media `SNB_tv3` + producción (81,3: no suma). ☑ `SNB_tv3L`, 6 épocas (05-12): empata (82,2 / 86,2) → las épocas no son la palanca. ☑ AdaSpot-b afinado con la misma receta (`train_adaspot.py`, `SoccerNetBall_big_tv1`, §7.27): 76,4, y su media con `SNB_tv3` tampoco suma (82,2 / 84,2) → vía «promediar» cerrada. ☐ **Receta de datos** (la palanca que queda): proporciones por fuente (hoy footpass 0,5 / snbas 0,33 / soccertrack 0,17; natural 83 / 6 / 11), `--p-event`, aplanado por clase; candidatas: SN-BAS más pesado (40 / 45 / 15), sin SoccerTrack (60 / 40), dos etapas. **En GPU desde el 09-12** (`scripts/spotter_tv/cola_receta.sh`, dentro de `cola_0912.sh`): tres recetas × 2 semillas, `SNB_tv3_s1` (ruido entre semillas), `SNB_tv4_clean` (200MF limpio → test oficial) y `SNB_tv3_anc` (anclas por fuente medidas en §7.30: `build_labels.py --anchors 7.30`; FOOTPASS pase +0,09 y no +0,17, tiro −0,08, SoccerTrack +0,24). ☐ Umbrales por clase de train (cachés de `SNB_tv3` en FOOTPASS train 48/48 ☑). ☑ 06-12 **radiografía** de todos los spotters sobre las cachés (§7.30: en TV el fallo es umbral y ancla, en amateur es detectar, no clasificar; AdaSpot se apaga por BatchNorm). ☐ **Arquitectura** (sesión paralela, §7.31, `scripts/arquitectura/`): backbone 3D X3D-M frente al control RegNetY de ImageNet; la noche del 06 → 07-12 **falló** (la GPU 0 cayó en «Unknown Error» a los 3400 clips; hubo que reiniciar el host) y **se relanzó el 09-12 detrás de la receta** (`cola_0912.sh`, con la variante a 25 fps al final); después resolución de entrada, backbone mayor | en curso | `scripts/spotter_tv/`, `docs/uso/spotter_tv.md` |
| 7 | Amateur: aplicar el sistema; umbral en Vandalia, evaluación una sola vez en La Roca. **Sin afinar con amateur por ahora** (decisión del 04-12): todo modelo de TV se mide en los 4 GT amateur en igualdad de condiciones (`SNB_tv3` y `SNB_tv3L` hechos, §7.26). ☑ 06-12 diagnóstico de tiros por cámara y carga de candidatos (§7.28). ☐ Estudio en CPU del revisor de candidatos sin VLM (ajuste en FOOTPASS train, una evaluación en La Roca; listón producción + AdaBN 70 / 64). ☐ Anotar a ciegas solo tiros y goles en las otras mitades. ☑ 06-12 herramientas del pipeline para los tiros (§7.29): puerta del portero sí, homografía y «fuera» de TV no. ☑ Detector de paradas con tracking (`scripts/fase2/paradas.py`, 11/12 y 10/11 tiros con parada; lista de anotación con miniaturas en `output/eventos_amateur/paradas/`). ☑ Capa de reglas (`scripts/fase2/tiros_reglas.py`): Vandalia 6-7/12 al 33-42 % (línea base 0-1); La Roca no transfiere. ☐ **Usuario**: anotar «fuera de fondo» / «saque de puerta» / «parada del portero» sobre los candidatos. ☑ 07-12 decisor aprendido sobre señales del pipeline (§7.30): no gana al spotter; la vía queda cerrada con estos datos (el usuario no anota más). Lo que queda vivo: umbral de SHOT aprendido en otros partidos (6-7/10 en La Roca) y la fase 1 (receta con cámara panorámica, modelo mayor) para la cámara ciega | cerrado | `output/eventos_amateur/run_amateur_tv3L.sh` |

El plan por etapas del 2026-11-28 (adaptar T-DEED al amateur) queda sustituido; lo medido con él (AdaBN no ayuda, umbral
que no se traslada, producción ciego a tiros en Vandalia; en La Roca los spotters fallan por confianza, no por ceguera) está
en §7.19-7.23 y en la bitácora.

**Partición** (`docs/particion_datasets.md` §6): **La Roca = evaluación** (no se ajusta nada con ella); **Vandalia–Colomera
= ajuste** (2.ª parte anotada a ciegas: 555 filas, 9 tiros, 4 goles); Middlesbrough y SN-BAS test = no-regresión en TV
(≤ −2 pt); FOOTPASS val = evaluación de la fase 2 en TV. Cifra que manda en amateur: P / R por clase al **umbral
trasladado** (elegido en Vandalia, aplicado a La Roca), no el mAP.

**Reglas del usuario.** Datos solo de este servidor (lo que falte se recalcula aquí; 2026-11-29). GPU compartida:
preguntar si son muchas horas; > 10 h, tarde y noche; > 20 h, fin de semana (2026-11-30). El disco de datos es mecánico:
descargar y calcular a la vez lo saturan (GPU al 0-14 %, 2026-12-01). **La eficiencia computacional no importa** (2026-12-04): vale afinar T-DEED y AdaSpot por separado, subir o cambiar el backbone (2D mayor o 3D) y ejecutar los dos a la vez para decidir la clase. **Sin SoccerNet-v2 ni cabeza SN en los afinados** (2026-12-04; la cabeza SN sale de `challenge2`).

**Highlights (sesión paralela).** Lo medido (8/8 goles, 21/21 clips en rango) no mide la selección de ocasiones en
amateur, que es lo que se ve mal. Primero una verdad (lista de jugadas de resumen en 1-2 amateur) y el criterio de
aceptación de §2.2; palancas: afinar el resumidor de SoccerHigh (3 M parámetros, minutos) y candidatos a gol por **audio +
saque de centro** (`scripts/audio_goal_candidates.py`: 6 de 6 goles de Vandalia a mano, sin modelos; el usuario quiere que
el pipeline haga al menos eso).

## 1. Diagnóstico (medido, 2026-10-19/20)

| Frente | Dónde está | Cuello de botella |
|---|---|---|
| main, TV | Tiros AP ±3 s 75,6 % con `SoccerNetBall_test` en los 3 EFL limpios (incluye Middlesbrough, validación) [M, estudio §2b]. Acciones F1 88,4 % en Middlesbrough [M, output/main_eval_20261015]. Gol como evento 1/5 en el Clásico a umbral 0,3 (GOAL 0,19-0,37 en los 5 goles) [M]. | Gol como evento; eventos sin equipo ni jugador (`EventSpan`); equipo de las acciones ~68 % [M, contra `team` del GT]. |
| main, juveniles | 5-7 tiros/partido; 0/3 goles en Mallorca; 13-14 córners y 17-24 faltas emitidos sin verdad [M, resumen.txt]. Espanyol es 30 fps y `STRIDE=2` fijo hace que T-DEED vea 15 fps en vez de 12,5 [M]. | T-DEED fuera de dominio (no es umbral); cero anotaciones de eventos (el CSV de `output/annotations` era un volcado del pipeline; el `Ground_Truth.csv` que estás corrigiendo es la primera verdad real). |
| highlights | Con marcador 8/8 goles, 0 falsos; lector 29/30 fuera de muestra; sin marcador 8/8 con 1 falso probable [M, docs/highlights/evaluacion.md]. Clips: Clásico mediana 43 s (33-61), Mallorca 28 s (25-65), Espanyol 34,5 s, Middlesbrough 48,5 s [M]. | Duración (nada mira la duración total; el lado posterior llega al tope de 45 s por repeticiones de TV); umbrales sin marcador fijados con esos 8 goles; decisión Ollama/VLM en main. |
| panorámica | Eval tiros 41,6 → 55,2 % con `SNB_pano1`; mAP 35 → 50 [M, estudio §10]. En 128057, 60,5 % frente a 79,5 % con la cámara de referencia: la cámara no acompaña el golpeo (cobertura SHOT 87,7 % frente a 96,5 %) [M]. 132831 (gran angular): base 34,5 %, afinado 59,3 % [M]. | Nada corre desde `main.py` ni el backend (`_CONFIG_OF` no conoce `SNB_pano1`); eval ya mirado 3 veces; sin vídeo panorámico real del usuario. |
| plataforma | Cadena subir → analizar → ver → highlights completa en 4 partidos; análisis a 1,2-2× tiempo real [M, run.json]. | GT fuera de git y sin generador; 4 arneses; `pipeline_commit` nulo; homografía calculada (12 min/partido) y sin consumir; PnLCalib calibra solo 34-71 % de los frames en TV [M]. |

GPU: otro proceso ocupa ~15 GB de 24 [M, nvidia-smi 2026-10-20]. Caben escaneos T-DEED (6,5 GB) y V-JEPA2 (2,3 GB); no caben
el afinado (18,7 GB), vLLM fp8 (10,8 GB) ni `qwen3.5:9b-q8_0` entero (10,7 GB). `/mnt/datasets` está montado en el host, no
en el contenedor (copiar al proyecto).

## 2. Hoja de ruta por frente

### 2.1 main / eventos ("lo que haya debe funcionar bien")

| | Paso | Criterio de hecho | Coste | Verdad |
|---|---|---|---|---|
| ☑ | **Arnés único** `scripts/evaluate_match.py` (acciones, eventos emparejados 1 a 1 con \|Δt\|, goles, equipo; fps real de `video.json`) + reescribir `scripts/build_ground_truth.py` + sacar `ground_truth/*.gt.json` del `.gitignore:20` | Hecho 2026-10-21: reproduce 87,7/89,1; equipo 68,1 %; gt.json y highlights_goals.json en git. El GT histórico lleva 4 anotaciones a mano (2 FOUL, 1 KICK-OFF, 1 SHOT a 9:52) que el generador no produce: se conserva tal cual | 1-2 d | Existente |
| ☑ | **Lector del CSV de anotación** (`tiempo,etiqueta,dorsal(=tracker_id),equipo`, filas en blanco y marcas `---` ignoradas) y plantilla de eventos | Hecho 2026-10-21 (`scripts/annotation_csv.py`, avisa de equipos/etiquetas ilegibles con nº de línea); Espanyol 25-30 medido | 0,5 d | A |
| ☑ | **Partición de juveniles** en `docs/particion_datasets.md` §6 (Mallorca, Espanyol = validación; 2 nuevos = evaluación) + §4 SoccerNet Tracking (el detector `yolo11s_snt_ball.pt` ya se entrenó con él) + Clásico declarado in-sample para T-DEED | Hecho 2026-10-21 | 1 h | — |
| ☑ | Decisión sobre `foul` (estimado / fuera) | Hecho 2026-10-21: marcado `estimated` (config + telemetría + API); falta pintarlo en el panel | 10 min | Existente |
| ☑ | **Tracker BoT-SORT con GMC y ReID en `main`** (sustituye a ByteTrack; `tracker="bytetrack"` sigue como opción) | Hecho 2026-11-06: test de SoccerNet-Tracking con las mismas cajas HOTA 56,4 → 59,4, IDF1 66,0 → 70,5, IDSW −14 % (la GMC sola −27 %, concentrado en paneos); reentradas 1 → 30 de 720; pipeline ~28 → ~15 fps (`docs/comparativa_benchmark.md` §7.10) | 1 d | B |
| ☐ | **Equipo y jugador en los eventos**: `EventSpan` con frame del pico, tracker y equipo del poseedor; re-etiquetar como `shot` la acción ±0,5 s bajo cada SHOT/GOAL emitido (no meter SHOT en `BALL_ACTION_LABELS`: el NMS y el umbral de acciones lo pisarían); `shot` en arnés, adaptador y vocabulario del frontend | telemetry.json de los 4 partidos con `team`/`tracker_id` en eventos; exactitud de equipo informada | 2 d | Existente |
| ☐ | **Curva GOAL**: barrido de GOAL y de "Goal" (cabeza SoccerNet) con lector Labels-ball en `tune_tdeed_event_thresholds.py` sobre `_test` (7 goles limpios EFL) y `challenge2` en los 10 SN-v2 (25 goles, in-sample) y el Clásico (5) | Tabla en estudio §12, aunque sea negativa (esperable [H]: mantener 0,3 y confiar el gol al marcador/saque de centro) | 0,5 d | Existente |
| ☐ | **Clásico como GT de TV**: alinear `Labels-v2.json` de SoccerNet (5 Goal, 20 tiros, 10 Corner, 18 Foul, 29 Throw-in) con el vídeo de YouTube (desfases ~359 s y ~3.554 s [M, preliminar]) y medir córner/falta/tiro/banda. In-sample para T-DEED: cifras optimistas, pero es la única verdad de córner y falta en TV | Informe por evento del Clásico | 0,5 d | Existente |
| ☐ | Córner, banda, tiro y falta en el juvenil anotado con `respot_telemetry.py`; prueba de remuestreo a 25 fps del Espanyol | Tabla P/R por evento en Espanyol | 1 d + 20 min GPU | A |
| ☐ | Confirmación de gol en main: por **saque de centro visto** (geometría del tracking, ya existe en highlights) y, si se decide el VLM, por marcador | Clásico 1 → 5 goles; Mallorca 0 → 3 | 1 d | Existente |
| ☑ | **Experimento barato SNB_pano1 en TV** (§3.6) | Hecho 2026-10-21: tabla en §3.6; señal en juveniles, pérdida en EFL | 1 h GPU | Existente |
| ☐ | **Etiqueta de las acciones: combinada o spotter** (hallazgo 2026-10-21 al regenerar con `respot_telemetry`, que etiqueta solo con T-DEED): Middlesbrough spotter 90,3/91,8 frente a combinada 87,7/89,1 (+2,7 F1), pero Espanyol 25-30 spotter 72,7/76,2 frente a combinada 81,1/84,9 (−8,5) [M]. El R3D-18 ayuda fuera de la EFL y estorba dentro | Decidir con el juvenil anotado entero; mientras, combinada (la de producción) | 0 | A |
| ☐ | **SNB_tv1** (§3.6 dio señal el 2026-10-21): `challenge2` + EFL train (4) **mezclado en cada lote** con renders de referencia de SoccerTrack train (+ juveniles de entrenamiento anotados cuando existan); entrenar las dos cabezas (SN con sus 10 partidos de ajuste) o `--freeze-backbone`; antes, `tdeed_finetune_data.py` tiene que aceptar EFL plano y mezclar fuentes (~0,5 d, CPU) | No bajar > 2 pt en Middlesbrough (tiros 85,0, acciones F1 ~91 con etiqueta spotter); header y cabeza SN estables; los 3 goles del Mallorca > 0,3 como tiro; precisión de tiros en el juvenil anotado | 2-3 d + 10-12 h GPU entera (hoy 8,8 GB libres: no cabe) | A (Mallorca 2.ª parte anotada: 10 tiros y 47 acciones que producción no ve, §7.16; falta el Espanyol) |
| ☐ | **Combinación T-DEED + AdaSpot en el pipeline** (§7.15; el 2026-11-13 pareció descartada porque AdaSpot-b se apaga en el Mallorca, §7.16; **reabierta el 2026-11-14** con §7.17: AdaSpot-s, o -b con BatchNorm recalculada por vídeo, responde en amateur y recoge el 19-68 % de lo que producción no ve; la media simple pierde precisión, así que tiene que ser la combinación aprendida de §7.15 §7 con rasgos de dominio): puntuar el partido también con AdaSpot-b y promediar (0,5 / 0,5) las curvas de las 10 clases comunes antes de los umbrales automáticos; FREE KICK y GOAL siguen saliendo solo de T-DEED | Acciones en Middlesbrough y en el juvenil anotado no peor que hoy; menos falsos positivos fuera de la EFL (FOOTPASS: 2.170 → 1.072 con producción); coste medido en un partido | 1-2 d; ~2× el tiempo de spotting, +4-7 GB de VRAM | Existente |
| ☐ | **Segunda etapa sobre los spotters congelados con el train de FOOTPASS** (§7.15 §6-§8; pendiente de tu visto bueno): los eventos raros se detectan (tiro, centro y bloqueo, 93-100 %) pero se etiquetan mal, y con la etiqueta perfecta el mAP pasaría de 66 a 87. Descargar el train (48 partidos, ~175 GB en Full HD; hay 803 GB libres), puntuarlo con T-DEED y AdaSpot-b (solo inferencia) y entrenar `scripts/benchmark/stack_scores.py` en CPU | Subir tiro, centro, bloqueo y entrada en FOOTPASS val y en Stoke/Reading frente a la media simple (54,3 y 64,0) | descarga + ~12 h de GPU de inferencia a 4-7 GB [NV] + CPU | Existente |
| ☐ | **Cabeza de clasificación con pesos por clase** (§7.15 §8; pendiente de tu visto bueno por la GPU): reentrenar solo la cabeza de T-DEED con SN-BAS + SoccerTrack v2 mezclados (221 entradas, 253 bloqueos y 183 tiros frente a 34, 128 y 100) y pérdida equilibrada; es `SNB_tv1` con el backbone congelado | No bajar > 1 pt en Stoke y Reading; subir bloqueo, entrada y tiro | conversor de datos (0,5 d, CPU) + GPU; VRAM con backbone congelado sin medir | Existente |
| ☐ | **Fusión por evento con filtro de acuerdo** (regla del ensemble de PAVE, `docs/estado_del_arte/pave_valoracion.md` §4.1; pendiente de tu visto bueno y **solo para TV/FOOTPASS**: en amateur AdaSpot-b no responde, §7.16): agrupar los eventos ya decodificados de T-DEED y AdaSpot-b a ±0,5 s y descartar los que apoya un solo modelo, salvo las clases que solo ve T-DEED (tiro, banda, entrada) | Falsos positivos en FOOTPASS val por debajo de 1.377 sin perder tiro ni banda; mAP no peor que 54,3 | 0,5 d, 0 GPU | Existente |
| ☐ | **Estado del juego en la segunda etapa** (`docs/estado_del_arte/pave_valoracion.md` §4.2; pendiente de tu visto bueno): posiciones y velocidades del h5 táctico de FOOTPASS val como entrada de `stack_scores.py`, 2 partidos entrenan y 1 predice; después, lo mismo con nuestro tracking | Subir banda, centro, conducción y tiro frente a §7.15 §7 (mAP 55,1); si no suben, cerrar la vía antes de descargar el train | 1 d, 0 GPU | Existente |
| ☐ | Coherencia temporal del balón en posesión si el equipo no supera el umbral acordado | Equipo > umbral | 2-3 d | Existente |
| ☐ | GT de Stoke y Reading desde Labels-ball con el generador reescrito (cachés `720p.tracks/possession` ya existen: 0 GPU) | Única cifra final limpia del pipeline en TV (`SoccerNetBall_test`) | 1 d | Existente |
| ☑ | **Arnés sin oráculo**: `--cv-minutes` (umbral elegido en los minutos pares y aplicado a los impares, y al revés) y `--threshold-from` (umbral de otro partido) en `eval_gt_prf.py` | Hecho 2026-11-28: dentro de un partido el cruzado = oráculo (§7.21) | 0 | A |
| ☐ | **AdaBN en T-DEED** (`core/ball_spotting.py --adapt-bn`, caché `_adabn`; BatchNorm recalculadas con 150 clips repartidos por el vídeo y restauradas después; código hecho el 2026-11-28, sin ejecutar: GPU ocupada) | F1 de producción + AdaBN en La Roca y Vandalia al umbral trasladado; mediana de confianza en las filas de la verdad | ~15 min de GPU por partido y modelo | A |
| ☐ | **Minutos de juego para el umbral automático**: bloques de 20 s con ≥ 3 picos ≥ 0,20 en vez de minutos con ≥ 3 picos ≥ 0,1 (§7.21: 34,7 / 38,0 min frente a 30,5 / 37,2 reales; hoy 50 / 49) y remedir `auto_action_rate_per_min` (15,8) con el mismo estimador en los 4 EFL de train | Umbral automático de La Roca por encima del suelo sin perder en Mallorca / Espanyol | 0,5 d + 40 min de GPU (cachés EFL) | Existente |
| ☐ | **Pseudoetiquetas por consenso** para `SNB_tv1` (`scripts/benchmark/consensus_labels.py --agree 3 --labels-ball-out`, con «ignorar»; §7.21: 81-85 % de precisión, 20-32 % de recall; cabezazo y tiro solo de las hojas y la EFL) | Precisión «3 de 3» medida en La Roca; Labels-ball de las partes sin anotar de Mallorca y Espanyol | 0 GPU | A |

### 2.2 highlights (rama `feat/highlights`)

| | Paso | Criterio de hecho | Coste |
|---|---|---|---|
| ☑ | **Duración 12-30 s con excepciones** (§3.4): `clip_min_s` 12, `clip_max_s` 30, `clip_max_goal_s` 45, `clip_back_max_s` 12 (15 en gol), `end_replay_max_s` 8, `clip_max_merged_s` 40; `fit_duration` tras fijar límites; replays solo cuentan como reacción en gol; tope de gol contado desde el gol (`goal_time`: cambio de rótulo − 4 s; sin rótulo, primer frame de celebración − 4 s solo con desplazamiento ≥ 10 s); `_merge_close` con tope | Hecho 2026-10-21: 20/20 en rango, goles con 12-38 s de celebración, 8/8 y 0 falsos, 10 tests (`tests/test_highlights_duration.py`). Los clips del backend siguen siendo los del 18-oct hasta regenerar | 0,5-1 d, 0 GPU |
| ☑ | `evaluate.py`: `duration_s`, `in_range`, `anchor_delta_s`, `start_before_goal_s`, `end_after_goal_s`, bloque `ref_clips` con límites dados por el usuario (Messi 6356-6406); GT de Mallorca/Espanyol apuntando a `backend/storage/outputs/*/full/highlights`; Middlesbrough con `goals: []`; `--vlm-cache-only` | Hecho 2026-10-21 | 0,5 d |
| ☐ | Pedir al usuario 2-3 referencias más de corte (una ocasión sin gol en TV, un gol de cámara única) antes de cerrar `clip_back_max_goal_s` y `clip_max_goal_s` (variantes ya medidas: 45/15 IoU 0,63 con Messi; 45/10 0,78; 50/10 0,88) | Referencias en `highlights_goals.json` | 15 min |
| ☑ | Propagar `goal_source`, `vlm.used`, `vjepa.used`, `scoreboard.*` y estado "degradado" a `HighlightsResponse` (`vlm_used`, `vlm_degraded`, `vjepa_used`, `scoreboard_available`, `n_scoreboard_changes`, `goal_source` por clip; test en `backend/tests/test_highlights.py`). Pendiente: panel del frontend; test "sin VLM nunca se etiqueta gol salvo por saque de centro"; pytest en la imagen (hoy se corre con `backend/.venv/bin/pytest` dentro del contenedor) | API hecha 2026-10-21; panel pendiente | 0,5 d |
| ☐ | Criterio de aceptación escrito en `docs/highlights/evaluacion.md` (propuesta: en N partidos nuevos con marcador como verdad, goles en clip ≥ 95 %, 0 "Gol" confirmados falsos, ≤ 1 "Gol probable" falso por partido sin marcador, ≤ 30 min/partido) | Sección escrita | 1 h |
| ☐ | Validación sin marcador fuera de muestra: (a) regresión barata en 7 EFL con cachés (fusión in-sample allí); (b) 3-5 SN-v2 **sin asignar** (los 10 copiados están en el entrenamiento del SVC), copiados desde `/mnt`, marcador como verdad | Tabla goles/falsos por partido | ≥ 3 h GPU por partido |
| ☐ | Experimento mínimo de VLM grande (§3.5) | AP de `is_goal`/`excitement` y Spearman con la nota del usuario, por modelo | 2-3 h, < 3 $ |
| ☐ | Decisión VLM en main (Ollama externo con degradación visible; vLLM fp8 no cabe hoy) y **merge** (un commit aquí, uno en el frontend) | Mergeado | 2 h |
| ☐ | Después: lector con rótulo oculto (PSG-Metz), `home`/`away` en títulos; publicador YouTube solo `--dry-run` con ≥ 10 GB libres y `/opt/venv-molmo` creado | — | — |

### 2.3 panorámica (rama nueva desde main; no se mergea hasta que esté completa)

| | Paso | Criterio de hecho | Coste |
|---|---|---|---|
| ☐ | Crear `feat/panorama-pipeline` desde `main`; código en módulos propios (`core/panorama/`) para que `git merge main` sea casi sin conflictos; cambios pequeños y neutros en main (registrar `SNB_pano1` en `_CONFIG_OF`, `PanoramaConfig`, valor `panorama` en `AnalysisMode`) | Rama creada | 1 h |
| ☐ | Clases emitidas: PASS, DRIVE, THROW IN, HIGH PASS, CROSS, SHOT+GOAL, OUT; fuera TACKLE (7 %) y BALL PLAYER BLOCK (6 %); FREE KICK a decisión del usuario. Umbral de tiros **0,30** desde validación (P 75 / R 64 [M, report_SNB_pano1_val.txt]), nunca el 0,13 que sale del eval | Lista y umbrales en `PanoramaConfig` | 1-2 d, 0 GPU |
| ☐ | **Tracking fuera de la cámara virtual** (tu idea, §3.2): detección por ventanas sobre la panorámica entera unificando persona+balón en un detector (evita doble pasada), ByteTrack a fps reducido, posesión en metros | Tracks de 117093/132877 medidos contra GSR `bbox_pitch` (recall, error mediano en m, fragmentación) | 3-5 d, ~0 GPU extra si se unifica |
| ☐ | **Homografía fija por mitad**: TPS píxel→metros desde los 65 keypoints (mediana 1,3-1,9 m [M, leave-one-out]; una homografía plana sobre el frame crudo falla, 49 m, por la distorsión [M]); en producto, calibración manual de 8-12 puntos en el frontend o PnLCalib una vez (no probado) | `tracks_2d.jsonl` + `heatmap.json` por equipo y jugador al final del análisis; capa `heatmap` del frontend activada | 2-3 d + 1-2 d de UI |
| ☐ | Probar `autocal.py` y `pancheck.py` de futtraffic (§3.1) sobre los 10 partidos: error de reproyección contra los 65 keypoints | Si ≤ 1-3 m: calibración sin clics para producto | 0,5 d, CPU |
| ☐ | Pipeline completo `--mode panorama` de punta a punta en 117093/132877: yolo11s_pano → Viterbi+L1 → render 796x448 → T-DEED `SNB_pano1` → tracking por ventanas → homografía fija → analytics → heatmap; pesos del detector a `models/`; polígono de campo propio en vez de `raw/*_keypoints.json` | Un `telemetry.json` panorámico con eventos, equipos y mapa | 3-5 d, ~35 min GPU/partido |
| ☐ | **Una** ronda de cámara (2-3 variantes) sobre los 214 tiros de train+val con el modelo base; go/no-go ≥ +5 pt AP±3 y cobertura SHOT ≥ 92 %; si no, cerrar por escrito | Informe | 3,5 h GPU/variante |
| ☐ | Vídeo panorámico real tuyo con lista de tiros (riesgo de dominio: un montaje no visto dio 34,5 % sin afinar) | AP±3 medido | 1 h + 35 min GPU |
| ☐ | Al final, con el frontend: `video_kind` ('broadcast' / 'panorama') elegido al subir con sugerencia automática (aspecto > 2,2 o ancho ≥ 3840; 117092 da 2,01 y 132831 2,55: el aspecto solo no basta); qué vídeo lleva overlays (4K original, render 796x448 o ambos). Condición de merge: cadena completa en val + una medida en eval + decisión de UI | Mergeado | 1-2 d |

### 2.4 plataforma

| | Paso | Coste |
|---|---|---|
| ☐ | Higiene: rotar el token que llevan los remotos de los dos repos; fps real en informes (Espanyol 136 min, no 163); `safe.directory` para `pipeline_commit`; commit y fps en `telemetry.json`; pytest en la imagen; renombrar los CSV exportados | 2-4 h |
| ☐ | Estadísticas por partido primero; por equipo cuando los eventos lleven equipo y la exactitud supere el umbral acordado; faltas "estimado" | 2-3 d |
| ☐ | Homografía en TV: consumirla (minimapa/heatmap con suavizado; solo 34-71 % de frames calibrados [M]) o `--skip-homography` por defecto (ahorra ~12 min/partido) | 3-5 d o 0 |
| ☐ | Dockerfile reproducible (T-DEED, PnLCalib, prtreid a SHA, parches de Soccer_Master, lock) | 1 d |
| ☐ | Posponer PostgreSQL, Q&A (`orquestrator/` estaba vacío y se borró el 2026-11-09) y re-identificación | — |

## 3. Valoración de las ideas del 2026-10-20

Texto completo (veredictos, diseño, comandos y tablas) en `docs/archivo/hoja_de_ruta_valoracion_ideas_2026-10-20.md`. Una
línea por idea:

| Idea | Veredicto | Cifra clave [M] | Dónde sigue |
|---|---|---|---|
| 3.1 Comparar la cámara virtual con futtraffic | No es una cámara virtual (pipeline por jugador para panorámica fija); prestar `autocal.py` (calibración sin clics) y `pancheck.py` (fijo frente a operador) | Su tracking en 128057: HOTA 0,38, por debajo del ByteTrack del leaderboard (0,42) | §2.3 |
| 3.2 Tracking fuera de la cámara virtual + homografía + mapa | Viable y la mejora de más valor de la rama panorámica: una homografía por mitad; diseño de 4 ventanas de 1024 + ByteTrack + TPS | TPS píxel→metros 1,3-1,9 m de mediana (p90 ~5 m); PnLCalib calibra el 34 % de los frames del Mallorca | §2.3 (3-5 d) |
| 3.3 No mergear la panorámica todavía | De acuerdo: rama nueva desde main y `git merge main` tras cada entrada | — | §2.3 |
| 3.4 Clips de 12-30 s con excepciones | Hecho el 2026-10-21: 12-30 s, gol ≤ 45 s contados desde el gol real, repeticiones solo tras gol | 5/19 clips en rango antes; 20/20 después, 8/8 goles | §2.2 y `docs/highlights/evaluacion.md` |
| 3.5 VLMs más grandes y «puntuar jugadas» | 25 trabajos verificados: ningún VLM puntúa jugadas mejor que las señales clásicas; el patrón que funciona es LLM sobre eventos ya extraídos. Experimento mínimo con Gemini (2-3 h, < 3 $) pendiente de tu decisión | SVHighlights: el mejor VLM+LLM acierta el primer highlight el 26,6 %; `is_goal` del 9B 4/5 goles y 8 falsos | §2.2, §4 |
| 3.6 Renders de SoccerTrack como datos para el T-DEED de TV | Hecho el 2026-10-21: afinar solo con renders especializa (Middlesbrough −11 pt en tiros, −14 en acciones, header 0/29) pero el estilo «cámara única sin zoom» transfiere → `SNB_tv1` solo mezclando EFL en cada lote o con backbone congelado | Mallorca, SHOT+GOAL en los 3 goles: 0,12 / 0,01 / 0,16 → 0,47 / 0,55 / 0,41 | §2.1 (SNB_tv1) |

## 4. Qué no hacer (vías agotadas, con cifra)

- Verificador VLM de tiros en cualquier variante: AUC tiro/centro 0,50-0,65 frente a 0,87 de T-DEED [estudio §2a-§5].
- V-JEPA2 sin recorte (31 % frente a 31-32 %) o como fuente de eventos (AP 34 %).
- Seguir ajustando la cámara L1 sola (70,2 y 70,9 frente a 70,7, ruido ±5) o recortes fijos (24-34 %).
- Mirar otra vez 128057, 132831, Stoke o Reading para ajustar (eval ya usado; la demo del 18-oct sobre 128057 ya contraviene
  la partición). Mallorca como evaluación (fijó `goal_audio_min_db` y las anclas).
- Bajar umbrales en juveniles (no hay señal); `auto_event_min_factor` < 1 (tiro 0,66 → 0,62); emitir card/kick-off/offside
  (F1 ≤ 0,35).
- Usar los 10 SN-v2 copiados para validar la fusión V-JEPA2 (están en su entrenamiento) ni como "limpios" para T-DEED
  (89 % de picos a ±0,15 s). Tratar `output/annotations/espanyol_damm_ball_actions_*.csv` como verdad (son el pipeline).
- `vlm_max_candidates` alto, `is_goal` del VLM o fusión sin celebración (8-9 falsos); `--force` en highlights (rehace todo).
- Afinados u Omni con la GPU compartida (3 OOM en octubre); publicador YouTube, PostgreSQL y Q&A ahora.
- Benchmark completo de futtraffic; comparar con cámaras de zoom variable.
- Reentrenar AdaSpot con RoI supervisada: con pesos congelados la RoI anotada queda 1-2 pt por debajo de la saliencia y no
  recupera los eventos que el selector deja fuera (§7.14). En la fusión de spotters: pesos por clase, un tercer modelo,
  un segundo T-DEED o la media geométrica (de ±0,5 a −4 pt, §7.15).
- AdaSpot-b original en el Mallorca (cámara baja tras cristal, sol): se apaga (probabilidad media de acción 0,005 frente a 0,05 en EFL;
  recall 3 %, §7.16). No generalizar a «amateur»: en el Espanyol responde (60 / 48) y la BatchNorm por vídeo o AdaSpot-s lo reflotan
  en parte (§7.17). Promediar sus curvas con T-DEED: sube el recall y hunde la precisión; combinar con pesos aprendidos.

## 5. Ramas

| Rama | Estado [M, 2026-10-20] | Decisión |
|---|---|---|
| `feat/highlights` | 1 commit propio (88e1cbd; ca27f22 ya en main por patch-id) | Mergear tras §2.2 (duración + validación + decisión VLM); a la vez el frontend (6c983af) |
| `feat/T-DEED` | 0 por delante; el código VLM se recupera con `git revert 6ceb32b` sin la rama | Tag `archive/` opcional y borrar |
| `feat/panorama-shots` | 0 por delante, mergeada | Borrar; el desarrollo nuevo va en `feat/panorama-pipeline` |
| `videoARM` | 0 por delante; vía agotada | Tag `archive/` y borrar |
| `VLLM` | 1 commit único (events_omni, 55 % en clips sesgados, 22 GB) | No mergear; tag `archive/` y borrar |
| `basketball` | 0 por delante. La carpeta `basketball/` salió de `main` el 2026-11-09 (ahora en `/media/dd3/ner-training/basketball_Sports-Classification`, con sus datasets y modelos) | Conservar la rama: es la copia versionada del código |

## 6. Riesgos transversales

- **GPU compartida**: `gpu_lock` no gobierna Ollama ni procesos ajenos; planificar qué entra cuando se libere (afinados,
  vLLM, análisis de SN-v2).
- **Evaluación contaminada**: todas las cifras de producción en TV son validación (`challenge2` entrenó con 6/7 EFL y
  preentrenó con SN-v2); solo `SoccerNetBall_test` se mide limpio; Mallorca/Espanyol ya tocados.
- **Dependencias**: Ollama ajeno (fallo silencioso → solo reglas), prtreid sin SHA, cachés T-DEED viejas (2-oct) que
  `ensure_scores` rehace en GPU bajo pasos "0 GPU", `labels_path.txt` del repo T-DEED sobrescrito hacia las etiquetas
  panorámicas.
- **GPL-3.0 de T-DEED**: `SNB_pano1` y cualquier `SNB_tv1` son derivados; decidir antes de distribuir.
- **Seguridad**: token en los remotos de los dos repos; salidas propiedad de root.
- **Confianza del usuario final**: no mostrar estadística por equipo con ~68 % de acierto ni faltas sin validar sin marcarlo.

## 7. Bitácora

Una línea por sesión. La entrada completa, con cifras y ficheros, está en `docs/archivo/hoja_de_ruta_bitacora.md`.

- **2026-10-19**: hoja de ruta inicial; hallazgos de partida (T-DEED ciego en juveniles, GT principal fuera de git).
- **2026-10-20**: segunda ronda sobre las ideas del usuario (§3); decisiones: `main` debe funcionar bien, la panorámica
  sigue en rama, clips de 12-30 s con excepciones.
- **2026-10-21**: carril B, semana 1 (lector del CSV, arnés único, GT en git, duración de clips, `foul` estimado) y
  experimento `SNB_pano1` en TV (§3.6).
- **2026-11-02**: modelo de SoccerHigh portado e integrado en highlights (`docs/highlights/soccerhigh.md`).
- **2026-11-06**: BoT-SORT + GMC + ReID OSNet sustituye a ByteTrack en `core/tracking.py` (59,4 HOTA).
- **2026-11-08**: estado del arte en tracking (`docs/estado_del_arte/tracking.md`).
- **2026-11-08**: tabla única de spotters (`docs/comparativa_benchmark.md` §7.11); el test de SN-v2 está limpio para T-DEED.
- **2026-11-09**: punto de trabajo P/R/FP y metraje nuevo PCBAS (§7.12); cabeza de 17 eventos de SN-v2 (§7.13).
- **2026-11-09**: limpieza del repo: basket fuera, docs y README partidos en resumen + detalle, `CLAUDE.md` nuevo, SoccerMaster sin lo que no se usa.
- **2026-11-09**: artículos de `docs/estado_del_arte/papers/` (T-DEED, AdaSpot, SoccerNet 2026) pasados a Markdown.
- **2026-11-09**: experimento de RoI anotada frente a saliencia en AdaSpot (§7.14 de la comparativa), rama `exp/adaspot-new-roi`; cola desatendida en marcha.
- **2026-11-11**: §7.14 cerrado (el recorte no es lo que frena a AdaSpot) y §7.15: anatomía de errores y fusión T-DEED + AdaSpot-b (SN-BAS test 62,5 → 64,0 de mAP; FOOTPASS 50,1 → 54,3 y F1 64,6 → 75,4).
- **2026-11-11**: anotación de la verdad desde el visor: el editor de clips corrige, borra y añade acciones y eventos sobre una copia revisada (`backend/…/review/analysis.json`) y exporta la hoja `tiempo,etiqueta,dorsal,equipo` de un tramo.
- **2026-11-12**: el editor atascaba el túnel SSH (38 MB de vídeo por apertura para las miniaturas): ahora las corta el backend (`/api/videos/{id}/thumbnail`, 40 KB por apertura) y la lista de acciones solo repinta la fila que cambia.
- **2026-11-12**: valoración de PAVE (ganador de PCBAS 2026) en `docs/estado_del_arte/pave_valoracion.md`: no replicable ni útil entero (su palanca es el estado del juego del dataset, no la visión); lo que se traslada es el filtro de acuerdo en la fusión y el estado del juego en la segunda etapa (2 pasos a 0 GPU propuestos en §2.1).
- **2026-11-13**: primera medida en verdad propia del dominio (Mallorca 2.ª parte, 721 filas del visor) y en Middlesbrough 0-20 min, T-DEED frente a AdaSpot (§7.16): producción 79 / 81 (umbral automático 0,27 ≈ óptimo 0,25) pero 2 % en lo añadido a mano y 30 % en tiros; AdaSpot-b se apaga (3 %) y la fusión queda descartada para amateur; `eval_gt_prf.py`; AdaSpot puntuable en CPU. Docs: `estado_del_arte/` (con `papers/`), `highlights/`, §3 archivado íntegro, baloncesto al archivo.
- **2026-11-14**: reto More than a Hack 2027 de Metrica (posesión H/A/D por fotograma con el balón ausente el 41 %, métrica spellF1 por tramos; entrega 17-11): investigación SOTA en `docs/investigacion/`, paquete `core/team_possession/` (EPTS, IDSSE, nuestro `tracks_2d.jsonl`, reglas, Viterbi, scorer oficial) y banco IDSSE degradado (§7.18): línea base 0,26, clasificador por fotograma con contexto + Viterbi **0,66**; transfiere a Metrica (0,58 frente a 0,43). Falta el partido del reto (inscripción) y probarlo en un partido nuestro. Todo en CPU; rama `exp/mtah-posesion`.
- **2026-11-14**: Espanyol 1.ª parte anotada (visor + hoja de 25-30 min fusionadas) y medida; AdaSpot probado en los dos juveniles (§7.17): -b se apaga en el Mallorca por el punto de vista de la cámara y responde en el Espanyol; BatchNorm recalculada por vídeo y AdaSpot-s lo reflotan en parte; donde responde recoge lo que producción no ve, pero la media simple pierde precisión → combinación aprendida (reabierta en §2.1). Pendiente: tramo anotado a ciegas.
- **2026-11-17**: estado del arte del procesado de cámara previo al análisis en `docs/investigacion/reports/Estado del arte procesado de cámara.md`: nadie ha medido el efecto de la cámara virtual, la restauración o la estabilización sobre el spotting amateur; lo medido favorece adaptar el modelo y garantizar la escala en píxeles, no restaurar la imagen; la caída a un tercio de Cabado et al. sale de un partido por dominio y la cámara única con operador profesional no pierde. Pendiente de decisión: qué experimento propio lanzar (entrada transformada frente a modelo afinado).
- **2026-11-26**: primera verdad anotada a ciegas (La Roca–Montmeló, 1.ª parte, 457 filas) y siete spotters medidos sobre ella (§7.19): todos empatan en F1 43-47 frente a 76-80 en los juveniles del visor, y fallan por confianza, no por instante ni por etiqueta. Resumen de todos los modelos en todos los conjuntos, con umbral óptimo y precisión / recall, en §7.20. Pendiente: revisar tres tramos sin anotar, fijar el papel de La Roca y Vandalia en la partición y decidir la prueba a 25 fps.
- **2026-11-28**: prioridades tras la migración: eventos (pro + amateur) y highlights; panorámica y MTAH aparcados. Rama `exp/eventos-amateur`; §0 reescrito con el plan por etapas. Vandalia–Colomera fijado como ajuste y La Roca como evaluación (§6 de la partición); goles de Vandalia localizados sin modelos con audio + saque de centro (`scripts/audio_goal_candidates.py`): 1 en la 1.ª parte y 5 en la 2.ª, que es la que anota el usuario. Medido sin GPU (§7.21): el umbral cruzado por minutos = oráculo dentro de un partido; el consenso de spotters solo vale con los 3 de acuerdo (81-85 % de precisión); `active_minutes` sobreestima el juego (50 frente a 30,5 min). Código: `--cv-minutes`/`--threshold-from`, `consensus_labels.py`, AdaBN en T-DEED (sin ejecutar). Descargas lanzadas: SN-BAS-2025 (hecho, enlazado en `england_efl/`) y SN-PCBAS-2026. GPU compartida y ocupada. Faltan aquí las cachés de La Roca.
- **2026-11-29**: hoja a ciegas de Vandalia 2.ª parte hecha (555 filas, 9 tiros, 4 goles: 76:29, 83:09, 88:31, 90:56; la 2.ª parte empieza ≈ 46:00). El audio solo recoge los 4 goles entre sus 8 primeros picos y ningún tiro sin gol (§7.22); la confirmación a ojo del saque de centro falló 3 de 6: tiene que ser geométrica. Sin GPU ni CPU libres (otro entrenamiento): script de puntuación de Vandalia con los 8 modelos listo para cuando se libere (`output/eventos_amateur/run_vandalia_scoring.sh`). FOOTPASS descargado entero (206 GB) y extrayéndose.
- **2026-11-30**: Vandalia y La Roca puntuadas aquí con 8 modelos (§7.23): producción gana en Vandalia (F1 55) pero su umbral no se traslada a La Roca (30) y está ciego a tiros en Vandalia; `SNB_pano1` los ve; AdaBN en T-DEED no ayuda. Diseñados el afinado (rama temporal + cabezas sobre rasgos congelados, ancla EFL, «ignorar») y la comparación de arquitecturas; siguiente: intercambio de bloques producción ↔ `SNB_pano1` (inferencia) para saber si los tiros están en la cabeza o en los rasgos. FOOTPASS es NC: no vale para el modelo comercial.

- **2026-12-01**: objetivo y plan nuevos en §0 (dos fases, TV primero); noche y día de GPU en `output/noche_1130/` (210 trabajos: cachés de FOOTPASS train 48 y val, EFL con 3 modelos, 20 vistas de SoccerTrack rehechas, análisis completos de Vandalia y La Roca); SoccerNet-v2 720p descargado entero desde un espejo de HF. §7.24: decisor de la fase 2 en FOOTPASS val 51 → 72 (umbral por clase +4, AdaSpot-b +11, aprendido +6 / +9 macro); contexto +1,8 y estado del juego sin balón +0,3 → la fase 2 toca techo, la palanca es la fase 1; techo del agente +8 macro / +14 tiro con ~260 consultas por partido. Entrada y bloqueo fuera del vocabulario.
- **2026-12-02/03**: fase 1 medida (§7.25): `SNB_tv1` gana en FOOTPASS y pierde en EFL; las variantes `b` y `c` (noche, `scripts/spotter_tv/cola_noche.sh`) no lo arreglan; la media con producción es el mejor detector de TV medido. Cachés de `SNB_tv1` en FOOTPASS train 14/48.
- **2026-12-04**: causa de la regresión en EFL encontrada y corregida (signo del desplazamiento del entrenador); `SNB_tv3` FOOTPASS 82,3 / Middlesbrough 86,3 (§7.25); el decisor (73-75) queda por debajo del detector con post-proceso estándar; decisiones del usuario registradas (sin SN-v2 ni cabeza SN; coste de cómputo irrelevante; afinar T-DEED y AdaSpot y promediar). §0 con tabla única. Amateur (§7.26): `SNB_tv3` mejor spotter suelto en Vandalia y La Roca; la media con producción gana con umbral trasladado en los 4 partidos. Cifra honesta FOOTPASS (`eval_prf --cv-games`): 82,3 / macro 6 clases 73,5 ≈ PAVE. Entrenador de AdaSpot escrito; `SNB_tv3L` y cola nocturna de AdaSpot en GPU.
- **2026-12-04 (noche) → 06**: cadena automática `cola_tv3L.sh` → `run_amateur_tv3L.sh` → `cola_adaspot.sh` terminada a las 04:12 del 05-12. `SNB_tv3L` (6 épocas) empata con `SNB_tv3` en TV (82,2 / 86,2; ganador `SNB_tv3`, §7.25) y en amateur (§7.26: Vandalia 57 vs 56, La Roca 48 vs 52 dentro del partido); 48 cachés de `SNB_tv3` en FOOTPASS train. AdaSpot-b afinado con la misma receta (§7.27): FOOTPASS val 72,9 → 76,4, 6 puntos bajo `SNB_tv3`; la fusión de los dos afinados no suma (82,2 / 84,2; pesos ajustados → AdaSpot 0) → la vía «promediar» queda medida y cerrada. Palanca de la fase 1: receta de datos (proporciones por fuente, muestreo), no épocas. Decisión del usuario (04-12): no afinar con amateur por ahora; todo modelo de TV se mide en los 4 GT amateur sin afinado amateur.
- **2026-12-06**: pregunta del usuario (vía a seguir; agente que repase el decisor para los tiros amateur). Medición en CPU (§7.28): Vandalia = ceguera de los modelos de TV (`SNB_tv3` 9/12 con SHOT < 0,05; producción y `SNB_tv3L` 12/12; solo `SNB_pano1` ve 5+4/12 a 42-119 candidatos/h), La Roca = confianza (`SNB_tv3` 8/11 con SHOT ≥ 0,05 pero gana en 3/11; producción a 0,10 recupera 8/11 con 15 candidatos); la clase tiro es inestable entre entrenamientos. Vía recomendada: (1) estudio en CPU del revisor sin VLM ajustado en FOOTPASS train y medido una vez en La Roca (listón: producción + AdaBN 70 / 64); (2) receta de datos de la fase 1 orientada a cámara y clases raras, con visto bueno de GPU y dos semillas; (3) anotar a ciegas solo tiros y goles en las mitades que faltan; (4) decisor encima del post-proceso con umbrales de train; (5) VLM solo como columna, si queda hueco. Fusión `SNB_tv3` + AdaSpot afinado medida (§7.27): no suma. **Giro del usuario (misma tarde)**: no entendió las seis opciones; propone razonar sobre el partido con las herramientas del pipeline (tracking + homografía → jugadores cerca del área; balón fuera → última acción = tiro). Medido en CPU (§7.29): la geometría separa (portero a 100 px del balón, juego a 9 m) pero la homografía solo es válida en el 6-24 % de los fotogramas amateur (0/12 tiros con posición en Vandalia) y el «fuera» de T-DEED dispara 3-10 veces de más; la regla tal cual ≤ 10 % de precisión. Como puerta, «portero cerca y (coge el balón o el balón desaparece)» da 10/12 tiros con 41 falsos/h en Vandalia. Siguiente: anotar «fuera de fondo» y «saque de puerta», detector de salida con el tracking, capa de reglas, calibración para cámaras amateur. **Noche**: detector de paradas junto a portería con tracking + posesión (`scripts/fase2/paradas.py`): parada a −3…+8 s de 11/12 y 10/11 tiros, 58 y 108 candidatos por parte con miniaturas para que el usuario anote «fuera de fondo» / «saque de puerta»; capa de reglas (`scripts/fase2/tiros_reglas.py`): en Vandalia (spotter ciego) 6-7/12 tiros al 33-42 % frente a 0-1 de la línea base; en La Roca no transfiere (3/11 al 13 %; allí bajar el umbral da 6/11 al 67-75 %) → red de seguridad con interruptor por partido o como características del decisor. Cola de GPU `cola_receta.sh` escrita (tres recetas × 2 semillas, segunda semilla de SNB_tv3, afinado limpio 200MF para el test oficial; ~16 h), pendiente de visto bueno. Pregunta del usuario sobre benchmarks: hoy no estamos medidos en el test oficial (nuestro afinado parte de pesos contaminados) y en PCBAS no somos comparables (sin jugador); lo sólido es +16 sobre el modelo público en FOOTPASS val. **Madrugada del 07**: el usuario no anota paradas ni fueras y rechaza reglas de umbral fijo → decisor aprendido sobre 98 señales del pipeline, dejando un partido fuera (§7.30): no gana al spotter (La Roca 7/10 al 15 % frente a 6/10 al 60 % de SHOT de producción con umbral aprendido); en Vandalia nada aprendido fuera funciona (2/10). Cierre de la vía «señales del pipeline para tiros» con estos datos; palanca = el spotter.
- **2026-12-06 (noche) → 07, sesión «arquitectura»**: radiografía de los spotters sobre las cachés (§7.30, `scripts/benchmark/radiografia.py`): en TV el fallo es umbral y ancla (96 % visto; FOOTPASS pases +125 ms), en amateur es detectar (det. F1 58-61, 290-500 FP/h) y no clasificar (88-92 %); AdaSpot se apaga por BatchNorm, no por la RoI; `SNB_pano1` va 0,24 s adelantado. Arquitectura (§7.31, `scripts/arquitectura/`): X3D-M con la parte temporal de T-DEED frente al control RegNetY de ImageNet, colas `cola_arq.sh` y `cola_arq2.sh` (variante con tallo a 25 fps) en las dos GPU toda la noche.
- **2026-12-09**: GPU libres y comprobadas → lo pendiente lanzado en cadena (`scripts/spotter_tv/cola_0912.sh`, ~39 h): receta de datos (3 recetas × 2 semillas), `SNB_tv3_s1`, afinado limpio 200MF para el test oficial y `SNB_tv3_anc` con las anclas medidas en §7.30 (`build_labels.py --anchors 7.30 --out`, `SPOTTER_TV_LABELS`); después arquitectura X3D-M + control (relanzada: el 06-12 cayó la GPU 0) y su variante a 25 fps. Resultados en `output/spotter_tv/eval/` y `output/arquitectura/eval/`; fichas 7.31 y 7.32 pendientes.
- **2026-12-09**: balance amateur en llano para el usuario (La Roca: `SNB_tv3` gana al original salvo en tiros; juveniles no comparan limpio; Vandalia = cámara más difícil, sus tiros no condicionan). Informe Word recopilatorio de P / R / F1 y umbral de 6 spotters × 8 conjuntos (`scripts/benchmark/informe_metricas_docx.py` → `output/informes/`). GPU libre; cola de arquitectura sin relanzar.
- **2026-12-10 (noche) → 11**: X3D-M a 25 fps peor en TV que a 12,5 (63,5 / 70,7; §7.31 cerrada); estudio de PAVE y banco de 24
  ensembles + fondo 0,05 (§7.33): nada sale del ruido en TV (mejor 86,9 / 82,5 frente a 86,3 / 82,3); en amateur el umbral que viaja
  mejora (La Roca con umbral de Vandalia 44 → 49-51) y el tiro por máximo une spotters (8 / 11 al 50 %). Tres vías cerradas (receta,
  arquitectura, PAVE): `SNB_tv3` sigue siendo el modelo de TV y pasa a producción (paso 7) con tiro al máximo; vías nuevas: `SNB_pano1`
  en la unión de tiros, cámara virtual en La Roca, datos amateur desde el editor de eventos; estudio de homografía y velocidades en el frontend.
- **2026-12-11 (tarde)**: `SNB_pano1` en la unión de tiros no entra (§7.33); cámara virtual cerrada sin GPU (las cámaras amateur ya
  siguen el balón, §7.34 §1); homografía amateur medida (6-10 % de fotogramas, 54 % de H falsas en La Roca) y arreglada en parte con anclas
  fiables + propagación por movimiento de cámara (10 % → 34 % de cobertura, 1-2 m de error a ≤ 5 s); velocidades y distancias por jugador en
  pipeline, backend y frontend (capas Speed y Minimap; §7.34). Vía abierta: cámara fija + calibración manual por mitad.
- **2026-12-12**: `SNB_tv3` medido en Stoke + Reading (90,0, a la par que producción, no limpio) y SoccerTrack v2 (70,0, el mejor; tiro 49
  frente a 23); informe de métricas regenerado con fecha 12-12 (§7.30 §4b).
- **2026-12-12**: `AdaSpot_big_tv1` medido en amateur (§7.35): ya no está ciego (La Roca válida 18 → 45 = `SNB_tv3`). Cola `scripts/spotter_tv/cola_adaspot2.sh` lanzada el sábado a las 22:43 (aprobada): afinados -s, -b con `--radi 2` y -b con SoccerNet-v2 (validación sin SN-v2, opción nueva `--val-sources`).
- **2026-12-13**: cola de AdaSpot terminada (§7.35): -s, `--radi 2` y + SoccerNet-v2 no superan a `SNB_tv3` (La Roca 48 con AdaBN frente a 44, dentro del ruido; Vandalia 53 frente a 56; TV a 5-14); vía «entrenar AdaSpot» cerrada; AdaSpot afinado + AdaBN queda como segunda opinión en amateur.
