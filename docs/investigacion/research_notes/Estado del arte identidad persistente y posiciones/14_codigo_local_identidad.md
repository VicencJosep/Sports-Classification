# 14 — Código local de identidad: módulos de SoccerFactory, cabezas de dorsal y rol, y volcado por detección (2026-12-24)

Encargo sin web: lectura del código local y pruebas en CPU dentro del contenedor (`CUDA_VISIBLE_DEVICES` vacío; la GPU
no se tocó). Rama `exp/camara-amateur`, commit `2ce6b19`. Completa a `R1_tracking_identidad.md` y a
`R3_banco_medida.md` sin repetirlas; lo que corrige de ellas y de las notas 04, 11 y 13 está en §8.

Marcas: **[C]** código leído (`fichero:línea`), **[M]** medido ahora, **[S]** nota previa sin reabrir la fuente,
**[I]** inferencia mía. Rutas relativas a la raíz del repositorio; `SG/` = `Soccer_Master/sn-gamestate/sn_gamestate/`,
`TL/` = `Soccer_Master/tracklab/`, `SM/` = `Soccer_Master/SoccerMaster/`, `UL/` =
`/opt/venv/lib/python3.12/site-packages/ultralytics/trackers/` (dentro del contenedor; ultralytics 8.4.211).

Pruebas [M]: siete guiones cortos (`g0`-`g3`, `h1`-`h3`), con sus registros y salidas en `output/plan_identidad/`
(§6). La principal (`h1`) pasa 30 fotogramas a paso 2 (7500-7558, 2,4 s de la cámara principal) de
`datasets/partidos_tv/mallorca_barcelona_juvenil_j28.mp4` (1280×720, 25 fps) por SoccerMaster, BoT-SORT y OSNet
**reales**, con un prototipo del volcado y de su relectura.

**Límites**: es un solo plano de 2,4 s, sin verdad de terreno y en CPU con float32 (la pasada real va en GPU con
float16). Las cifras de las cabezas describen **cómo se comportan**, no si aciertan. Los tamaños por partido salen de
multiplicar los cocientes de ese plano por el recuento de R1 (1,1 M de detecciones emitidas por partido a paso 2) [S].

## 0. Lo esencial

1. **Los módulos de SoccerFactory no se reutilizan: se reescriben.** No se importan con Python 3.12 y pandas 3 [M], el
   voto de dorsal falla al ejecutarse [M], ninguno comprueba equipo, rol, distancia ni duración del hueco [C, M], la
   fusión por dorsal es todo o nada, la fusión por ReID es un bucle de coste ≈ n^2,5 [M] y el origen es GPL-3.0 [S].
   Son 30-90 líneas cada uno: lo aprovechable son las reglas, no el código (§1).
2. **La cabeza de dorsal está entrenada con focal sigmoide, no con softmax** [C]. La probabilidad correcta es la
   sigmoide por clase. Medido: cuando gana un número, su sigmoide vale 0,20-0,48 y su softmax 0,07-0,23; solo el 6,8 %
   de las detecciones firmes lleva número, y la cabeza holística y las de dígitos **discrepan en el 40 % de esas
   lecturas**, casi siempre en la decena (9 frente a 19) [M] (§2).
3. **Todos los logits de atributos son una función lineal exacta del token de 256** que el modelo ya devuelve
   (`out["outputs"]`) [C, M]. Guardar el token (512 B) permite regenerar los 129 logits y entrenar cabezas nuevas en
   CPU con las etiquetas de la reserva de desarrollo (§2.5).
4. **La detección no depende de los otros fotogramas del clip ni de las 8 capas temporales**: la salida de un
   fotograma suelto por las 16 capas espaciales coincide con la del forward completo de 30 fotogramas a menos de
   3·10⁻⁶ [M]. En CPU ese camino corto cuesta la mitad (2,01 frente a 4,10 s por fotograma) [M]. Falta comprobarlo en
   GPU, pero puede dejar el paso 1 al precio actual del paso 2 (§3.10).
5. **Volcado**: ~1,8 kB por detección con score ≥ 0,1 (token, logits, OSNet, `tracker_id`) → **2,9 GB por partido a
   paso 2 y 5,8 GB a paso 1**, más 0,5-1 GB de embeddings de equipo [I sobre M]. El enganche cabe en un parámetro
   opcional: con él activado `tracks.jsonl` sale idéntico [M], y BoT-SORT se **repite desde el volcado, sin vídeo ni
   GPU, con salida idéntica a 2,5 ms por fotograma** [M] (§3).
6. **Evaluador**: HOTA, CLEAR e IDF1 se calculan aquí con `eval_mot._load_metrics` [M]; lo que falta en `mint2` son
   los datos. Un IDF1 propio de 20 líneas da exactamente lo mismo [M]. TrackEval no avisa si un id se repite en un
   fotograma (el caso que crea un cosido erróneo) y `build_data` es cuadrático (§5).

## 1. Módulos de SoccerFactory (`SG/`)

### 1.1 Qué hace cada uno [C]

| Módulo (fichero, líneas) | Entrada → salida | Algoritmo |
|---|---|---|
| `VotingTrackletJerseyNumber`, `jersey/voting_tracklet_jn_api.py` (34) | `track_id`, `jersey_number`, `jn_confidence` → `jn_tracklet` (`:14-15`) | Por `track_id`, el valor con mayor **suma de confianzas** (`:30`; `TL/tracklab/utils/attribute_voting.py`, 17 líneas). Ningún YAML lo usa |
| `MajorityVoteTrackletFilter`, `tracklet_agg/majority_vote_filter_api.py` (86) | `{attr}_detection`, `{attr}_confidence` → `{attr}`, con `attr` ∈ `jersey_number`, `role` (`:25-33`) | Dorsal: descarta la lectura *i* si en la ventana *i*−1…*i*+1 hay menos de **2** valores iguales al suyo (`:55-64`) y vota por suma de confianzas lo que queda (`:76`). Rol: voto ponderado sin filtro (`:82`) |
| `ConcatTrackletsByJN`, `concat_tracklets_by_jn/concat_tracklets_by_jn_api.py` (91) | `track_id`, `jersey_number` y, sin declararlo, `image_id` → `track_id` (`:25-26`) | Moda del dorsal por tracklet (`:41-50`). Por cada dorsal: si **algún** par de tracklets comparte un `image_id`, no funde ninguno; si no, los funde todos (`:60-80`). Renumera todos los ids desde 1 (`:58`, `:83-89`) |
| `ConcatTrackletsByReid`, `concat_tracklets_by_reid/concat_tracklets_by_reid_api.py` (90) | `track_id`, `embeddings` e `image_id` → `track_id` (`:21-22`) | Embedding medio por tracklet (`:37`). Bucle: matriz de coseno completa (`:49`), lista de pares ordenada (`:60`), funde el primer par con distancia ≤ umbral e imágenes disjuntas (`:63-82`, media ponderada por nº de imágenes) y vuelve a empezar. Para cuando la menor distancia supera el umbral (`:64-66`). Umbral 0,05 (`:24`); 0,1 en los ejemplos (`configs/gsr_step_3_example.yaml:72`) |
| `TrackletTeamClustering`, `team/tracklet_team_clustering_api.py` (55) | `track_id`, `embeddings`, `role` → `team_cluster` (`:19-20`) | Solo `role == "player"` (`:28`), media por tracklet (`:35`), `KMeans(2, random_state=0)` (`:49`), `merge` por `track_id` (`:53`). Es lo mismo que nuestro `TeamClusterer` (`core/classification.py:423-498`) |
| `QWEN2_5VL_OCR_BATCH`, `jersey/qwen2_5vl_ocr_api.py` (142) | `bbox_ltwh` y, opcional, `legibility_score` → `jersey_number_detection`, `jersey_number_confidence` (`:21-22`, `:34-37`) | Recorte → Qwen2.5-VL-7B con una instrucción fija («si está de espaldas, da el dorsal; si no, "No"», `:51`), respuesta voraz de hasta 128 tokens (`:55`, `:123`); el dorsal es la concatenación de **todos** los dígitos de la respuesta (`:83`). **Confianza binaria**: 1,0 si hay número, 0,0 si no (`:134`) |
| `QWEN2_5VL_JN_AND_ROLE_BATCH`, `jersey_and_role/qwen2_5vl_jn_and_role_api.py` (214) | igual, más `role_detection`, `role_confidence` | El paso de dorsal anterior y otro de rol con la imagen entera y el recorte; confianza también binaria |

Orden del pipeline de ejemplo (`configs/gsr_step_3_example.yaml:33-47`): … legibilidad → dorsal → rol →
`remove_outside` → voto → fusión por dorsal → fusión por ReID → voto → equipo → lado. **El equipo se calcula después de
las dos fusiones**: aunque quisieran, no podrían comprobarlo. El ejemplo usa Qwen2.5-VL-7B para el dorsal y un
Qwen2.5-VL-**72B** para el rol (`:70-71`).

### 1.2 Lo que comprueban y lo que no [C, confirmado en §1.3]

| | Solape temporal | Equipo | Rol | Distancia o velocidad | Duración del hueco | Orden temporal |
|---|---|---|---|---|---|---|
| Voto con filtro | — | — | — | — | no (dos lecturas «contiguas» pueden estar a minutos) | usa el orden de filas, no `image_id` |
| Fusión por dorsal | sí (todo o nada) | no | no | no | no | — |
| Fusión por ReID | sí (por par) | no | no | no | no | — |

### 1.3 Comportamiento medido con tablas sintéticas [M] (`g2_funcional.py`, pandas 3.1.1)

| Caso | Resultado |
|---|---|
| `MajorityVoteTrackletFilter.process` tal cual | **Falla**: `TypeError: Invalid value '['7', '7']' for dtype 'float64'`. Crea la columna con `np.nan` (`:38`) y luego le asigna cadenas. Lo de abajo se midió forzando columnas de tipo objeto |
| Lecturas 7, 7, –, 7 | 7 |
| 7, –, 7, –, 7 (tres iguales, nunca contiguas) | sin dorsal |
| Una sola lectura / dos contiguas | sin dorsal / vale |
| 10, 10, 1, 1, 1 | 1 (no hay preferencia por dos dígitos) |
| Las mismas filas barajadas | cambia el resultado (de 7 a sin dorsal) |
| Varias instancias del módulo | `input_columns` es una lista de clase y crece con cada una (32 entradas; `:25-33`) |
| Fusión por dorsal: mismo número, equipos distintos, sin solape | fundidos |
| … tres tracklets con el 7, dos de ellos solapados | no funde ninguno, tampoco el tercero con el que sí era compatible |
| … hueco de 10⁶ fotogramas | fundidos |
| … 10 filas sin `track_id` | reciben todas un mismo id nuevo |
| Fusión por ReID: misma apariencia; dorsal, equipo y rol distintos; sin solape | fundidos con 0,05 y con 0,1 |
| … coste | 110 tracklets 1,1 s; 220, 3,2 s; 440, 18,3 s: exponente ≈ 2,5. Con los 3 000-3 500 tracklets de una parte (BRIEF: 122-153 fragmentos por jugador) serían de 40 min a más de 1,5 h por parte [I] |
| `TrackletTeamClustering` | agrupa 38 de 40 tracklets (los árbitros quedan sin equipo) y **no conserva el índice** del DataFrame (`:53`) |
| `VotingTrackletJerseyNumber` | una lectura de confianza 0,9 gana a dos de 0,4 |

### 1.4 ¿Se pueden importar? [M] (`g1_imports.py`; Python 3.12.3, pandas 3.1.1)

- **Tal cual, ninguno.** Todos caen en `TL/tracklab/datastruct/tracking_dataset.py:26`
  (`image_gt: pd.DataFrame = pd.DataFrame(...)` en un `dataclass`): `ValueError: mutable default … use
  default_factory`. Solo `tracklab.utils.attribute_voting` se importa sin tocar nada.
- Con `tracklab.datastruct` sustituido por un módulo vacío: se importan el voto simple, el equipo, el lado y
  `remove_outside`. El voto con filtro y las dos fusiones piden además `mim` (openmim), por un
  `from tracklab.utils.openmmlab import get_checkpoint` que no usan.
- Los dos módulos de Qwen piden `qwen_vl_utils` (no instalado), cargan con `attn_implementation="flash_attention_2"`
  (`qwen2_5vl_ocr_api.py:42`; `flash_attn` tampoco está) y necesitan unos pesos que no tenemos.
- No instalados: `tracklab`, `hydra`, `omegaconf`, `mim`, `qwen_vl_utils`, `flash_attn`, `trackeval`, `sn-trackeval`,
  `motmetrics`, `pyarrow`, `zarr`. Sí: numpy 2.5.4, pandas 3.1.1, scipy 1.18.1, scikit-learn 1.9.1, h5py 3.16.0,
  lap 0.5.14, polars 2.1.0.

### 1.5 Licencia y cabeceras

- Ninguno de los siete ficheros lleva cabecera de licencia y `Soccer_Master/sn-gamestate/` no tiene `LICENSE` [C].
  El origen (sn-gamestate) es GPL-3.0 [S, nota 12]; `TL/LICENSE` es MIT [C].
- Nuestro repositorio no versiona nada de eso: `.gitignore:39` ignora `Soccer_Master/*` y solo hay tres ficheros
  seguidos, los tres de `SM/` [M `git ls-files`, `git check-ignore -v`]. Copiar código de `SG/` a `core/` metería
  GPL-3.0 en el repositorio; reescribir las reglas descritas arriba, no.

### 1.6 Veredicto

| Pieza | Qué hacer |
|---|---|
| Voto ponderado por confianza (17 líneas) | Reescribir. Con los logits completos el voto pasa a ser una suma de evidencia por número (§2), no un recuento de argmax |
| Filtro «2 de 3» | Mantener la idea (exigir persistencia), pero sobre fotogramas ordenados y con un hueco máximo |
| Fusión por dorsal | Reescribir con equipo, rol, viabilidad espacial y fusión por pares (no todo o nada). Un dorsal mal leído en un tracklet largo bloquea hoy a todos los demás de ese número |
| Fusión por ReID | Reescribir como agrupamiento con restricciones (no enlazar si hay solape, si el equipo difiere o si los dorsales votados chocan) y con coste n² log n |
| Módulos de Qwen | No sirven aquí: dependencias y pesos ausentes, confianza binaria. Un segundo lector sería un trabajo de GPU aparte sobre recortes guardados (§3.8) |

## 2. Cabezas de dorsal y de rol de SoccerMaster

### 2.1 Arquitectura y entrenamiento [C]

- Backbone SigLIP2-large de 24 capas y cabeza Deformable-DETR con 300 consultas, **una** capa de decodificador y
  dimensión 256 (`SM/configs/default.yaml`: `DETR_NUM_QUERIES: 300`, `DETR_DEC_LAYERS: 1` en `:161`,
  `DETR_HIDDEN_DIM: 256`, `DETR_DETECT_BALL: False` en `:141`).
- Cada cabeza de atributo es un `nn.Linear(256, n)` sobre el estado oculto de la consulta
  (`SM/models/deformable_detr/deformable_detr.py:43-170`, aplicadas en `:246-256`): persona (1), rol (6), dorsal
  holístico (101), decena (10), unidad (11). El checkpoint de 6,0 MB tiene esas formas y los sesgos siguen cerca de
  su valor inicial −log 99 = −4,60 [M `g0_ckpt_heads.py`]. `out["outputs"]` es ese estado oculto, `[1, T, 300, 256]`
  (`:318-319`).
- Clases (`SM/data/soccernet_gsr_detection.py:21-28`): rol = balón 0, portero 1, otro 2, jugador 3, árbitro 4,
  ninguno 5; dorsal = «0»…«99» → 0…99 y **100 = nulo**; decena = «1»…«9» → 0…8 y 9 = ninguna; unidad = «0»…«9» →
  0…9 y 10 = ninguna.
- Objetivo de entrenamiento (`:238-255`): el dorsal anotado **solo si la legibilidad precalculada del recorte supera
  0,5**; si no, nulo. Un dígito → unidad = dígito y decena = ninguna; dos → decena y unidad; nulo → ambas ninguna.
  La clase 100 significa por tanto «persona cuyo dorsal no se lee en este fotograma», no «persona sin dorsal».
- Pérdida (`deformable_detr.py:446-572`, con `ENABLE_SOFTMAX_FOCAL_LOSS: False` en `default.yaml:177`, que
  `pretrain.yaml` no cambia): **focal sigmoide sobre las 300 consultas**, con objetivo one-hot solo en las emparejadas
  y todo ceros en las demás (`:564-566`). Cada salida es un clasificador binario independiente de «esta consulta es
  una persona **y** su dorsal es *k*». Lo mismo para rol y dígitos.
- Inferencia (`PostProcess.forward`, `:958-1016`): `sigmoid` del logit de persona, las 100 mejores de 300, y para
  rol, dorsal, decena y unidad un `argmax` de los logits crudos, cada uno por su lado. `_to_sv`
  (`core/tracking.py:471-505`) se queda con score ≥ 0,1 y **solo lee el argmax holístico**; los logits y las dos
  cabezas de dígito mueren ahí.

### 2.2 Qué probabilidad es la correcta

- **σ(z_k) ≈ P(persona ∧ atributo = k)**: sigmoide, por clase, conjunta con «es persona» [I sobre C]. La suma sobre
  clases se comporta como un score de persona, no vale 1 por construcción, y en una consulta de fondo todas las clases
  valen ≈ 0. El softmax da el mismo argmax pero no es lo que se entrenó: reparte masa 1 también en el fondo y cambia
  la escala (§2.3).
- La focal con γ = 2 deja de empujar los positivos ya fáciles, así que las sigmoides quedan bajas [I]; el número que
  gana vale 0,31 de mediana [M]. Hay que **calibrarlas en la reserva de desarrollo** (una temperatura por cabeza)
  antes de usarlas como confianza, y cualquier umbral debe ir en escala sigmoide.

### 2.3 Medido en el plano [M] (`h2_stats.py`; 853 detecciones con score ≥ 0,1, 591 con ≥ 0,25)

| Medida | Valor |
|---|---|
| Suma de las 6 sigmoides de rol (score ≥ 0,25), p5 / p50 / p95 | 0,90 / 0,97 / 1,02; correlación con el score 0,97 |
| Suma de las 101 sigmoides de dorsal (score ≥ 0,25), p5 / p50 / p95 | 0,99 / 1,32 / 3,72; correlación con el score 0,60 |
| Las mismas sumas en 7 383 consultas de fondo (score < 0,05) | rol: p50 0,02, máx. 0,12; dorsal: p50 0,06, máx. 0,48 |
| Sigmoide del nulo (score ≥ 0,25), p25 / p50 / p75 | 0,68 / 0,82 / 0,88 (softmax: 0,73 / 0,90 / 0,95) |
| Detecciones en las que gana un número | 42 de 853 (4,9 %); 40 de 591 con score ≥ 0,25 (**6,8 %**) |
| Cuando gana un número, p5 / p50 / p95 | sigmoide del número 0,20 / 0,31 / 0,48; **softmax del mismo 0,07 / 0,11 / 0,23**; sigmoide del nulo 0,05 / 0,16 / 0,26 |
| Cuando gana el nulo (811): mejor sigmoide de un número | p50 0,019, p90 0,072, p99 0,23; **125 con algún número > 0,05** y 21 con > 0,2 |
| Números distintos leídos en 2,4 s | 13 en 42 lecturas (el 3, 12 veces; el 10, 7; el 7 y el 9, 5; el 15, 3; ocho más, 1 o 2) |
| Masa de sigmoide de números fuera de los 3 mejores (744 candidatas) | p50 0,39; p99 3,2; máx. 4,0 |
| Rol: sigmoide del ganador (score ≥ 0,25), p5 / p50 / p95 | 0,37 / 0,71 / 0,89 (softmax 0,43 / 0,89 / 0,99); la segunda supera 0,2 en 185 de 591 |
| Rol por argmax, score ≥ 0,25 / entre 0,1 y 0,25 | jugador 542, árbitro 45, otro 4 / jugador 172, **árbitro 86**, otro 4 |
| Dígitos coherentes con la holística | 96,8 % del total; 98,8 % cuando la holística da nulo; **59,5 % (25 de 42) cuando da número** |
| Desacuerdos | los dígitos dan número y la holística nulo, 10; al revés, 1; ambos dan número distinto, 16 |
| Ejemplos (holística → número que forman los dígitos) | 9 → 19; 5 → 15; 7 → 17; 20 → 10; 15 → 10; 26 → 24; 14 → 18; 26 → 6 |

Lectura:

- La suma de rol sigue al score con correlación 0,97 y vale ≈ 0 en el fondo: confirma la semántica sigmoide conjunta.
  La de dorsal pasa de 1 porque, cuando ve un número y duda, reparte masa entre muchos (hasta 4 unidades fuera de los
  3 mejores).
- Un umbral de confianza de 0,5 tiraría las lecturas con número: su softmax no pasa de 0,23 en ninguna de las 42, y
  en escala sigmoide solo 1 de 42 lo supera (máximo 0,50).
- Hay tres veces más lecturas «blandas» (125 con un número por encima de 0,05 aunque gane el nulo) que «duras» (42).
  Sin verdad no sé si son señal o ruido; solo se puede decidir si se guardan los logits.
- 13 números distintos en 2,4 s de un plano con una veintena de jugadores: por fotograma la lectura es ruidosa.
- El rol dudoso es frecuente (segunda sigmoide > 0,2 en el 31 %) y las detecciones de score bajo se van a «árbitro»
  (33 % frente a 7,6 %): el rol de tracklet debe votarse con los valores blandos y ponderado por score.

### 2.4 Holística y dígitos: no se combinan en ningún sitio

- `PostProcess` devuelve tres argmax separados, `_to_sv` solo lee el holístico, `DetectionMetrics`
  (`deformable_detr.py:1580-1613`) evalúa cada cabeza por su cuenta y `SM/infer_mp4.py` solo usa la holística [C].
- Propuesta [I]. Con p_d(k) = σ(zd_k) / Σσ(zd) y p_u(k) = σ(zu_k) / Σσ(zu), la probabilidad factorizada de un número
  es p_dig(n) = p_d(d(n)) · p_u(n mod 10), con d(n) = «ninguna» si n < 10 y ⌊n/10⌋ si no; el nulo es
  (ninguna, ninguna). Tres usos:
  1. **Veto**: si las dos vías discrepan (aquí el 40 % de las lecturas con número, casi siempre uno frente a dos
     dígitos) la lectura no vota en firme.
  2. **Evidencia parcial**: una unidad clara con la decena dudosa apoya a todos los dorsales de la plantilla que
     acaban en ese dígito, algo que el argmax holístico no puede expresar.
  3. **Mezcla**: e(n) ∝ p_hol(n)^a · p_dig(n)^(1−a), con *a* ajustado en la reserva de desarrollo.
- En el plano las dos estimaciones del número ganador correlacionan 0,85 [M]. Cuál acierta cuando discrepan no se
  puede saber sin verdad de terreno.

### 2.5 Qué guardar por detección

- **Los logits crudos en float16 de las cuatro cabezas de atributo (128 valores, 256 B) y el token (256 valores,
  512 B).** Ni probabilidades ni top-k:
  - La normalización y la temperatura se decidirán después con datos; los logits no comprometen ninguna.
  - El top-k con p_nulo ahorra unos 185 B por detección (un 10 % del volcado) y tira justo la incertidumbre
    estructurada que hace falta para acumular evidencia débil y cruzarla con la plantilla.
  - Con el token todos los logits se recalculan: `W·token + b` reproduce los del modelo con error 0 en float32 y
    ≤ 1,3·10⁻³ con el token en float16, con el mismo argmax en las 9 000 consultas [M]. Si el disco aprieta, basta el
    token y el checkpoint de 6 MB.
  - El token es además un vector de apariencia gratuito, y con él se puede ajustar en CPU una cabeza de dorsal nueva
    sobre las etiquetas de la reserva de desarrollo, sin volver a la GPU [I]. Si sirve como ReID no está medido.
- Rol: los 6 logits (12 B). Score de persona: el `confidence` actual (float32).

## 3. Volcado por detección para una sola pasada de GPU

En esta sección las líneas sin fichero (`:538`, `:781`…) son de `core/tracking.py`.

### 3.1 Qué existe y dónde muere [C]

| Dato | Dónde está | Qué pasa hoy |
|---|---|---|
| Logits de rol, dorsal, decena y unidad; token | `det[...]`, `core/tracking.py:439-449` | `_postprocess` los reduce a argmax (`:454`) y `_to_sv` filtra por score (`:473`) |
| Índice de consulta de cada caja | `results[i]["topk_boxes"]` (`deformable_detr.py:991`) | no se lee |
| Detecciones con score ≥ 0,1 que no llegan a `tracks.jsonl` | `_filter_persons` (`:1093-1102`), NMS (`:769-770`), BoT-SORT | se pierden: área < 300 px², duplicados, puntuación baja sin emparejar y la primera caja de cada track nuevo (solo se emiten los `is_activated`, `UL/byte_tracker.py:512-514`; un track nuevo nace activado solo en el primer fotograma, `:111-112`) |
| Embedding OSNet de cada candidata | `_EmbedderEncoder.__call__` (`:634-649`) → `BOTrack.curr_feat` | vive dentro del tracker |
| Afín de la GMC | `warp`, local en `UL/byte_tracker.py:375-386` | se descarta; los inliers de RANSAC ni se piden (`UL/utils/gmc.py:288-332`) |
| Embedding PRTReID por recorte | `core/classification.py:624-633` | se acumula suma y cuenta por `tracker_id`; visibilidad, máscaras y rol del modelo se tiran (`:297-299`) |

### 3.2 Esquema

Una fila por **consulta con score ≥ 0,1** (el umbral de `_to_sv` y el umbral bajo de BoT-SORT), llegue o no a
emitirse. La clave es `(frame_idx, query_idx)`.

**`det`** (≈ 28 filas por fotograma procesado en el plano):

| Campo | Tipo | Forma | B | Nota |
|---|---|---|---|---|
| `frame_idx` | int32 | [N] | 4 | el mismo índice que en `tracks.jsonl` |
| `query_idx` | int16 | [N] | 2 | 0…299 |
| `xyxy` | float32 | [N, 4] | 16 | píxeles del fotograma original, la misma caja que se emite |
| `conf` | float32 | [N] | 4 | sigmoide del logit de persona; en float32 para que la repetición sea exacta |
| `flags` | uint8 | [N] | 1 | bit 0 pasa `_filter_persons`; bit 1 sobrevive a la NMS (candidata); bit 2 emitida |
| `tracker_id` | int32 | [N] | 4 | −1 si no se emite |
| `role_logits` | float16 | [N, 6] | 12 | |
| `jn_logits` | float16 | [N, 101] | 202 | |
| `dh_logits`, `dt_logits` | float16 | [N, 10], [N, 11] | 42 | |
| `token` | float16 | [N, 256] | 512 | |
| `reid` | float16 | [N, 512] | 1 024 | OSNet normalizado (el `curr_feat` del tracker); ceros si no es candidata |
| `reid_norm` | float16 | [N] | 2 | norma del vector crudo; 0 = sin rasgo |
| **Total** | | | **1 825** | el prototipo midió 1 829 B por candidata [M] |

**`weak`** (opcional, ≈ 25 filas por fotograma): consultas con 0,05 ≤ score < 0,1, solo `frame_idx`, `query_idx`,
`xyxy` y `conf` (26 B). Es el seguro barato por si una detección débil ayuda a rellenar un hueco. Por debajo de 0,05
no compensa (124 consultas por fotograma con ≥ 0,02, más que el tope de 100 de `PostProcess`) [M].

**`frame`** (una fila por fotograma procesado, 40 B):

| Campo | Tipo | Forma | Nota |
|---|---|---|---|
| `frame_idx` | int32 | [F] | |
| `warp` | float32 | [F, 2, 3] | afín de la GMC del fotograma procesado anterior a este; identidad en el primero |
| `n_det`, `n_cand`, `n_emit` | uint16 | [F] | para comprobar la coherencia al leer |
| `diff` | float32 | [F] | diferencia media de gris a 64×36 con el anterior: detector de corte de plano casi gratis |

**`team`** (opcional, del paso de equipos): `frame_idx` int32, `tracker_id` int32, `emb` float16 [K, 256] y la
visibilidad que hoy se tira (float16). `(frame_idx, tracker_id)` es clave porque un id sale una vez por fotograma.

**`manifest.json`**: versión del esquema; vídeo (ruta, tamaño, fps, ancho, alto, nº de fotogramas); paso; umbrales
(score 0,1; alto 0,25 y bajo 0,1 de BoT-SORT; NMS 0,7; área mínima 300; `lost_track_buffer`); `fp16`; nombres y
tamaños de los checkpoints; mapas de clases de §2.1; commit del repo; lista de partes con sus rangos de fotogramas.

Los datos por fotograma de calibración (nota 13 §1.3) van en su propio fichero con el mismo `frame_idx`.

### 3.3 Tamaño por partido

Supuestos: 1,1 M de detecciones emitidas por partido a paso 2 [S, R1]; en el plano, 1,44 detecciones con score ≥ 0,1
y 1,26 candidatas por cada emitida [M] (853 / 744 / 592).

| | Paso 2 | Paso 1 |
|---|---|---|
| Filas de `det` | 1,58 M | 3,17 M |
| `det` completo, sin comprimir | **2,9 GB** | **5,8 GB** |
| … con gzip-4 y shuffle (−24 % medido) | 2,2 GB | 4,4 GB |
| … sin `reid` | 1,3 GB | 2,5 GB |
| `weak` | 0,05 GB | 0,09 GB |
| `frame` | 3 MB | 6 MB |
| `team` (float16, todas las detecciones de jugador) | 0,5 GB | 1,0 GB |
| Recortes JPEG q95 de todas las emitidas (a 720p) | 1,9 GB | 3,9 GB |
| Recortes solo con indicio de número (≈ 20 %) | 0,4 GB | 0,8 GB |

Nueve partidos (3 de val y 6 de reserva) con `det` y `team`: unos 31 GB a paso 2 y 61 GB a paso 1 [I]. En `mint2`
quedan 294 GB libres en `/media/ugiat/dd2`, al 92 % [M]; el disco del servidor principal no lo he mirado. Los cocientes
vienen de un plano: el error puede ser del ±30 %.

### 3.4 Formato

Medido con las 744 candidatas del plano [M]:

| Formato | B por candidata | `reid` | `token` | `jn` |
|---|---|---|---|---|
| `npz` sin comprimir | 1 838 | 1 024 | 512 | 202 |
| HDF5 sin comprimir | 1 921 (sobrecoste de trozos en un fichero tan pequeño) | 1 024 | 512 | 202 |
| HDF5 lzf + shuffle | 1 742 | 910 | 512 | 160 |
| HDF5 gzip-4 + shuffle | 1 468 | 739 | 443 | 134 |
| `npz` comprimido | 1 459 | — | — | — |

Los embeddings en float16 casi no comprimen: como mucho se gana un 24 %.

**Recomendación: partes `npz` sin comprimir, una cada 750 fotogramas procesados (≈ 40 MB), escritas con tmp + rename,
y un `manifest.json`.**

- Cada parte es atómica: un trabajo de 4-5 h que se corta deja partes completas y se reanuda en la siguiente. Como la
  detección de un fotograma no depende de los demás (§3.10), la reanudación es exacta; el estado del tracker se
  reconstruye repitiéndolo desde las partes (2,5 ms por fotograma) y hay que cebar la GMC con el fotograma anterior.
- Se lee solo con numpy y por columnas: `np.load(parte)["jn_logits"]` no toca el resto. La columna entera de dorsal
  de un partido son 0,3 GB en memoria; el token, 0,8 GB.
- HDF5 (h5py 3.16) sirve igual como formato **consolidado** de un solo fichero. No lo recomiendo para escribir durante
  la pasada: no he comprobado que un fichero abierto sobreviva a un corte. No hay `pyarrow` ni `zarr`.

### 3.5 Correspondencia entre la caja de BoT-SORT y su detección [C, M]

- `PostProcess` devuelve `topk_boxes`, el índice de consulta de cada una de las 100 mejores
  (`deformable_detr.py:991`). Con una sola clase (`DETR_DETECT_BALL: False`) cada consulta sale como mucho una vez:
  `(frame_idx, query_idx)` identifica la detección.
- El índice viaja como un array 1-D más en `Detections.data`. Sobrevive a `_filter_persons` (`:1093-1102`), a
  `with_nms` (`:770`) y a `persons[out[:, 7]]` (`:781`), y llega a `FrameTrackingResult.detections.data` (`:1007`).
- La caja que se emite es la **de la detección**, no la del filtro de Kalman: BoT-SORT devuelve la suya junto con
  `idx` (`UL/byte_tracker.py:208-211`, `:299`), pero `BotSortTracker.update` solo lee `idx` y el id y con ellos
  indexa las detecciones originales (`core/tracking.py:781-782`). La unión es exacta.
- **Trampa** [M]: `sv.Detections.merge` (`:538`) exige las mismas claves en todos los `.data`. Con `query_idx` solo
  en las personas falla (`ValueError: All data dictionaries must have the same keys to merge.`); con −1 en el balón,
  funciona. Por eso la clave debe añadirla `_with_role_data`, que usan todos los detectores y los dobles de los tests.
- Los arrays pesados **no** deben viajar en `data`. Técnicamente sobreviven (un array 2-D pasa por `merge` y por la
  NMS [M]), pero solo llegarían las cajas emitidas y obligaría a rellenar el balón. Se quedan en un canal lateral del
  detector y se unen por `query_idx`, **nunca por posición** (`HybridDetector` quita filas en `:536`).

### 3.6 OSNet y GMC

- **OSNet**: BoT-SORT llama al codificador una vez para las candidatas altas y otra para las bajas
  (`UL/bot_sort.py:187-195`), con el reparto de `_split_detections` (`UL/byte_tracker.py:323-339`: alta si conf ≥ 0,25;
  baja si 0,1 < conf < 0,25; ambas con ancho y alto > 0). Basta con que `_EmbedderEncoder` recuerde lo que devuelve
  en cada llamada y `update` lo reparta con esas dos máscaras. Medido: 744 candidatas, 0 sin rasgo, y en las 592
  emitidas `curr_feat` es exactamente el rasgo capturado normalizado.
- No leer `track.curr_feat` al final: `update` y `re_activate` solo renuevan el rasgo si el nuevo no es `None`
  (`UL/bot_sort.py:86-94`), así que con un recorte inválido el track conserva el anterior y se guardaría uno de otro
  fotograma. No ocurrió en el plano, pero puede ocurrir.
- Se guarda normalizado en float16, con la norma aparte. Con float16 la repetición del tracker dio 30 de 30 registros
  idénticos [M]; en un partido entero no está comprobado (un casi-empate puede caer del otro lado).
- **Recalcular OSNet en CPU no es viable**: el propio código anota 220 ms por fotograma (22 recortes) en CPU frente a
  0,4 ms en GPU (`core/osnet.py:222-224`), y en esta sesión, con la máquina compartida, costó **0,6-0,8 s por
  recorte** (15-20 s por lote de 25, también con el tamaño de lote fijo) [M `h3_osnet_cpu.py`]. De ahí salen los 17 s
  por fotograma del tracker en `h1`. Debe salir de la pasada de GPU.
- **GMC**: envolver `self._impl.gmc.apply` y guardar la matriz 2×3 que devuelve. En el plano: traslación mediana
  0,5 px, máxima 19,9 px; escala 1,0026 [M]. El objeto sobrevive a `reset()` (`core/tracking.py:764-766`,
  `UL/bot_sort.py:216-219`). A diferencia de OSNet, sí es recalculable en CPU: 7 ms por fotograma a 720p [M], más la
  decodificación. Los inliers pedirían reimplementar la llamada a `estimateAffinePartial2D`: opcional.

### 3.7 Embeddings de equipo (PRTReID)

- `assign_teams` (`core/classification.py:562-698`) es una segunda lectura del vídeo: recorta todas las detecciones
  `role == "player"` de `tracks.jsonl` y solo conserva suma y cuenta por `tracker_id` (`:622-633`).
- Cambio mínimo: guardar el índice de fotograma junto a `batch_tracker_ids` (`:622`, `:666`) y pasar
  `(frame_idx, tracker_id, emb)` a un sumidero opcional en `_flush`. La visibilidad sale gratis si `embed_batch` deja
  de tirarla (`:297-299`): `extract_test_embeddings` devuelve embedding `[N, 1, 256]`, visibilidad `[N, 1]`, máscaras
  `[N, 1, 64, 32]`, un `None` y un diccionario [M].
- Sin volcado, reagrupar los equipos después de coser tracklets obliga a repetir esa pasada. Alternativa a medir en
  CPU con el primer volcado: si OSNet o el token separan los equipos igual de bien, la pasada de PRTReID sobra [I].

### 3.8 Recortes JPEG [M]

- 592 recortes de emitidas: mediana **26 × 61 px** (alto p5 43, p95 99). En este vídeo de 720p los dígitos miden
  menos de 10 px: dudo que un segundo lector saque mucho de ahí [I].
- JPEG q95: 1 765 B de media y 0,05 ms por recorte; q90, 1 445 B; q80, 1 197 B; reescalado a 256×128 con q90,
  5 130 B. El coste de CPU es despreciable (del orden de 1 min por partido).
- **No hacen falta para no repetir la GPU**: se regeneran en CPU con el vídeo y las cajas del volcado. Este vídeo se
  decodifica a 264 fps en esta máquina [M]: unos 10 min por partido [I]. Si se quieren a mano, guardar solo los de
  detecciones con algún número por encima de 0,05 (≈ 20 % en el plano; el argmax da 40 de 592), a tamaño nativo y
  q95.

### 3.9 Puntos de enganche y cambio mínimo

Todos los cambios son parámetros opcionales con el valor actual por defecto.

1. `core/tracking.py:242-250`, `_with_role_data(detections, roles, jerseys, query_idx=None)`: añade
   `data["query_idx"]` (int16; −1 si no se pasa). Cubre YOLO (`:305-330`), `_empty_detections` (`:253-255`) y los
   dobles de `tests/test_tracking_botsort.py`. Los consumidores de `.data` solo hacen `.get("role")` y
   `.get("jersey")` (`:989-990`, `scripts/benchmark/detect_mot.py:39`) [M `grep`].
2. `core/tracking.py:471-505`, `_to_sv`: pasar `res["topk_boxes"][keep]` a `_with_role_data` (`:505`).
3. `core/tracking.py:439-456`, `SoccerMasterDetector.detect`: con `keep_raw=True`, tras `:454`, dejar en
   `self.last_raw[i]`, para cada fotograma real (no los de relleno), `query_idx`, `token` (`det["outputs"]`) y los
   cuatro logits de las consultas con score ≥ 0,1, en CPU y float16. Es el mismo sitio y el mismo patrón que el
   `last_field` de la nota 13 (§2.3): las dos cabezas de campo ya se ejecutan en este forward [M].
4. `core/tracking.py:508-539`, `HybridDetector`: propiedad `last_raw` que delega en `person_detector`.
5. `core/tracking.py:626-649` y `:721-783`: `_EmbedderEncoder(embedder, keep=False)` recuerda sus salidas;
   `BotSortTracker(tap=False)` envuelve `gmc.apply` y, al final de `update`, deja en `self.last_tap` el `query_idx`,
   el rasgo, el `tracker_id` (−1 si no se emite) de cada candidata y la afín. `_build_tracker` (`:928-949`) debe
   propagar el parámetro, porque `process_video` reconstruye el tracker con los fps reales.
6. `core/tracking.py:955-972`, `PlayerTracker.process_batch`: con `self.sink` (por defecto `None`), tras cada
   `_track_frame` del bucle (`:968-971`) llamar a `sink.add_frame(frame_idx, ts, self.detector.last_raw[k],
   self.tracker.last_tap, frame)`. Es el único punto donde coinciden el índice dentro del lote, `frame_idx` y el
   tracker. `_track_frame` no se toca.
7. Quien lanza la pasada: `scripts/estado_juego/tracking_val.py:41-60` (paso 2), `ensure_tracking`
   (`core/tracking.py:1185-1227`) y la CLI (`:1230-1311`): una opción `--dump <carpeta>`.
8. Nuevo `core/det_dump.py` (≈ 250 líneas): escritor por partes, lector por columnas y `replay`, que rehace
   `tracks.jsonl` desde el volcado con un BoT-SORT cuyo codificador y cuya GMC devuelven lo guardado.

Variante más limpia para una pasada larga [I]: que la GPU no ejecute el tracker. Detector, OSNet de **todas** las
personas con score ≥ 0,1 antes de la NMS (un 8 % más de recortes) y GMC van al volcado, y el tracker es siempre la
repetición en CPU (≈ 3 min por partido). No hay estado que restaurar al reanudar y los parámetros del tracker se
reajustan sin GPU. A cambio, la salida puede diferir de la actual en casi-empates (OSNet por lotes distintos en
float16). Propongo empezar por los puntos 1-8, que dejan la salida intacta, y pasar a esta variante cuando la
repetición se haya comparado con la salida en línea en un partido entero.

### 3.10 Lo que demuestra la prueba [M] (`h1_volcado_cpu.py`)

- **El enganche no cambia la salida**: con `query_idx` en `data` y los envoltorios puestos, los 30 registros de
  `to_telemetry()` (592 filas, 22 ids) son idénticos byte a byte a los del tracker sin tocar.
- **Embudo por fotograma** (mínimo / mediana / máximo): 21 / 30 / 36 detecciones con score ≥ 0,1 → 21 / 28 / 33 tras
  `_filter_persons` → 20 / 25 / 29 candidatas tras la NMS → 18 / 20 / 21 emitidas. Totales 853 / 806 / 744 / 592: una
  de cada cinco candidatas no llega a `tracks.jsonl`.
- **Repetición sin vídeo ni GPU**: BoT-SORT alimentado con las cajas, los rasgos float16 y la afín float32 leídos del
  HDF5, y una imagen vacía, da **30 de 30 registros idénticos** en 2,5 ms por fotograma. Extrapolado, unos 3 min por
  partido [I].
- **Independencia entre fotogramas**: 3 fotogramas sueltos por las 16 capas espaciales más la cabeza de detección,
  frente al forward completo del clip de 30. Diferencia máxima: 9,5·10⁻⁷ en el logit de persona, 1,2·10⁻⁷ en las
  cajas, 2,9·10⁻⁶ en el dorsal y 9,5·10⁻⁷ en el token. Cajas, rol, dorsal y token **no dependen del clip, del paso ni
  del relleno del último lote**.
- **Coste**: forward completo 4,10 s por fotograma; 16 capas más detección 2,01 s (CPU, 3 hilos, máquina cargada). La
  nota 13 midió 2,0 s con las dos cabezas de campo, así que la mitad del tiempo se va en las 8 capas temporales, que
  no alimentan nada de lo que usamos.
- Consecuencias [I]:
  - Un volcado a paso 2 es un subconjunto exacto del de paso 1: los fotogramas impares se pueden añadir después sin
    rehacer los pares (solo cambian la afín de la GMC y el tracker, que son de CPU).
  - Si el recorte del backbone se confirma en GPU, la pasada cuesta la mitad. Paso 1 con 16 capas ≈ paso 2 de hoy.
  - El lote ya no tiene por qué ser de 30 fotogramas: se elige por memoria.
- Montar las filas del volcado cuesta 2,3 ms por fotograma en CPU.

## 4. Contrato de un módulo de identidad fuera de línea (`core/identity.py`)

Regla base: **`tracks.jsonl` no se reescribe** (cuesta horas de GPU) y `tracker_id` conserva su significado de
tracklet. La identidad es un derivado pequeño que se recalcula en CPU.

**Lee**: el volcado de §3 (`tracker_id`, logits, `reid`, `token`, `warp`, `diff`); `tracks_2d.jsonl` si existe
(viabilidad espacial); embeddings de equipo o `teams.json`; opcionalmente la lista de dorsales por equipo.

**Escribe** `<vídeo>.identity.json`:

```json
{"schema": 1,
 "players":  [{"player_id": 7, "state": "named", "team": 0, "role": "player", "jersey": 10,
               "jersey_conf": 0.94, "jersey_alt": [[19, 0.04]], "n_frames": 30122, "n_segments": 41}],
 "segments": [{"tracker_id": 812, "f0": 10234, "f1": 10961, "player_id": 7, "conf": 0.91,
               "evidence": ["jersey", "reid", "pitch"]}]}
```

- `player_id`: entero ≥ 1, estable dentro del vídeo. `state`: `named` (equipo y dorsal), `anonymous` (grupo coherente
  sin número, incluido el portero si no se le lee), `official` (árbitros) o, en un segmento, `player_id: null`
  (**sin asignar**: es un estado legítimo, no un error).
- La unidad es el **segmento** `(tracker_id, f0, f1)` y no el tracklet: con una pureza del 95-96 % [S, BRIEF] hay
  cambios de identidad dentro de un tracklet y el módulo tiene que poder partirlo.
- Invariantes, comprobados al escribir:
  1. En un fotograma, un `player_id` aparece como mucho una vez.
  2. Cada `(tracker_id, fotograma)` de `tracks.jsonl` cae en exactamente un segmento.
  3. Un dorsal por equipo corresponde a un solo `player_id`.

**Cómo lo consumen**:

- Una función `apply_identity(registros, identidad)` añade `player_id` (o `None`) y `id_conf` a cada track al vuelo,
  sin duplicar ficheros. Para consumidores antiguos, `tracker_id_out = player_id`, o `10 000 + tracker_id` si no hay
  asignación (rangos disjuntos).
- `core/kinematics.py`: agrupa por `int(t["tracker_id"])` en `:97` y `:141`. Añadir `id_field="tracker_id"` y saltar
  los `None`. El invariante 1 es obligatorio: `:106` ordena los puntos de cada id por fotograma y deriva sobre ellos,
  y la velocidad se guarda por `(id, fotograma)`; dos puntos del mismo id en un fotograma (Δt = 0) la rompen [I]. Los
  huecos mayores de `MAX_GAP_S` = 1 s ya parten tramos, así que la distancia por jugador no inventa recorrido fuera
  de cámara.
- Backend: `backend/app/adapters/tracklets.py:14-59` vota rol y dorsal por `tracker_id` con un `Counter` sin pesos ni
  umbral. Con identidad, la lista de jugadores sale de `players`; `Tracklet` («es un tracklet, no un jugador») se
  queda para depurar; `TeamAssignments.assignments` y `BallAction` reciben un `player_id` opcional.
- `main.py:71-115` (`_build_team_by_tracker_id`) sigue valiendo: el equipo por `tracker_id` se deriva de los
  segmentos.
- Banco: `scripts/estado_juego/tracking_vs_footpass.py:52-61` lee `t["tracker_id"]` y tira `jersey`. Añadir
  `--identity` y `--id-field`; con eso las cifras actuales (pureza, fragmentos, reentradas) se recalculan por
  `player_id` sin tocar el emparejamiento (`:89-98`), y se añaden las de §5.

## 5. Estado del evaluador

- **Las métricas funcionan en esta máquina** [M `g3_evaluador.py`]: `scripts/benchmark/eval_mot._load_metrics()`
  (`:39-51`) registra paquetes vacíos y carga `hota`, `clear` e `identity` de `TL/trackeval/metrics/` sin pasar por
  los `__init__` rotos (el del paquete importa un `datasets` que no existe y el de `metrics` un `yolo_old` que
  tampoco). Con datos sintéticos calcula HOTA, MOTA e IDF1.
- **Lo que falta son los datos**: en `mint2` no hay verdad de tracking de SoccerNet, ni FOOTPASS, ni SoccerTrack
  [M `ls`]. Tampoco están instalados `trackeval`, `sn-trackeval` ni `motmetrics`; para IDF1 y HOTA sobre cajas no
  hacen falta. GS-HOTA sí pediría `sn-trackeval` [S, nota 11].
- **Falta el adaptador**: `tracking_vs_footpass.py` empareja por IoU y cuenta pureza y fragmentos, pero no calcula
  IDF1 ni HOTA [S, R3]. Hay que convertir FOOTPASS al diccionario de `build_data` o usar el IDF1 propio.
- **`build_data` es cuadrático** (`eval_mot.py:76-80` filtra la tabla entera en cada instante): 2,0 s con 3 000
  instantes y 29,2 s con 12 000 [M]. Una parte a paso 1 (67 500 instantes) serían unos 15 min [I]. Agrupar una vez
  por fotograma lo deja en segundos.
- **IDF1 propio** [M]: contar por par (identidad real, id del tracker) los fotogramas con IoU ≥ 0,5 y resolver una
  asignación global con `scipy.optimize.linear_sum_assignment`; IDF1 = 2·IDTP / (cajas reales + cajas del tracker).
  Es la misma definición (minimizar IDFN + IDFP equivale a maximizar IDTP). **Diferencia con TrackEval: 0,00 en los
  cuatro casos**; 0,97 s con 12 000 fotogramas y 4 592 ids, frente a 33 s.
- **TrackEval no avisa de ids repetidos** [M]: con un `player_id` duplicado en 1 404 de 3 000 fotogramas (lo que
  produce un cosido con nombres equivocados) devuelve un IDF1 de 0,770 sin queja; con el invariante aplicado es 0,743.
  El evaluador debe comprobar el invariante 1 de §4 antes de puntuar.
- **Métricas con nombre** [I; probadas en sintético]: sobre el emparejamiento húngaro por fotograma,
  - cobertura = cajas reales cuya caja emparejada tiene (equipo, dorsal) / cajas reales;
  - precisión del nombre = las que lo tienen bien / las que lo tienen;
  - IDF1 con nombre = 2 · aciertos de nombre / (cajas reales + cajas del tracker), siempre ≤ IDF1 porque fija la
    correspondencia por el nombre en vez de optimizarla.

  Es lo que mide «el 10 del equipo A es el mismo todo el partido». En el sintético: cobertura 0,77, precisión 0,95,
  IDF1 con nombre 0,741 frente a un IDF1 de 0,743.
- Recorrido de la métrica en el sintético (22 identidades, unos 250 tracklets y 949 falsos positivos sueltos): IDF1
  0,21 con los tracklets tal cual y 0,97 con un cosido perfecto, con HOTA de 0,31 a 0,82 y MOTA quieto en 0,93.
  **MOTA no ve la identidad a largo plazo**; el plan debe fijarse en IDF1, AssA y las métricas con nombre.

## 6. Las pruebas, resumidas

Todo en `output/plan_identidad/`: el guion de cada una y su resultado (`.json` en todas menos `g0`; `.log` en `g0`,
`g3`, `h1` y `h2`).

| Prueba | Qué comprueba | Resultado |
|---|---|---|
| `g0_ckpt_heads.py` | formas y sesgos de las cabezas en el checkpoint | pasa: 1, 6, 101, 10 y 11 salidas sobre 256; sesgos ≈ −4,6 |
| `g1_imports.py` | importar los módulos de `SG/` | **falla** tal cual (todos); con dependencias calzadas, §1.4 |
| `g2_funcional.py` | comportamiento de voto y fusiones | **falla** el voto con filtro tal cual; el resto, §1.3 |
| `g3_evaluador.py` | métricas vendorizadas e IDF1 propio | pasa: diferencia 0,00 en 4 casos |
| `h1_volcado_cpu.py` | enganche, volcado, repetición, independencia entre fotogramas, formatos, JPEG, PRTReID | pasa: salida idéntica con enganche; repetición 30 de 30; diferencia ≤ 2,9·10⁻⁶ |
| `h2_stats.py` | estadística de las cabezas y linealidad sobre el token | §2.3; error ≤ 1,3·10⁻³, argmax igual en el 100 % |
| `h3_osnet_cpu.py` | de dónde sale el coste del tracker en CPU | OSNet 0,6-0,8 s por recorte; GMC 7 ms por fotograma; decodificación 264 fps |

`h1` tardó 23 min, casi todo en OSNet sobre la CPU compartida (18 de ellos en las dos pasadas del tracker). Salidas
reutilizables: `prueba_sm_det_raw.npz` (logits y token de las 300 consultas de los 30 fotogramas) y
`prueba_volcado_det_*.h5` (el volcado prototipo).

## 7. Qué implementar ANTES de la pasada de GPU, por prioridad

**Bloqueante: sin esto la pasada habría que repetirla para la identidad.**

1. **Sumidero de volcado y enganches** (§3.9, puntos 1-6 y 8): `query_idx`, `last_raw` (token y logits), captura de
   OSNet y de la afín, escritor por partes atómicas con manifiesto. Unas 300 líneas.
2. **Tests sin GPU** sobre los dobles de `tests/test_tracking_botsort.py`: telemetría idéntica con y sin sumidero;
   cada `(frame_idx, tracker_id)` emitido está en el volcado con la misma caja; personas y balón se funden con la
   clave nueva; una pasada cortada y reanudada da el mismo volcado.
3. **`replay` desde el volcado** con su test de igualdad. Es la reanudación de una pasada cortada y lo que permite
   reajustar el tracker en CPU.
4. **Decidir el paso y el recorte del backbone antes de lanzar**, con una prueba de 5 min en GPU sobre 300
   fotogramas: (a) con float16, ¿las 16 capas dan las mismas cajas, logits y token que el forward completo?;
   (b) ¿cuánto se gana? Si se confirma el ×2 de la CPU, el paso 1 sale al precio actual del paso 2.
5. **Volcado bruto de calibración y de las cabezas de campo** en la misma pasada (nota 13 §7), con el mismo
   `frame_idx` y el mismo manifiesto.
6. **Embeddings de equipo**: sumidero en `assign_teams` (§3.7), o decidir que el equipo saldrá de OSNet o del token.
   Es una pasada de GPU aparte y más ligera, pero también se repetiría.
7. **Prueba de humo en GPU de la cadena entera** antes de lanzar los partidos: volcado coherente con `tracks.jsonl`,
   repetición idéntica con float16, tamaño por fotograma y velocidad.

**Conviene: barato ahora y evita rehacer después.**

8. Manifiesto completo (umbrales, mapas de clases, checkpoints, commit): sin él los logits no se interpretan dentro
   de seis meses.
9. `weak` (cajas con score entre 0,05 y 0,1) y `diff` por fotograma (corte de plano).
10. Evaluador: IDF1 propio, métricas con nombre, `--id-field`, comprobación de ids repetidos y `build_data`
    agrupado. No bloquea la pasada; sí la primera decisión que se tome con ella.
11. Recortes JPEG con indicio de número: solo si se va a probar un segundo lector.

**Después de la pasada, solo CPU**: `core/identity.py` (§4); calibrar las sigmoides y la mezcla holística-dígitos en
la reserva de desarrollo; cabeza de dorsal nueva sobre los tokens; comparar OSNet, token y PRTReID como rasgo de
equipo y de cosido.

## 8. Lo que esta nota corrige o matiza de lo anterior

- **Nota 04 (§ de SoccerFactory, «filtro de 3 lecturas consecutivas»)**: el comentario del código dice 3, pero la
  condición es 2 iguales en una ventana de 3 (la lectura y al menos una vecina) [C `majority_vote_filter_api.py:55-64`,
  M]. Además el módulo falla tal cual con pandas 3 y depende del orden de filas.
- **Inventario previo («la fusión por dorsal solo exige que no haya solape»)**: cierto, y además es todo o nada por
  número y renumera todos los ids [C, M].
- **Nota 13 §2.5** («cortar el backbone ahorraría del orden de un tercio», «no la comparé con el forward completo»):
  comparado, coincide a menos de 3·10⁻⁶; en CPU el ahorro medido es la mitad [M].
- **Nota 11 (tabla de adopción) y BRIEF §4** («GTA-Link portado»): `scripts/benchmark/gta_link.py` es un envoltorio
  que importa `Tracklet.py` y `refine_tracklets.py` de `models/gta_link/repo`, que **no existe en `mint2`** [C, M
  `ls`]. Aquí no se puede ejecutar.
- **Nota 11 y BRIEF §4** (el `trackeval` vendorizado está incompleto «porque git ignora `datasets/`»): ese árbol
  entero está fuera de git por `.gitignore:39` (`Soccer_Master/*`), tanto las carpetas que están como la que falta
  [M `git check-ignore -v`]; por qué falta `trackeval/datasets/` en esta copia no lo puedo determinar. En cualquier
  caso **no bloquea**: las métricas se cargan sin él (§5).
- **R1** (≈ 2,3 kB por detección): coherente. Aquí son 1,83 kB por fila de `det` más 0,5 kB de PRTReID por jugador,
  pero las filas son 1,44 veces las emitidas, no las emitidas [M].
- **Semántica del dorsal** (las notas previas hablan de «confianza» sin precisar): es una sigmoide focal conjunta con
  la detección, no un softmax; la clase 100 es «no legible en este fotograma» [C].

## Sin verificar

- **Nada en GPU**: igualdad con float16 entre las 16 capas y el forward completo, ganancia real de velocidad, efecto
  del tamaño de lote en OSNet con autocast, y coste de añadir PRTReID a la misma pasada.
- **Acierto del dorsal**: no hay verdad de terreno aquí. No sé cuál de las dos vías (holística o dígitos) acierta
  cuando discrepan, ni si las lecturas blandas son señal. Que la focal deje las sigmoides bajas es inferencia mía.
- **Cocientes de un solo plano** (1,44 detecciones y 1,26 candidatas por emitida; 6,8 % con número; 26×61 px): en
  FOOTPASS, con otra cámara y resolución, pueden cambiar bastante. El recuento de 1,1 M emitidas por partido es de R1.
- **Repetición con float16 en un partido entero**: comprobada solo en 30 fotogramas.
- **HDF5 ante un corte de proceso**: no probado; por eso recomiendo partes `npz`.
- **Licencia GPL-3.0 de sn-gamestate**: tomada de la nota 12, sin reabrir la fuente (encargo sin web). La copia local
  no trae `LICENSE`.
- **Módulos de Qwen**: leídos, no ejecutados (faltan dependencias y pesos).
- **Por qué OSNet va 60 veces más lento en CPU que lo anotado en el código** (0,6-0,8 s por recorte frente a 10 ms):
  no investigué la causa. No afecta a la pasada de GPU.
- **Disco del servidor principal** y presencia allí de `models/gta_link/repo`: no los he mirado.
- **El diccionario que devuelve `extract_test_embeddings`** en quinta posición: no inspeccionado.
- **El token como rasgo de ReID o de equipo**: es una propuesta; no hay ninguna medida.
