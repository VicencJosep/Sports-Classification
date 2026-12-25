# 15 — FOOTPASS: formato, semántica y condiciones de uso de los datos tácticos (2026-12-24)

Encargo: aclarar qué significan las columnas del h5 táctico de FOOTPASS (la referencia con la que se van a medir
identidad y posición), cómo se generó y en qué condiciones se puede usar. Resuelve las dudas 1, 2 y 5 de
`R3_banco_medida.md` y completa las notas 03, 08, 11 y 12; lo que corrige de ellas y de nuestros documentos está en §10.

Marcas: **[P]** fuente primaria leída ahora (URL; en el devkit, `fichero:línea` de su commit `f63f37c`, 2026-06-17),
**[S]** secundaria, **[C]** código o documento local (`fichero:línea`), **[M]** medido ahora, **[I]** inferencia mía.

**Cómo se ha medido sin el h5.** El h5 no está en esta máquina, pero el devkit público trae dos ficheros que, unidos,
dan el `PLAYER_ID` de cada evento con caja:

- `data/TAAD_sample_list.json`: por evento con caja, (clase, `player_id`, fotograma, mitad); 74 377 de train y 5 008 de
  val. El cargador oficial compara ese `player_id` con la columna `PLAYER_ID` del h5 (`utils/TAAD_Dataset.py:185,260`),
  luego es la misma numeración [P].
- `playbyplay_GT/playbyplay_{train,val}.json`: por evento, `[frame, team, shirt, class, bbox, replay]` (97 397 eventos).

Unidos por (mitad, fotograma, clase) casan 79 385 de 79 385, todos con pareja única [M]. Son 51 partidos (102 mitades).
**Límite**: solo veo los instantes de evento con caja, no las demás filas del h5; lo que falta por comprobar en el h5
entero está en §8.1 (un guion de un minuto de CPU). Guiones propios (solo leen JSON, nada del devkit se ejecuta) en
`/tmp/claude-1000/s/820946171749/scratchpad/inv/n15_scripts/`; clon del devkit en
`/tmp/claude-1000/s/820946171749/scratchpad/inv/repos/n15_FOOTPASS/repo`. Val se ha mirado solo para entender el
formato; no se ha ajustado nada con él.

## 0. Lo esencial

1. **`PLAYER_ID` es un jugador, no una plaza, y vale para el partido entero.** En 1 569 jugadores-partido la relación
   id ↔ (club, dorsal) es uno a uno, sin una sola excepción, y los 1 079 ids presentes en las dos mitades conservan el
   dorsal [M]. La identidad real es (partido, `PLAYER_ID`) ≡ (partido, `PLAYER_ID // 100`, `SHIRT_NUMBER`).
2. **El rango es 100-115 y 200-215, no 100-110 / 200-211.** Los ids x00-x10 son los once titulares **ordenados por
   dorsal ascendente** (102 de 102 equipos-partido); x11-x15 son los suplentes, más o menos por orden de entrada [M].
   El «200-211» de §7.44 es solo `game_18_H1`, donde el equipo 2 hizo un cambio en la primera parte [M].
3. **En una sustitución el suplente estrena id**; el del sustituido deja de aparecer. Hay 13-16 identidades por equipo y
   partido (mediana 16) [M]. Qué pasa en una expulsión no lo dice ninguna fuente: hay que mirarlo en el h5.
4. **`LEFT_TO_RIGHT` no es el club: es el lado, y se invierte en el descanso** (51 de 51 partidos) [M]. 0 = equipo que
   ataca desde la izquierda, 1 = el de la derecha [P]. El club es la centena del id, como ya hace nuestro banco [C].
5. **El portero se identifica por `ROLE_ID == 1`, no por el id x00**: x00 es el titular de dorsal más bajo, y solo en 51
   de 102 equipos-partido lleva el 1 [M].
6. **Las cajas son de jugadores aislados, dentro del campo y en fotogramas calibrados, y además están interpoladas**: los
   huecos de menos de 50 fotogramas se rellenaron [P]. No hay columna de repetición; la marca oficial es «fotograma sin
   ninguna caja» [P]. El h5 va a 25 fps y `FRAME` es el índice del fotograma en `game_<n>.mp4` [P][M].
7. **Todo lo táctico sale de la cadena automática de Footovision.** Ninguna fuente declara corrección humana del
   tracking ni publica una sola cifra de error de detección, identidad, dorsal u homografía [P]. Lo manual son los
   eventos (con el dorsal del ejecutor) y, en parte, los roles [P].
8. **Uso**: repositorio de Hugging Face restringido con aprobación manual y NDA de KAUST, «only for non-commercial
   research purposes», sin redistribución [P]. No es un dato «publicly available under open licenses» [P].
9. **Métrica oficial**: verdadero positivo si coinciden clase, lado y dorsal a ±12 fotogramas, con confianza ≥ 0,15;
   el reto puntúa Macro-F1 [P]. **Nadie ha publicado la exactitud de atribución aislada.** La saco de las predicciones
   públicas de la línea base en val: de los eventos acertados en clase e instante, lleva el (lado, dorsal) correcto el
   90,0 % (94,7 % si el ejecutor tiene caja) [M].
10. **Nuestro código interpreta bien las columnas** (identidad, club, cajas, clases, portero). Hay dos descuidos menores
    y un dato mal documentado (§8).

## 1. `PLAYER_ID`, dorsal, sustituciones y mitades

### 1.1 Qué es

| Comprobación (instantes de evento con caja, train + val) | Resultado [M] |
|---|---|
| Dentro de una mitad: ids con más de un dorsal | 0 de 2 648 |
| Dentro de una mitad: (lado, dorsal) con más de un id | 0 de 2 648 |
| Partido entero: ids con más de un dorsal · (centena, dorsal) con más de un id | 0 de 1 569 · 0 de 1 569 |
| Ids presentes en las dos mitades que conservan el dorsal | 1 079 de 1 079 |
| Equipos-partido con un dorsal repetido entre dos ids | 0 de 102 |
| Valores de `player_id` | 100-115 y 200-215, en train y en val |
| Ids x00-x10 con algún evento en la primera parte | 1 122 de 1 122 (= 51 × 22): son los titulares |
| Titulares: dorsal estrictamente creciente con el id | 102 de 102 equipos-partido |
| Id más alto del equipo en el partido | x12: 5 · x13: 9 · x14: 26 · x15: 62 |
| Ids con evento por equipo y partido | 13: 6 · 14: 9 · 15: 27 · 16: 60 (mediana 16) |

- Es un **índice en la hoja del partido**: `100 × club + posición`. Posiciones 0-10 = titulares por dorsal ascendente;
  11-15 = suplentes que entran [M]. Con cinco cambios permitidos, 62 de 102 equipos llegan a x15 [M].
- El cargador oficial trata el id como identificador de tracklet dentro de un clip (`utils/TAAD_Dataset.py:260`) y usa
  300 como id de relleno (`:237`) [P]. El artículo no describe la columna: solo dice que los datos traen «player
  identities (via jersey numbers, team memberships, and roles)» (§3) [P].
- **`PLAYER_ID` y `SHIRT_NUMBER` son dos etiquetas de la misma entrada de la plantilla**: si Footovision se equivoca de
  jugador en una caja, se equivocan las dos a la vez. Que la relación sea perfecta dice qué significa la etiqueta, no
  que sea exacta [I].
- La centena no es el lado: en 27 partidos el club 1xx es el de la derecha en la primera parte y en 24 el de la
  izquierda [M]. Si es el local o no, no se sabe (los partidos van anonimizados).

### 1.2 Sustitución

- El suplente recibe un id nuevo (x11 en adelante) y un dorsal distinto del de cualquier compañero [M]. Ejemplo,
  `game_18`: el titular 207 (dorsal 20) tiene su último evento en el minuto 15,9 del vídeo y el 211 (dorsal 31) el
  primero en el 19,6; por eso la primera parte tiene 100-110 y 200-211, y la segunda 100-115 y 200-215 sin 102, 103,
  104, 203 ni 207 [M].
- 447 identidades de suplente: 434 solo con eventos en la segunda parte y 13 ya en la primera (al menos 13 de 51
  partidos tienen un cambio antes del descanso) [M]. Minuto mediano del primer evento: x11, 62; x12, 68; x13, 76;
  x14, 82; x15, 85 [M].
- Orden de los suplentes: entre pares del mismo equipo, el id mayor tiene el primer evento más tarde en 703 de 795; con
  más de 5 min de separación, en 585 de 600 [M]. Compatible con «por orden de entrada», con empates arbitrarios en los
  cambios dobles [I]. No es por dorsal (solo 11 de 102 equipos lo cumplen) [M].
- El h5 trae 22 filas por fotograma [C] `docs/comparativa_benchmark/7.41_estado_juego_footpass.md:30`, así que la fila
  del sustituido desaparece cuando empieza la del suplente [I]. No comprobado en el h5.

### 1.3 Entre la primera y la segunda parte

- El id y el dorsal se conservan; los sustituidos en el descanso dejan de aparecer y los que entran estrenan id [M].
- `LEFT_TO_RIGHT` se invierte en los 51 partidos, y dentro de cada una de las 102 mitades la relación centena ↔ lado
  no tiene ni una excepción [M].
- `FRAME` sigue contando: las dos mitades están en el mismo vídeo y el descanso está recortado (entre el último evento
  de la primera parte y el primero de la segunda hay 0,1-1,4 min, mediana 0,2) [M].

### 1.4 Expulsión

No lo dice ninguna fuente y no se deduce de los eventos. El artículo anterior de los mismos autores prevé el caso:
el vector de estado tiene 26 huecos «despite substitutions, exclusions, or role mismatches» y los huecos vacíos se
rellenan con −15 [P] <https://arxiv.org/html/2505.09455>. Lo esperable son 21 filas tras una roja [I]. Nuestro «22
filas siempre» de §7.41 no distingue si hubo alguna roja en esos partidos: hay que mirarlo (§8.1).

## 2. Cajas (`ROI_*`), repeticiones, fps y alineación

- **Formato**: `ROI_X, ROI_Y` = esquina superior izquierda; `ROI_WIDTH, ROI_HEIGHT`; píxeles de 1920 × 1080 (los
  cargadores dividen por 3 y por 3,068 para pasar a 640 × 352); NaN si no hay caja [P] `utils/TAAD_Dataset.py:267-274`.
  Visible = `ROI_X` no NaN [P] `run_TAAD_on_matches.py:150`.
- **Quién tiene caja** [P] <https://arxiv.org/html/2511.16183> §3.1.1:
  - solo detecciones de un único jugador: «an initial triage of bounding boxes is performed to retain only
    single-player detections»;
  - solo dentro del campo o su borde inmediato (máscara de campo por segmentación);
  - solo donde hay homografía, que se estima «for each frame of the broadcast video, excluding replays»;
  - solo jugadores: ni árbitros ni balón (las cajas de árbitro son «future work», §5).
- **Las cajas están interpoladas.** La cobertura del 81,5 % se define «after tracklet interpolation to fill gaps shorter
  than 50 frames», y el pie de la figura 3 añade «and extrapolation» [P]. El h5 publicado ya las lleva: los eventos de
  val con caja son 5 008 en el JSON oficial [M] y 5 008 contando cajas en el h5 [C]
  `docs/comparativa_benchmark/7.42_estado_juego_fuga.md:21,96`. Consecuencias [I]: una caja «visible» puede no ser una
  detección sino una recta de hasta 2 s que atraviesa una melé; y un jugador nunca «sale y vuelve» en menos de 2 s en
  esta verdad. Qué fracción de las cajas es interpolada no está publicado.
- **No se dice que sea solo el plano general.** Si un plano en vivo de otra cámara calibra, puede tener cajas. No
  verificado.
- **Repeticiones y planos cortos**: el h5 no tiene columna para ellos. La marca oficial se deriva: en el JSON de
  eventos, `replay` = «1 if the frame has no visible players (all ROI_X NaN)» y `bbox` = «1 if a bbox exists for that
  event» [P] `utils/metric_utils.py:406-408`. Es lo mismo que nuestro `nadie` [C]
  `scripts/estado_juego/tracking_vs_footpass.py:163`. Esa marca reproduce las cifras de «replay» del artículo (saque de
  banda 46,9 % medido frente a 46,8 % publicado; tiro 0,5 % frente a 0,5 %) [M][P], luego «repetición» en FOOTPASS
  significa operativamente «nadie tiene caja»: incluye primeros planos y cualquier fotograma sin calibrar [I].
- **Reparto de los eventos** (train + val): con caja 81,5 %; sin caja con otros en plano 9,1 %; sin nadie 9,4 % [M].
  El artículo: «80 % … 20 % without (with 9 % due to replays)» (§4.3) [P]. Las posiciones siguen existiendo en esos
  fotogramas: «Tracking data is recorded continuously, including during game pauses» [P]
  <https://arxiv.org/html/2505.09455> (dataset privado de los mismos autores, misma cadena).
- **25 fps, una fila por jugador y fotograma.** Vídeo nativo «at 25 fps, and properly synchronized» (§3.1); los clips
  de la línea base son «50 frames sampled at 25 frames per second (2 seconds)» (§4.2) y el código recorre fotogramas
  consecutivos buscando `FRAME == t` [P] `run_TAAD_on_matches.py:168`, `utils/TAAD_Dataset.py:207,221`. Con 25 fps la
  primera parte dura 45,9-58,1 min entre el primer y el último evento (mediana 48,0); a 12,5 fps duraría 96 min [M]. Los
  eventos caen en fotogramas pares e impares por igual (48 600 y 48 797) [M]. **Los 12,5 Hz son nuestro `stride` 2, no
  del h5.**
- **Alineación**: `FRAME` es el índice desde 0 del fotograma en `videos/game_<n>.mp4`, un solo fichero por partido para
  las dos claves `game_<n>_H1` y `_H2` [P] `utils/TAAD_Dataset.py:188,207`, README:46. El primer evento cae en el
  fotograma 16-5 397 (mediana 99): el vídeo empieza casi en el saque inicial [M]. Nuestra comprobación previa (reloj
  común con el spotter, desfase 0-2 pasos) [C] `7.41_estado_juego_footpass.md:31-33` es gruesa; una fina y barata es
  desplazar nuestras cajas ±1 y ±2 fotogramas y quedarse con el IoU medio máximo [I].

## 3. Cómo se generaron identidad, dorsal y posiciones

Cadena secuencial declarada [P] <https://arxiv.org/html/2511.16183> §3.1.1:

1. Líneas y marcas del campo por segmentación (datos privados) → homografía por fotograma salvo repeticiones →
   intrínsecos y extrínsecos por descomposición → refinado no lineal de pose y distorsión.
2. Detección de jugadores (datos privados) → criba a cajas de un jugador → máscara de campo → punto medio del borde
   inferior de la caja proyectado al campo.
3. Tracking «in multiple passes using a custom matching algorithm that combines: team membership prediction,
   recognized jersey numbers **and the roster of numbers present in the match**, segmentation-based color profiles of
   different body regions, deep feature similarity, inter-frame bounding boxes intersection-over-union and distances,
   and statistical priors on player positions and roles».
4. Imputación de los no visibles (§4).

- **Corrección humana**: ninguna fuente la declara para el tracking, la identidad o el dorsal. El artículo llama
  «ground truth» a los eventos y al estado de juego, pero solo atribuye trabajo manual a los eventos («annotated by a
  professional team… accurate identification of the acting player») y a los roles («trajectory analysis, clustering,
  and expert annotation») [P].
- **Cifras de error**: ninguna. Ni detección, ni cambios de identidad, ni dorsal, ni homografía, ni posición [P]. Lo
  único es «this production process of positional data is FIFA EPTS certified» [P]. El estándar de FIFA para TV
  comprueba distancia y velocidad contra VisionKit, no la identidad, y FIFA avisa de que esa validez concurrente «is
  not a scientific gold standard» [S] (resumen automático de
  <https://inside.fifa.com/innovation/news/assessing-the-quality-of-player-tracking-data-generated-using-broadcast-footage>).
  No he localizado el informe de certificación de Footovision.
- **La identidad de la verdad usa la plantilla como dato de entrada** (punto 3): es conjunto cerrado desde el principio.
  Un sistema sin alineación juega con desventaja frente a esta verdad [I].
- La única señal independiente de la cadena es el dorsal del ejecutor de cada evento, que es manual. No sirve para
  auditar la identidad de las cajas: la fila del evento se localiza precisamente por ese dorsal [I].

## 4. Posiciones de los no visibles

- Método declarado: «missing values are imputed and the trajectories of invisible players are inferred using a custom
  algorithm that interpolates positions between visible timesteps, subject to constraints on speed and acceleration, as
  well as statistical priors on relative positioning based on player roles»; «on average 9 to 12 players are
  simultaneously visible» [P] §3.1.1. Y en §3.1: «the positions of players not visible in the broadcast footage are
  inferred» [P]. Sin error publicado.
- Nuestra medida anterior: aceleración 20 veces menor que con caja y acoplada a los eventos anotados (la fila del
  ejecutor coincide con la posición anotada en el 74-79 % de los eventos que nadie ve) [C]
  `7.42_estado_juego_fuga.md:120-130`. No valen como verdad de posición.
- Unidades: `X_POS, Y_POS` en 0-1 con el centro en 0,5 (los espejos del código son `1 − x`) [P]
  `utils/DST_Dataset.py:149,177`; origen arriba a la izquierda visto desde la cámara, es decir x hacia la derecha e y
  hacia la cámara [P] <https://arxiv.org/html/2505.09455>, coherente con nuestra medida [C]
  `7.44_posiciones_tracking_footpass.md:50`. Ni las dimensiones reales del campo ni las unidades de `X_SPEED, Y_SPEED`
  están documentadas; el 105 × 68 y el factor de velocidad son calibraciones nuestras [C] `7.44…:53-56`.

## 5. `ROLE_ID`, `CLS` y `LEFT_TO_RIGHT`

- **`ROLE_ID`** (1-13) [P] README:84-98: 1 Goalkeeper, 2 Left Back, 3 Left Central Back, 4 Mid Central Back, 5 Right
  Central Back, 6 Left Midfielder, 7 Right Midfielder, 8 Defensive Midfielder, 9 Attacking Midfielder, 10 Left Winger,
  11 Right Winger, 12 Central Forward, 13 Right Back.
  - Es **táctico y cambia en el tiempo**: «These roles depend on the team formation adopted during the game and may vary
    dynamically» [P] §3.1.1. No es una identidad.
  - Un equipo ocupa 11 de los 13 a la vez; (lado, rol) es único por fotograma [C] `7.41…:32`.
  - Las líneas base y todos los participantes trabajan con 26 huecos = `LEFT_TO_RIGHT × 13 + (ROLE_ID − 1)` [P]
    `utils/DST_Dataset.py:113-114`, y pasan de hueco a dorsal mirando qué dorsal ocupa el hueco en ese fotograma, «to
    handle substitutions or role changes» [P] `utils/metric_utils.py:222-262`.
  - Izquierda y derecha del rol son relativas al sentido de ataque: el espejo en x cambia de equipo y de lado del rol;
    el giro de 180° cambia de equipo y conserva el rol [P] `utils/DST_Dataset.py:142-143,198-199`.
- **`CLS`**: 0 = fondo; 1 drive, 2 pass, 3 cross, 4 throw-in, 5 shot, 6 header, 7 tackle, 8 block [P]
  `evaluation.py:32`. Vale distinto de 0 solo en la fila del ejecutor y en el fotograma ancla: «augmenting each
  player's state with class labels, including a background class for non-action frames» [P] §3.1.2. La fila existe
  aunque el ejecutor no tenga caja.
- **`LEFT_TO_RIGHT`**: es el campo `team` de los eventos, «0 for the left team, 1 for the right team» [P] §3.1.2,
  README:47; el código lo obtiene como `hueco // 13` [P] `utils/metric_utils.py:267`. El orden de los equipos empieza
  por «the team attacking from the left» [P] <https://arxiv.org/html/2505.09455>. Nuestra medida: el equipo con valor
  1 tiene el portero en x ≈ 0,88 [C] `7.44…:52`. Todo cuadra con «posición del equipo en el orden de izquierda a
  derecha»: **1 no significa «ataca de izquierda a derecha», sino lo contrario** [I]. Se invierte al voltear la imagen
  (`utils/GNN_Dataset.py:413-415`) [P] y en el descanso [M].

## 6. Condiciones de uso

| Qué | Condición | Evidencia |
|---|---|---|
| Vídeo, datos tácticos y `tactical_data_format.txt` | Repositorio `SoccerNet/SN-PCBAS-2026` con acceso restringido y aprobación manual; `license: other` con enlace al NDA; sin sesión, HTTP 401 | [P] <https://huggingface.co/api/datasets/SoccerNet/SN-PCBAS-2026>, [M] |
| Casillas del formulario | «research and non-commercial use only»; «protected by copyright»; «not to share the dataset with anyone else»; firma electrónica del NDA | [P] misma URL |
| NDA (con KAUST) | Usos permitidos: «Use only for non-commercial research purposes and do not distribute to tiers» (sic); no concede licencia de propiedad intelectual (cl. 8); las obligaciones expiran a los dos años de la firma (cl. 10); ley saudí | [P] <https://docs.google.com/document/d/1Efz8yP-baa8CtcMB7SYIID7Bn5sH7sGTB4-u1YdVRf4/export?format=txt> |
| Devkit (código y JSON de eventos de train y val) | README: «Dataset annotations & baselines released under CC BY-NC 4.0. Redistribution of SoccerNet broadcast videos is prohibited under the NDA»; el fichero `LICENSE` es Apache-2.0 (contradicción; tratar como no comercial) | [P] README:310-312, `LICENSE` |
| Artículo | Los vídeos «remain subject to SoccerNet's current non-disclosure agreement» | [P] arXiv 2511.16183, «Data availability» |
| Test del artículo = conjunto de reto (partidos 0, 36, 50) | Verdad oculta; sus datos tácticos sí se distribuyen (`tactical_data_CHALLENGE.zip`); el servidor «will be prolonged after the SoccerNet challenge» | [P] HF, README:186 |

- Tamaños: datos tácticos de val 157 MB, train 2,46 GB, reto 155 MB (comprimidos); el repositorio entero, 236 GB [P].
  Última modificación 2026-10-04; no existe un `SN-PCBAS-2027` entre los 29 datasets de la organización [P]
  <https://huggingface.co/api/datasets?author=SoccerNet>.
- **¿Cuenta como dato público para otros retos de SoccerNet?** No está escrito. Las reglas del reto GSR 2027 exigen que
  los datos externos sean «publicly available under open licenses» y definen como privado lo que no es «accessible to
  all participants under the same conditions: older SoccerNet data are not private» [P] `RULES.md:31,33` de
  <https://github.com/SoccerNet/sn-gsr-2027> (commit `d928b97`). FOOTPASS cumple lo segundo y no lo primero: zona gris,
  hay que preguntarlo antes de entrenar con él algo que vaya a un envío [I]. Para **medir** no hay restricción. Detalle
  en la nota 11 §5.
- Para el producto: es un dato de investigación no comercial. Aquí se usa para medir; qué se puede derivar de él para
  algo comercial es decisión del usuario, no técnica [I]. Ver nota 12.

## 7. Métrica oficial del reto PCBAS y atribución de jugador

### 7.1 Qué exige

- Predicción = `[frame, team, shirt, class, score]`; verdad = `[frame, team, shirt, class, bbox, replay]`; un JSON por
  partición con una lista por mitad [P] README:120-160, `utils/metric_utils.py:397-410`.
- Se descartan las predicciones con confianza < 0,15; se ordenan por confianza; cada una se empareja con el evento
  libre más cercano **del mismo (team, shirt, class)** a ±12 fotogramas [P] `utils/metric_utils.py:482,499-505,530-538`,
  `evaluation.py:16-17`.
- `team` es el lado en esa mitad (0 izquierda, 1 derecha), no el club. Quien atribuya por club tiene que convertirlo
  por mitad [I].
- El devkit imprime precisión y recall por clase y un F1 micro (`:696`); el reto puntúa **Macro-F1** de las ocho
  clases [P] <https://arxiv.org/html/2607.07320> §3.2. Se anotan y puntúan también los eventos en repeticiones y
  primeros planos (§3.1 del informe) [P].
- Detalle del devkit: solo evalúa las mitades presentes en los dos ficheros; el aviso dice que las ausentes cuentan
  como fallos, pero el bucle no las recorre [P] `utils/metric_utils.py:434,461-463`.

### 7.2 Qué se ha publicado sobre atribución

- Clasificación 2026: 58,94 / 56,40 / 55,69 / 50,35 / línea base 46,41 / 46,06 / 44,63 de Macro-F1; 6 equipos, 124
  envíos [P] informe §3.3. Solo esa cifra conjunta.
- **Ninguno de los métodos descritos lee el dorsal del vídeo ni publica la exactitud de atribución aislada.** El informe
  resume cuatro de los seis equipos (§8.2: PCBAS-1, 2, 6 y 7) y los cuatro eligen entre las filas de los datos
  tácticos: los 26 huecos de rol de la línea base (PAVE <https://arxiv.org/html/2606.28389>, PCBAS-6 y Rawat) o «fixed
  player slots» con rol y lado (PC-SSAS) [P]. De los otros dos equipos no hay descripción.
- Lo más cercano: recall sin caja del ejecutor 3,9 % (TAAD), 2,6 % (TAAD+GNN) y 33,4 % (TAAD+DST) [P] artículo §4.3;
  una «jersey re-assignment» para cabezazo, entrada y bloqueo, sin cifra propia [P]
  <https://arxiv.org/html/2606.09679>; y el aviso de que pasar de rol a jugador con el dorsal propagado «can be
  unreliable near substitutions, changes in tactical assignment, or extended periods without a visible shirt number»
  [P] <https://arxiv.org/html/2608.01696>.

### 7.3 Lo que se puede sacar de las predicciones públicas [M]

El devkit trae las predicciones de las dos líneas base en val. Reimplementé el emparejamiento oficial y lo apliqué en
tres etapas: oficial; luego mismo lado y clase; luego solo clase. El Macro-F1 oficial que sale para TAAD+DST, 0,493,
coincide con el que Rawat da para la línea base en lo que llama «test set» [P]; no dice qué partidos son, y la
coincidencia sugiere que es val [I].

| Val (6 070 eventos), τ = 0,15, ±12 | TAAD | TAAD+DST |
|---|---|---|
| Oficial (clase + lado + dorsal): F1 micro · Macro-F1 | 0,410 · 0,244 | 0,719 · 0,493 |
| Clase + lado: F1 micro · Macro-F1 | 0,426 · 0,255 | 0,778 · 0,571 |
| Solo clase: F1 micro · Macro-F1 | 0,447 · 0,273 | 0,798 · 0,591 |
| De los aciertos de clase e instante: jugador correcto · lado bien y dorsal mal · lado mal | 91,7 · 3,5 · 4,8 % | 90,0 · 7,4 · 2,6 % |
| Jugador correcto si el ejecutor tiene caja (5 008) | 94,9 % | 94,7 % |
| … sin caja con otros en plano (448) · sin nadie (614) | 10,7 · 73,9 % | 48,2 · 68,0 % |

- Lectura: **con la identidad de Footovision regalada**, la línea base se equivoca de jugador en 1 de cada 10 eventos
  que detecta, y en 1 de cada 19 cuando el ejecutor se ve. Acertar siempre el jugador le daría como mucho +9,8 puntos de
  Macro-F1 (cota superior: el emparejamiento solo por clase puede casar eventos distintos) [I].
- Vectores de prueba para nuestra implementación de la métrica: `playbyplay_DST_val.json` → 4 267 aciertos, precisión
  0,735, recall 0,703; `playbyplay_TAAD_val.json` → 3 822 aciertos, 0,304 y 0,630 [M].

## 8. Cómo interpreta hoy nuestro código estas columnas

| Dónde [C] | Qué asume | Veredicto |
|---|---|---|
| `scripts/estado_juego/tracking_vs_footpass.py:38` | 25 fps | Correcto [P] |
| `…:47-49` | Dos mitades concatenadas; solo val | Correcto: `FRAME` es continuo [M]. Falta `--split` |
| `…:157` | Visible = ancho no NaN y > 0 | Correcto, pero incluye cajas interpoladas (§2): no todas son detecciones |
| `…:163` | `nadie` = fotogramas sin ninguna caja | Igual que la marca oficial `replay` [P]. No es solo repetición |
| `…:200` | Caja = esquina + tamaño | Correcto [P] |
| `…:205` | Identidad de la verdad = `PLAYER_ID` | **Correcto**: es la persona y vale todo el partido [M] |
| `…:230` | Fragmentos por (jugador, mitad) | Válido. El corte por mitad ya no es necesario: se puede medir por partido. La media sin ponderar mezcla titulares con suplentes de 5 minutos [I] |
| `…:235` | Cambios por minuto con paso 2 fijo | Frágil si cambia el `stride` |
| `…:312-316` | Club = `PLAYER_ID // 100`, una sola correspondencia por partido | **Correcto** [M]. Con `LEFT_TO_RIGHT` habría fallado en la segunda parte |
| `…:58` | Descarta `jersey` de nuestros tracks | Falta: el dorsal nunca se compara con `SHIRT_NUMBER` |
| `…:37` | Campo de 105 × 68 m | Sin respaldo de la fuente; hipótesis razonable |
| `scripts/estado_juego/preparar.py:48-52` | El hueco de cada jugador es el orden de su fila dentro del fotograma | **Dudoso como identidad**: no está indexado por id ni por rol; tras un cambio el orden puede moverse. Inocuo para un modelo de conjunto; no reutilizar ese índice. Comprobar el orden real (§8.1) |
| `…:60` | «equipo» = `left_to_right` | Es el lado y cambia en el descanso. Vale como rasgo; no es el club |
| `…:62` | Rol tal cual | Correcto; cambia en el tiempo [P] |
| `scripts/spotter_tv/build_labels.py:57-59,62` | Mapa de clases; 25 fps | Correcto [P] |
| `…:153-159` | G1 con caja · G2 nadie · G3 otros | G1 = `bbox 1`; G2 = `replay 1`; G3 = el resto. 5 008 = 5 008 [M] |
| `…:164-166` | Guarda `player_id`, `shirt`, `role`; **no guarda el lado** | **Falta**: sin la columna 2 no se puede calcular la métrica oficial desde estos JSON. `int(row[3])` fallaría si hubiera un dorsal NaN (el devkit lo contempla, `metric_utils.py:230`) |
| `scripts/benchmark/eval_bas.py:108` | `team` = left si la columna 2 vale 0 | Correcto [P] |
| `scripts/estado_juego/preparar_tracking.py:80,99-101` | Portero = rol 1; `left_to_right` por (grupo, mitad) | Correcto [P][M] |
| `docs/comparativa_benchmark/7.44…:48` (y el encargo común) | «id (100-110 / 200-211)» | **Inexacto**: es solo `game_18_H1`. El rango es 100-115 / 200-215 [M] |
| `docs/comparativa_benchmark/7.41…:30` | «Exactamente 22 filas por fotograma» | Sin comprobar con expulsiones (§1.4) |

Ninguna interpretación es incorrecta en el código del banco. Lo que hay que tocar son las dos faltas (dorsal en el
banco, lado en las etiquetas) y el dato del rango.

### 8.1 Comprobaciones pendientes sobre el h5 (CPU, un minuto por partición)

Probado aquí con un h5 sintético en el contenedor [M]; falta lanzarlo donde estén los datos:
`python comprobar_h5.py datasets/SoccerNet/pcbas-2026/labels/val_tactical_data.h5`.

```python
import sys, h5py, numpy as np
with h5py.File(sys.argv[1], "r") as h:
    for k in sorted(h):
        a = h[k][:]
        fr, pid, vis = a[:, 0].astype(np.int64), a[:, 1].astype(int), ~np.isnan(a[:, 9])
        uf, n = np.unique(fr, return_counts=True)
        club = [np.unique(fr[pid // 100 == c], return_counts=True)[1] for c in (1, 2)]
        ids = np.unique(pid)
        varios = lambda col: sum(len(np.unique(v[~np.isnan(v)])) > 1 for v in (a[pid == p, col] for p in ids))
        cortos = huecos = lineales = 0
        for p in ids:
            s = a[(pid == p) & vis]
            s = s[np.argsort(s[:, 0])]
            falta = np.diff(s[:, 0]) - 1                      # fotogramas sin caja entre dos con caja
            huecos += int((falta > 0).sum()); cortos += int(((falta > 0) & (falta < 50)).sum())
            if len(s) > 2:                                    # segunda diferencia nula = caja interpolada
                recto = np.abs(np.diff(s[:, 9:13], 2, axis=0)).max(1) < 1e-6
                lineales += int((recto & (falta[:-1] == 0) & (falta[1:] == 0)).sum())
        print(f"{k}: fotogramas {uf[0]}-{uf[-1]}, paso 1 en {int((np.diff(uf) == 1).sum())} de {len(uf) - 1} | "
              f"ids {ids.min()}-{ids.max()} ({len(ids)}) | filas/fotograma {n.min()}-{n.max()}, por club "
              f"{[f'{c.min()}-{c.max()}' for c in club]} | dorsal NaN {int(np.isnan(a[:, 3]).sum())} | ids con >1 dorsal "
              f"{varios(3)}, >1 lado {varios(2)}, >1 rol {varios(4)} | huecos de caja < 50 fotogramas {cortos} de {huecos} | "
              f"cajas en tramo lineal {lineales} de {int(vis.sum())} | orden de filas del primer fotograma "
              f"{pid[fr == uf[0]].tolist()}")
```

Qué debe salir si esta nota acierta: paso 1 en todos los fotogramas (25 fps); ids hasta 115 / 215; «>1 dorsal» y
«>1 lado» a 0 en todas las mitades; «>1 rol» mayor que 0; «huecos < 50» a 0 o casi; y una fracción apreciable de cajas
en tramo lineal. Lo que no se sabe: si algún club baja de 11 filas (expulsión), si hay dorsales NaN y en qué orden
vienen las filas.

## 9. Recomendaciones para el banco de identidad

**Clave de identidad de la verdad**

- Usar `(partido, PLAYER_ID)`. Nombre legible: `(PLAYER_ID // 100, SHIRT_NUMBER)`. Son equivalentes [M].
- Evaluar por **partido entero**, no por mitad: el id cruza el descanso [M]. Dar también la cifra por mitad para comparar
  con §7.44.
- Club = centena, con una única correspondencia grupo ↔ club por partido (como ahora). Eso además mide si nuestro
  agrupamiento de equipos aguanta el cambio de campo, que en la verdad es explícito (`LEFT_TO_RIGHT` se invierte).
- El dorsal solo no identifica: los dos equipos comparten entre 2 y 12 dorsales en cada partido (mediana 7, 51 de 51
  partidos) [M].
- Para la métrica oficial, convertir club → lado por mitad con la columna 2.

**Plantilla**

- La alineación sale gratis de la verdad: ids x00-x10 = titulares, x11-x15 = suplentes [M]. Sirve como oráculo de
  plantilla para medir la cota superior; no es dato permitido en el reto GSR 2027 (`RULES.md:23`) [P].
- Datos para dimensionar el lector de dorsal [M]: el 66,8 % de las identidades lleva dorsal de dos cifras; en un equipo
  mediano, el 25 % de los jugadores tiene un dorsal contenido en el de un compañero (7 y 17): una lectura parcial no
  decide sin la plantilla.

**Sustituciones**

- Sacar del h5 el intervalo de presencia de cada id (primer y último fotograma con fila). La restricción real es «como
  mucho 11 a la vez por equipo y hasta 16 en el partido», y un sustituido no vuelve [M][I].
- Ponderar por fotogramas visibles y dar titulares y suplentes por separado: un suplente de 5 minutos no puede pesar
  como un titular en «identidades por jugador».
- Una identidad predicha cuyo (club, dorsal) no está en la plantilla es un error distinto de una confusión entre dos
  jugadores reales: contarlo aparte.
- Hay un cambio antes del descanso en al menos 13 de 51 partidos [M]: no suponer que la primera parte es de plantilla
  fija.

**Porteros**

- Portero = `ROLE_ID == 1` en ese fotograma, nunca el id x00 [M].
- SoccerMaster no les da dorsal: evaluar su identidad como (club, portero) frente al id que tenga el rol 1 en ese
  intervalo, y sacarlos de la cifra de exactitud de dorsal [I].
- Aparecen poco en TV: darlos como fila aparte para que no se diluyan ni inflen la media [I].

**Fotogramas que excluir o separar**

1. Los que el h5 no cubre (antes del inicio, entre las dos partes y después del final) [C]
   `scripts/benchmark/visibilidad_footpass.py:23`.
2. Los `nadie` (sin ninguna caja): fuera de la puntuación de identidad y de detección. Son además los puntos donde
   nuestro enlace no debe encadenar posiciones (la pantalla enseña otra escena) [I].
3. Las cajas en tramo lineal (interpoladas): informar con y sin ellas. Si la pureza o los cambios de identidad se mueven
   mucho, parte de los «cambios» actuales (9-13 por minuto) son de la verdad y no nuestros [I].
4. Para posición: solo filas con caja. Las imputadas, nunca (§4).
5. Los eventos caen en cualquier fotograma y nuestro tracking va a paso 2: buscar el ejecutor en ±1 [M].

**Qué NO se puede medir con FOOTPASS**

- La identidad en las melés: las cajas de varios jugadores se descartaron, y es justo donde se producen los cambios.
- La identidad y la posición durante repeticiones y primeros planos.
- El error absoluto: la verdad es otra cadena automática sin error publicado. Una discrepancia no es necesariamente un
  fallo nuestro; diferencias de 1-2 puntos no significan nada sin auditar una muestra a mano [I].
- La posición de los que están fuera de cámara (imputada y acoplada a los eventos).
- Precisión de detección, DetA, MOTA y falsos positivos: las cajas no son exhaustivas. Tampoco árbitros ni balón.
- La legibilidad del dorsal: la verdad da el número siempre, se lea o no en la imagen. «Dorsal correcto» mide
  identificación, no lectura.
- La fragmentación del tracking de Footovision: solo se publica la identidad final.
- Reentradas de menos de 2 s: están rellenadas.
- Identidad entre partidos distintos (anonimizados) y cualquier cosa del dominio amateur.

**Referencia externa para «quién»**: 90,0 % de jugador correcto entre los eventos acertados y 94,7 % con el ejecutor en
plano, con la identidad de la verdad como entrada (§7.3). Nuestra cadena, que lee la identidad del vídeo, hay que
compararla con el 94,7 %, no con el Macro-F1 del reto.

## 10. Qué corrige esta nota

| Dónde | Decía | Es |
|---|---|---|
| Encargo común §5, §7.44:48, nota 08 §2.3 | ids 100-110 / 200-211 | 100-115 / 200-215; el 211 era un cambio en la primera parte de `game_18` |
| R3 §9 duda 1 | «puede ser un hueco que hereda el suplente» | Es la persona; el suplente estrena id |
| R3 §9 duda 2 | «¿se mantiene el id entre mitades?» | Sí, y el dorsal; lo que cambia es `LEFT_TO_RIGHT` |
| R3 §8 fila 2 | Verificar `PLAYER_ID` antes de nada | Resuelto en los instantes de evento; queda el guion de §8.1 como confirmación |
| Nota 08 §2.1 | El campo `replay` «sirve para separar vivo y repetición» | Solo dice que nadie tiene caja en ese fotograma, y solo existe en los eventos |
| Notas 03 y 08 | La cobertura de caja del 81,5 % | Es tras interpolar: las cajas del h5 ya están interpoladas |

## 11. Sin verificar

- **El h5**: no está aquí. Todo lo de §1 sale de 79 385 instantes de evento con caja; falta confirmarlo en todas las
  filas con el guion de §8.1.
- Filas por fotograma tras una expulsión y qué pasa con el id del expulsado.
- Si `SHIRT_NUMBER` tiene NaN en alguna fila y en qué orden vienen las filas de un fotograma.
- Qué fracción de las cajas es interpolada y en qué consiste la «extrapolation».
- Si hay cajas en planos en vivo que no son de la cámara principal.
- `tactical_data_format.txt` (365 bytes) y la ficha de Hugging Face: restringidos (HTTP 401). Quien tenga la descarga
  puede leerlos; es la única descripción oficial del formato que no he visto.
- La versión publicada en CVIU (HTTP 403) y el registro de HAL: solo he leído arXiv v1 (2025-11-20, única versión).
- El informe de certificación FIFA EPTS de Footovision: no localizado; solo consta la frase del artículo.
- Codabench 11232: pide sesión. No he leído las reglas del reto PCBAS 2026 ni sé si el servidor sigue abierto.
- Unidades de `X_SPEED, Y_SPEED` y dimensiones reales del campo: no documentadas.
- Qué club es el 1xx (¿local?).
- El orden exacto de los ids de suplente (por entrada es una inferencia).
- Qué partidos forman el «test set» de Rawat y cómo atribuyen jugador los dos equipos del reto sin descripción.
- Que 1 en `LEFT_TO_RIGHT` sea el equipo de la derecha **de la imagen**: sale de tres fuentes coherentes, no de mirar
  un fotograma.
- Si FOOTPASS vale como dato externo en los retos de 2027: no está escrito.
- La página del FIFA la leí a través de un resumen automático, no directamente.

## 12. Fuentes

- Artículo: Ochin et al., «FOOTPASS», arXiv 2511.16183 v1 — <https://arxiv.org/html/2511.16183>
- Devkit: <https://github.com/JeremieOchin/FOOTPASS> (commit `f63f37c`, 2026-06-17; único repositorio que existe:
  `Footovision/FOOTPASS`, que cita el README, y `SoccerNet/sn-pcbas` no existen [M])
- Hugging Face: <https://huggingface.co/datasets/SoccerNet/SN-PCBAS-2026> ·
  <https://huggingface.co/api/datasets/SoccerNet/SN-PCBAS-2026>
- NDA de SoccerNet: <https://docs.google.com/document/d/1Efz8yP-baa8CtcMB7SYIID7Bn5sH7sGTB4-u1YdVRf4/export?format=txt>
- Informe de los retos 2026: <https://arxiv.org/html/2607.07320> §3 y §8.2 (copia local
  `docs/estado_del_arte/papers/SoccerNet-2026-results-2607.07320v1.md:129-170,450-470`)
- Participantes: PAVE <https://arxiv.org/html/2606.28389> · Rawat <https://arxiv.org/html/2606.09679> · ME-DST
  <https://arxiv.org/html/2608.01696>
- Ochin et al., «Beyond Pixels» (DST, dataset privado de Footovision): <https://arxiv.org/html/2505.09455>
- Reglas GSR 2027: <https://github.com/SoccerNet/sn-gsr-2027> `RULES.md` (commit `d928b97`, 2026-11-25)
- FIFA, EPTS de TV: <https://inside.fifa.com/innovation/news/assessing-the-quality-of-player-tracking-data-generated-using-broadcast-footage>
- Local: `scripts/estado_juego/{tracking_vs_footpass,preparar,preparar_tracking,comprobar}.py`,
  `scripts/spotter_tv/build_labels.py`, `scripts/benchmark/eval_bas.py`,
  `docs/comparativa_benchmark/7.41_…md`, `7.42_…md`, `7.44_…md`, `docs/datasets_catalogo/4B_util_en_el_futuro.md`
