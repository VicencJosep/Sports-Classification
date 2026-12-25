# Diseño: de tracklets a jugadores con nombre, cámara suavizada y posiciones fuera de plano

Anexo de [plan.md](plan.md). Todo lo de este fichero corre en CPU sobre el volcado de [volcado.md](volcado.md) y se
ajusta solo en desarrollo ([evaluacion.md](evaluacion.md)). Marcas: **[M]** medido en el repo (§7.NN de la comparativa
o nota 13 o 14), **[C]** leído en el código, **[P]** publicado (nota NN de
`docs/investigacion/research_notes/Estado del arte identidad persistente y posiciones/`, o el informe de
`docs/investigacion/reports/`), **[I]** valor de partida sin medir. Todos los umbrales de este fichero son [I] salvo
que digan otra cosa: se fijan en desarrollo, cada uno ajustado en un partido y comprobado en el otro.

## 1. Qué es una identidad

- `tracker_id` sigue siendo un identificador de **tracklet**: lo emite BoT-SORT, muere tras 60 actualizaciones sin
  emparejar (4,8 s a paso 2; 2,4 s a paso 1) y no se reutiliza [C `config.py:51`, `core/tracking.py:762`]. No se
  reescribe: de él dependen `teams.json`, el backend y el banco.
- **Segmento** = `(tracker_id, f0, f1)`: un tracklet entero o el trozo que queda tras un corte. Es la unidad a la que
  se asigna identidad.
- `player_id` es nuevo: un entero ≥ 1 por persona dentro del partido, con estado `named` (equipo y dorsal),
  `anonymous` (jugador real al que no se le ha leído dorsal) u `official` (árbitro). La etiqueta legible (`0-17`,
  `1-GK`, `0-anon-3`, `ARB`) se deriva de él. Un segmento sin `player_id` queda «sin asignar».
- La capa es **offline**: lee el partido entero y decide con toda la evidencia. Abstenerse es una salida válida: un
  hueco cuesta menos que una identidad equivocada. Interpolar por tracklet no ayudó a la segunda etapa de eventos
  (62,9 sin interpolar; 62,0 con huecos ≤ 1 s; 62,6 con ≤ 3 s [M §7.44]).

## 2. Capa de identidad (`core/identity/`, nuevo; CLI `scripts/identidad/enlazar.py`)

Señales, de más a menos fiable: exclusión temporal (dos cajas a la vez no son la misma persona), equipo (96 % [M
§7.44]), dorsal votado, apariencia adaptada al partido y posición en el campo (solo con H del modelo).

Los módulos de identidad de `sn-gamestate` que hay en `Soccer_Master/` no se reutilizan: no importan con Python 3.12 y
pandas 3, su voto con filtro falla, no comprueban equipo, rol, distancia ni huecos, funden por dorsal a todo o nada y
son GPL-3.0 [M nota 14]. Las reglas se reescriben.

### 2.1 v0: reglas con abstención

| # | Paso | Qué hace | Puerta |
|---|---|---|---|
| 1 | Planos y «directo» (`core/shots.py`, nuevo) | Corte = salto de la diferencia de gris del volcado (`diff`) o GMC sin solución. Un plano es directo si ≥ 50 % de sus calibraciones tienen H del modelo y el alto mediano de caja es < 300 px. Todo tracklet se parte en cada corte. Los segmentos de planos que no son directo **votan la plantilla** (un primer plano lee bien el dorsal) pero no dan semillas ni entran en exclusión ni en cinemática | PD |
| 2 | Tabla de segmentos | Por segmento: fotogramas, rol votado, equipo y su margen **recalculados desde el PRTReID del volcado** (distancia de cada detección a los dos centroides), evidencia de dorsal, apariencia (media y 5 medoides, sin las detecciones solapadas con otra caja a IoU ≥ 0,3 ni las cortadas por el borde), posición de entrada y de salida (mediana de 0,5 s, solo con H del modelo) y borde de imagen por el que entra y sale. Fuera: rol `other` y menos de 0,5 s | P0, P-eq |
| 3 | Cortes de pureza | Además de los cortes de plano: (a) dos dorsales incompatibles (ninguno es lectura parcial del otro) con masa ≥ 3 cada uno; (b) cambio de equipo sostenido ≥ 1 s (Viterbi sobre el margen por detección, como `core/team_possession/decode.py`); (c) hueco interno ≥ 1 s, porque un track perdido se recupera solo por apariencia [C `core/tracking.py:652-673`] | P2 |
| 4 | Voto de dorsal con rechazo | Las cabezas se entrenaron con focal sigmoide [C `Soccer_Master/SoccerMaster/configs/default.yaml:177`]: la probabilidad de cada número es su sigmoide, no un softmax, y la clase 100 significa «no legible en este fotograma», no «sin dorsal». Cuando gana un número su sigmoide vale solo 0,20-0,48, y la cabeza holística y las de dígitos discrepan en el 40 % de las lecturas con número (típico: 9 frente a 19) [M nota 14]. Por eso: temperatura por cabeza calibrada en desarrollo; acuerdo entre cabezas = evidencia completa, desacuerdo = evidencia parcial para las dos lecturas. Calidad `q` = 0 si la caja está solapada o mide menos de 40 px de alto (corte probablemente optimista: lo fija la curva de acierto por alto). Una lectura solo cuenta si coincide con una vecina en ventana de 3. `S(n) = Σ q·c`; una lectura de un dígito da crédito parcial a los dorsales de dos dígitos de la plantilla que lo contienen (el 48 % de los errores publicados es leer dos dígitos como uno [P nota 03]). Rechazo: «sin dorsal» si `Σ S < 3`; «ambiguo» si la cuota del primero < 0,8 | P1 |
| 5 | Plantilla por equipo | Inducida: dorsal sostenido por ≥ 5 segmentos con voto en ≥ 3 minutos distintos; dos dorsales confundibles (7 y 17) se aceptan ambos solo si coinciden alguna vez en el mismo fotograma. Cada dorsal lleva un intervalo de actividad (primera semilla − 3 min, última + 3 min). Una **sustitución es una ventana**, no un instante: el que entra y el que sale coexisten junto a la banda; el límite de 10 de campo se aplica sobre presencia confirmada (semillas), no sobre los intervalos. Toda asignación posterior elige solo entre identidades activas en ese momento. En amateur, lista de intervalos por dorsal: allí hay cambios de ida y vuelta [P informe]. Modos: `--plantilla fichero.json` (la da el usuario) y `--plantilla-oraculo` (cota, desde el h5) | P3 |
| 6 | Semillas y fusión por clave | Semilla = segmento en directo, de rol jugador, con margen de equipo alto y un dorsal de la plantilla con probabilidad calibrada ≥ 0,9. Por masa decreciente, una semilla entra en su identidad si esta no tiene ya un segmento en esos fotogramas (en el clip amateur local, el 9 % de los pares de semillas con la misma clave coinciden en el tiempo [M]: la exclusión se comprueba siempre) y el salto desde el anterior y hasta el siguiente es recorrible (veto físico solo con H del modelo en los dos extremos: 5 m + 9 m/s · Δt). Se mide frente a la alternativa «el dorsal solo vota» (en LTPI poner el dorsal como primera etapa no mejora: 0,709 frente a 0,716 [P nota 06]) | P1 |
| 7 | Cosido corto | Un segmento que acaba dentro de la imagen, en directo, se enlaza con el que nace ≤ 3 s después si es del mismo equipo, no coexisten y la posición es compatible (H del modelo en los dos extremos). Solo une, nunca pone nombre. Si P0 sale > 2, este paso va antes del 5 | G6 |
| 8 | Porteros y árbitros | Portero = rol votado `goalkeeper`; su equipo es el que defiende ese lado en ese periodo (mediana de x de sus jugadores de campo, que además detecta el cambio de lado del descanso); uno por equipo en cada instante. Respaldo geométrico (el jugador más retrasado de cada equipo dentro de su área), porque los autores de SoccerMaster admiten porteros clasificados como jugadores [P informe]; el acierto del rol por segmento se mide contra `ROLE_ID == 1`. SoccerMaster no lee dorsal a porteros ni árbitros [P nota 03]. Árbitro = rol votado `referee` → `official`, fuera de las plantillas **y de la exclusión** (hay asistentes en las bandas) | — |
| 9 | Propagación por apariencia | Para cada segmento sin semilla: candidatas = identidades activas de su equipo sin solape temporal con él; puntuación = coseno medio con las semillas de esa identidad más cercanas en el tiempo (galería, no centroide). Asignación voraz por margen decreciente, actualizando la exclusión. Se asigna solo con margen y puntuación por encima de los umbrales que dan exactitud ≥ 95 % en desarrollo; el resto queda sin asignar | P-ap, P4 |

Esto no es la recuperación online por apariencia que §7.10 descartó: aquí hay anclas con nombre, plantilla cerrada,
exclusión y abstención, y cada paso tiene su puerta.

### 2.2 v1: apariencia del partido y asignación global (solo si P4 no se cumple con v0)

- **Apariencia adaptada**: por equipo, análisis discriminante lineal con las semillas como clases y regresión logística
  encima (`sklearn`). Con los tracklets como clases, que es la receta de HAT [P nota 02], un jugador quedaría separado
  de sí mismo. Se aparta el 20 % de los segmentos semilla de cada jugador: da una exactitud interna que no necesita
  verdad y sirve también en amateur. El rasgo (OSNet, token de consulta, PRTReID o concatenados) lo elige el banco de
  re-asociación (puerta P-ap).
- **Asignación global** por equipo y mitad con `scipy.optimize.milp`: una etiqueta como mucho por segmento; cada
  etiqueta, un segmento como mucho en cada instante; saltos imposibles excluidos; etiquetas solo dentro de su intervalo
  de actividad. La puntuación sale de un clasificador ajustado en un partido de desarrollo y comprobado en el otro (es
  un componente aprendido: ver J4 en [evaluacion.md](evaluacion.md) §1). Los términos de pares se limitan a hermanos de
  un corte y a segmentos consecutivos a ≤ 8 s con ≤ 4 vecinos: sin ese límite el programa no escala (13.978 pares
  agotan 600 s; 6.711 se resuelven en 23,5 s [M sintético, panel de diseño]). Se queda solo si mejora ≥ 1 punto al
  voraz.
- **Anónimos**: los segmentos de jugador sin asignar se agrupan por equipo con la restricción «no pueden ir juntos si
  se solapan»; un grupo que suma ≥ 2 min pasa a ser una identidad `anonymous`.
- **Pista joven absorbida**: cuando un grupo sin nombre consigue por fin una lectura firme, toda su identidad
  provisional se funde con la del dorsal (idea de PHALP++ [P nota 10]).
- `id_conf`: isotónica del coste de cambiarle la etiqueta al segmento.

### 2.3 Escalera del dorsal (si P1 no se cumple) y v2

Por orden de coste; cada peldaño entra solo si el anterior no basta:

1. Sigmoides calibradas, cabezas de dígitos y plantilla: ya están en la v0.
2. **Cabeza nueva sobre el token, en CPU.** Todos los logits de atributos son una función lineal exacta del token de
   256 dimensiones [M nota 14]: una cabeza distinta es una regresión logística sobre el volcado, ajustada con los
   dorsales de FOOTPASS de un partido de desarrollo y comprobada en el otro. Sin GPU.
3. **Lector sobre recortes a resolución nativa** (trabajo J5a). SoccerMaster lee sobre el fotograma reducido a
   512 × 512 [C `core/tracking.py:396`, `:465`]: un jugador de 102 × 40 px, la mediana en televisión [P informe],
   queda en ≈ 48 × 11. Candidato: PARSeq afinado de Koshkina y Elder (código CC BY-NC: solo para medir) [P notas 03 y
   12].
4. **VLM solo sobre las semillas dudosas** (trabajo J5b): Qwen3-VL-8B (Apache-2.0, 16,6 GB), con muestreo por
   bisección y parada con 3 respuestas iguales, sin el respaldo de «un voto basta» de la línea base del reto [P nota
   11 §6.1]. Pide bajar pesos y quizá tocar la imagen del contenedor: decisión del usuario.
5. **Alineación del usuario y confirmación humana.** La alineación cierra la plantilla (en LTPI sube el acierto del
   dorsal entre lo asignado de ≈ 51 % a ≈ 82 % [P informe]). La confirmación son ≤ 30 grupos de segmentos por
   partido; una inscripción útil pide ≥ 60 s por jugador (LTPI: 0,652 con 30 s, 0,704 con 60 s, 0,712 con 120 s [P
   informe]).

Lo demás de la v2 entra solo si la puerta P5 lo señala: ReID afinado por partido con positivos del segmento y
negativos por co-ocurrencia; galería por orientación (el dorsal se lee de espalda); prior de zona por rol. La
formación sola no identifica (58,4 % [P informe]): solo como señal extra.

### 2.4 Oráculos

Cada medida de identidad se acompaña de cuatro cotas: **O1** semillas perfectas, **O2** propagación perfecta (techo ≈
pureza del segmento), **O3** equipo perfecto y **O4** máscara de directo tomada del h5. El mayor salto dice dónde
invertir; ningún componente nuevo entra sin ese dato.

## 3. Cámara y homografía

Hoy: H libre de 8 parámetros por fotograma con PnLCalib a paso 5 [C `core/homography.py:431`, `config.py:262`],
anclas «fiables» y propagación encadenando flujo óptico desde una sola ancla hasta 5 s [C `core/camera_motion.py`].
Error con H del modelo 0,54-0,62 m de mediana; con H propagada 1,12-2,59 m y p90 de 13,4-14,9 m; H en el 69-75 % de
los fotogramas [M §7.44; la primera cifra está contaminada por la fuga del §3.1]. Lo que justifica trabajar la cámara
es esa medida propia, no lo publicado.

| Etapa | Qué | Dónde | Entra si |
|---|---|---|---|
| H0 | Arreglar la fuga, guardar la procedencia de cada muestra (`h_source`, `h_gap_s`) y medir error por origen y por distancia al ancla, y cobertura sobre jugadores visibles en directo | `core/camera_motion.py:165`, `core/homography.py:389`, banco | Siempre; no necesita GPU. Se mide en desarrollo; sobre las cachés de val de §7.44 solo dentro de una apertura registrada |
| H1 | Arreglos baratos: anclas solo con roles jugador y portero y margen de 3 m (hoy cuentan todos los roles con 20 m [C `core/homography.py:89`, `core/camera_motion.py:107-125`]); mezclar la propagación desde el ancla anterior y la siguiente con peso inverso al hueco; alcance `g*` = mayor hueco con p90 ≤ 4 m | `core/camera_motion.py` | Solo con `game_10` y `game_21`. Cada arreglo se queda si mejora su cifra sin perder más de 2 puntos de cobertura |
| H2 | Resolver en CPU desde los picos crudos del volcado: barrido de umbrales de puntos y líneas contra FOOTPASS (moverlos cambia la H 1,0 m de mediana en 20 fotogramas de un plano [M nota 13]); picos de las cabezas de campo de SoccerMaster como segunda opinión (veto si discrepan > 10 px); paso de calibración simulado (2, 4, 5, 10) | `solve_from_raw` (nuevo) | Siempre que exista el volcado; cuesta minutos de CPU |
| H3 | Pista de cámara PTZ: centro, roll y k1 compartidos por grupo de planos; pan, tilt y log-focal por fotograma; flujo óptico como odometría de 3 grados de libertad; Kalman + suavizador RTS entre fijaciones; cascada de rechazo; covarianza por muestra | `core/camera_model.py`, `core/camera_track.py` (nuevos) | Si la puerta G3 no se cumple con H1 y H2; y en todo caso antes de volver a amateur |

Origen de cada H, en los tres vocabularios que conviven:

| Caché de hoy (`.homography_prop.jsonl`) | Banco de §7.44 | `h_source` nuevo |
|---|---|---|
| `source: "model"` (ancla fiable), o registro sin clave `source` (`.homography.jsonl`) | `model` | `model` |
| `source: null` con H: modelo no fiable y sin ancla cerca (la fuga) | `model`, mal contado | `untrusted`, con la H anulada |
| `source: "propagated"` + `anchor_gap_s` | `propagated` | `propagated` + `h_gap_s` |
| — | — | Con H3: `fijacion`, `puente`, `extrapolada` |
| Sin H | Sin H | `none` |

### 3.1 La fuga (H0)

`propagate` conserva la H del modelo de un fotograma **no fiable** con `source` nulo cuando no encuentra ancla a
menos de 5 s; `HomographySequence.load` solo descarta `homography is None` y el banco la cuenta como «model» [C
`core/camera_motion.py:136-180`, `core/homography.py:380-394`, `scripts/estado_juego/tracking_vs_footpass.py:64-77`].
Tres cambios: el escritor anula esa H y marca `source: "untrusted"`; el lector salta los registros cuyo
`rec.get("source", "model")` es nulo o `"untrusted"` (la clave ausente sigue siendo modelo, así que las cachés planas
cargan igual y las ya escritas se arreglan sin recalcular el flujo); el banco separa «no fiable» de «model». Con solo
el tercero y los ficheros existentes se mide cuánto pesaba. No hay ningún test de `propagate` ni de
`HomographySequence`: se añaden con el arreglo.

### 3.2 Por qué una pista de cámara (H3), y por qué detrás de una puerta

- Una cámara de televisión o sobre trípode gira y hace zoom desde un punto casi fijo. Fijado el centro, cada
  fotograma tiene 3 incógnitas en vez de 8 y bastan 2 puntos del campo en vez de 4 [P nota 05]. En el prototipo local
  el ajuste con centro compartido cierra igual que la cámara libre (5,1 frente a 5,0 px de RMS) y con 2-3 puntos
  queda a 0,10-0,24 m de la solución con todos [M nota 13; un plano de 1,5 s, sin verdad: prueba estabilidad, no
  exactitud].
- Entre dos fijaciones el error máximo cae a mitad de tramo y vale la mitad que encadenando desde un solo lado; hoy
  la propagación parte de una sola ancla.
- Lo publicado no dice que lo temporal gane a la red. En BroadTrack, de los 19,7 puntos de JaC@5 la distorsión radial
  aporta 12, el flujo 1,9 y el trípode 0,8, y fijar el centro de forma rígida pierde 5,9; el mejor JaC@5 de ese test,
  69,38, es de un calibrador por fotograma sin modelo temporal [P nota 05 e informe]. Lo temporal da cobertura y
  estabilidad; la exactitud la deciden el modelo de lente y la red. Por eso el centro va como prior suave por grupo de
  planos y k1 dentro del modelo.
- La cámara que se deduce de una sola H es demasiado ruidosa para un filtro fino (focal entre 2.544 y 5.271 px en 20
  fotogramas buenos [M nota 13]): la cascada usa plausibilidad gruesa y el residuo con centro compartido.
- `SequentialCalib`, que venía en la copia local de PnLCalib, no sirve de atajo: casi no usa el fotograma anterior,
  deja libre el centro y rechaza 8 de 20 fotogramas [M nota 13].
- **Regla de parada.** El punto de apoyo de la caja se mueve 3,7 px por fotograma de mediana y la perspectiva lo
  amplifica [M `docs/uso/homografia.md:61-67`]: cuando el error de posición deja de bajar al mejorar la cámara, lo que
  queda es la caja y no se sigue refinando la cámara.

Cascada de rechazo de una fijación, contada por causa: cámara implausible (altura fuera de 3-60 m, centro sobre el
terreno, roll > 5°, centro a > 5 m del de su grupo); residuo con centro fijo > 3σ; innovación del filtro fuera del
99,9 % (aquí caen las inversiones izquierda-derecha); menos del 90 % de los jugadores dentro del campo con 3 m de
margen; escala (alto de caja frente al alto proyectado de 1,75 m fuera de 0,7-1,4).

Salidas por fotograma: parámetros y covarianza, `h_source`, tiempo a la fijación anterior y a la siguiente, plano,
grupo y **huella** (la parte del campo que ve la cámara). Además un `.homography.jsonl` compatible, para que
`project_tracks` siga funcionando sin cambios.

Incertidumbre de cada posición: primero una tabla empírica de σ por estrato (alto de caja × tiempo a la fijación),
medida en desarrollo. Si la puerta G4 pide más: `Σ_xy = J_θ Σ_θ J_θᵀ + J_u Σ_u J_uᵀ + σ₀² I` (cámara, pie de la caja y
suelo), con 4 escalares por máxima verosimilitud [P fórmula de UCMCTrack, nota 05]. Usos: puerta del cosido corto,
peso de cada muestra en la cinemática y regla de publicación del §5.

## 4. Cinemática (`core/kinematics.py`)

Hoy agrupa por `tracker_id` [C `core/kinematics.py:97`, `:141`]: gana un parámetro `id_field`. Función nueva
`smooth_identity` junto a `series_kinematics`: Kalman + RTS de velocidad constante en el campo por `player_id`, con la
σ de cada muestra y ruido de aceleración de 3 m/s². Un enlace con `id_conf` < 0,9 no se suaviza de un lado a otro: sus
extremos quedan como tramos separados. La distancia solo suma muestras observadas.

Tres reglas de distancia, una por uso: el **veto de enlace** (5 m + 9 m/s · Δt: un enlace no puede exigir un esprint
máximo sostenido), el **tope de cinemática** (12 m/s de pico instantáneo [C `core/kinematics.py:29`]) y el **margen
de campo** (3 m, para anclas y fijaciones).

## 5. Fuera de plano (`core/offscreen.py`, nuevo)

El error lo manda la duración del hueco: publicado, sin entrenar y en causal, 3,3-3,7 m hasta 2 s, 7,2-8,9 m de 2 a
9,6 s y 15,6-16,9 m por encima, y el 50-57 % de las muestras ocultas llevan más de 9,6 s fuera [P nota 07].

| Peldaño | Cuándo | Cómo | `pos_state` |
|---|---|---|---|
| E0 | Hay caja y cámara | Proyección con su σ | `observed` |
| E1 | Hueco ≤ `T_puente` (como mucho 2 s, puerta G9) entre dos apariciones del **mismo `player_id`** con `id_conf` ≥ 0,9 en los dos extremos | Suavizador diferido del §4 entre extremos, con tope de velocidad | `bridged` |
| E2 | Hueco mayor | Ancla de rol: cada compañero visible vota el centroide del equipo; el oculto va en ese centroide más su desplazamiento habitual (Choi B4, MIT, un fichero, CPU [P nota 07]) | `anchored` |
| E3 | Lo mismo en diferido | Mezcla de E1 desde los dos extremos y de E2, con peso que decae con el tiempo oculto; la huella de la cámara corrige: un estimado que cae dentro de la huella sin detección durante > 1 s se empuja a su borde | `anchored` |
| E4 | Solo si la puerta G12 lo pide | Desplazamientos de rol aprendidos (regresión con el balón como variable) y, después, una red tipo MIDAS | `learned` |

Los lectores de Metrica y de IDSSE para el banco A ya existen [C `core/team_possession/io_metrica.py`,
`io_sportec.py`].

Dos usos que cierran el círculo con la identidad: la posición predicha entra como **prior de reentrada** al asignar
(si nace un segmento a menos de 3 m de un estimado en ≤ 2 s se propone el enlace) y la huella dice **por dónde** puede
volver un jugador. La posición solo veta en huecos largos: en las reentradas el movimiento engaña.

Regla de publicación: una muestra con σ > 3 m no se dibuja como posición ni suma distancia; nada estimado entra en un
total sin su bandera.

## 6. Contrato de datos (lo que leerán las estadísticas por jugador)

Ficheros nuevos por partido, en la carpeta de salida. `tracks.jsonl` y `tracks_2d.jsonl` no se reescriben nunca.

| Fichero | Contenido |
|---|---|
| `<vídeo>.identity.json` | Partido: periodos (fotograma inicial y final), sentido de ataque de cada equipo por periodo, origen de la plantilla (`inducida`, `usuario`), hash del volcado y de la configuración. `players[]`: `player_id`, `state`, `team`, `role`, `jersey`, `jersey_conf`, `jersey_alt`, `n_frames`, `n_segments` y nombre (lo pone el usuario). `segments[]`: `tracker_id`, `f0`, `f1`, `player_id` o nulo, `conf` y `evidence` (`jersey`, `appearance`, `stitch`, `goalkeeper`, `exclusion`, `manual`) |
| `frames.parquet` | Una fila por fotograma procesado: `frame_idx`, `period`, `shot`, `live`, `h_source`, `h_gap_s` y huella |
| `trayectorias.parquet` | Una fila por jugador y fotograma procesado: posición suavizada, velocidad, `pos_state` y `pos_sigma_m` (`polars` escribe parquet en el contenedor sin `pyarrow` [M nota 14]) |
| `player_stats_id.json` | Clave `player_id`. No pisa `player_stats.json`, que ya existe con clave `tracker_id` y lo leen el backend y un test [C `backend/app/services/football_memory.py:75`, `backend/app/adapters/tracklets.py:15`, `tests/test_kinematics.py:65-70`]. Minutos y distancia **observados** aparte de los estimados, nunca sumados; velocidad punta como media de los 3 mejores valores observados con H del modelo; sprints «al menos N»; cobertura = observado / tiempo en directo; recuentos de eventos por clase con su confianza de autor y, por equipo, `autor_sin_identificar` |
| `calidad.json` | Por partido y mitad: % de directo, % con H por origen, % de pares con nombre, identidades por equipo, segmentos por identidad y la marca `precision_reducida` |

- **Invariantes**, que comprueba `apply_identity()` y un test: un `player_id` aparece como mucho una vez por
  fotograma; cada (`tracker_id`, fotograma) cae en un solo segmento; un dorsal de un equipo corresponde a un solo
  `player_id` y al revés.
- `apply_identity(registro, identidad)` devuelve el registro de `tracks.jsonl` con `player_id` e `id_conf` añadidos.
  La traducción evento → jugador es (`tracker_id`, fotograma) → segmento → `player_id`.
- `precision_reducida` es cierta si la configuración usada no cumplió en desarrollo alguna puerta de su cadena, o si
  los indicadores internos del partido (exactitud en las semillas apartadas, plantilla incompleta) caen por debajo de
  su umbral. Es la marca que acompaña a cualquier cifra por jugador que se enseñe.
- Mapas de calor: se normalizan por **exposición** (tiempo que la huella cubrió cada zona), no por tiempo de partido;
  si no, dibujan dónde miró la cámara.
- `pos_state == "observed"` equivale al `is_visible` del Common Data Format [P nota 10], por si se exporta.
- En cámara amateur (H válida en el 6-10 % de los fotogramas [M §7.34]) solo salen recuentos y clips, nada métrico,
  hasta que H3 cambie esa cobertura.
- La regla vigente de la hoja de ruta se mantiene: ninguna estadística por jugador se enseña sin su marca de
  fiabilidad [C `docs/hoja_de_ruta.md:209`].
