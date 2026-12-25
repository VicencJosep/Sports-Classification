# Evaluación: conjuntos, métricas, puertas y sesgos

Anexo de [plan.md](plan.md). Marcas: **[M]** medido en el repo (§7.NN de la comparativa), **[C]** leído en el código,
**[P]** publicado (nota NN de `docs/investigacion/research_notes/Estado del arte identidad persistente y posiciones/`,
o el informe de `docs/investigacion/reports/`), **[I]** valor de partida sin medir. Todos los umbrales son [I] salvo que
digan otra cosa.

## 1. Conjuntos

| Conjunto | Partidos | Para qué | Regla |
|---|---|---|---|
| Desarrollo | `game_10`, `game_21` (train de FOOTPASS, reserva de §7.41) | Ajustar todo: umbrales, calibradores, elección entre variantes | Lista escrita a mano en una constante: `particion()` sortea entre los JSON de etiquetas presentes y con otra copia daría otra lista [C `scripts/estado_juego/entrenar.py:46-54`]. Vídeos en Full HD, extraídos del zip de train si hace falta (train se extrajo primero a 352 × 640 [C `docs/archivo/hoja_de_ruta_bitacora.md:377`]); nunca se desarrolla con val |
| Desarrollo ampliado | `game_23`, `game_32`, `game_38`, `game_45` (resto de la reserva) | Comprobar umbrales; entrenar lo que aprenda entre partidos | Trabajo J4, condicional y decidido por el usuario: si entra un componente aprendido (clasificador de la asignación de v1, ReID afinado, imputador E4) o si los 3 valores de val caen fuera del rango de las 4 mitades de desarrollo ± 5 puntos |
| Val | `game_18`, `game_24`, `game_47` | Medida final | Solo evaluación (regla del usuario). Registro versionado en `docs/identidad/registro_val.md` (se crea con la primera apertura): una apertura = una ejecución del banco sobre val cuyas cifras se miran, con fecha, commit, hash de configuración de toda la cadena, motivo y cifras. Cupo: (a) versión congelada (J3), que recalcula con el mismo banco la línea base de §7.44; (b) reserva, solo si J4 amplía desarrollo. No se abre para diagnosticar. Lo que se termine después de (a) se informa en desarrollo. En val se lee la tabla; los fallos se inspeccionan en desarrollo |
| Fuera de plano con verdad real | IDSSE (7 partidos, CC BY 4.0), Metrica (3), SoccerTrack v2 (10, CC BY 4.0) | Huecos largos | Cámara simulada. Ajuste: Metrica 1-2 e IDSSE 1-5; prueba congelada: Metrica 3 e IDSSE 6-7. Nunca las filas sin caja de FOOTPASS |
| Control externo (opcional) | Clips públicos de SN-GSR-2025 `valid`; mitad `SNGS-201` del reto 2027 | Validar el exportador; única medida con etiquetas manuales a mitad entera | El reto tiene 10 envíos en total, prohíbe alineaciones y ajuste por mitad y exige aceptar su acuerdo no comercial [P nota 11]: decide el usuario |
| Amateur | Vandalia, La Roca | Indicadores sin etiquetas | Sin verdad. Vandalia: único ajuste permitido, el alcance de la propagación (puerta A1), con una medida de coherencia interna. La Roca: una medida de comprobación |

## 2. La verdad de FOOTPASS

La semántica está reconstruida del devkit público [P nota 15]; el h5 no está en `mint2`. El paso 0.2 del plan empieza
ejecutando el guion de la nota 15 §8.1 (un minuto de CPU) para confirmarla sobre el fichero.

- h5 táctico a 25 Hz; `FRAME` es el índice de fotograma de `game_<n>.mp4`, con las dos mitades en un solo vídeo. Hasta
  22 filas por fotograma con `PLAYER_ID`, `SHIRT_NUMBER`, `ROLE_ID`, `LEFT_TO_RIGHT`, posición 0-1, velocidad, caja en
  píxeles (`NaN` si no hay) y clase de evento.
- `PLAYER_ID` es una persona para todo el partido y equivale a (partido, `PLAYER_ID // 100`, `SHIRT_NUMBER`). Rango
  **100-115 y 200-215**: x00-x10 son los titulares por dorsal ascendente y x11-x15 los suplentes, que reciben id al
  entrar. Hay 13-16 identidades por equipo (mediana 16) y al menos 13 de los 51 partidos tienen un cambio antes del
  descanso. El club es la centena; `LEFT_TO_RIGHT` es el lado y se invierte en el descanso; el portero es `ROLE_ID ==
  1` (el rol es táctico y cambia durante el partido).
- **Solo las filas con caja son verdad observada, y no todas.** Hay caja para los jugadores aislados y dentro del
  campo en fotogramas calibrados: 6-11 por fotograma; el 35-43 % de los «sin caja» están en plano [M §7.42]. Además
  las cajas están **interpoladas**: los huecos de menos de 50 fotogramas se rellenan, así que una caja «visible» puede
  ser una recta de hasta 2 s. El banco marca los tramos lineales (≥ 5 fotogramas seguidos con segunda diferencia de la
  caja < 0,5 px [I]; la fracción sale del paso 0.2) y da cada cifra con y sin ellos. En esta verdad nadie sale y vuelve
  en menos de 2 s: las reentradas se miden desde 2 s.
- Las posiciones sin caja son la imputación de Footovision y filtran la etiqueta de los eventos [M §7.42]: no son
  verdad de nada.
- Un fotograma sin ninguna caja es la marca oficial de repetición, pero incluye primeros planos y cualquier directo
  que Footovision no calibró.
- Es verdad **plateada**: la generó una cadena comercial que usa dorsal, plantilla y apariencia, sin error publicado
  (solo «certificada FIFA EPTS»). Comparte modos de fallo con nuestro método. Todo se informa como «acuerdo con
  FOOTPASS», no se persiguen diferencias de menos de 2 puntos y las puertas de precisión se leen después de la
  auditoría del §7.
- Nadie ha publicado tracking ni identidad evaluados contra estos datos: no hay cifra externa con la que compararse.
  La única referencia cercana es la atribución de la línea base de FOOTPASS, que acierta el jugador en el 90,0 % de
  los eventos (94,7 % si el ejecutor tiene caja) **con la identidad de Footovision como entrada** [P nota 15 §7.3].
- Uso: repositorio con acceso restringido, acuerdo con KAUST, investigación no comercial, sin redistribución.

## 3. Base común y convenios

En cada fotograma común, emparejamiento voraz por IoU ≥ 0,5 entre nuestras cajas y las del h5 [C
`scripts/estado_juego/tracking_vs_footpass.py:89-98`]. Hoy solo entran las detecciones cuyo rol es `player` o
`goalkeeper` [C `:58-59`]; el banco nuevo empareja **todas las cajas de los tracklets votados jugador o portero** e
informa los pares que gana (en el clip amateur, el 10,6 % de las detecciones de esos tracklets llevan otro rol [M
revisión de evaluación]). Los pares se guardan una vez por pasada (`pares.npz`) y todas las variantes de identidad se
puntúan sobre ellos, en los fotogramas pares aunque el volcado sea a paso 1. `j` = jugador real; `u` = identidad
nuestra (el campo de `--id-field`: `tracker_id` para la línea base, `player_id` para la capa nueva); `C[u, j]` =
número de pares.

Convenios, que cambian el resultado (la misma salida da PI = 0,95 o 0,62 según cuente o no el nulo [M revisión de
evaluación, sintético]):

- El **nulo no es una identidad**. Un **anónimo sí es una identidad, pero no es un nombre**.
- CN, EN y CCN: solo nombres (equipo, dorsal). PI: sobre `u` no nulo, numerador y denominador. CIM e IDR-m: el máximo y
  el emparejamiento excluyen el nulo; el denominador son todos los pares (CIM) o todas las cajas de verdad (IDR-m).
  Frag≥1s: identidades no nulas, con la fracción de pares nulos al lado.
- Portero = `ROLE_ID == 1` en la verdad: sus cajas salen del numerador y del denominador de CCN y van a CCN-GK. Un
  portero nuestro sobre un jugador de campo es un error de EN.
- Un nombre puesto sobre una caja nuestra sin caja de verdad no penaliza en ninguna métrica: se cuenta aparte
  («pares-fotograma con nombre sin caja de verdad, en directo»).

## 4. Métricas

| Métrica | Definición | Qué dice |
|---|---|---|
| **CCN**, con CN y EN | CN = pares con nombre / pares; EN = pares con el nombre correcto / pares con nombre, con los errores partidos en «dorsal fuera de la plantilla real» y «otro jugador real»; **CCN = pares con el nombre correcto / cajas de verdad** = recall × CN × EN. En tres niveles: lectura cruda, voto por tracklet e identidad final | La cifra principal: fracción de las cajas de FOOTPASS (jugadores aislados) con su nombre bien puesto. No es «tiempo visible» |
| IDR-m | Suma del mejor emparejamiento uno a uno `u ↔ j` sobre `C` / cajas de verdad | Lo mismo sin exigir nombre: compara con la línea base de tracklets |
| CIM | Por jugador, `max_u C[u, j] / Σ_u C[u, j]`; mediana y mínimo entre jugadores con ≥ 60 s de caja | Cobertura de la identidad mayor; el peor jugador es el que estropea un informe |
| Frag≥1s | Identidades con ≥ 1 s emparejado por (jugador, mitad), entre jugadores con ≥ 60 s de caja; titulares y suplentes aparte. Se da también la definición antigua (≥ 1 fotograma) y el cociente con las rachas con caja de la verdad (puerta P0) | Fragmentación |
| PI | `Σ_u max_j C[u, j] / Σ C`, y fracción de identidades con ≥ 90 % de un solo jugador | Mezcla de jugadores en una identidad: una fusión falsa es peor que un fragmento |
| Reentradas | Huecos de caja de un jugador ≥ 2 s: vuelve con la misma identidad, con otra, con la de otro jugador o con nulo en algún extremo; por duración (2-5, 5-10, 10-30, 30-120, > 120 s y descanso) | «Sale de cámara y vuelve» |
| Ventanas y RP | IDR-m y CIM en ventanas de 30 s, 1, 2, 5, 10 y 20 min, mitad y partido; RP = IDR-m(mitad) / IDR-m(30 s) | Persistencia. Curva informativa: no es puerta ni es comparable con el 31,35 → 12,25 de GS-HOTA publicado [P nota 04] |
| Re-asociación | Acierto al elegir entre los 10 compañeros de campo: galería = un prototipo por compañero, construido con sus tracklets de otros instantes; huecos de 1 s, 4 s, 12 s, 1 min, 10 min y entre mitades; por rasgo (OSNet, token, PRTReID). Se da el azar (10 %) al lado | Cuánto vale la apariencia. Publicado, con otra galería y no comparable: 62,2 % a 12 s con ReID afinado y 33,0 % sin afinar [P nota 02] |
| Posición | Error en metros: mediana, p90 y FE5 = fracción > 5 m, por origen de la H ([diseno.md](diseno.md) §3) y por alto de caja. CU2 = pares con posición y error < 2 m / cajas de verdad | Precisión y cobertura útil en una sola cifra |
| Velocidad | Error vectorial y correlación frente al suelo del estimador (ya existe [C `tracking_vs_footpass.py:288-308`]) | — |
| Atribución | En los eventos con caja del autor (5.008 de 6.070 en val [M §7.42]), con eventos oráculo y buscando al autor en ± 1 fotograma (los eventos caen por igual en fotogramas pares e impares [P nota 15]): autor correcto, sin identificar o erróneo; error absoluto medio y Spearman del recuento de pases por jugador | Lo que prepara las estadísticas por jugador (puerta PA) |
| HOTA, IDF1 y AssA sobre emparejados; GS-HOTA | `scripts/benchmark/eval_mot.py` carga HOTA, CLEAR e Identity en el contenedor; un IDF1 propio de 20 líneas coincide con TrackEval [M nota 14]. TrackEval no avisa de ids duplicados en un fotograma: se comprueba antes | Secundarias, para ver la tendencia. La única cifra comparable con la literatura es la del control externo en clips de SN-GSR |

No se usan como cifra principal: precisión de detección, DetA, MOTA e IDP (las cajas de la verdad no son exhaustivas)
ni HOTA o IDF1 globales (los domina la longitud del vídeo).

## 5. Puertas

Se miden en desarrollo, salvo G1 (clip de humo y ensayo), G10-G12 (banco A) y A1 (Vandalia). **La línea base que
cuenta es la de desarrollo**, medida con el banco nuevo al terminar J2; «De» son las
cifras de val de §7.44 o las publicadas, solo como referencia. No existen G5 ni G7: la numeración viene de las
propuestas de origen.

| Puerta | Qué se mide | De | Objetivo [I] | Si no se alcanza |
|---|---|---|---|---|
| G1 | El volcado reproduce las salidas de la pasada ([volcado.md](volcado.md) §4) | — | Todas sus filas | No se lanza ningún trabajo largo |
| P0 | Fragmentos de `tracker_id` por jugador y mitad / rachas con caja de la verdad (R, del paso 0.2) | 122-153 fragmentos con la definición antigua [M §7.44]; R sin medir | ≤ 1,5: la fragmentación la pone la cámara | > 2: el cosido en plano (G6) va antes que la plantilla |
| P-paso | En CPU, tras J2, con los dos partidos enteros: semillas provisionales (tracklet con ≥ 3 lecturas iguales y cuota ≥ 0,8, sin plantilla) y Frag≥1s a paso 1 (buffer 60 y 120 actualizaciones) frente a paso 2 simulado (buffer 60) | Sin medir | Paso 1 en J3 solo si multiplica la cobertura de semillas por ≥ 1,3 o baja los fragmentos ≥ 20 %, y el intervalo emparejado por bloques de 1 min excluye 0 | J3 a paso 2 |
| PD | Máscara de directo. Antes se miran 100 fotogramas `nadie` de desarrollo para saber qué fracción es directo sin calibrar | 58.701-89.455 cajas nuestras donde FOOTPASS no ve a nadie [M §7.44] | Quita ≥ 90 % de nuestras cajas en fotogramas `nadie` que no son directo, conservando ≥ 98 % de las emparejadas | TransNetV2 (MIT; instalarlo pide red) para los cortes |
| P1 | Semillas: precisión ponderada por pares y cobertura (pares de semillas / pares) | Sin medir en TV. Clip amateur: llevan número el 6,8 % de las detecciones firmes [M nota 14] | Precisión ≥ 97 % con cobertura ≥ 25 %; por mitad y equipo, ≥ 80 % de los jugadores de campo con ≥ 10 min de caja tienen ≥ 6 semillas | Escalera de [diseno.md](diseno.md) §2.3. Con 10-25 % se sigue y el segundo lector entra en paralelo; con < 10 % o sin precisión, el segundo lector va antes que la apariencia; si tampoco, alineación del usuario y confirmación humana |
| P2 | Pureza del tracklet tras cortar | 95,2-95,9 % [M §7.44] | ≥ 98 % con ≤ 25 % más de tracklets | Semillas solo de tracklets sin cruces |
| P3 | Plantilla inducida frente a los dorsales del h5 | Sin medir | Por equipo, ≥ 9 de los 10 titulares de campo y ≤ 1 dorsal fantasma; suplentes y últimos 30 min, aparte | Más soporte y co-ocurrencia; lo que falte va a anónimos. Mide si hay que pedir la alineación |
| P-eq | Equipo recalculado desde el volcado (PRTReID por detección; OSNet o token como alternativa) | 95,9-96,5 % con PRTReID por tracklet [M §7.44] | Diferencia emparejada frente a `teams.json`: no pierde más de 1 punto | Se conserva la etapa de equipos de hoy (0,7-0,9 h por partido [M]) |
| P-ap | Re-asociación entre compañeros a ≥ 12 s | Ver §4 | El discriminante ajustado con semillas suma ≥ 5 puntos al rasgo crudo; ≥ 50 % a ≥ 1 min con exclusión | La apariencia solo decide junto a exclusión o continuidad, y en huecos < 12 s |
| G6 | Cosido de finales interiores (tracklet que acaba dentro de la imagen, en directo) con sucesor a ≤ 3 s | Sin medir: se cuenta en desarrollo cuántos hay por mitad | Resuelve ≥ 80 % con precisión ≥ 98 % | Menos enlaces; si resuelve < 50 %, no se cose por posición |
| P4 | Identidad final | Frag 122-153 con la definición antigua [M §7.44]; Frag≥1s y reentradas, sin medir en FOOTPASS. Referencia externa: el tracker recupera el 4,2 % de las reentradas en clips de 30 s de SoccerNet-Tracking [M §7.10] | EN ≥ 95 % con CN ≥ 60 %; Frag≥1s ≤ 3; PI ≥ 95 %; de las reentradas con identidad no nula en los dos extremos, ≥ 95 % conservan la misma (se informa la fracción con nulo) | Puerta P5. Se cierra sin cumplirse tras 3 rondas de ajuste: se congela la mejor, se mide una vez en val y decide el usuario |
| P5 | Reparto de los pares mal asignados por causa, con los oráculos | — | — | Semillas erróneas → segundo lector; confusión entre compañeros → apariencia por partido; equipo → clasificador de equipo; falta de cobertura → anónimos; si nada llega → confirmación humana |
| P6 | Val, una vez por versión congelada | — | Informativa: los 2 valores de desarrollo, los 3 de val y las 10 mitades | No se reajusta mirando val. J4 solo en el caso del §1, y lo decide el usuario |
| PA | Atribución: autor correcto en los eventos con caja del autor, con eventos oráculo | 94,7 % con la identidad de Footovision [P nota 15] | ≥ 90 % | Los recuentos por jugador salen con marca de precisión reducida y con `autor_sin_identificar` por equipo |
| G2 | Error en fijaciones de cámara aceptadas; fijaciones malas (mediana de ≥ 3 jugadores > 3 m) | Val: 0,54-0,62 m, p90 1,7-2,5 m [M §7.44, con la fuga] | No empeora: el intervalo de la diferencia emparejada de mediana y de p90 no excluye 0 a peor; malas ≤ 2 % | Refinamientos por orden (k1 según zoom, dimensiones del campo, segunda opinión de SoccerMaster) |
| G3 | Error en fotogramas puenteados a ≤ 5 s de una fijación; directo sin cámara | Val: 1,12-2,59 m, p90 13,4-14,9 m; H en el 69-75 % de los fotogramas, con repeticiones en el denominador [M §7.44] | Mediana ≤ 1,0 m y p90 ≤ 4 m; la mitad de fotogramas de directo sin cámara que la línea base | Alcance = mayor tramo con p90 ≤ 4 m; lo demás, sin cámara. Si no se cumple con H1 y H2, entra H3 |
| G4 | Calibración de la incertidumbre: Mahalanobis² del error por alto de caja y tiempo a la fijación, ajustando en `game_10` y comprobando en `game_21`, y al revés | No existe | Mediana entre 1,1 y 1,7; 85-94 % dentro de la elipse del 90 % | Tabla empírica de σ por estrato |
| G8 | Velocidad | Val: 0,47-0,71 m/s de error (suelo 0,20-0,26); correlación 0,68-0,84 [M §7.44] | Mejora emparejada frente a la línea base; orientativo, ≤ 0,40 m/s y ≥ 0,85 | Se queda `series_kinematics` con pesos |
| G9 | `T_puente` | No existe | Como mucho 2 s con el banco B(b): mayor hueco con mediana ≤ 1,5 m, p90 ≤ 4 m y ≥ 95 % de enlaces con el mismo jugador real a los dos lados. Más allá de 2 s lo fija el banco A | 1 s; si a 2 s ya pasa de 3 m, no se interpola |
| G10 | Nuestro port del ancla de rol en Metrica, con la ventana de 44 m y el protocolo de Choi (tramos ≤ 2 s, 2-9,6 s y > 9,6 s; 5 fps; primeros 45 min) | 3,3-3,7 / 7,2-8,9 / 15,6-16,9 m [P nota 07] | Dentro de ± 15 % | El banco está mal: no se compara nada hasta arreglarlo |
| G11 | E3 frente a la mejor de (lineal entre apariciones, ancla causal) en 2-9,6 s, en el mismo banco | Ancla causal 7,2-8,9 m [P nota 07] | ≥ 20 % mejor en mediana | Se queda E2 |
| G12 | Mediana del estrato 2-9,6 s tras G11 | — | > 6 m → desplazamientos aprendidos; red solo si aún > 4,6 m (RMSE del mejor proveedor comercial en extrapolados, otra estadística [P nota 07]) | No se entrena nada |
| A1 | Amateur, dejando un ancla fuera en Vandalia. Es la distancia entre dos H, una a veces falsa: coherencia interna, no error | En Vandalia, sin medir. En La Roca: 1,15-1,33 m (0-2 s) y 4,4-5,0 m (5-15 s) [M §7.34] | No peor que la línea base de Vandalia medida antes; en La Roca, una medida de comprobación | El alcance sigue en 5 s |

Por qué esos números:

- **95 % de exactitud** es un valor de partida. SkillCorner declara ≈ 97 % sin auditoría [P nota 09]; la hoja de ruta
  solo dice que no se enseña una estadística con ~68 % de acierto sin marcarlo [C `docs/hoja_de_ruta.md:209`] y deja
  el umbral sin fijar: lo decide el usuario.
- **60 % de cobertura a esa exactitud no tiene precedente publicado a partido entero.** Maglo 2022 da 53,6 % de recall
  con ≈ 70 tracklets anotados a mano del propio partido (rugby a siete, 14 min) y LTPI llega al 82,5 % de cobertura con
  un 20,8 % de identificaciones erróneas e inscripción manual [P notas 01 y 06]. Si P4 no se alcanza no es un fallo de
  ejecución: la confirmación humana es el camino probable.
- **4 m** en G3: con la tolerancia de 5 m de GS-HOTA una muestra a 4 m puntúa 0,15 y a 2,4 m, 0,5 [P nota 08].
- **98 %** en G6: con N finales interiores por mitad (N se mide), un 2 % de enlaces falsos cruza 0,02 · N identidades.

## 6. Fuera de plano

| Banco | Datos | Qué mide | Límite |
|---|---|---|---|
| A | IDSSE y Metrica con máscara simulada. v0: ventana de 44 m que sigue al balón y protocolo de Choi (puerta G10). v1: huella ajustada a las huellas reales de desarrollo, con pérdida de detección según nuestro recall, ruido de posición e identidad degradada | Error por tiempo oculto (≤ 2 s, 2-9,6 s, > 9,6 s) y sesgo de distancia | Cámara simulada, no retransmisión real |
| B | FOOTPASS, desarrollo. (a) Error al reaparecer tras un hueco **nuestro** (el jugador deja de tener caja nuestra con identidad y vuelve), solo con imputadores causales. (b) Auto-enmascarado: se ocultan nuestras observaciones de un jugador 1 y 2 s dentro de una racha nuestra y se mide contra nuestras propias posiciones ocultadas (no contra FOOTPASS, cuya caja en un hueco corto puede ser una recta) | Huecos cortos con nuestra cadena | (b) es una cota inferior: no incluye el error de identidad. 5 y 10 s, solo en el banco A. Nunca contra las filas imputadas |
| C | SoccerTrack v2 con cámara virtual sobre la panorámica | De extremo a extremo con verdad de los 22 | Opcional; panorámica, no TV; su verdad no resuelve por debajo de ≈ 2 m [P nota 08] |

Líneas base en los tres: última posición, lineal entre apariciones y ancla de rol. Las cifras de A y de B se dan por
separado, nunca mezcladas.

## 7. Sesgos y control

| Sesgo | Control |
|---|---|
| Cajas solo de jugadores aislados | Nada de precisión, DetA ni MOTA; todo sobre emparejados y recall. Los cambios dentro de una melé no se ven |
| Verdad automática sin error publicado, que usa la plantilla | **Auditoría antes de leer P1 y P2**: ≥ 300 cajas de verdad al azar de desarrollo (150 por partido, estratificadas por alto de caja), cada una con su tira de ± 2 s para encontrar un fotograma legible. Con 0 errores en 300 el error queda por debajo del 1 % (en 150, del 2 %; 30 muestras no acotan nada: 9,5 %). Las puertas de precisión se leen como «umbral − cota superior del error auditado». Son ≈ 2 h de una persona [I]: decisión del usuario; sin ella todo queda como «acuerdo con FOOTPASS» |
| Cajas interpoladas | Marca de tramo lineal; cada cifra con y sin ellos |
| Posiciones ocultas imputadas y con fuga | Nunca son verdad: bancos A-C |
| Repeticiones y primeros planos | Fuera de las métricas; el oráculo O4 dice cuánto estorban; se cuentan aparte los pares con nombre que caen en ellos |
| Val pequeña y ya mirada en §7.41-7.44 | Registro y cupo del §1; todo se ajusta en desarrollo |
| Calibradores ajustados donde se miden | La v0 y la v1 ajustan en desarrollo calibradores de pocos parámetros (confianza del dorsal, `id_conf`, σ de posición, puntuación de la asignación): cada uno se ajusta en un partido y se comprueba en el otro, cruzado, y esa es la cifra de la puerta |
| Equipos y estadios repetidos entre partidos (50 equipos en 54 partidos [P nota 08]) | Los partidos van anonimizados: el solape entre los 5 que se usan se estima comparando equipación y conjuntos de dorsales por club (dos clubes distintos comparten 2-12 dorsales [P nota 15]) y se declara |
| Campo de 105 × 68 por decreto y verdad con su propia homografía | Solo diferencias emparejadas; ninguna conclusión por debajo de 0,3 m |
| «Fragmentos por jugador» mezcla tracker y cámara | Puerta P0: se normaliza por las rachas con caja de la verdad |
| Mediana de 4,8-6,9 s por tracklet | Es solo el tramo emparejado de los tracklets emparejados; sobre todos los tracklets del clip amateur la mediana es 0,6 s [M panel de diseño]: hay que contar con miles de tracklets muy cortos por mitad |
| Tres ayudas que recibe la medida | Correspondencia grupo ↔ equipo (1 bit por partido, como hoy), fotograma de inicio de la segunda parte (del h5; en producto lo confirma el usuario) y, en la variante «con alineación», la lista de dorsales. Se declaran en cada tabla |

**Intervalos.** Bloques de 5 min (identidad) y de 1 min (posición y velocidad) dentro de cada mitad; las contingencias
por bloque son aditivas. Intervalo por jackknife de bloques con cuantil t sobre la diferencia emparejada entre dos
variantes (el remuestreo percentil con menos de 40 bloques solo cubre el 88-93 % [M revisión de evaluación]). Vale para
CCN, CN, EN, PI, CU2, error y velocidad. Para Frag≥1s, reentradas, mínimos entre jugadores y ventanas ≥ 10 min no se
da intervalo: se dan los valores por mitad y equipo (8 unidades en desarrollo). El intervalo es condicional a los
partidos medidos: dice «en estos partidos», no «el método». Una mejora cuenta si el intervalo de la diferencia excluye
0 en **cada uno** de los dos partidos de desarrollo; en val se informa el signo y no decide nada. Se anota cuántas
variantes se compararon sobre los mismos bloques.

## 8. Cambios en el banco

- `scripts/estado_juego/tracking_vs_footpass.py` se toca lo mínimo y con valores por defecto idénticos a los de hoy,
  para que §7.44 siga siendo reproducible: `filas_footpass` con split (hoy `H5["valid"]` fijo, `:47`); `leer_tracks`
  añade `jersey` y el campo de identidad (`:58`); `origen_h` separa «no fiable» y devuelve `anchor_gap_s` (`:64-77`);
  paso por parámetro (hoy `* 2`, `:235`); `teams.json` de la carpeta de `--tracks` (hoy siempre de
  `output/estado_juego/tracking/<partido>/`, `:368-372`). Las reproducciones escriben con `--salida
  output/identidad/linea_base/<partido>/benchmark`, para no pisar el original.
- `scripts/identidad/h5_identidad.py` (nuevo, sin GPU ni vídeo): empieza por el guion de la nota 15 §8.1 y saca, por
  partido y mitad, dorsales y roles de cada `PLAYER_ID`, unicidad de (equipo, dorsal) por fotograma, minutos de las
  sustituciones, rachas con caja por jugador (R) y distribución de huecos, fracción de tramos lineales y alto de caja
  de los visibles. Fija la clave de verdad y el suelo de fragmentación.
- `scripts/identidad/banco.py` (nuevo): contingencia, métricas del §4 con los convenios del §3, oráculos, ventanas,
  intervalos y `pares.npz`. Test `tests/test_banco_identidad.py` con un h5 y un `jsonl` sintéticos de respuesta
  conocida.
- `scripts/identidad/auditoria.py` (nuevo): sortea las cajas de la auditoría y monta las tiras de recortes.
- Atribución: la métrica oficial de PCBAS (clase + lado + dorsal, ± 12 fotogramas) se implementa con los vectores de
  prueba de la nota 15; hoy `scripts/spotter_tv/build_labels.py:164-166` no guarda el lado.

## 9. Documentación de resultados

Cada medida, en su fichero `docs/comparativa_benchmark/7.NN_*.md` con la estructura de 7.44 y una fila en la tabla de
§7. Antes de numerar: `ls docs/comparativa_benchmark | tail -3` (hoy el siguiente libre es 7.46; otra sesión puede
ocuparlo). Orden previsto: humo y ensayo (ritmo, VRAM,
tamaño, atajo del detector, cobertura del dorsal en TV); línea base de desarrollo, peso de la fuga y decisión de paso; identidad; cámara; fuera de plano. Al
entrar el módulo: `docs/uso/identidad.md`, valores por defecto en `config.py` y la partición de desarrollo de FOOTPASS
en `docs/particion_datasets.md`. Cada sesión, su entrada en la bitácora y una línea en el §7 de la hoja de ruta.
