# Informe de traspaso: el audio en los highlights de partidos amateurs (rama `exp/audio-highlights`)

Fecha: 2026-12-13. Estado: trabajo de los días 2026-12-11/12, sin commit (todo está en el árbol de trabajo de la
rama). Destinatario: quien siga con el audio en otra rama y en otro servidor. Este documento resume lo descubierto,
las pruebas que lo sostienen, lo que ya está en el código y lo que hace falta llevar a la otra máquina. El detalle
numérico completo está en los tres resultados de benchmark de la rama:

| Resultado | Pregunta | Fichero |
|---|---|---|
| §7.15 | ¿Un modelo de audio preentrenado (AST, AudioSet) mejora a la sonoridad? TV frente a cámara única | `docs/comparativa_benchmark/7.15_audio_highlights.md` |
| §7.16 | En cámara única, ¿a qué eventos corresponden los picos de audio y qué eventos suenan? | `docs/comparativa_benchmark/7.16_audio_picos_eventos_amateur.md` |
| §7.17 | En el pipeline real, ¿cuánto cambia el resumen con el audio apagado, el actual y el nuevo? | `docs/comparativa_benchmark/7.17_highlights_con_y_sin_audio_amateur.md` |

**Nota (2026-12-14)**: este informe se escribió en otra máquina y su código no está en este repo. La continuación en este
servidor, con los 4 partidos amateur, el silbato propio y los top-3 de los spotters en los picos, es
`docs/comparativa_benchmark/7.36_audio_eventos_amateur.md` (rama `exp/audio-eventos`, `scripts/audio_eventos/`).

Convenciones del repositorio: [M] medido aquí, [P] publicado por otros, [NV] no verificado (idea o propuesta sin medir).

## 0. Resumen

1. **El gol es el único evento que suena siempre y fuerte en cámara única** [M]: +14 dB sobre el fondo en el mismo
   segundo, AUC 0,95-0,99 en los partidos anotados, y la celebración se apaga en 15-20 s. Con un umbral de 4 dB
   aparecen los 9 goles de los tres partidos.
2. **Un tiro sin gol suena poco** [M]: mediana de +2,8 a +3,9 dB, solo 1 de 14 llega a 6 dB. El audio encuentra la
   ocasión muy clara, no la corriente. Pases, conducciones, bandas y cabezazos no suenan nada.
3. **Las faltas suenan tanto como un tiro o más** (protestas) [M] y son la fuente principal de falsos. La señal de
   grada de AST (*cheering* / *crowd* / *applause*) casi no reacciona a ellas: sirve para separar celebración de protesta.
4. **El nivel depende del micrófono, no solo de la jugada** [M]: 6 dB fijos dan 2 picos en 50 min de La Roca y 11 en
   45 min de Vandalia. El umbral tiene que ser relativo a cada partido.
5. **En el pipeline real el audio es lo que recupera los goles del dominio del producto** [M]: sin audio, 5 de 9 goles
   etiquetados y los 5 los pone el rótulo del marcador; en Vandalia (sin rótulo y con T-DEED ciego) 0 de 4, y 3 de
   los 4 ni siquiera son candidatos. Con audio, 8 de 9.
6. **La forma actual de usar el audio (media de 15 s, 6 dB fijos) es la peor de las probadas** [M]: pierde la
   celebración corta de un campo pequeño, inunda de candidatos cuando hay público y mete un gol falso. La
   combinación recomendada es **ventana de 3 s + umbral relativo (10 picos/h)**: los mismos 8 de 9 goles, 0 goles
   falsos, lista de candidatos corta.
7. **La grada de AST vale como veto, no como voto** [M]: añadida con «o» mete un gol falso; como veto (griterío con
   grada baja = protesta) elimina los goles falsos de Vandalia sin perder ninguno. El umbral del veto (5) se eligió
   mirando esos mismos datos y hay que confirmarlo.
8. **En TV el audio sin entrenar no aporta nada sobre la señal visual** [M]: la grada es un fondo constante y
   *Crowd*/*Cheering* van al revés. Se mantiene `audio_informative = false` en TV.
9. **Dos fallos genéricos del pipeline, ya corregidos, valían más que cualquier umbral** [M]: los rasgos de audio y
   el fin provisional del clip miraban solo el ancla y no el grupo de anclas fusionadas, y el griterío queda 10-15 s
   después del tiro de T-DEED que da el ancla.
10. Todo está integrado en `analytics/highlights` detrás de opciones de `HighlightsConfig` con los valores por defecto
    de antes (salvo las dos correcciones), con 7 tests sintéticos que pasan.

## 1. Punto de partida

- Los highlights de partidos amateur de cámara única salían mal y §7.14 (Vandalia–Colomera, 2.ª parte anotada por el
  usuario) midió dónde se perdían las jugadas: el spotter T-DEED `challenge2` da **5,5 de AP en tiro y 0 en gol** y
  no emite ningún tiro ni gol; SoccerHigh no marca ningún tramo; 6 de las 10 jugadas de resumen no llegaban a
  candidato. El único que veía algo de tiro era `SNB_pano1` (5 de 13).
- El tiro y el gol son las clases que más cuestan en ese dominio: hay pocas (4 goles y 6 tiros en 45 min), el
  spotter está entrenado con TV, la cámara no se acerca y no hay rótulo que confirme el gol.
- El audio que había en producción era la sonoridad: RMS en dB sobre la mediana móvil de 5 min
  (`audio_rel`), su media hacia delante de 15 s (`audio_sustained`), ancla cuando supera 6 dB con el balón en juego,
  rasgo de reglas, cola del clip y voto de «gol probable» (`goal_audio_min_db`). En TV se descartaba
  (`pipeline.audio_informative`). Nadie había medido qué hace el audio frente a los eventos reales ni si un modelo
  de audio aprendido valía más (la literatura dice que sí: `docs/estado_arte_highlights.md` §1).

## 2. Señales de audio estudiadas

| Señal | Qué es | Coste | Dónde está |
|---|---|---|---|
| `rms_rel` (`audio_rel`) | dB sobre la mediana móvil de 5 min, por segundo | Despreciable (ffmpeg + numpy) | `signals.audio_excitement` |
| `rms_sus15` (`audio_sustained`) | Media hacia delante de `rms_rel` en 15 s: la señal de producción | Despreciable | `signals.sustained_from_rel` |
| Media de 3 s | Lo mismo con ventana de 3 s: capta la celebración corta de un campo amateur | Despreciable | `HighlightsConfig.audio_window_s` |
| Grada de AST (`audio_crowd`) | Máximo de las log-probabilidades AudioSet de *Cheering*, *Crowd* y *Applause* (AST `MIT/ast-finetuned-audioset-10-10-0.4593`, ventanas de 10,24 s con paso de 2 s), sobre la mediana móvil de 5 min | 24 s por 10 min de audio en la RTX 4060 Ti (≈ 4 min por partido), < 1 GB de VRAM; se cachea en `signals.npz` | `signals.audio_crowd_curve`, `HighlightsConfig.audio_crowd_enabled` |
| AST *Whistle* | Log-probabilidad de silbato relativa | Igual que la grada | Solo en los scripts de benchmark |
| Otras 11 clases de AST | *Narration*, *Shout*, *Screaming*, *Air horn*, *Speech*, *Roar*… | Igual | Solo en `audio_highlights_probe.py` |

La grada de AST mira ventanas de 10 s, así que su curva va unos 5 s adelantada respecto al RMS; en el código el
instante del ancla se toma siempre del arranque del pico instantáneo de RMS.

## 3. Pruebas y evidencia

### 3.1 TV frente a cámara única (§7.15)

Montaje: por segundo, RMS y 15 clases de AST. Verdad en TV: tramos de resumen de SoccerHigh en 4 partidos (8 mitades,
6,1 h, 2,5 % del tiempo es resumen). Verdad en cámara única: 10 jugadas anotadas de Vandalia y 3 goles de Mallorca,
ventana [t − 2, t + 15] s frente a ventanas de 17 s lejos de cualquier jugada.

| | TV: AUC / AP (azar 0,025) | Vandalia AUC | Mallorca AUC |
|---|---|---|---|
| SoccerHigh visual (rasgos publicados) | **0,918 / 0,380** | – | – |
| `rms_sus15` (producción) | 0,723 / 0,084 | 0,828 | 0,931 |
| AST *Cheering* relativo | por debajo del azar | 0,853 | 0,983 |
| AST *Crowd* relativo | por debajo del azar | 0,728 | **0,990** |
| AST *Applause* relativo | ≈ azar | **0,885** | 0,769 |
| AST *Whistle* | ≈ azar | 0,343 | 0,508 |

- En TV ninguna fusión con la señal visual gana (visual sola AP 0,360; + RMS 0,376; + AST 0,32), y solo audio da
  0,11. Lo poco que hay está en el narrador (*Narration*, *Shout*, *Screaming*) y en las bocinas.
- En cámara única, al mismo recall (la mitad de las jugadas), AST *Cheering* deja **3-6 veces menos ventanas falsas**
  que el RMS (Vandalia 34 frente a 102 de 467; Mallorca 4 frente a 24 de 1.167). Ninguna clase gana en los dos
  partidos, por eso la señal de producción es el máximo de las tres.
- Las ocasiones sin gol son mudas: 5 de las 6 de Vandalia tienen 2-4 dB y *Cheering* ≈ 0.

### 3.2 Qué suena: picos frente a eventos anotados (§7.16, secciones 1-4)

Montaje: La Roca–Montmeló (50 min anotados: 2 goles, 8 tiros sin gol, 5 faltas, 6 libres, 1 córner, 22 bandas, 408
pases y conducciones) y Vandalia–Colomera (45 min: 4 goles, 6 tiros, 10 faltas, 1 libre, 2 córners, 14 bandas, 511
otras). Goles de Mallorca añadidos a las curvas. Respuesta de un evento = máximo de la señal en [t − 2, t + 15] s;
AUC frente a todos los segundos del tramo.

| Evento | n | Máximo medio de RMS (instante) | Máximo medio de grada AST | AUC RMS (La Roca / Vandalia) | AUC grada |
|---|---|---|---|---|---|
| Gol | 8 | **+14,0 dB (+0 s)** | **4,9** | **0,96 / 0,95** | **0,99 / 0,97** |
| Tiro sin gol | 14 | +5,1 dB (+2 s) | 1,5 | 0,71 / 0,74 | 0,73 / 0,72 |
| Falta | 15 | +6,6 dB (+0 s) | 1,3 | 0,82 / 0,78 | **0,58 / 0,56** |
| Córner + libre | 10 | +4,7 dB (+11 s) | 1,6 | 0,6-1,0 | 0,5-1,0 |
| Banda | 36 | +2,0 dB (sin pico) | 0,9 | 0,41 / 0,42 | 0,50 / 0,40 |
| Pase, conducción, cabezazo | 476 | +1,0 dB (sin pico) | 0,7 | 0,4-0,6 | 0,4-0,6 |

- La reacción es inmediata (0-2 s), así que el ancla actual (segundo más fuerte menos 1 s) está bien colocada. El
  sonido del gol sube ya 5 s antes (la llegada al área) y vuelve al fondo en 15-20 s.
- Con los picos de producción (RMS ≥ 6 dB) en Vandalia, 5 de 11 picos son faltas. Con la grada de AST al mismo número
  de picos, las faltas bajan de 5 a 2 y las jugadas de resumen suben del 35 % al 45 % de los picos.
- Los picos sin evento anotado se explican al ver los fotogramas: un jugador que sale aplaudiendo (cambio), un
  jugador en el suelo junto a la grada, el árbitro pitando una falta que no está anotada.
- El volumen no mide la intensidad del juego: correlación entre acciones por bloque de 10 s y nivel de +0,22 en La
  Roca y −0,19 en Vandalia.
- El silbato no se detecta bien con AST (pico en ±4 s del 20-40 % de las faltas frente al 8-11 % al azar; nunca en
  goles ni tiros). Haría falta un detector de tono propio (energía en 2-4 kHz durante 0,2-1 s), no probado [NV].

### 3.3 El audio como detector paralelo y como criterio de orden (§7.16, secciones 5-6)

**Detección de «aquí pasa algo»** con los K picos más altos por hora (umbral relativo, supresión de 20 s), acierto si
hay gol, tiro, falta, córner o libre en [t − 15, t + 3] s. Hay 45 de esos eventos en 95 min:

| Picos/h | Precisión | Falsos/h | Goles | Tiros | Faltas | Córner + libre |
|---|---|---|---|---|---|---|
| 10 | 62 % | 4 | 4/6 | 3/14 | 3/15 | 1/10 |
| 20 | 59 % | 8 | **6/6** | 4/14 | 7/15 | 3/10 |
| 30 | 50 % | 15 | 6/6 | 6/14 | 9/15 | 5/10 |
| 60 | 33 % | 40 | 6/6 | 9/14 | 11/15 | 6/10 |

**Clasificación del pico** con el instante conocido (cota superior), rasgos de RMS y de AST, 47 eventos, validación
dejando uno fuera y después entrenando con un partido y probando en el otro:

| Tarea | Azar | Dejando uno fuera | Entre partidos |
|---|---|---|---|
| Gol / tiro / falta / córner + libre | 32 % | 51 % (bosque 60 %) | 50 % / 64 % |
| Ocasión (gol, tiro) / parada (falta, córner, libre) | 53 % | **85 %** | **82 % / 91 %** |
| Gol / resto | 83 % | 89 % (7 de 8 goles, 4 falsos de 39) | – |

Lo que separa ocasión de parada es el silbato cerca del evento (indica parada; en tiros y goles no aparece nunca), la
voz y el murmullo (parada) frente a palmas y aplausos (ocasión).

**En paralelo a la imagen**, con las 20 jugadas de resumen de La Roca y Vandalia (6 goles, 14 ocasiones):

| Disparadores | Picos | Jugadas encontradas (goles / ocasiones) | Picos sin jugada |
|---|---|---|---|
| T-DEED tiro, 20 picos/h | 32 | 11/20 (3/6 / 8/14) | 21 |
| T-DEED + audio 10/h con decisor ocasión/parada | 42 | **15/20 (6/6 / 9/14)** | 25 |
| T-DEED + audio 20/h con decisor | 49 | 16/20 (6/6 / 10/14) | 29 |

El audio añade los goles que la imagen pierde; el decisor quita falsos (sobre todo faltas) sin perder jugadas. Como
criterio de orden (percentiles por partido, media sin pesos entrenados) los 43 candidatos de T-DEED + audio dan AUC
con jugada / sin jugada de 0,66-0,75 con cada señal sola, 0,78 con audio + T-DEED tiro, **0,90 con todo** (audio,
grada, T-DEED tiro y gol, SoccerHigh, decisor). Los 10 primeros candidatos por partido incluyen los 6 goles y 13 de
las 20 jugadas.

### 3.4 El pipeline real con y sin audio (§7.17)

Montaje: `analytics/highlights` completo (anclas → candidatos → V-JEPA2 → VLM `qwen3.5:9b-q8_0` → selección 3-6 clips)
sobre La Roca, Vandalia y Mallorca (9 goles, 14 ocasiones), sin tracking (telemetría ligera a partir de la caché de
T-DEED, `scripts/benchmark/telemetry_lite.py`, igual para todas las variantes), anclas acotadas al tramo anotado
(`--restrict-range`), 12 variantes × con/sin VLM, cachés del VLM reutilizadas por ancla para que el mismo candidato
reciba el mismo veredicto en todas.

Solo reglas (sin VLM), totales sobre 9 goles y 14 ocasiones:

| Variante | Goles en clip | Ocasiones en clip | Clips con jugada anotada (de 18) |
|---|---|---|---|
| Sin audio | 4/9 | 3/14 | 7 |
| Audio de producción (15 s, 6 dB fijos) | 7/9 | 3/14 | 10 |
| Audio relativo 10/h | 7/9 | 3/14 | 10 |
| Audio corto 3 s / 8 dB | **8/9** | 3/14 | **11** |
| Audio corto 3 s relativo | **8/9** | 2/14 | 10 |

Con VLM:

| Variante | Goles en clip | Etiquetados «gol» | Goles falsos | Ocasiones en clip | Candidatos (3 partidos) |
|---|---|---|---|---|---|
| Sin audio | 6/9 | 5/9 (los 5 por el rótulo del marcador) | 0 | 1/14 | 7-36 |
| Audio de producción | 8/9 | 8/9 | 1 (protesta por falta) | 1/14 | 13-55 |
| Audio relativo 10/h | 8/9 | 8/9 | 1 (la misma) | 1/14 | 13-48 |
| Audio fijo + grada AST como voto | 8/9 | 8/9 | 1 (ocasión con grada 3,1) | 2/14 | 20-64 |
| **Audio corto 3 s relativo** | 8/9 | 8/9 | **0** | 1/14 | **13-46** |
| Audio fijo + grada como veto, umbral 5 | 8/9 | 8/9 | **0** | 1/14 | 20-64 (las anclas son las de «fijo + grada») |
| Audio corto 3 s relativo + grada como veto, umbral 5 | 8/9 | 8/9 | **0** | 1/14 | no tabulado en §7.17 |

Lo que hay detrás de los totales:

- **Vandalia es el caso del producto** (sin rótulo, T-DEED ciego): sin audio 0/4 goles etiquetados y 3 de 4 ni
  candidatos; con cualquier audio 3/4, todos por «celebración vista + griterío». El gol 2 («sin tiro» para T-DEED)
  solo existe gracias al ancla de audio.
- **La Roca y Mallorca** llevan rótulo con el resultado y el OCR lo lee: los goles se etiquetan por el marcador en
  todas las variantes. Ahí el audio solo cambia cuántos clips de relleno entran (Mallorca: 3 con el audio de
  producción, 0 con el corto relativo).
- **Por qué falla el audio de producción**: el gol 1 de La Roca sube +15 dB en el instante pero su media de 15 s es
  2,5 dB (celebración de pocos segundos, poco público); en Mallorca (público numeroso) 6 dB fijos dan 33 anclas de
  audio y 55-85 candidatos; en Vandalia una falta protestada (RMS 6 dB, grada AST 2,3) se etiqueta gol.
- **El gol que no sale en ninguna variante** (Vandalia gol 1, 4589 s): T-DEED no ve ninguna acción de balón en
  ±30 s (el filtro «balón en juego» lo descarta) y su pico de 3 s (10,4 dB) es el 11.º de la parte, fuera de los 8
  que deja el modo relativo (10/h × 45 min). Quitar el filtro de balón no cambia nada por eso mismo.
- **Las ocasiones sin gol** quedan en 1/14 en clip con VLM en todas las variantes (3/14 solo con reglas): el juez del
  VLM las puntúa bajo y `select_min_score` las deja fuera. Es un problema del juicio del VLM, no del audio.
- Tiempos: la primera variante con VLM tarda 22 min para los tres partidos; las siguientes, de 20 s a 5 min gracias a
  la caché por ancla. La grada de AST cuesta ~4 min de GPU por partido la primera vez.

### 3.5 Tests

`tests/test_highlights_audio.py` (7 tests, señales sintéticas, sin vídeo ni modelos; pasan en el contenedor en 1,6 s):
umbral fijo frente a relativo, sin balón en juego no hay ancla, sin audio no hay anclas ni rasgos, grada de AST como
ancla, rasgo y voto, la ventana corta capta la celebración breve, el audio del grupo cubre la celebración tras el
tiro, y la grada baja veta el gol por griterío.

```bash
docker exec -w /app Sports-Classification python -m pytest tests/test_highlights_audio.py -q
```

## 4. Cómo ayuda el audio al gol y al tiro

### 4.1 Gol

El gol es la clase que el audio resuelve casi del todo en cámara única, y es justo la que T-DEED no ve en amateur
(AP 0, §7.14). Lo que hace hoy en el código, medido en §7.17:

| Papel | Mecanismo | Evidencia [M] |
|---|---|---|
| Encontrar el gol cuando ningún spotter lo ve | Ancla de audio (`find_anchors`, fuente `audio` o `crowd`) | Vandalia: sin audio solo 1 de 4 goles es candidato, con audio 3 de 4 (los goles 2 y 4 entran solo por el ancla de audio); todos los goles salen a 20 picos/h |
| Confirmar que es gol sin rótulo | `goal_decision`: celebración vista por el VLM + griterío (`goal_audio_min_db`, `goal_crowd_min`) | Vandalia 0/4 → 3/4 goles etiquetados |
| Quitar goles falsos | Veto de grada: RMS alto con grada AST < `goal_crowd_min` es protesta, no celebración | Goles falsos 1 → 0 sin perder goles (umbral 5 ajustado sobre la prueba) |
| Ordenar | Rasgos `audio_sustained`, `audio_peak`, `crowd` en `rule_score`; percentil de los goles 96-98 | La Roca gol 2 pasa del 9.º al 5.º puesto solo por reglas |
| Delimitar el clip | El clip cubre el grupo de anclas y se alarga mientras dure la celebración (`audio_tail_db`) | La celebración se apaga en 15-20 s; el fin provisional ya no corta 4 s antes del gol |
| Colocar el ancla | Arranque del pico instantáneo menos 1 s | La reacción llega en 0-2 s desde el gol |

### 4.2 Tiro y ocasión

El audio solo no detecta el tiro corriente (mediana +2,8 a +3,9 dB; 9 de 14 tiros sin gol no dan pico ni a 4 dB).
Lo que sí aporta, medido:

- **Como complemento de T-DEED a umbral bajo**: T-DEED tiro con 20 picos/h encuentra 8 de 14 ocasiones y 3 de 6
  goles; sumando 10 picos de audio por hora se pasa a 9 de 14 y 6 de 6 con solo 4 picos falsos más. Las dos señales
  fallan en sitios distintos (el audio en las ocasiones, T-DEED en los goles).
- **Como criterio de orden**: en la lista fundida de T-DEED + audio, pasar de T-DEED solo (AUC 0,68) a todas las
  señales (0,90) deja los falsos al final; los 5 primeros candidatos por partido tienen jugada en 9 de 10.
- **Como filtro de parada**: el clasificador ocasión/parada sobre rasgos de audio (82-91 % entre partidos) descarta
  los picos que son falta, córner o libre. Está en `scripts/benchmark/audio_detect_classify.py`, no en el pipeline.
- **La ocasión muy clara sí suena**: la de 1:15:17 de Vandalia da 9,5 dB; con la grada de AST entra una ocasión más
  en Vandalia como candidata (2/6) y en clip (1/6).

### 4.3 Propuestas para que el audio ayude a entrenar o afinar los spotters [NV]

Ninguna de estas se ha medido; son las vías que la evidencia anterior hace razonables:

1. **Pseudoetiquetas de gol para amateur**: los picos de audio a 20/h contienen todos los goles con un 59 % de
   precisión global y un 89 % de acierto gol/resto con el clasificador de §3.3. Revisar esos picos (unos 20 por hora)
   es una forma barata de anotar goles y tiros claros en partidos nuevos para afinar T-DEED `challenge2` al dominio
   amateur, que hoy tiene AP 0 en gol.
2. **Reforzar localmente al spotter**: en vez de un umbral global de tiro para T-DEED (`shot_min_score` 0,08),
   bajarlo en las ventanas con pico de audio y subirlo fuera: el audio paga la sensibilidad extra solo donde algo
   pasa. Se mide con `evaluate` igual que las variantes de §7.17.
3. **Rasgos de audio en el spotter**: concatenar `rms_rel` y la grada de AST (o el embedding de AST) a los rasgos
   visuales de T-DEED o de la cabeza de SoccerHigh. Es lo que hace la literatura en TV (SVHighlights, `docs/estado_arte_highlights.md`)
   y es la vía supervisada; necesita los partidos anotados.
4. **Cabeza de audio supervisada para TV**: embeddings de AST o PANN con las etiquetas de SoccerHigh (237 partidos;
   falta el desfase HQ → 720p de cada partido) o transcripción del narrador (Whisper + «gol/goal/but»). Es lo único
   con evidencia en TV, donde el audio sin entrenar no sirve.
5. **Un juez con audio nativo** (Gemini, `docs/hoja_de_ruta.md` §3): el VLM de selección actual no oye.

## 5. Qué hay implementado en la rama

Todo está en el árbol de trabajo sin commit. `git status` muestra 11 ficheros modificados y 12 nuevos.

### 5.1 Opciones nuevas de `HighlightsConfig` (`config.py`)

| Opción | Valor por defecto | Efecto |
|---|---|---|
| `audio_enabled` | `True` | `False` ignora el audio del todo (anclas, rasgos, cola del clip, decisión de gol); brazo «sin audio» de §7.17 |
| `audio_anchor_mode` | `"fixed"` | `"relative"`: los `audio_peaks_per_hour` picos más altos del partido (o del `time_range_s`) en vez del umbral fijo |
| `audio_peaks_per_hour` | `10.0` | Presupuesto de anclas de audio en modo relativo |
| `audio_window_s` | `15.0` | Ventana de la media hacia delante del audio; 3 s capta la celebración corta amateur |
| `audio_min_sustained_db` | `6.0` | Umbral del modo fijo (ya existía; con ventana de 3 s se usó 8 dB) |
| `audio_crowd_enabled` | `False` | Calcula la grada de AST (GPU, ~4 min por partido, cacheada en `signals.npz`) |
| `audio_crowd_model` | `MIT/ast-finetuned-audioset-10-10-0.4593` | Modelo de Hugging Face |
| `crowd_min_score` | `3.0` | Grada que es ancla en modo fijo (gol 4,9-6,3; falta 1,3) |
| `w_crowd` | `0.25` | Peso del rasgo `crowd` en `rule_score` (tope 8) |
| `goal_crowd_min` | `3.0` | Grada que, con celebración vista, vota «gol probable»; en §7.17 el veto funcionó con 5 |
| `audio_crowd_veto` | `False` | Con grada calculada, RMS alto y grada < `goal_crowd_min` no cuenta como griterío |
| `time_range_s` | `None` | Solo anclas en ese tramo (evaluación de una parte anotada; lo pone `evaluate --restrict-range`) |

**Recomendación pendiente de decidir**: `audio_window_s=3` y `audio_anchor_mode="relative"` como valores por defecto.
No se han cambiado en la rama. La grada de AST (`audio_crowd_enabled`, `audio_crowd_veto`, `goal_crowd_min=5`) se
activaría cuando quepan los 4 min de GPU por partido.

### 5.2 Código

- `analytics/highlights/signals.py`: `sustained_from_rel` (media con ventana variable), `audio_crowd_curve` (AST),
  campo `audio_crowd` y propiedad `has_crowd` en `MatchSignals`, persistencia en `signals.npz` (compatible con cachés
  antiguas: si falta el campo, grada vacía).
- `analytics/highlights/candidates.py`: `audio_peak_bins` (umbral fijo o relativo, filtro de balón en juego, tramo),
  anclas `crowd`, `span` (primera y última ancla) en `merge_anchors`, `provisional_end` con `span_end`,
  `compute_features` con rasgos de audio sobre el grupo y rasgo `crowd`, `w_crowd` en `rule_score`. **Las dos
  correcciones del `span` cambian la salida de producción con los valores por defecto** (a mejor: goles en clip solo
  con reglas 5/9 → 7/9).
- `analytics/highlights/pipeline.py`: `_cached_for_anchor` (reutiliza juicio y fin del VLM de otro id con la misma
  ancla), `goal_decision` con `crowd_min` y `crowd_veto`, `_goal_hint` con grada, etapa `audio_crowd` en
  `generate_highlights`, brazo `audio_enabled=False` y ventana distinta de 15 s como copias en memoria (la caché
  guarda siempre la media de 15 s), bloque `audio` en el informe JSON.
- `analytics/highlights/evaluate.py`: `--restrict-range`, `--work-dir` (carpeta persistente por partido), `--tag`
  (guarda `highlights.<tag>.json`), y `inputs` explícitos en el ground truth para partidos sin backend.
- `ground_truth/highlights_goals.json`: partido `la_roca` nuevo (2 goles, 8 ocasiones, 15 otros eventos, tramo
  anotado 194-3193 s); `inputs` y `dir` de Mallorca y Vandalia apuntan a la telemetría ligera de `output/highlights_eval/`
  (el `backend_dir` original se conserva como referencia).
- `tests/test_highlights_audio.py`: 7 tests.
- Documentación: §7.15-7.17 y sus filas en `docs/comparativa_benchmark.md` §7, párrafo «Audio» en
  `docs/uso/highlights.md`, línea en `docs/estado_arte_highlights.md`, entrada en `docs/archivo/hoja_de_ruta_bitacora.md`
  y línea en `docs/hoja_de_ruta.md` §7, figuras en `docs/comparativa_benchmark/img/7.16_*.png`.

### 5.3 Scripts de benchmark (`scripts/benchmark/`)

| Script | Qué hace | Salida que produjo |
|---|---|---|
| `audio_highlights_probe.py` | §7.15: RMS y 15 clases de AST por segundo; TV (SoccerHigh) y cámara única; `--only tv/single`, `--lags` | `output/audio_highlights/probe.log`, cachés en `output/audio_highlights/cache/*.npz` |
| `audio_peaks_events.py` | §7.16 secciones 1-4: picos → eventos, eventos → audio, curvas medias, silbato, figuras | `output/audio_highlights/peaks_events.log`, `docs/comparativa_benchmark/img/7.16_*.png` |
| `audio_detect_classify.py` | §7.16 sección 5: K picos/h y clasificador gol / tiro / falta / córner y ocasión / parada | `output/audio_highlights/detect_classify.log` |
| `audio_highlights_parallel.py` | §7.16 sección 6: audio en paralelo a T-DEED y SoccerHigh, decisor, orden combinado | `output/audio_highlights/parallel.log`, `parallel_suma.log` |
| `telemetry_lite.py` | Telemetría sin tracking a partir de la caché de T-DEED (`--from-cut` para un recorte) | `output/highlights_eval/<partido>/pipeline/telemetry.json` |
| `highlights_audio_variants.sh` | Lanza `evaluate --rerun` para las 12 variantes de §7.17 (copiado en esta rama desde `output/highlights_eval/run_variants.sh`, que no está versionado) | `output/highlights_eval/metrics/<variante>.vlm.json` y `.novlm.json`, logs |
| `highlights_audio_compare.py` | Tabla de §7.17 a partir de esos JSON | `output/highlights_eval/tablas*.md` |

## 6. Llevarlo a otro servidor

### 6.1 Lo que viaja con git

El código, la configuración, los tests, los scripts, los tres resultados de benchmark con sus figuras y
`ground_truth/highlights_goals.json`. Hace falta hacer commit de la rama (lo hace el usuario).

### 6.2 Lo que no viaja con git y hay que copiar o regenerar

| Qué | Ruta en esta máquina | Tamaño | Si no se copia |
|---|---|---|---|
| **Anotaciones de eventos** (La Roca y Vandalia) | `ground_truth/ground_truth_00m00-107m26.csv`, `ground_truth/vandalia_colomera_2a_parte.csv` | 8 y 10 KB | **Imprescindibles** para §7.16 y para la verdad de §7.17. Quedan fuera de git por `.gitignore` línea 17 (`ground_truth/*`): copiarlas a mano o añadir la excepción `!ground_truth/*.csv` |
| Vídeo La Roca | `output/la_roca_inferencia/la_roca_56m.mp4` | 2,6 GB | Sin él no hay audio ni VLM de La Roca |
| Vídeo Vandalia | `backend/storage/videos/44ce7cc16ec49134/source.mp4` | 1,6 GB | Ídem (es el vídeo del backend, 91 min) |
| Vídeo Mallorca | `datasets/partidos_tv/mallorca_barcelona_juvenil_j28.mp4` | 1,5 GB | Ídem |
| Cachés de T-DEED `challenge2` | `*.tdeed.SoccerNetBall_challenge2.npz` junto a cada vídeo (rutas en `inputs` del ground truth) | pequeñas | Se regeneran pasando T-DEED al vídeo (horas de GPU; ver `docs/uso/`) |
| Telemetría ligera | `output/highlights_eval/{la_roca,mallorca,vandalia}/pipeline/telemetry.json` | pequeña | Se regenera en minutos con `telemetry_lite.py` a partir de la caché de T-DEED |
| Señales y cachés de los modelos | `output/highlights_eval/work/<partido>/` (`signals.npz` con la grada de AST, `vlm_cache.json`, `scoreboard.json`, `vjepa_cache.json`, `candidates.json`, `highlights.<variante>.json`) y `output/highlights_eval/<partido>/highlights/` | 7 MB | Se regeneran, pero cuesta ~22 min de VLM y 4 min de AST por partido |
| Métricas de §7.17 | `output/highlights_eval/metrics/*.json` (24 ficheros) | 0,5 MB | Son los datos de las tablas; sin ellos solo queda el Markdown |
| Logs de los experimentos | `output/audio_highlights/*.log`, `output/highlights_eval/logs/` | pequeños | Detalle por partido y por pico que no está en los documentos |
| Señales por segundo del sondeo | `output/audio_highlights/cache/*.npz` (11 ficheros) | 2,3 MB | Se regeneran con `audio_highlights_probe.py` (AST, minutos) |
| Audio PCM de los 4 partidos de TV | `output/audio_highlights/pcm/*.s16` (16 kHz mono) | 674 MB | Solo para la parte de TV de §7.15; se extrae con ffmpeg de los 720p de `/mnt/datasets/SoccerNet` |
| Verdad y puntuaciones para el paralelo | `output/cruce_soccerhigh/referencias.json` y `output/cruce_soccerhigh/*/soccerhigh_scores.npy` | 5 KB + pequeños | Solo para `audio_highlights_parallel.py` (el resto de `output/cruce_soccerhigh/`, 8,3 GB de rasgos VideoMAEv2, no hace falta) |

Modelos que se descargan o ya deben estar: AST desde Hugging Face a `HF_HOME` la primera vez que se activa
`audio_crowd_enabled`; `qwen3.5:9b-q8_0` en Ollama; pesos de T-DEED `challenge2`, SoccerHigh (VideoMAEv2-Giant) y
V-JEPA2 según `docs/dependencias_y_problemas.md` y `docs/uso/`.

### 6.3 Orden de los comandos

Todo corre en el contenedor `Sports-Classification` con el repo en `/app`.

```bash
# 1. Telemetría ligera de un partido (si no se copió)
docker exec -w /app Sports-Classification python -m scripts.benchmark.telemetry_lite \
    --video output/la_roca_inferencia/la_roca_56m.mp4 \
    --tdeed output/la_roca_inferencia/la_roca_56m.tdeed.SoccerNetBall_challenge2.npz \
    --out output/highlights_eval/la_roca/pipeline

# 2. Picos frente a eventos (§7.16) y detector / clasificador / paralelo
docker exec -w /app -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e CUDA_VISIBLE_DEVICES=1 Sports-Classification \
    python -m scripts.benchmark.audio_peaks_events > output/audio_highlights/peaks_events.log
docker exec -w /app Sports-Classification python -m scripts.benchmark.audio_detect_classify > output/audio_highlights/detect_classify.log
docker exec -w /app Sports-Classification python -m scripts.benchmark.audio_highlights_parallel > output/audio_highlights/parallel.log

# 3. Una variante del pipeline real (§7.17); --no-vlm para solo reglas
docker exec -w /app Sports-Classification python -m analytics.highlights.evaluate --rerun --restrict-range \
    --set audio_window_s=3 --set audio_anchor_mode=relative \
    --work-dir output/highlights_eval/work --tag audio_corto_relativo.vlm \
    --json output/highlights_eval/metrics/audio_corto_relativo.vlm.json

# 4. Las 12 variantes y la tabla
mkdir -p output/highlights_eval/{logs,metrics,work}
scripts/benchmark/highlights_audio_variants.sh novlm
scripts/benchmark/highlights_audio_variants.sh vlm
python scripts/benchmark/highlights_audio_compare.py output/highlights_eval/metrics
```

Qué partidos entran y de dónde salen sus rutas: claves `la_roca`, `vandalia` y `mallorca` de
`ground_truth/highlights_goals.json` (`--match` para acotar; `inputs` da vídeo, telemetría y caché de T-DEED).

### 6.4 Trampas de la máquina de origen que conviene comprobar en la nueva

- `/dev/shm` del contenedor es de 64 MB: T-DEED y AdaSpot fallan con `docker exec`; hay que usar `docker run --rm
  --shm-size 8g` de la misma imagen.
- Con la GTX 1080 Ti visible cuDNN falla: PyTorch debe ver solo la RTX 4060 Ti (`CUDA_DEVICE_ORDER=PCI_BUS_ID
  CUDA_VISIBLE_DEVICES=1`, como en los comandos de arriba).
- Ollama con `qwen3.5:9b-q8_0` ocupa 13,8 GB de VRAM y deja a V-JEPA2 y AST sin memoria: descargarlo antes
  (`curl localhost:11434/api/generate -d '{"model":"qwen3.5:9b-q8_0","keep_alive":0}'`; el script de variantes lo hace).
- Los ficheros que escribe el contenedor en `output/` son de root.
- El contenedor no ve `/mnt`: el audio de los partidos de TV se extrae en el host.

## 7. Siguientes pasos propuestos, por orden

1. **Decidir los valores por defecto** (`audio_window_s=3`, `audio_anchor_mode="relative"`) y hacer commit de la rama.
   Antes, pasar la variante recomendada a un partido amateur **nuevo y anotado** (tercer partido): los umbrales de
   §7.16-7.17 (10 picos/h, veto con grada 5, `crowd_min_score` 3) se eligieron mirando La Roca, Vandalia y Mallorca.
2. **Vandalia gol 1**: probar `audio_peaks_per_hour=15` (no medido) y un spotter que vea el balón ahí (T-DEED no da
   ninguna acción en ±30 s). Es el único gol que no sale en ninguna variante.
3. **Ocasiones sin gol** (1/14 en clip con VLM): es el juicio del VLM y `select_min_score`, no el audio. Medir con
   `evaluate` qué pasa al bajar el umbral o al dar al juez el rasgo de T-DEED tiro.
4. **Validar el veto de grada** en partidos nuevos: en La Roca los goles dan grada 4,3-4,7, por debajo del umbral 5;
   allí los confirma el marcador, pero en un campo parecido sin rótulo el veto los dejaría sin etiqueta. Quizá el
   umbral deba ser relativo al partido como el de RMS.
5. **Llevar el clasificador ocasión/parada al pipeline** como filtro de anclas de audio (hoy solo está en el script):
   82-91 % entre partidos, 47 ejemplos; necesita más partidos anotados para no sobreajustar.
6. **Pseudoetiquetas y afinado de T-DEED** para gol y tiro en amateur a partir de los picos de audio (§4.3, [NV]).
7. **Detector de silbato propio** (tono en 2-4 kHz) como señal de parada de juego [NV].
8. **TV**: cabeza de audio supervisada con SoccerHigh o transcripción del narrador; nada sin entrenar sirve.

## 8. Límites de la evidencia

- Tres partidos amateurs, 9 goles, 14 tiros sin gol y 15 faltas anotadas; Mallorca solo tiene goles anotados.
- Umbrales, ventanas de atribución ([t − 15, t + 3] s) y clases de AST elegidos sobre los mismos datos en que se miden.
- §7.17 corre sin tracking (telemetría ligera): sin metros de conducción, distancia a portería ni geometría de saque
  de centro, igual para todas las variantes. En Vandalia se evalúa la 2.ª parte con las anclas acotadas a ella.
- La anotación no incluye cambios, lesiones ni todas las faltas: parte de los picos «sin evento» son eventos reales
  sin anotar.
- La supuesta regla «toda ocasión con tiro entra en el resumen» viene de §7.14; el usuario no ordenó las jugadas.
- En TV, 4 partidos de SoccerHigh y ninguna señal entrenada: la conclusión es «sin entrenar no sirve», no «el audio
  no sirve en TV».
