# 09 · Del tracking a la estadística por jugador: precisión necesaria, sistemas y prácticas

Fecha: 2026-12-23. Ángulo: qué estadísticas por jugador son defendibles con una sola cámara que no ve a todos, con qué
precisión, cómo las calculan y validan otros y qué diseño de producto reduce el riesgo.

Marcas de evidencia: **[P]** leído en la fuente primaria en esta sesión (HTML de arXiv, PDF del repositorio
institucional, README, API de GitHub, API del centro de ayuda, resumen oficial en Europe PMC); **[P-wf]** página oficial
leída a través de WebFetch (un modelo pequeño resume la página: las cifras son de la página, la redacción no);
**[S]** visto solo en un buscador o en el resumen de otro; **[M]** medido por nosotros (bitácora del proyecto);
**[D]** derivación o propuesta propia, no publicada.

Método: lectura previa de `sistemas_comerciales_patentes.md` §3, `hoja_de_ruta.md` §6, `docs/uso/homografia.md`,
cabecera de `core/kinematics.py`, `backend/README.md` y de las notas 01-08 de esta carpeta (para no repetir: Crang et
al. y el manual EPTS ya están en la nota 08 §2.4; la atribución en PCBAS en la 03 §2.5; la imputación en la 07).
Barrido de arXiv por fecha: 11 consultas a la API (`export.arxiv.org`, una agotó los reintentos por HTTP 429) y 16 más
al listado `arxiv.org/search` ordenado por fecha de anuncio. Europe PMC para ciencias del deporte. API de GitHub para
licencias y fechas.

---

## 1. Lo más importante

1. **El error de las métricas físicas de retransmisión está casi todo en los tramos no vistos, y ahí la distancia se
   pierde o se inventa.** En el único estudio independiente (FIFA, 1 partido del Mundial 2022, 3 proveedores comerciales
   frente a TRACAB Gen 5), la señal de programa deja sin detectar el **58-64 %** de los jugador-fotograma, la cámara 1 el
   36-44 % y la táctica el 4-11 %. El sesgo de distancia total por jugador en la parte detectada es de −298 a +66 m
   (proveedores 1 y 2, 720p); en la parte no detectada, de **−1.489 a −1.689 m** en programa (proveedor 3: +1.794 m) [P].
   Bajo el supuesto de reparto proporcional, la trayectoria imputada pierde alrededor de un tercio de la distancia
   oculta [D]. https://shura.shu.ac.uk/37394/1/Mills-ConcurrentValidityOf%28VoR%29.pdf
2. **Las métricas de pico aguantan la visibilidad parcial; las de volumen no.** Bassek et al. (Sci. Med. Football 2025):
   en la señal de TV se ve menos del 50 % de la actividad de los jugadores (97 % en la señal de scouting), la
   visibilidad «afecta significativamente» a distancia total y de alta velocidad, y apenas a la detección de formación
   [P, resumen]. SkillCorner valida precisamente lo que no depende de la cobertura: Peak Velocity con r = 0,96
   (R² = 0,92) frente a óptico, media de los 3 mejores valores por jugador [P-wf, cifra del proveedor].
   https://doi.org/10.1080/24733938.2025.2533808 · https://www.skillcorner.com/articles/skillcorner-releases-new-peak-velocity-metric
3. **Velocidad desde GSR monocular: útil solo en el tercio fiable.** Bou et al. (arXiv 2604.05636), test de SN-GSR con
   Broadcast2Pitch: velocidad MAE 0,485 m/s, RMSE 1,103 m/s, r = 0,879 con ventana de 1,64 s; aceleración r = 0,716.
   El 30 % más fiable: r = 0,975 ± 0,021 y MAE 0,234 m/s; el 30 % menos fiable: r = 0,489 y MAE 1,078 m/s [P]. Con
   ~1,1 m/s de RMSE (4 km/h) no se separa carrera de alta velocidad (20-25 km/h) de sprint (> 25 km/h) [D].
   https://arxiv.org/html/2604.05636
4. **Los pases se cuentan bien incluso con tracking de retransmisión; los tiros no.** Mills et al. (FIFA, Sports
   Engineering 2026): auto-eventos por reglas sobre tracking de retransmisión, pases y centros con F1 máximo de 0,93
   (cámara 1), 0,91 (programa) y 0,90 (táctica) frente a 0,93 del óptico; media entre proveedores 0,81 / 0,78 / 0,69.
   Tiros: 0,48 con óptico y 0,24 en el mejor caso de retransmisión. El emparejamiento es por tipo a ±3 s, **sin exigir
   el jugador** [P]. https://shura.shu.ac.uk/37410/1/Mills-AutomaticEventDetection%28VoR%29.pdf
5. **Los recuentos por jugador toleran un F1 de evento mediocre porque los errores se compensan.** PathCRF (KDD 2026,
   arXiv 2602.12080), solo trayectorias de los 22 sin balón: F1 de evento 75,69 % exigiendo tipo + jugador + 1 s;
   emisor correcto 80,44 %, receptor 82,28 %. Aun así, el grado de cada jugador en la red de pases tiene MAE de 2,64
   sobre una media de 45,19 (local) y 2,73 sobre 24,27 (visitante): 6-11 % [P]. Ojo: con tracking óptico completo.
   https://arxiv.org/html/2602.12080
6. **Con vídeo de TV, uno de cada cinco eventos no tiene al autor en una caja.** FOOTPASS: 81,5 % de eventos cubiertos
   tras interpolar huecos < 50 fotogramas (pases 81,5 %, tiros 81,6 %, saques de banda 43,8 %); el 20 % sin caja, 9
   puntos por repeticiones; el 46,8 % de los saques de banda cae dentro de una repetición [P]. Techo del recuento por
   jugador: PCBAS 2026 ganó con Macro-F1 58,94 (clase + equipo + dorsal a ±12 fotogramas) [P en la nota 03].
   https://arxiv.org/html/2511.16183
7. **El líder comercial entrega el dato sin censurar y con un índice de calidad; el agregado sí filtra.** SkillCorner:
   bandera `is_detected` por jugador y fotograma, «around 97 % of the player identity we provide are accurate»,
   agregados solo de actuaciones de más de 60 minutos [P, README]; Physical Quality Index de 0 a 6 por actuación,
   recomendación de PQI ≥ 3 y exclusión de PQI < 3 en los agregados [P-wf, glosario].
   https://github.com/SkillCorner/opendata · https://skillcorner.crunch.help/en/glossaries/physical-data-glossary
8. **El producto amateur de referencia asume que la identidad falla y lo diseña.** Veo Analytics 2 (centro de ayuda,
   diciembre de 2026): identidad «mainly from the jersey numbers», etiqueta de partido **«Reduced accuracy»** que no se
   puede quitar, jugador sin mapear como «Jersey #X», reasignación manual de eventos que recalcula las estadísticas,
   físicas (distancia, velocidad, sprints) no editables pero marcables, y ritual de enseñar los dorsales a cámara
   antes de cada parte [P].
   https://support.veo.com/hc/en-us/articles/49272029444241-How-to-get-the-best-results-with-Veo-Analytics-2
9. **Nadie publica cuántos minutos de corrección humana lleva un partido.** FIFA solo dice que en óptico «tracking
   occlusions require manual corrections» [P-wf]; Crang et al., que los sistemas «often require human intervention» [P].
   Es un hueco real: hay que medirlo con nuestra propia herramienta (§2.7).
10. **Código abierto de punta a punta: ninguno calcula estadística por jugador validada.** roboflow/sports (MIT, 5.558
    estrellas, activo) llega hasta el radar y lista como retos abiertos dorsal, ReID y calibración [P]; TrackLab (MIT) y
    sn-gamestate (GPL-3.0) entregan el estado del juego, no estadísticas [P]. Lo reutilizable está aguas abajo:
    kloppy (BSD-3), floodlight (MIT), mplsoccer (MIT) [P].

---

## 2. Respuestas a las preguntas del encargo

### 2.1 Métricas físicas desde retransmisión o cámara única

**Qué error tiene un sistema «bueno» (para situar el listón)**

| Sistema y referencia | Posición | Velocidad | Distancia | Fuente |
|---|---|---|---|---|
| TRACAB Gen 4 / Gen 5 frente a VICON (20 jugadores, circuito y juegos reducidos) | RMSE 0,09 / 0,08 m | RMSE 0,09 / 0,08 m/s; aceleración 0,26 / 0,21 m/s² | total +0,42 ± 0,60 % / +0,27 ± 0,35 %; Gen 4 a baja velocidad −19,41 ± 13,24 % y a alta +8,94 ± 9,49 %; pico < 0,5 % | Linke, Link y Lames, PLOS ONE 2020 [P, resumen] |
| GNSS Catapult 10 Hz frente a TRACAB 25 Hz (16 partidos, 24 jugadores, épocas de 5 min) | — | — | ICC: total 0,974; HSR 0,766; sprint 0,822; **n.º de HSR 0,659; n.º de sprints 0,640** | Makar et al., Sci. Prog. 2023 [P, resumen] |
| GPS Vector frente a TRACAB y Second Spectrum (30 jugadores, 5 partidos de la Premier) | — | — | diferencias «small to huge»; hacen falta ecuaciones de conversión; HSR 19,8-25,2 km/h, sprint > 25,2 km/h | Ellens et al., Sci. Med. Football 2021 [P, resumen] |
| TRACAB Gen 5 + Mediacoach frente a GPS-IMU (46 jugadores de LaLiga, 662 registros) | — | — | aceleraciones totales ICC 0,974 (−5,0 %); > 4 m/s² ICC 0,571 (+20,5 %); deceleraciones totales −16,6 % | González-Rodenas et al., Sensors 2025 [P-wf] |
| Óptico frente a GPS en la Premier: total +4 %, HSR +12 %, sprint +18 % | | | | [S] (resumen del buscador; no abrí el PDF) |

Lectura: **ni dos sistemas certificados coinciden en sprints**. El recuento de esfuerzos (ICC 0,64-0,66) y las
aceleraciones fuertes (ICC 0,57) son frágiles incluso con multicámara y GPS; la distancia total es lo único
intercambiable (ICC 0,97). Una cadena monocular no debería prometer más que eso.

**Retransmisión frente a óptico: Crang et al., J. Sports Analytics 2026** (resumen general en la nota 08 §2.4; aquí lo
que añade para estadística por jugador) [P]:

| Señal | Jugador-fotograma detectados (P1 / P2 / P3) | Sesgo de distancia, detectado (m) | Sesgo, no detectado (m) | Sesgo total (m) |
|---|---|---|---|---|
| Programa 720p | 42 / 36 / 42 % | −184 / −56 / +150 | −1.489 / −1.689 / +1.794 | −1.672 / −1.745 / +1.945 |
| Cámara 1 720p | 63 / 56 / 64 % | −222 / −9 / +174 | −236 / −150 / +1.222 | −458 / −159 / +1.395 |
| Táctica 720p | 94 / 89 / 96 % | −298 / +66 / +591 | −3 / +158 / +804 | −302 / +225 / +1.395 |

- Media de referencia: 7.997 ± 3.297 m por jugador. En porcentaje, cámara 1 y táctica dan de −0,74 a −5,73 % y de
  −1,20 a +3,78 % (proveedores 1 y 2) [P].
- Conclusión textual de los autores: posición y velocidad «do not appear usable in many contexts when the AI model is
  required to impute player location» y recomiendan señal táctica a 720p o 1080p [P].
- Derivación [D]: si la distancia se reparte como los fotogramas, en programa hay ~4,6 km ocultos por jugador y el
  proveedor 1 pierde 1,49 km (−32 %), el 2 pierde 1,69 de 5,1 km (−33 %) y el 3 añade 1,79 km (+39 %). Las
  trayectorias imputadas suaves acortan el camino; las ruidosas lo alargan. Imputar para sumar metros no es fiable en
  ningún sentido.
- No comparable con nuestras cifras: ellos dan RMSE y nosotros mediana y p90 [M]; su «detectado» incluye identidad
  correcta del proveedor.

**Visibilidad: Bassek, Theiner, Ewerth, Memmert y Raabe, «Broadcast analytics», Sci. Med. Football 9(4):467-477, 2025,
DOI 10.1080/24733938.2025.2533808** [P, solo el resumen; artículo de pago, sin copia abierta]:
- Emulan tracking de retransmisión recortando el tracking oficial con la visibilidad real de dos señales: scouting
  (97 % de la actividad visible) y TV (< 50 %).
- Experimento 1: la visibilidad afecta de forma significativa a distancia total y de alta velocidad. Experimento 2: la
  detección de formación por plantillas no se ve afectada en scouting y pierde poco en TV.
- Piden transparencia del proveedor sobre cómo imputa. Las cifras de error por métrica no están en el resumen.
- Es el mismo diseño que nos conviene replicar en CPU con datos abiertos (§3, candidato 5).

**Velocidad y aceleración desde GSR: Bou et al., «Towards Athlete Fatigue Assessment from Association Football
Videos», arXiv 2604.05636 (7-4-2026, diez autores, entre ellos Giancola, Van Droogenbroeck y Cioppa; financiado por el programa UEFA MRGP; sin código enlazado)** [P]:

| Ventana de derivación (±l_n muestras a 25 fps) | Velocidad MAE / RMSE (m/s) | r | Aceleración MAE / RMSE (m/s²) | r |
|---|---|---|---|---|
| l_n = 2 (0,20 s) | 1,067 / 1,729 | 0,616 | 3,442 / 4,172 | 0,094 |
| l_n = 5 (0,44 s), Kalman | 0,761 / 1,350 | 0,739 | 1,788 / 2,470 | 0,320 |
| l_n = 10 (0,80 s), Kalman | 0,607 / 1,192 | 0,816 | 0,926 / 1,486 | 0,531 |
| l_n = 20 (1,64 s), Kalman | 0,485 / 1,103 | 0,879 | 0,451 / 0,932 | 0,716 |

- Procesado: interpolación lineal solo de huecos ≤ 3 fotogramas (0,12 s) y «longer gaps are ignored, as the athlete
  may have simply exited the field of view»; Kalman de velocidad constante (gana por poco a Savitzky-Golay y a no
  filtrar; la diferencia desaparece con l_n = 20); descarte de > 15 m/s; aceleración con media móvil.
- Fiabilidad `R = r · 1/(1 + MAE) · cobertura`. 30 % superior (173 trayectorias, 537 fotogramas visibles de media =
  21,48 s de 30): velocidad r 0,975 ± 0,021, MAE 0,234 ± 0,055; aceleración r 0,896 ± 0,137. 30 % inferior (351
  fotogramas = 14,04 s): velocidad r 0,489 ± 0,327, MAE 1,078 ± 0,751, RMSE 4,545 ± 5,554.
- Avisos de los propios autores: la verdad de velocidad sale de las posiciones anotadas con el mismo método (sesgo a
  favor de ventanas largas); piden un banco con GPS; en el medio tiempo de 45 min no hay verdad y el resultado es
  cualitativo (pendiente A-S más inclinada en la segunda mitad del tramo).
- Incoherencia en la tabla 3: para el 30 % superior da RMSE 0,132 < MAE 0,234, imposible para una misma serie;
  probablemente agregan de otra forma. No usar ese RMSE.
- Qué nos dice: (a) nuestra ventana de ±0,5 s (`VEL_HALF_S`) está entre sus filas de 0,44 y 0,80 s; conviene probar
  ±0,8 s; (b) la cobertura del tracklet predice la fiabilidad, así que un filtro por cobertura y longitud es la primera
  defensa; (c) el perfil aceleración-velocidad usa solo las dos mayores aceleraciones por tramo de 0,5 m/s (método de
  Morin): es una métrica de pico, no de volumen.

**Otros** [S]: Rustebakke, Sarkhoosh, Midoglu y Halvorsen, «Extracting Player Speed from Football Videos», IEEE ISM
2025, pp. 266-273: rejilla de perspectiva manual, error relativo medio del 11,8 % en su dataset propio (151 vídeos, 163
eventos de velocidad); cifra del TFM de Oslo vista en el buscador, no abrí el artículo.

**Cómo extrapolan a 90 minutos**

| Quién | Qué hace | Evidencia |
|---|---|---|
| SkillCorner | Tracking «extrapolated» de los 22 todo el partido con un modelo propio; las físicas salen de ahí; filtros: PQI ≥ 3 y actuaciones > 60 min; normaliza por 90 min y por 60 min de balón en juego (TIP + OTIP); mínimo recomendado de 5 partidos | README [P]; glosario [P-wf]; P90, BIP y los 5 partidos [S] |
| Stats Perform (Opta Vision, remote) | Modelos entrenados con su histórico que «reconstruct complete tracking data from partial remote inputs», apoyados en la secuencia de eventos; «on average only 11 of the 22 players» en plano | [S] (resúmenes de statsperform.com; la página devolvió 403) |
| Proveedores 1-3 de Crang | Imputan; el resultado es el de la tabla de arriba | [P] |
| Bou et al. | No extrapolan: ignoran los huecos > 0,12 s y usan métricas de pico | [P] |
| Veo, Spiideo, zone14, BePro | Cámara panorámica fija que ve todo el campo: no hay fuera de cámara, solo oclusión e identidad | [P] Veo; resto en `sistemas_comerciales_patentes.md` §3 |

Estimadores posibles para nosotros [D], de menos a más arriesgado: (a) distancia observada con su cobertura (cota
inferior exacta); (b) ritmo observado × minutos jugados (sesgado si el jugador visto corre más que el oculto, que es lo
esperable con una cámara que sigue el balón); (c) observada + minutos ocultos × ritmo medio oculto por rol y fase,
calibrado con datos de campo completo y cámara virtual; (d) longitud de la trayectoria imputada (descartado por la
tabla de Crang).

### 2.2 Mapas de calor y métricas espaciales con visibilidad parcial

- **No encontré ningún artículo que corrija mapas de calor por visibilidad de cámara** (ponderación inversa, ocupación
  condicionada). Búsquedas: «heatmap partial observability», «visibility-weighted occupancy», «camera bias heatmap»
  en WebSearch extendido y arXiv. Lo más cercano:
- **Garrido et al., «Heatmaps in soccer: event vs tracking datasets», arXiv 2106.04558** [P]: 1.320 participaciones en
  60 partidos de LaLiga (Mediacoach frente a eventos de Opta). El mapa hecho solo con los instantes de acción con balón
  correlaciona «moderadamente» con el de tracking: correlación media máxima de **0,56** en una rejilla de 5 × 5 (25 celdas
  según la figura 3; las conclusiones dicen 36); la correlación va de
  negativa a casi 1; ajuste C = 0,41 + 0,0026 · n.º de eventos (r² = 0,154); defensas los que más se parecen,
  delanteros los que menos. Es el análogo directo de nuestro sesgo: ver al jugador solo cuando está cerca del balón.
- **Choi, arXiv 2607.11548** (leído entero en la nota 07 §2.1): mide el efecto de la imputación en control del campo,
  no en mapas de calor por jugador.
- **PathCRF** [P]: los mapas KDE de eventos por equipo y del jugador más activo «closely align» con los reales, sin
  cifra.
- **Veo** [P]: su mapa de posición es «average field coverage across your selected matches»: agrega varios partidos,
  lo que diluye el ruido de identidad de uno solo.

Diseño que se deduce [D]:
1. Rejilla gruesa (5 × 5 o tercios × carriles): es donde la señal sobrevive (Garrido) y donde 1-2 m de error de H no
   cambian la celda.
2. Dos mapas distintos y rotulados: «dónde lo vimos» (ocupación observada, con minutos observados) y «dónde
   participó» (eventos con balón). No presentar ninguno como «dónde estuvo».
3. Corrección por visibilidad: peso de cada muestra = 1 / P(celda visible | posición del balón), con P estimada de
   nuestras propias huellas de cámara (`image_corners_projection` equivalente: el polígono del campo visible que ya da
   la H). Recortar pesos (p. ej. a 5) y no pintar celdas con visibilidad < 10-15 %. Validable en CPU con campo completo
   y cámara virtual: correlación 2D del mapa corregido y sin corregir frente al real, por rol.
4. Alternativa barata: mapa relativo al bloque del equipo (posición respecto al centroide de los compañeros visibles),
   que depende menos de qué zona enfoca la cámara. Sin evidencia publicada.

### 2.3 Estadísticas de eventos por jugador

| Trabajo | Entrada | Qué exige el acierto | Cifra | Límite |
|---|---|---|---|---|
| FOOTPASS, baselines (arXiv 2511.16183) | Vídeo TV + tracklets con equipo, dorsal y rol del dataset | Clase + equipo + dorsal, ±12 fotogramas | F1 micro: TAAD 35,9; TAAD+GNN 52,1; TAAD+DST 67,5. Recall con caja / sin caja: 74,6 / 33,4 (DST) | Identidad dada por el dataset [P en la nota 03] |
| PCBAS 2026 (reto) | Igual | Igual, Macro-F1@0,15 | PAVE 58,94; baseline 46,41 | Nadie lee el dorsal del vídeo [P en la nota 03] |
| Mills et al., Sports Eng. 29:15, 2026 | Tracking de retransmisión (3 proveedores × 3 señales) + balón; reglas de Vidal-Codina | Mismo tipo a ±3 s frente a eventos manuales de FIFA (984 pases y centros, 27 tiros, 2 goles); **no comprueba el jugador** | Pases y centros: máx. 0,93 / 0,91 / 0,90; media 0,81 / 0,78 / 0,69 (cámara 1 / programa / táctica); óptico 0,93. Tiros 0,24 (óptico 0,48). Saques de banda 0,87 (óptico 0,97). Balón RMSE 3,5-16,2 m | 1 partido; estado vivo/muerto prestado del óptico para 2 proveedores [P] |
| Vidal-Codina et al., Sports Eng. 25:18, 2022 (arXiv 2202.00804) | Tracking óptico + balón; árbol de decisión con zona de posesión de 0,5-1 m | Tipo | Pases: precisión y recall > 90 % sobre > 30.000 eventos; tiros: precisión 78, recall 53 | Necesita balón y estado vivo/muerto; errores por intercambios de identidad [P] |
| PathCRF, Kim et al., KDD 2026 (arXiv 2602.12080) | Solo trayectorias de los 22 (sin balón), 5 fps; grafo dinámico + CRF con transiciones prohibidas + Viterbi | Tipo + jugador + ≤ 1 s | F1 75,69 % (P 73,18, R 78,37); arista 69,64 %; emisor 80,44 %; receptor 82,28 %; posesión de equipo por fotograma 92,40 %; cuota 62,64 frente a 62,13 real; grado de pase MAE 2,64 / 45,19 y 2,73 / 24,27 | Sportec Open DFL (5 + 1 + 1 partidos), tracking óptico completo [P] |
| ELASTIC, Kim et al., CIKM 2026 (arXiv 2608.30227) | Eventos + tracking | Sincroniza cada evento con el fotograma del toque (Needleman-Wunsch sobre candidatos de toque) | Banco propio sobre DFL | No detecta, alinea [P, resumen] |

Las cuatro familias de cifras **no son comparables**: tolerancias de 0,48 s, 1 s y 3 s, y solo dos exigen el jugador.

Lo que se deduce para contar por jugador:
- **El recuento es más robusto que el F1.** En PathCRF, con un 24 % de eventos mal detectados o mal atribuidos, el
  recuento por jugador se desvía un 6-11 % porque falsos positivos y negativos se reparten. Hay que medir el recuento,
  no solo el F1: MAE y error relativo de pases por jugador, y Spearman del ranking del equipo [D].
- **La atribución es el cuello, no la detección.** Cadena evento → tracklet (el más cercano al balón o el pico de
  logit, como GameChanger en la nota 03) → identidad del tracklet (dorsal). Con 122-153 fragmentos por jugador y mitad
  [M], la mayoría de los eventos caerá en tracklets sin dorsal leído. Hace falta la categoría **«pase del equipo A, autor
  sin identificar»**, que es además lo que hace Veo con «Jersey #X».
- **Tope por visibilidad**: 18,5 % de eventos sin caja del autor en TV (FOOTPASS). En cámara amateur que sigue el balón
  el autor casi siempre está en plano; el problema allí es leer el dorsal.
- **Pase completado y receptor**: el receptor se acierta el 82 % con tracking óptico completo. No mostrar «% de acierto
  en el pase» por jugador en una primera versión; sí «pases intentados».
- **Tiros**: ni el óptico con reglas pasa de 0,48. Vienen del spotter de vídeo, no del tracking.

Prácticas de recuento robusto:
- Deduplicar por (equipo, dorsal o tracklet, clase) en ±12 fotogramas, como PAVE (nota 03).
- Contar solo en tramos de plano general en vivo (§2.6) y dar los recuentos por 90 min y por tiempo de balón en juego
  (SkillCorner normaliza a 60 min de BIP [S]); nuestro `team_possession` ya da vivo/muerto por fotograma.
- Mínimos de muestra: SkillCorner recomienda 5 partidos para físicas [S]; para rankings de eventos por jugador, agregar
  partidos antes de comparar.
- Semiautomático: PathCRF recupera casi el 80 % de los eventos reales a 1 s y 4 m y el 86,1 % a 2 s y 10 m aunque
  falle el jugador [P]: corregir un atributo cuesta menos que anotar el evento.

### 2.4 Proveedores

| Proveedor | Entrada | Qué entrega por jugador | Identidad | Fuera de cámara | Precisión declarada o validada | Trabajo humano | Ev. |
|---|---|---|---|---|---|---|---|
| **SkillCorner** | Una señal: retransmisión o táctica | XY a 10 fps de los 22; físicas (distancia por bandas 15-20, 20-25, > 25, > 30 km/h; aceleraciones 1,5-3 y > 3 m/s²; PSV-99; Peak Velocity; explosivas; cambios de dirección); cortes por posesión, fase y tramos de 15 min; carreras sin balón; eventos dinámicos | No explican el método; «around 97 % … accurate» | Modelo de extrapolación propio; bandera `is_detected` | Marca «FIFA Basic» de retransmisión (2024), sin cifras; Peak Velocity r = 0,96 frente a óptico; ensayo de 10 cámaras en Sunderland: identificación 90-98 %, balón > 92 % «for most camera positions» | «Fully automated», «no manual input required»; no dicen si se revisa | [P] README; [P-wf] web |
| **Stats Perform, Opta Vision (remote)** | Cámara principal de TV + eventos de Opta | Tracking de los 22 «uninterrupted», fusionado con eventos | No lo dicen | Modelos generativos condicionados por los eventos | Sin cifras | Los eventos de Opta son manuales | [S] |
| **PFF FC + Sportlogiq** | Retransmisión | Tracking y físicas; eventos y notas de PFF | No lo dicen; el dato abierto del Mundial 2022 trae visibilidad por jugador (nota 08) | Estimado y marcado | Sin cifras | PFF recoge los eventos con personal propio | [S] |
| **Hudl (Wyscout / StatsBomb Physical)** | «Single camera footage», 120+ competiciones | 14 métricas base por partido (distancia, alta intensidad, sprints, aceleraciones 1,5-3 y > 3 m/s²) | No lo dicen | No lo dicen | «Validated through quality checks» diseñados por sus especialistas, sin cifras | Controles de calidad | [P-wf] lanzamiento 9-11-2026; resto [S] |
| **Proveedores 1-3 de Crang y Mills** (anónimos, con certificación EPTS) | Programa, cámara 1, táctica | XY y velocidad a 25 Hz | — | Imputan | Tabla del §2.1 | — | [P] |
| **TRACAB, Second Spectrum (Genius), Hawk-Eye** | Multicámara en estadio | Tracking completo | No verificado aquí | No aplica | TRACAB Gen 5 RMSE 0,08 m | «Tracking occlusions require manual corrections» (FIFA, óptico en general) | [P] resumen; [P-wf] FIFA |
| **Track160** | Una o varias cámaras fijas cosidas | Tracking, físicas, eventos automáticos | «Machine learning» | No aplica (campo completo) | Certificación EPTS 2019 | No lo dicen | [S] |
| **Veo (Analytics 2)** | Cámara panorámica propia | Goles, asistencias, tiros; velocidad punta, distancia, sprints; mapa de tiros; mapa de posición agregado | Dorsal 0-99 leído del vídeo + alineación; mejor de 1 a 50, peor de 76 a 99 | No aplica | Ninguna cifra; etiqueta «Reduced accuracy» | El usuario corrige eventos y alineación | [P] |
| **Spiideo, Pixellot, zone14, BePro** | Panorámica fija | Ver `sistemas_comerciales_patentes.md` §3 | — | No aplica | Pixellot «98 %» sin definir; BePro EPTS | Spiideo Advanced: analistas | repo |
| **Trace** | Cámara propia | Resúmenes por jugador | Antes con sensores en el jugador; ahora solo cámara según un usuario | — | — | — | [S] débil |
| **PlayerData, Catapult** (GPS) | Dispositivo en el jugador | Físicas completas | Trivial | No aplica | FIFA: GNSS «no operator needed», con dudas de precisión | Ninguno | [P-wf] FIFA |

Patrones comunes:
1. Nadie que parta de una cámara que sigue el balón publica el error de las físicas por jugador; lo único independiente
   es Crang y Mills, con proveedores anónimos.
2. Todos los de retransmisión imputan y venden «los 22 durante 90 minutos». SkillCorner y PFF al menos marcan cada
   muestra como vista o estimada.
3. Los productos de fútbol base evitan el problema con cámara panorámica; ninguno trabaja con una cámara de operador o
   de seguimiento automático con zoom, que es nuestro caso amateur. Ahí no hay referencia comercial que copiar.
4. La identidad descansa en dorsal + alineación introducida por una persona (Veo de forma explícita).

### 2.5 Código abierto de punta a punta

| Repositorio | Licencia | Último push | Qué calcula | Qué no | Ev. |
|---|---|---|---|---|---|
| roboflow/sports | MIT (los YOLO de la demo llevan otra licencia; recomiendan RF-DETR, Apache-2.0) | 2026-12-15 | Modos: campo, jugadores, balón, tracking, equipos (SigLIP + reducción de dimensión + KMeans) y radar | Ni velocidad, ni distancia, ni dorsal, ni estadísticas; el README lista dorsal, ReID y calibración como retos abiertos | [P] |
| TrackingLaboratory/tracklab | MIT | 2026-05-01 | Marco modular de tracking, ReID y evaluación | Estadísticas | [P] metadatos |
| SoccerNet/sn-gamestate | GPL-3.0 | 2026-05-02 | Línea base GSR (minimapa con rol, equipo y dorsal), GS-HOTA | Estadísticas; no trata cortes ni repeticiones (nota 04) | [P] metadatos |
| abdullahtarek/football_analysis | sin licencia | 2024-04-23 | Tutorial YOLO + tracking + velocidad y distancia con transformación fija | Sin licencia no es reutilizable | [P] metadatos; contenido [S] |
| hyunsungkim-ds/pathcrf | MPL-2.0 | 2026-06-08 | Eventos y posesión desde trayectorias | Necesita los 22 | [P] |
| hyunsungkim-ds/elastic | MPL-2.0 | 2026-12-15 | Sincronización evento-tracking | — | [P] |
| PySport/kloppy | BSD-3 | 2026-12-23 | Modelo de datos y cargadores (SkillCorner, PFF, Metrica, Sportec, etc.) | No calcula métricas | [P] |
| floodlight-sports/floodlight | MIT | 2026-05-04 | Distancias, velocidades, aceleraciones, potencia metabólica y distancia equivalente, centroides, control por Voronoi, entropía aproximada; cargador de SkillCorner | Nada de visión | [P] |
| andrewRowlinson/mplsoccer | MIT | 2026-12-14 | Campos, mapas de calor, redes de pases | — | [P] metadatos |
| ML-KULeuven/socceraction | MIT | 2026-10-18 | SPADL, VAEP, xT sobre eventos | — | [P] metadatos |
| UnravelSports/unravelsports | MPL-2.0 | 2026-01-16 | Presión, formaciones, grafos desde tracking | — | [P] metadatos |

Novedades de 2026 en arXiv de tipo «cadena completa» (2604.08722, YOLO + SAM2 + homografía; 2602.18504, YOLO +
ByteTrack): sin identidad persistente ni validación de métricas; no aportan [P, resúmenes]. En GitHub, la búsqueda
«soccer game state reconstruction» con push desde 2025 da 8 repositorios, todos de 0-1 estrellas salvo sn-gamestate [P].

Conclusión: no hay nada que adoptar de punta a punta. Lo sensato es exportar nuestro `tracks_2d.jsonl` a un formato
que kloppy entienda y calcular aguas abajo con floodlight y mplsoccer.

### 2.6 Repeticiones y tiempo de juego

Cifras de base:
- SoccerNet-v2 (arXiv 2011.13367) [P]: planos en vivo 86,7 %, repetición de una acción 10,9 %, otra repetición 2,4 %;
  transiciones por corte 71,4 %, fundido 14,2 % y logo 14,2 %. Detección de fronteras: histograma 78,5 mAP (corte 83,2;
  fundido 54,1; logo 82,2), CALF 59,6, contenido 62,2. Segmentación en 13 tipos de cámara: 47,3 mIoU (CALF). Son líneas
  base de 2021.
- FOOTPASS [P]: 9 de los 20 puntos de eventos sin caja se deben a repeticiones; saques de banda 46,8 % en repetición;
  tiros 99,5 % en vivo, cabezazos 95,4 %, bloqueos 95 %.
- Mills et al. [P]: la señal de programa es la peor para auto-eventos «largely due to broadcast replay artifacts»; no
  detecta goles porque la repetición tapa el saque de centro siguiente; saques de puerta 0,62 frente a 0,97 en cámara 1.
- Barrido de arXiv («replay detection», «replay grounding» + soccer): solo SoccerNet-v2 y el trabajo de Baidu de 2021;
  **nada nuevo de 2025-2026 específico de detectar repeticiones**. No abrí el informe de retos de 2024.

Práctica recomendada [D], con piezas que ya tenemos:
1. Máscara por fotograma de **plano general en vivo**: H válida de modelo + clasificador de plano + ausencia de
   transición de logo. La H ya separa mucho: el 25-31 % de fotogramas sin H [M] son sobre todo repeticiones y planos
   cortos. Falta lo difícil: la repetición a cámara lenta desde la cámara principal, que sí calibra.
2. Señales baratas para ese caso: marcador ausente o reloj parado (ya leemos el marcador para los resúmenes), velocidad
   aparente anómalamente baja de todos los jugadores, par de transiciones de logo que la encierran (histograma, 82 mAP).
3. Todo recuento y toda métrica física solo dentro de la máscara. Cada tracklet muere en el corte y no se enlaza a
   través de una repetición sin evidencia de dorsal.
4. Tiempo efectivo: `team_possession` (H/A/D/X por fotograma) da el balón en juego; publicar minutos observados en
   juego por jugador y normalizar por ellos.
5. Deduplicación de eventos: mismo (equipo, autor, clase) en ±12 fotogramas se funde (PAVE); además descartar eventos
   cuyo fotograma ancla cae fuera de la máscara, salvo los saques de banda, que el spotter ve mal en vivo (medir aparte).
6. En cámara amateur no hay repeticiones: la máscara se reduce a «H fiable» y «balón en juego».

### 2.7 Diseño de producto

Lo que hacen los que ya venden [P salvo indicación]:

| Práctica | Quién | Detalle |
|---|---|---|
| Bandera visto / estimado por muestra | SkillCorner (`is_detected`), PFF [S] | El consumidor decide si usa lo estimado |
| Índice de calidad por actuación, sin censurar | SkillCorner PQI 0-6 [P-wf] | Se entrega todo; los agregados excluyen PQI < 3; antes (v3) era pasa / no pasa y lo fallido no se entregaba |
| Etiqueta de partido | Veo «Reduced accuracy» | Automática por señales de calidad, no se puede quitar, no dice la causa; «treat the results as lower-confidence» |
| Umbral de minutos | SkillCorner: > 60 min en los agregados | Evita extrapolar actuaciones cortas |
| Identidad sin resolver visible | Veo «Jersey #X» | «They're always included in the table, so no data is ever lost» |
| Corrección humana de eventos | Veo | Quitar dorsal y elegir «Who did it?»; el evento queda como editado y las estadísticas se recalculan; goles y duelos (dos jugadores) solo en el editor de escritorio |
| Físicas no editables | Veo | «AI-generated and can't be manually edited… you can flag it» |
| Requisitos al usuario | Veo | Alineación y dorsales antes del partido; dorsal único y estable; contraste; enseñar los dorsales a cámara al inicio de cada parte y tras parones |
| Aviso de alineación incompleta | Veo | Lista de partidos con alineación incompleta sobre las clasificaciones |
| Agregar partidos | Veo (mapa de posición), SkillCorner (5 partidos [S]) | Las clasificaciones se muestran sobre varios partidos |
| Informar detectado y no detectado por separado | Crang et al. | Recomendación de los autores |

**Minutos de corrección humana por partido: no hay cifra publicada** (busqué TRACAB, Second Spectrum, Stats Perform,
Metrica, Veo y los artículos de datasets: FOOTPASS dice «professional team using custom-built annotation software» y
SoccerTrack v2 «manually checked and corrected», sin tiempos) [P]. Propuesta para medirlo [D]: la unidad de revisión
no es el fotograma sino el grupo de tracklets que el enlazador cree un mismo jugador; se le enseñan 3-4 recortes y el
dorsal propuesto y se confirma, se cambia o se parte. Con 22 jugadores y, tras el enlace global, pocos grupos dudosos,
el objetivo razonable es 10-15 min por partido; registrar clics y segundos por partido y la curva «minutos de revisión
→ % de tiempo-jugador con identidad confirmada».

Qué es defendible y cómo mostrarlo [D], a partir de lo anterior y de nuestras cifras [M]:

| Estadística | TV | Cámara amateur (hoy) | Condición y presentación |
|---|---|---|---|
| Distancia y ritmo **por equipo** en plano | Sí | No (sin H fiable) | No necesita identidad (equipo 96 % [M]); solo H de modelo; «mientras estuvo en plano» |
| Velocidad punta por jugador | Sí, con filtro | No | Tracklet con dorsal confirmado, H de modelo, tramo ≥ 1,5 s; media de los 3 mejores o percentil 99 por encima de 15 km/h; nunca el máximo instantáneo |
| N.º de sprints **observados** | Con cautela | No | Como «al menos N»; ni dos sistemas certificados coinciden (ICC 0,64) |
| Distancia por jugador | Solo como «observada» + cobertura | No | «3,1 km en 34 de 90 min observados»; la estimación a 90 min, en gris, con rango y solo si la cobertura supera un umbral que hay que calibrar |
| Distancia por bandas, aceleraciones | No, de momento | No | Error de velocidad del orden del ancho de banda; aceleración con r ≤ 0,72 |
| Mapa de calor | «Dónde lo vimos», rejilla gruesa, con minutos observados | Sin metros: por tercios, si acaso | Nunca como «dónde estuvo»; corrección por visibilidad cuando esté validada |
| Pases intentados por jugador | Sí, con «autor sin identificar» aparte | Sí, es lo más defendible | Recuento por 90 min y por tiempo en juego; editable |
| Tiros y goles por jugador | Sí, revisables | Sí, revisables | Pocos por partido: revisar uno a uno cuesta segundos |
| % de pase completado, receptor, redes de pases | No | No | Receptor 82 % incluso con óptico |
| Recuperaciones, duelos | No | No | Clases flojas en PCBAS; sin validar |
| Comparativas entre jugadores de un partido | No | No | Coberturas distintas; solo al agregar varios partidos |

Reglas de presentación:
- Tres estados visibles: **observado** (con caja y H de modelo), **estimado** (H propagada o posición imputada: se
  pinta, no suma) y **sin dato**.
- Cada cifra con su cobertura (minutos observados / minutos jugados) y su origen; cada partido con un índice de calidad
  de 0 a 5 calculado con: % de fotogramas con H de modelo, % de tiempo-jugador con dorsal confirmado, fragmentos por
  jugador, cobertura mediana. Umbrales calibrados contra el error real en FOOTPASS.
- Etiqueta de partido «precisión reducida» automática. En cámara amateur con PnLCalib calibrando el 6-10 % y la mitad
  de las H válidas falsas [M], todo lo métrico queda fuera: solo eventos, clips por jugador y recuentos.
- Lo editable (identidad de un grupo de tracklets, autor de un evento) se corrige y recalcula; lo físico no se edita,
  se marca.
- Pedir al usuario lo que mejora la identidad a coste cero: alineación con dorsales antes del partido y dorsales a
  cámara al inicio de cada parte (cuando controla la grabación).

---

## 3. Qué nos sirve y cómo (ordenado por valor frente a coste)

| # | Candidato | Pieza que cambia | Datos (¿los da FOOTPASS?) | Coste de implementación | Cómputo | Licencia | Cómo se mide la mejora |
|---|---|---|---|---|---|---|---|
| 1 | **Contrato observado / estimado + cobertura** (como `is_detected` de SkillCorner) | `tracks_2d.jsonl` y `player_stats.json`: origen de la posición (caja + H de modelo, H propagada, imputada) por muestra; minutos observados y jugados por jugador; la API lo expone | Sí: filas con `ROI_*` no NaN = visto | 1-2 días | CPU, sin reentrenar | propio | Error de distancia y posición separado por origen; hoy ya sabemos 0,56-0,74 m frente a 1,1-2,6 m de mediana [M] |
| 2 | **Banco de físicas al estilo Crang** | Script nuevo sobre los tracks ya volcados de los 3 partidos de val | Sí: `X_POS`, `Y_POS`, `X_SPEED`, `Y_SPEED`; usar solo filas con caja; SoccerTrack v2 para campo completo | 2-3 días | CPU | propio | RMSE de posición y velocidad (Butterworth 1 Hz), sesgo de distancia en % con Bland-Altman, por jugador y por equipo, por bandas de FIFA, detectado frente a no detectado |
| 3 | **Ajuste de la cinemática** (ventana ±0,8 s, Kalman CV, fiabilidad por tracklet) | `core/kinematics.py`: `VEL_HALF_S`, filtro, y un `R` por tramo (cobertura × longitud × origen de H) | Sí | 1-2 días | CPU | propio | r y MAE de velocidad frente a FOOTPASS en función de la ventana; referencia: 0,485 m/s y r 0,879 a 1,64 s (no comparable al 100 %: otro dataset y otra cadena) |
| 4 | **Métricas de pico** (velocidad punta top-3, percentil 99 > 15 km/h, sprints observados) | `player_stats.json` + API | Sí, exige identidad por tracklet | 1 día tras el 3 | CPU | propio | Correlación por jugador con la punta derivada de FOOTPASS; comparar con el «máximo» actual |
| 5 | **Estudio del sesgo de visibilidad con cámara virtual** | Nada de la cadena: produce tablas de corrección y la decisión de qué mostrar (distancia oculta por rol y fase; pesos del mapa de calor) | No: hace falta campo completo. Sportec Open DFL (7 partidos, CC-BY 4.0), Metrica (3), SoccerTrack v2 (10, ya lo tenemos); máscara de 2607.11548 o las huellas reales de FOOTPASS | 3-4 días | CPU | datos CC-BY; código propio | Sesgo de distancia y de alta velocidad observado → estimado (a)-(c) del §2.1; correlación 2D del mapa de calor con y sin ponderar, por rol |
| 6 | **Recuento por jugador con atribución y deduplicación** | Entre los spotters de PCBAS y la API: evento → tracklet → identidad; categoría «autor sin identificar»; fusión ±12 fotogramas | Sí: eventos con dorsal y cajas | 2-3 días | CPU sobre predicciones volcadas | propio | Métrica nueva: MAE y error relativo del recuento por jugador y Spearman del ranking, además de F1 clase → + equipo → + dorsal (nota 08 §2.5) |
| 7 | **Índice de calidad de partido y etiqueta «precisión reducida»** | Informe final y API | Sí, para calibrar umbrales contra el error real | 2 días tras 1 y 2 | CPU | propio | AUC del índice para predecir que el sesgo de distancia por jugador supera el 10 % |
| 8 | **Máscara de plano general en vivo** | Antes del tracking y de los recuentos: H válida + clasificador de plano + logo + reloj | FOOTPASS distingue vivo y repetición en su análisis (comprobar si el dato viene en el dataset); SoccerNet-v2 trae 300.000 anotaciones de cámara para entrenar | 2-3 días | Clasificador ligero sobre rasgos ya volcados; GPU mínima | SoccerNet: uso de investigación | Recall de eventos con y sin máscara; cambios de identidad por minuto; tracklets que cruzan un corte |
| 9 | **Revisión humana por grupos de tracklets** | Backend + frontend: confirmar, cambiar o partir la identidad de un grupo; reasignar autor de evento; recalcular | Sí, para simular: cuántas confirmaciones hacen falta para llegar al X % de tiempo identificado | 3-5 días | CPU | propio | Minutos y clics por partido; curva revisión → % de tiempo-jugador con identidad correcta |
| 10 | **Exportación a kloppy + floodlight + mplsoccer** | Salida del pipeline | — | 1 día | CPU | BSD-3 / MIT / MIT | Paridad con `core/kinematics.py` en distancia; nos ahorra potencia metabólica, centroides y Voronoi |
| 11 | **PathCRF o reglas de Vidal-Codina como contraste de pases** | Paralelo al spotter: pases desde trayectorias | PathCRF exige los 22 (solo con posiciones imputadas, que en FOOTPASS filtran la etiqueta); las reglas exigen balón en el campo | 3-5 días | PathCRF entrena en una RTX 4090; las reglas, CPU | MPL-2.0; reglas sin código público localizado | Acuerdo de recuento por jugador con el spotter y con la verdad | 

Orden propuesto: 1 → 2 → 3 → 4 (una semana, todo CPU, deja medido qué físicas son defendibles) → 6 y 7 → 5 → 8 → 9. El
11 solo si los recuentos del spotter no bastan. Nada de esto necesita la gráfica; lo que la necesita (identidad
persistente) es lo que alimenta la columna «dorsal confirmado».

Dependencia que hay que tener presente: los candidatos 4, 6 y 9 valen lo que valga el enlace global de identidad
(notas 01-03). Con 9-13 cambios de identidad por minuto [M], una distancia por jugador es hoy la suma de fragmentos de
5-7 s atribuidos por dorsal: la cobertura con identidad confirmada será mucho menor que la cobertura con caja, y es
la primera que hay que medir.

---

## 4. Huecos y dudas

- **Bassek et al. 2025**: solo el resumen (artículo de pago, sin copia en PMC). Faltan el tamaño del sesgo de distancia
  total y de alta velocidad por señal y si prueban alguna corrección.
- **Informe técnico de SkillCorner** del ensayo de 10 cámaras (31-3-2026): enlazado desde su artículo, no localizado;
  solo las cifras del titular. Cómo se calcula el PQI: no documentado en lo que abrí. P90, BIP y «5 partidos»: [S].
- **Ninguna validación independiente con el proveedor identificado** (SkillCorner, Opta Vision, PFF, Hudl). Los tres
  de Crang y Mills son anónimos.
- **Minutos de corrección humana por partido**: sin cifra en ningún proveedor ni dataset.
- **Corrección de mapas de calor por visibilidad**: no encontré ningún trabajo; lo propuesto en el §2.2 es nuestro.
- **Exactitud de atribución separada de la detección** en vídeo de TV: sigue sin publicarse (coincide con la nota 03).
  PathCRF la da (emisor 80 %, receptor 82 %) pero con tracking óptico.
- **Stats Perform**: la página de IA generativa devolvió 403; todo lo de Opta Vision es [S]. La entrevista de SVG de
  2024 que apareció en la búsqueda trata de baloncesto (AutoStats), no de fútbol.
- **PFF**: el cargador de kloppy que abrí lee `homePlayersSmoothed` y no expone visibilidad; la bandera por jugador la
  tomo de la nota 08, no la verifiqué aquí.
- **Track160, Trace, Pixellot, Spiideo, Hawk-Eye, Second Spectrum**: sin fuente primaria nueva en esta sesión; lo de
  Trace es la opinión de un usuario.
- **Listado EPTS de FIFA** de sistemas de retransmisión certificados: no abierto.
- **Rustebakke et al. (ISM 2025)** y el estudio de la Premier óptico frente a GPS (+4 / +12 / +18 %): solo [S].
- **Repeticiones**: no abrí los informes de retos de SoccerNet 2022-2024 ni busqué fuera de arXiv; puede haber trabajo
  industrial sin publicar. Falta comprobar si FOOTPASS distribuye la segmentación vivo / repetición.
- **Tabla 3 de Bou et al.**: RMSE menor que MAE en el tercio fiable; cifra dudosa.
- **API de arXiv**: una de las once consultas agotó los reintentos por HTTP 429; la repetí en el listado web, que exige
  todos los términos y devuelve pocos resultados. Puede haberse escapado algún artículo de 2026 con otro vocabulario.
- **Derivaciones propias** ([D]): el «tercio de la distancia oculta» supone reparto proporcional de la distancia entre
  fotogramas vistos y no vistos; los umbrales de cobertura y de pesos del mapa están sin calibrar.

---

## 5. Fuentes

Validación de métricas físicas
- Crang et al., «Concurrent validity of computer-vision artificial intelligence player tracking software using
  broadcast footage», J. Sports Analytics 12, 2026: https://shura.shu.ac.uk/37394/1/Mills-ConcurrentValidityOf%28VoR%29.pdf · https://arxiv.org/abs/2508.19477
- Bassek et al., «Broadcast analytics: an evaluation of video-based tracking systems with constrained player
  visibility», Sci. Med. Football 2025: https://doi.org/10.1080/24733938.2025.2533808 · ficha: https://www.sponet.de/sponet/Record/4096118?lng=en
- Bou et al., «Towards Athlete Fatigue Assessment from Association Football Videos»: https://arxiv.org/abs/2604.05636 · https://arxiv.org/html/2604.05636
- Linke, Link y Lames, «Football-specific validity of TRACAB's optical video tracking systems», PLOS ONE 2020: https://doi.org/10.1371/journal.pone.0230179
- Makar et al., GNSS frente a óptico, Sci. Prog. 2023: https://doi.org/10.1177/00368504231187501
- Ellens et al., «Interchangeability of player movement variables from different athlete tracking systems in
  professional soccer», Sci. Med. Football 2021: https://doi.org/10.1080/24733938.2021.1879393
- González-Rodenas et al., «Validity of Coupling TRACAB's Gen5 and Mediacoach Systems to Calculate Accelerations and
  Decelerations in Professional Football», Sensors 2025: https://www.mdpi.com/1424-8220/25/6/1804
- Rustebakke et al., «Extracting Player Speed from Football Videos», IEEE ISM 2025 (TFM): https://home.simula.no/~paalh/students/2025-UiO-OleKristianRustebakke.pdf
- FIFA, sistemas EPTS: https://inside.fifa.com/technical/football-technology/standards/epts/epts-1

Eventos y atribución
- Mills et al., «Automatic event detection in association football using broadcast-derived tracking data», Sports
  Engineering 29:15, 2026: https://shura.shu.ac.uk/37410/1/Mills-AutomaticEventDetection%28VoR%29.pdf · https://doi.org/10.1007/s12283-026-00549-4
- Vidal-Codina et al., «Automatic event detection in football using tracking data», Sports Engineering 2022: https://arxiv.org/abs/2202.00804
- Kim et al., «PathCRF: Ball-Free Soccer Event Detection via Possession Path Inference from Player Trajectories»: https://arxiv.org/abs/2602.12080 · https://github.com/hyunsungkim-ds/pathcrf
- Kim et al., «ELASTIC: Trajectory-Based Synchronization of Event and Tracking Data in Soccer»: https://arxiv.org/abs/2608.30227 · https://github.com/hyunsungkim-ds/elastic
- FOOTPASS: https://arxiv.org/html/2511.16183
- Bassek et al., «An integrated dataset of spatiotemporal and event data in elite soccer» (Sportec Open DFL, 7 partidos,
  CC-BY 4.0), Sci. Data 2025: https://doi.org/10.1038/s41597-025-04505-y

Mapas de calor y visibilidad
- Garrido et al., «Heatmaps in soccer: event vs tracking datasets»: https://arxiv.org/abs/2106.04558
- Choi, «Training-Free Off-Screen Player Imputation for Broadcast-Based Spatial Football Analytics»: https://arxiv.org/abs/2607.11548

Repeticiones
- Deliège et al., «SoccerNet-v2»: https://arxiv.org/abs/2011.13367

Proveedores
- SkillCorner opendata (README): https://github.com/SkillCorner/opendata
- SkillCorner, glosario de datos físicos: https://skillcorner.crunch.help/en/glossaries/physical-data-glossary
- SkillCorner, Physical Data: https://skillcorner.com/physical-data · XY Tracking Data: https://skillcorner.com/products/football/xy-tracking-data
- SkillCorner, Peak Velocity (11-6-2026): https://www.skillcorner.com/articles/skillcorner-releases-new-peak-velocity-metric
- SkillCorner, posición de cámara (31-3-2026): https://www.skillcorner.com/articles/does-camera-position-and-capture-style-affect-tracking-quality
- SkillCorner, FIFA EPTS (7-3-2024): https://skillcorner.com/blog/fifa-epts
- Veo, «How to get the best results with Veo Analytics 2» (16-12-2026): https://support.veo.com/hc/en-us/articles/49272029444241-How-to-get-the-best-results-with-Veo-Analytics-2
- Veo, «How to fix a Match Event assigned to the wrong player» (7-12-2026): https://support.veo.com/hc/en-us/articles/49504411443857-How-to-fix-an-event-assigned-to-the-wrong-player
- Veo, «Player Stats in Analytics Studio» (5-10-2026): https://support.veo.com/hc/en-us/articles/26638373131409
- Veo, «How to set up your roster, lineup, and formation» (11-12-2026): https://support.veo.com/hc/en-us/articles/22257664675217
- Hudl StatsBomb, métricas físicas (9-11-2026): https://www.hudl.com/blog/hudl-statsbomb-physical-metrics-launch · https://www.hudl.com/products/data/tracking-data
- Stats Perform, Opta Vision: https://www.statsperform.com/opta-vision/
- PFF FC, datos del Mundial 2022: https://www.blog.fc.pff.com/blog/pff-fc-release-2022-world-cup-data
- Track160 (Training Ground Guru): https://archive.trainingground.guru/articles/how-hoffenheim-are-helping-to-democratise-tracking-data

Código abierto
- roboflow/sports: https://github.com/roboflow/sports
- TrackLab: https://github.com/TrackingLaboratory/tracklab · sn-gamestate: https://github.com/SoccerNet/sn-gamestate
- kloppy: https://github.com/PySport/kloppy · floodlight: https://github.com/floodlight-sports/floodlight · mplsoccer: https://github.com/andrewRowlinson/mplsoccer
- socceraction: https://github.com/ML-KULeuven/socceraction · unravelsports: https://github.com/UnravelSports/unravelsports
- abdullahtarek/football_analysis: https://github.com/abdullahtarek/football_analysis
- arXiv 2604.08722: https://arxiv.org/abs/2604.08722 · arXiv 2602.18504: https://arxiv.org/abs/2602.18504
