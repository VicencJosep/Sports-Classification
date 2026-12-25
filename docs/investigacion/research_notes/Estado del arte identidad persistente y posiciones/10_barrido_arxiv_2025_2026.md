# 10 · Barrido en serie de arXiv (2025-01 a 2026-12) y lectura de los pendientes

Fecha: 2026-12-24. Encargo: recorrer en serie las novedades de arXiv de las diez familias de esta investigación, informar
solo de lo que las notas 01-09 no citan y leer los artículos que la ronda anterior vio sin leer.

Origen de cada afirmación: **[P]** fuente primaria leída ahora (con su URL); **[S]** fuente secundaria; **[M]** medido
ahora sobre la caché del barrido; **[I]** inferencia mía. `arXiv:NNNN.NNNNN` abrevia `https://arxiv.org/abs/NNNN.NNNNN`;
el texto se leyó en `https://arxiv.org/html/NNNN.NNNNN`. «Clip» es una secuencia de segundos o de pocos minutos; cuando
algo se mide a duración de parte se dice expresamente. Las «conclusiones 1-8» son las orientadoras del encargo común.

## 0. Resumen

1. **Barrido completo y sin fallos**: 48 consultas a la API de arXiv (una cada 15 s, ninguna respuesta 429, ningún
   reintento) dan 1.332 artículos únicos; 69 ya estaban en las notas 01-09 y 1.263 son nuevos [M]. De los 72
   identificadores de 2025-2026 que citan las notas, el barrido recupera 67 (93 %) [M].
2. **Nada de lo nuevo obliga a cambiar el plan.** En ReID de jugadores, dorsales, GSR, calibración del campo, imputación
   fuera de cámara, métricas físicas y cámaras amateur (familias b, c, d, e, f, h, j) no hay ni un artículo nuevo de
   arXiv que toque una decisión: las notas ya tenían todo lo relevante [M][I].
3. **Sigue sin haber un resultado de identidad a duración de parte en fútbol** fuera de los que ya citan las notas [M].
4. **Lo más útil viene de fuera del deporte.** PHALP++ (arXiv:2612.04681) mide identidad en vídeo editado de 20 min con
   cientos de cortes: 48,9 de IDF1 estricto frente a 13,4 como mucho de los seguidores de extremo a extremo y 30,8 de
   SAM 3 con el prompt de la verdad; SAM 3 con un solo prompt inicial se hunde a los pocos minutos [P]. Su diseño es el
   del plan con la cara en lugar del dorsal [I].
5. **Pendientes**: de 16 entradas, 12 leídas enteras y una a medias. Se han podido abrir esta vez GIF (WACV 2026),
   Broadcast2Pitch++ (por su preprint) y Event2Tracking (por Wayback). De Jo et al. (CIKM 2025) y de la versión TPAMI de
   GC-VRNN solo el resumen. Hughes et al. (CVIU 2026) sigue cerrado.
6. **GIF y su dataset MuPNIT** (baloncesto de TV con cortes, hasta 5 min): con galería de identidades el AssA se queda
   en 22-31 y el enlace sin conexión (GTA-Link) gana al enlace en línea con galería por 7 puntos de HOTA [P].
7. **Broadcast2Pitch++**: +1,1 de GS-HOTA en clips de 30 s (62,56); deja dos detalles para el coste de fusión [P].
8. **Event2Tracking**: con 700 partidos privados, eventos y 60 s de contexto, 3,22 m de error medio por jugador [P].
9. **Añadidos pequeños**: SportsShot (dataset de planos con clase «plano general» en fútbol; licencia sin verificar) y
   el campo `is_visible` del Common Data Format como nombre de referencia para la bandera observado/estimado [P].
10. MOTIP2, PI-MOT, SAMIDARE, UniTrack, TAQ-MOTR, LiAM-SAM, FDTA y los demás seguidores nuevos suben entre 1 y 5 puntos de
    HOTA en clips de SportsMOT: **no cambian nada** [P][I].

## 1. Método y límites

- **Lo ya citado.** Extraje de las notas 01-09 todas las cadenas con forma de identificador de arXiv: 136, de las que 72
  son de 2025-2026 [M].
- **Consultas.** 48 llamadas a `https://export.arxiv.org/api/query`, una cada 15 s o más, páginas de 150 resultados, con
  el filtro `submittedDate:[202501010000 TO 202612312359]` (salvo la 33, la 34 y la 46). Todas devolvieron HTTP 200 a
  la primera: 0 reintentos, 0 fallos [M]. La tabla completa, con la expresión literal de cada una, está en el anexo A.
- **Fusión.** 1.332 artículos únicos (850 de 2026, 479 de 2025 y 3 anteriores que entraron por las consultas sin
  fecha); 69 ya citados; 1.263 nuevos [M].
- **Control de exhaustividad.** De los 72 identificadores de 2025-2026 citados en 01-09, el barrido devuelve 67 (93 %).
  Faltan 2502.09075 (PTZ-Calib), 2510.00936 (VPFA), 2512.22105 (TDLP), 2601.20598 y 2604.10805: los cinco son
  métodos genéricos que no nombran el deporte en el resumen [M]. Conclusión: el barrido es fiable para lo que nombra
  el deporte o la tarea y tiene un punto ciego en los métodos genéricos que no lo nombran; ese hueco lo tapan solo en
  parte las consultas genéricas 03, 04, 06, 18, 24, 38 y 48 [I].
- **Criba.** Primero automática (término deportivo más tarea en título y resumen): 262 superan el corte y 1.001 no [M].
  Después, a mano: los 262, las listas genéricas de MOT, SAM, ReID, VLM, cortes de plano e imputación, y los 66 nuevos
  de `cs.CV` que nombran «soccer» o «football» [M].
- **Lectura.** 21 artículos nuevos bajados de `arxiv.org/html` (o de `arxiv.org/abs` cuando no hay HTML): 8 leídos
  enteros o por secciones y 13 en resumen, tablas y disponibilidad de código. Más las 16 entradas pendientes (§3).
- **Límites.** (1) Solo arXiv: lo que se publica solo en revista o congreso no sale; así estaban fuera GIF,
  Broadcast2Pitch++, Event2Tracking y SportsShot, que encontré por otra vía. (2) La consulta 12 era demasiado amplia
  (625 resultados, casi todos de física por «field lines»); bajé solo la primera página y la sustituí por la 35. (3)
  La API busca en título y resumen, no en el texto. (4) No usé la API de GitHub: de cada repositorio leí solo el
  `README` y el `LICENSE` por `raw.githubusercontent.com`; no sé fechas de último cambio. (5) No he ejecutado nada.

## 2. Consultas por familia

Un artículo puede salir en varias familias, así que las columnas no suman 1.332. «Criba» son los nuevos que superan el
corte automático [M].

| Familia | Consultas | Únicos | Ya citados | Nuevos | Criba | Nuevo que merece ficha |
|---|---|---|---|---|---|---|
| a · MOT en deporte, tracklets, largo plazo, identidad | 01-06, 37, 40, 47 | 319 | 43 | 276 | 65 | PHALP++, windsurf, LiAM-SAM; ninguno de fútbol a duración de parte |
| b · ReID en deportes de equipo | 07, 38 | 73 | 10 | 63 | 7 | ninguno (VLA-ReID y DART³ son genéricos) |
| c · dorsales e identificación | 08, 09, 39 | 59 | 12 | 47 | 14 | ninguno |
| d · game state reconstruction | 10, 11 | 35 | 20 | 15 | 13 | ninguno |
| e · registro del campo y calibración | 12, 13, 35 | 189 | 7 | 182 | 16 | ninguno |
| f · imputación y fuera de plano | 14-17, 41, 46 | 134 | 23 | 111 | 60 | ninguno de método; CDF como formato |
| g · cortes de plano y repeticiones | 18, 19, 36 | 271 | 2 | 269 | 7 | TransVLM y, fuera de arXiv, SportsShot |
| h · métricas físicas y atribución | 20-22, 42 | 37 | 14 | 23 | 23 | ninguno que cambie nada |
| i · SAM 2, SAM 3 y VLM | 23-25, 48 | 192 | 8 | 184 | 20 | PHALP++ (mide SAM 3), NORTH, LiAM-SAM, VLM-as-a-Judge |
| j · cámara fija, panorámica y amateur | 26-28, 43 | 44 | 16 | 28 | 19 | ninguno |
| z · barridos generales de control | 29-32, 44, 45 | 319 | 50 | 269 | 164 | — |
| p · pendientes por identificador y por título | 33, 34 | 10 | 10 | 0 | — | — |

Comprobación de los «ninguno» sobre los 1.263 nuevos [M]: ningún resumen nuevo contiene «game state reconstruction»,
«GS-HOTA» ni «SoccerNet-GSR»; los que hablan de dorsales o de identificar jugadores se reducen a un artículo de
subtitulado de baloncesto (2507.20163); los de calibración u homografía con término deportivo son de bádminton, tenis
de mesa, hockey y rugby; los de imputación con término deportivo se reducen a Graph Imputer (2021), que las notas 07 y
08 ya tratan por su nombre; y de ReID con término deportivo no hay ninguno de fútbol.

## 3. Pendientes de la ronda anterior

### 3.1 Tabla

| Pendiente | Leído | Datos y duración | Cifra clave | Código y licencia | Para el plan |
|---|---|---|---|---|---|
| **MOTIP2** (arXiv:2610.10391, BMVC 2026) | entero [P] | SportsMOT y DanceTrack; clips | SportsMOT test, entrenado solo con SportsMOT: 76,0 HOTA / 67,5 AssA / 78,9 IDF1; DanceTrack 73,4 HOTA; tolera 60 fotogramas sin ver al objeto | sin enlace a código | no cambia nada |
| **PI-MOT** (arXiv:2611.35479) | entero [P] | SportsMOT y DanceTrack; clips | SportsMOT test 75,0 / 64,5 / 75,8 (77,0 / 66,6 / 77,6 con train+val); DanceTrack 70,7 HOTA | `github.com/FaithFlow/PI-MOT`, Apache-2.0 [P] | no cambia nada |
| **SAMIDARE** (arXiv:2604.22162) | entero [P] | SportsMOT; clips | test 77,3 HOTA / 78,6 IDF1 (SAM2MOT 76,4 / 76,5; McByte 76,9 / 77,5; Deep-EIoU 75,8 / 77,6) | `github.com/ZabuZabuZabu/SAMIDARE`, sin fichero `LICENSE` [P] | no cambia nada; un dato útil (§3.5) |
| **UniTrack** (arXiv:2602.05037) | resumen y tablas [P] | MOT17, MOT20, SportsMOT, DanceTrack; clips | pérdida de grafo añadida a GTR en SportsMOT: 66,1 HOTA (+11,7), 73,6 IDF1 (+12,3); mejora una base floja | `github.com/ostadabbas/UniTrack`, sin `LICENSE` [P] | no cambia nada |
| **TAQ-MOTR** (arXiv:2611.05205) | entero [P] | SportsMOT y DanceTrack; clips | SportsMOT test 72,3 HOTA / 63,6 AssA / 75,6 IDF1; su tabla pone a FDTA (CVPR 2026) en 74,2 / 65,5 / 78,5 | `github.com/Magicmiya/TAQ-MOTR`, MIT, con pesos [P] | no cambia nada |
| **GIF, Global ID Fusion** (WACV 2026) | entero, PDF de CVF [P] | MuPNIT: NBA de TV con cortes; 200 vídeos de unos 10 s y 10 de unos 5 min | OC-SORT 33,5 HOTA / 14,4 AssA → con GIF 41,5 / 22,1 → con GTA-Link 48,7 / 30,6 | `github.com/Wojak27/GIF`, sin `LICENSE` [P] | refuerza el plan; ficha en §3.2 |
| **Broadcast2Pitch++** (Machine Vision and Applications 37(6), 2026) | preprint entero [P]; la versión de revista no | SN-GSR test: 49 clips de 30 s | GS-HOTA 62,56 (Broadcast2Pitch 61,48) | sin código | casi nada; ficha en §3.3 |
| **Event2Tracking** (AAAI 2025) | entero, copia de Wayback [P] | 700 partidos para entrenar y 52 para evaluar, privados; ventanas de 10 a 60 s a 5 Hz | 3,22 m de error medio por jugador con 60 s (interpolación lineal 6,72 m) | ni código ni datos | fija la expectativa; ficha en §3.4 |
| **Hughes et al., CVIU 264:104626** (2026) | **no abierto** | — | — | — | sin verificar (§7) |
| **GC-VRNN** (arXiv:2303.16005, CVPR 2023) | entero [P] | NBA y NFL (fútbol americano); observa 40 fotogramas y predice 10 | imputación en baloncesto: 5,39-7,03 pies según el patrón de huecos (la media como línea base, 8,5-9,5) | `github.com/colorfulfuture/GC-VRNN`: solo un `README` («under legal review») [P] | no cambia nada |
| **GMC-VRNN** (versión TPAMI 2025 de GC-VRNN, DOI 10.1109/tpami.2025.3627470) | solo resumen [S, OpenAlex] | «dos datasets deportivos» | sin cifras en el resumen | — | sin verificar; no se espera cambio |
| **Jo et al., CIKM 2025** (DOI 10.1145/3746252.3760868) | solo resumen [P, registro institucional archivado] | 13 partidos; eventos más «snapshots» | 5,84 m de error medio en el instante de cada evento | no consta | no cambia nada |
| **Native Association** (arXiv:2609.33450) | entero [P] | corpus deportivo privado y WIDER-Attribute | publica los pesos de WIDER-Attribute y la receta; «The sports corpus and checkpoint are proprietary and not released» | no hay pesos de dorsales | cierra la duda de la nota 03 |
| **arXiv:2611.25283** (identidad persistente con registro) | entero [P] | 11 vídeos, 12.778 fotogramas en total (6 clips de SportsMOT más GTA5, MOT16-04 y MOT20-03), con las cajas de la verdad | SVM registrado 95,72 IDF1, pero se entrena con recortes verdaderos del 20 % de los fotogramas, futuros incluidos; con galería 83-85; en los 6 clips de SportsMOT gana StrongSORT (79,44) | `github.com/rathaROG/pyppbox-plus`, AGPL-3.0 [P] | no cambia nada |
| **arXiv:2612.32863** (quitar trayectorias de no jugadores) | entero [P] | TeamTrack y TrackID3x3, baloncesto con cámara fija y dron | HOTA medio 44,41 → 54,87 con XGBoost sobre dos proporciones de observación (oráculo 55,49) | sin código | no cambia nada: supone una zona de juego fija en la imagen |
| **arXiv:2609.28049** («Prompt, Probe, Train, or Annotate?») | entero [P] | voleibol, 66 partidos, privado | las reglas globales ayudan y encadenar decisiones locales perjudica (§3.5) | ni datos ni código | refuerza la asignación global |

Fuentes [P] de los que no están en arXiv: GIF, `https://openaccess.thecvf.com/content/WACV2026/papers/Wojtulewicz_Advancing_Player_Identification_and_Tracking_with_Global_ID_Fusion_GIF_WACV_2026_paper.pdf`;
Broadcast2Pitch++, `https://www.researchsquare.com/article/rs-9790440/latest.pdf`; Event2Tracking,
`http://web.archive.org/web/20251201075539/https://ojs.aaai.org/index.php/AAAI/article/download/33289/35444`; Jo et al.,
`http://web.archive.org/web/20260313231423/https://pure.uos.ac.kr/en/publications/imputing-multi-agent-trajectories-from-event-and-snapshot-data-in/`.

### 3.2 GIF y MuPNIT (WACV 2026): identidad a través de cortes, pero en baloncesto y hasta 5 min

- **Datos y duración** [P]: MuPNIT son 200 vídeos cortos (unos 10 s) y 10 largos (unos 5 min) de retransmisiones de la
  NBA **con cortes de cámara, zooms y repeticiones**, con un identificador global por jugador válido en todos los
  vídeos: 2,19 M de cajas, 283.000 fotogramas, 78,5 min, 720p, unas 450 horas de anotación. MuPNIT-ReID: 396.000
  imágenes de 211 jugadores. El test son 4 vídeos largos y 10 cortos.
- **Método** [P]: enlace global en línea. Las detecciones y tracklets sin emparejar se comparan con una galería por
  identidad (coseno y asignación lineal) y cada tracklet toma el identificador global mayoritario.
- **Cifras** [P, tablas 5, 9 y 10]: OC-SORT 33,5 HOTA / 14,4 AssA / 23,7 IDF1 / 1.002 cambios de identidad; con GIF
  41,5 / 22,1 / 42,7 / 297; con GTA-Link (sin conexión) **48,7 / 30,6 / 52,2 / 175**. Los «+25,3 % de HOTA y +79,5 %
  de IDF1» del resumen son relativos y con la plantilla del partido como galería (10 imágenes por jugador); con la
  galería de todos los jugadores del test bajan a +13,6 % y +44,0 %. La precisión cae al crecer la galería y las caras
  casi nunca son detectables. Con una galería de texto genérica: SportsMOT val (fútbol) 67,4 → 68,2 HOTA; SoccerNet
  test 52,9 → 51,9 HOTA, aunque los cambios de identidad bajan de 5.932 a 3.823. Coste: 39,5 ms por fotograma frente a
  33,0.
- **Código y licencia** [P]: `https://github.com/Wojak27/GIF`, con `README` pero sin fichero `LICENSE`; el dataset se
  baja de BaiduYun o OneDrive y sus condiciones de uso no las he leído.
- **Para el plan** [I]: (1) es el banco público más parecido a «identidad a través de cortes», pero es baloncesto (10
  en pista, dorsal grande) y no pasa de 5 min; (2) aun con galería el AssA se queda en 22-31: el problema no está
  resuelto ni a 5 min; (3) el enlace sin conexión gana por 7 puntos de HOTA al enlace en línea con galería; (4) la
  plantilla cerrada del partido casi duplica la ganancia de la galería global. Respalda las conclusiones 1 y 2. No
  cambia el plan; solo añade un banco externo posible.

### 3.3 Broadcast2Pitch++ (preprint de 2026-06, revista 2026-08)

- **Lo leído** [P]: el preprint de Research Square (CC BY 4.0, DOI 10.21203/rs.3.rs-9790440/v1). La versión de revista
  (DOI 10.1007/s00138-026-01895-w) no se abre: Springer devuelve una página de desafío. Las cifras son del preprint.
- **Datos y duración** [P]: SN-GSR test (49 clips de 30 s) y SoccerNet-Tracking test.
- **Método** [P]: (1) asociación de Deep-EIoU con profundidad monocular; (2) IDASTR, versión blanda de IDATR: la partición
  es la de IDATR (corta un tracklet en los huecos de más de 25 fotogramas si a ambos lados difiere el voto mayoritario
  de rol, de dorsal o de color) y lo nuevo es la fusión, con el coste `C = d_cos(ReID medio) + 0,5·r_trav + 0,2·Ī`, donde `Ī` es la fracción de atributos (rol, dorsal, color) en
  desacuerdo y `r_trav` el exceso del recorrido normalizado sobre 0,5 con velocidad máxima de 80 px por fotograma. Se
  fusiona si `C < 0,45`, sin solape temporal y con recorrido factible, de menor a mayor coste.
- **Cifras** [P]: GS-HOTA con atributos predichos: línea base 22,26; Golovkin 55,82; Broadcast2Pitch 61,48; Deep-EIoU
  más IDASTR **62,56** (GS-DetA 48,85, GS-AssA 80,12); con profundidad e IDASTR 58,91 (GS-AssA 81,87, GS-DetA 42,40).
  Con atributos de la verdad: 79,52 → 80,91 (IDASTR) → 81,18 (más profundidad). SoccerNet-Tracking test: 85,98 → 86,54
  HOTA con profundidad. Los autores reconocen que la profundidad fragmenta y que su VLM de dorsales es caro.
- **Código**: sin enlace [P].
- **Para el plan** [I]: +1,1 de GS-HOTA en clips de 30 s. Aprovechables: el desacuerdo de atributos como término
  blando del coste en vez de veto duro, y el residuo de recorrido normalizado. Avisos: la puerta espacial está en
  píxeles y no en metros, y la profundidad monocular cuesta de 1,4 a 6,4 puntos de GS-DetA. Nada a duración de parte.

### 3.4 Event2Tracking (AAAI 2025): el techo publicado de la reconstrucción con eventos

- **Datos y duración** [P]: 700 partidos profesionales para entrenar y 52 para evaluar, con eventos, tracking real de
  TV y tracking de estadio emparejados (Stats Perform, privados); 5 Hz; ventanas de 10, 20, 30, 45 y 60 s; el balón
  no aparece nunca en el tracking de TV; 16 h de entrenamiento en 4 GPU A10.
- **Cifras** [P] (error medio de desplazamiento en metros, jugadores / balón, de 10 s a 60 s de ventana): interpolación
  lineal 8,98 → 6,72 / no aplicable; Graph Imputer 4,66 → 4,60 / 7,69 → 7,99; STT 4,25 → 3,62 / 6,23 → 5,46;
  **Event2Tracking 4,13 → 3,22 / 4,24 → 3,51**. Pasar de 10 a 60 s de contexto mejora un 22 % el error de jugadores.
- **Código y datos**: ninguno [P].
- **Para el plan** [I]: el mejor resultado publicado, con 700 partidos, eventos y un minuto de contexto, deja 3,2 m de
  error medio por jugador. No desglosa por duración del hueco, así que no se puede poner al lado de la tabla de la
  conclusión 6, pero no la contradice. No es reproducible. No cambia el plan: confirma que el contexto largo y los
  eventos ayudan y que el error de varios metros es el régimen normal. Jo et al. (CIKM 2025, 5,84 m con 13 partidos y
  solo eventos más «snapshots») apunta en la misma dirección [P, resumen].

### 3.5 Tres datos sueltos de los demás pendientes

- **SAMIDARE** [P]: la mayoría de las salidas de plano de SportsMOT duran menos de 6 s (150 fotogramas a 25 fps, su
  figura 4). Reactivar a los que salen por su última caja, y no por la máscara de SAM 2, sube el HOTA de fútbol de 79,5
  a 82,2. La regla solo vale para huecos cortos [I].
- **arXiv:2609.28049** [P, §7.3]: restringir con reglas globales (las que valen para toda la jugada o el partido)
  ayuda; encadenar una decisión incierta con la siguiente perjudica («Every local-chaining constraint we tried reduced
  accuracy»), porque un error aguas arriba elimina al candidato correcto del paso siguiente. Es voleibol, pero es el
  mismo argumento que lleva a asignar identidades con una optimización global y no en secuencia [I].
- **arXiv:2611.25283** [P]: su resultado de 95,7 de IDF1 depende de registrar a cada persona con recortes de la verdad
  que incluyen apariciones futuras; no dice nada de un sistema real. La métrica de cobertura con nombre literal que
  define ya está recogida en la nota 08.

## 4. Artículos nuevos relevantes

### 4.1 PHALP++, «Remembering Faces for Long-Range Human Tracking» (arXiv:2612.04681, 2026-12-02)

No es deporte: es el único trabajo del barrido que mide identidad en vídeo largo con cortes de plano.

- **Datos y duración** [P]: tres bancos de vídeo editado (una serie y dos películas): 197 clips, 727 min, clips de 1 a
  30 min y dos episodios enteros de 20 min; uno de ellos tiene 354 cortes y una ausencia del protagonista de 3 min 25 s.
- **Método** [P]: (1) cara como pista dentro del plano; (2) memoria persistente por identidad con las K caras de más
  calidad y los K recortes de cuerpo más recientes, que no guarda recortes solapados con otra detección y exige una
  prueba de exclusividad para que una asociación errónea no la contamine; (3) estados de pista: perdida, **dormida en
  el corte de plano** y retirada; (4) decisión de memoria en cada corte y para cada detección sin emparejar: una regla
  de admisibilidad (la pista fuerte es la cara; «appearance alone can link only at a shot boundary»; dos caras
  utilizables que discrepan vetan) y un lector aprendido que solo puede vetar o reordenar, nunca crear un enlace que la
  regla rechaza; (5) absorción de pistas jóvenes: una pista nueva se funde con una identidad antigua cuando más tarde
  consigue una cara utilizable.
- **Cifras** [P]: IDF1 estricto 77,8 frente a 30,9 del mejor seguidor de extremo a extremo en la serie, 78,2 frente a
  59,1 y 36,1 frente a 12,1 en las películas. En los episodios de 20 min: **48,9 de IDF1 estricto y 40,9 de HOTA**,
  frente a 13,4 / 13,9 como mucho de los seguidores de extremo a extremo y **30,8 / 15,7 de SAM 3 con el prompt de la
  verdad**. En el tiempo: conserva casi todo su IDF1 hasta ventanas de 5 min y la mitad a 20 min; PHALP y los
  seguidores de extremo a extremo caen a una décima parte en 10 min. SAM 3 con un solo prompt al principio es casi
  perfecto el primer minuto y después varios de sus objetos convergen sobre las mismas personas. Ablación: sin caras en
  la memoria 77,8 → 45,9; sin apariencia de cuerpo → 69,0; de las pistas dentro del plano solo importa la posición
  (−3,7). El lector enlaza al 87 % de las identidades que vuelven con un 94 % de precisión (la regla, 77 % y 97 %), y
  donde no hay caras la regla acierta como el azar. Con un nombre por personaje se recupera el 48,6-54,0 % de su
  tiempo en pantalla; con cinco nombres, cerca del 90 %. Velocidad: 3,0 fotogramas por segundo en una RTX PRO 4000 con
  3,5 GB.
- **Código y licencia**: el artículo no da enlace [P].
- **Para el plan** [I]: valida la arquitectura con otra pista fuerte: cara allí, dorsal aquí. Trasladable: pista fuerte
  y escasa como ancla; apariencia de cuerpo sola únicamente en condiciones restringidas; memoria protegida de
  contaminación; estado dormido en los cortes; absorber la pista joven cuando por fin se lee el dorsal; un modelo
  aprendido que solo veta. Dos avisos: sin pista fuerte el sistema baja a 45,9, y en fútbol el dorsal se lee en una
  fracción pequeña de los fotogramas y el portero y el árbitro no lo tienen (conclusión 3), así que nuestro régimen
  estará más cerca del peor caso; y aun con caras, a 20 min se pierde la mitad. Aporta una métrica fácil de explicar:
  tiempo en pantalla recuperado con los k fragmentos mayores de cada identidad. Y es la prueba que faltaba de que
  SAM 3 no sostiene la identidad durante minutos.

### 4.2 SportsShot (dataset, fuera de arXiv) y TransVLM (arXiv:2604.27975)

- **SportsShot** [P, `https://mcg-nju.github.io/SportsVideo/SportsShot.html`]: 1.200 vídeos de voleibol, baloncesto y
  **fútbol** de competiciones de primer nivel, más de 4 M de fotogramas y más de 30.000 planos anotados con siete
  clases: primer plano, plano corto, **plano general («full view»)**, público, transición, zoom y otros. Hay una
  competición en CodaLab (20982). La descarga es un dataset restringido de Hugging Face (sin sesión devuelve acceso
  denegado). Licencia y artículo sin verificar; que sea CC BY-NC 4.0 lo vi solo en un resultado de búsqueda [S].
- **TransVLM** [P]: detección de transiciones como segmentos con un VLM y flujo óptico. En datos públicos, F1 de
  segmento 78,3 % frente a 75,1 % de AutoShot, y F1 de fotograma 56,8 frente a 53,2. En transiciones graduales
  sintéticas AutoShot cae a 10,2 % de F1 de fotograma. Los detectores especializados siguen ganando a los VLM
  generales en cortes secos. Coste: factor de tiempo real 0,50 frente a 0,03 de AutoShot. Su banco de 5.215 vídeos
  incluye un 9,3 % de deporte, tomado de SportsShot. Página: `https://chence17.github.io/TransVLM/`; no he confirmado
  que haya pesos ni código.
- **Para el plan** [I]: la nota 05 decía que no hay detector moderno de planos con código y que la receta es
  TransNetV2 más estabilidad de la homografía. SportsShot es el primer dato con clase «plano general» y con
  transiciones como intervalos en fútbol televisado: serviría para evaluar, o entrenar, el paso «segmentar planos y
  marcar cámara principal» sin etiquetar a mano. Depende de la licencia. TransVLM no compensa: 17 veces más lento que
  AutoShot por 3 puntos, y su ventaja está en las transiciones graduales.

### 4.3 Sistema sin conexión para vídeo de windsurf (arXiv:2609.24492)

- **Datos y duración** [P]: 21 vídeos de desarrollo de plano lejano con barridos de cámara grandes, reconstruidos a
  mano, 41.004 observaciones. Los autores avisan de que no es una comparación limpia ni con test aparte.
- **Método** [P]: tracklets locales conservadores (598 de 601 puros); grafo de candidatos con huecos de hasta 3 s;
  coste de movimiento (Mahalanobis con compensación de cámara), apariencia del fragmento entero y término de hueco;
  **vetos de plausibilidad absolutos antes de la optimización entera**, porque las penalizaciones de inicio y fin
  pueden hacer que un enlace malo salga más barato que partir; cobertura de caminos con programación entera.
- **Cifras** [P]: precisión de pares 0,957, exhaustividad 0,918, F1 0,937, frente a 0,792 de OC-SORT y 0,828 de
  BoT-SORT; el exceso de fragmentación baja de 845 a 42; 9 de 95 pistas mezclan identidades y afectan a 7 de los 21
  vídeos. Los errores se concentran en los cruces, donde los recortes de los extremos contienen a los dos objetos.
- **Código y licencia** [P]: `https://github.com/BertilBraun/Windsurf-Analysis` (etiqueta `windsurf-report-v1.5`), sin
  fichero `LICENSE` en la raíz.
- **Para el plan** [I]: no cambia nada y respalda tres decisiones de diseño: tracklets puros antes que largos, vetos
  absolutos antes de cualquier optimización global, y apariencia del fragmento entero y no de sus extremos. La métrica
  de precisión y exhaustividad de pares es fácil de explicar y castiga de forma asimétrica la fusión falsa.

### 4.4 SAM con individuos casi idénticos: NORTH (arXiv:2612.09021) y LiAM-SAM (arXiv:2609.28078)

- **NORTH** [P, solo el resumen; no hay versión HTML]: ocho ventanas de 2 min por vista; en la lateral, con 3 ratones
  casi idénticos, SAM 3 a secas produce un objeto falso en el 91,1 % de los fotogramas y su precisión de identidad es
  del 40,5 %. Un arnés
  sin entrenamiento que conoce el número de animales la sube al 75,5 % y baja los fotogramas con objeto falso al
  10,0 %, a costa de más animales perdidos (del 4,0 al 13,0 %). La continuidad de identidad (AssA, cambios) no mejora
  de forma detectable.
- **LiAM-SAM** [P]: seguidor sobre SAM 2 con memoria por etapas de vida de la pista. SportsMOT test **81,8 HOTA / 86,4
  IDF1 / 76,7 AssA**, la cifra más alta de SportsMOT test de este barrido; DanceTrack test 79,55 HOTA. En una A100
  procesa 5 fotogramas por segundo con 4 objetos y 2 con 30 (10 y 5 con su poda de memoria). Sin enlace a código.
- **Para el plan** [I]: junto con PHALP++, tres medidas independientes dicen lo mismo: SAM 2 y SAM 3 son buenos
  corrigiendo máscaras e identidades a corto plazo y malos como memoria de identidad con individuos parecidos. Conocer
  el número de individuos (plantilla cerrada) quita objetos falsos pero no arregla la continuidad. A 2-5 fotogramas
  por segundo con 30 objetos en una A100, una parte de 45 min (67.500 fotogramas) serían entre 3,75 y 9,4 horas: no
  sirve como seguidor base. La nota 01 ya usa SAM 3 solo en ventanas dudosas (SMP, 2606.13033): se mantiene.

### 4.5 Common Data Format, CDF v1.0.0 (arXiv:2505.15820)

- **Qué es** [P]: propuesta de formato común para acta, vídeo, eventos, tracking y metadatos de partidos, con un
  paquete de validación en Python. En tracking, cada jugador puede llevar `is_visible` («Denotes if a player was
  visible (in view of the camera) (true) or not (false)»), además de `dist`, `vel` y `acc`; los puntos corporales
  llevan su propio `is_visible` («detected (true) or inferred (false)»); el tipo de sistema admite `mobile`,
  `in_stadium` o `broadcast`. El texto reconoce que el tracking de TV no ve a todos los jugadores, pierde los
  momentos de repetición y primer plano, y que hay proveedores que predicen a los que no están en plano.
- **Para el plan** [I]: no cambia ninguna decisión. Sirve de referencia de nombres para el contrato de datos de la
  bandera observado/estimado (conclusión 8) y para una exportación que otros puedan leer.

### 4.6 Otros dos con una idea aprovechable

- **Multi-THuMBS** (arXiv:2607.01626) [P, resumen e introducción]: mantiene la identidad de varias personas a través de
  cortes reconstruyendo los dos fotogramas del corte en un espacio 3D común y reidentificando con apariencia, pose y
  distancia 3D. En fútbol ese espacio común ya existe: el plano del campo. La idea equivale a exigir continuidad de
  posición en el campo a ambos lados de un corte cuando los dos planos están calibrados [I]. No cambia el plan.
- **VLM-as-a-Judge** (arXiv:2611.03027) [P]: un VLM general sin ajustar (Qwen3.6 de 27B o 35B) reordena la lista corta
  de candidatos de dos modelos de ReID y sube 12,9 puntos el acierto a la primera en CHIRLA (ReID con cambio de ropa
  a meses vista); llamarlo solo cuando los dos expertos discrepan ahorra el 40 % de las llamadas. Código:
  `https://github.com/bdager/JudgeReID`, MIT [P]. Para el plan [I]: es la idea de un árbitro caro solo
  para los enlaces dudosos, pero el banco es el caso contrario al nuestro (allí cambia la ropa y se ve la cara; aquí
  la ropa es idéntica y la cara no se ve). Sin evidencia en deporte. No cambia el plan.

### 4.7 Leídos que no cambian nada

| Artículo | Qué es y cifra [P] | Por qué no cambia nada [I] |
|---|---|---|
| arXiv:2512.19528, escena de fútbol con cámara táctica | 283 partidos privados, ventanas de 9,6 s; deduce el balón de las trayectorias y los recortes de jugadores (error 1,17 m) y al poseedor (89,56 %) | datos privados y cámara táctica; parte de trayectorias ya identificadas |
| arXiv:2502.15462, estado de juego más detección de acciones | GNN sobre posiciones, velocidad y equipo unido a TAAD; clips de 997 partidos de Footovision, vídeo sin publicar | es el antecedente de FOOTPASS, ya citado |
| arXiv:2607.21267, BasketEvent | eventos de la NBA atribuidos al jugador responsable; 1.000 muestras con intervalo exacto; promete datos y código | baloncesto y clips |
| arXiv:2507.20163, LLM-IAVC | subtitulado de baloncesto que reconoce al jugador por imagen; dataset NBA-Identity | clasifica entre nombres conocidos en clips de hasta 60 fotogramas |
| arXiv:2512.02392, FDTA (CVPR 2026) | adaptadores que hacen más discriminativos los embeddings de un seguidor de extremo a extremo; código en `github.com/Spongebobbbbbbbb/FDTA`, MIT | SportsMOT, clips |
| arXiv:2511.20418, StableTrack | seguimiento con detecciones a baja frecuencia: +11,2 % de HOTA a 1 Hz en DanceTrack val | idea de ahorro de cómputo, no de identidad |
| arXiv:2607.17157, VLA-ReID | resta a cada embedding la dirección de apariencia común del fotograma; abejas (BEE24): +1,1 HOTA; código en `github.com/holmescao/VLA-ReID`, MIT | misma intuición que centrar por equipo o que HAT (conclusión 4), ya en el plan |
| arXiv:2607.17120, «The generator is the tracker» | un generador de vídeo de 22B pinta cada persona de un color persistente; DanceTrack test 40,3 HOTA | muy por debajo de los especialistas (66-76) |
| arXiv:2603.15812, ModTrack | seguimiento multivista con fusión de posición y covarianza y filtro GM-PHD; 95,5 de IDF1 en WildTrack | varias cámaras calibradas; no es nuestro caso |
| arXiv:2603.12758, FC-Track | corrección local tras la asociación cuando hay solape; MOT17 test 66,95 HOTA | en línea y peatones |
| arXiv:2505.18337, DART³ | adaptación en test contra el sesgo de cámara en ReID | redes de cámaras de vigilancia |
| arXiv:2609.02705, localización métrica de atletas | mosaico adaptativo más dos puntos clave (pelvis y proyección al suelo); LocSim 97,44 en SynLoc | cámara fija calibrada; SynLoc ya está en la nota 06 |
| arXiv:2609.22291, estudio empírico de MOT | el detector aporta más del 10 % y la asociación menos del 5 %; código en `github.com/linh-gist/VisualMOT` | mide seguidores en línea sobre clips |

## 5. Qué cambia respecto a las notas 01-09

**En una frase: no cambia ninguna decisión; se cierran cuatro dudas, se añaden dos recursos y cinco detalles de diseño.**

### 5.1 Por conclusión orientadora del encargo

| Conclusión | ¿Cambia? | Qué aporta este barrido |
|---|---|---|
| 1. La apariencia sola no aguanta una parte | No; se refuerza | PHALP++: sin pista fuerte el IDF1 baja de 77,8 a 45,9 y aun con ella se pierde la mitad a 20 min [P]. GIF: AssA 22-31 con galería a 5 min [P]. |
| 2. Receta de GSR: partir, fusionar por (equipo, dorsal), ReID, plantilla cerrada | No; se afina | Sin conexión mejor que en línea con galería (GIF) [P]; restricciones globales sí y encadenado local no (2609.28049) [P]; vetos absolutos antes de optimizar (windsurf) [P]; desacuerdo de atributos como término blando (Broadcast2Pitch++) [P]. |
| 3. El dorsal se ve poco | No | Ningún artículo nuevo de dorsales en arXiv [M]. Native Association no publica sus pesos de deporte [P]. |
| 4. Adaptar la apariencia al partido es barato | No | VLA-ReID llega a la misma idea por otro camino [P]. |
| 5. Calibración: lo temporal rinde más | No | Ningún artículo nuevo de calibración de fútbol en arXiv [M]. |
| 6. Fuera de cámara manda la duración del hueco | No | Event2Tracking: 3,22 m de media con 700 partidos y eventos [P]; Jo et al.: 5,84 m [P, resumen]. Ninguno publica datos ni código. |
| 7. SoccerNet 2027, «Long Form GSR» | No | Ningún artículo de arXiv hasta el 2026-12-23 describe aún un método para esa tarea [M]. |
| 8. Estadística por jugador con bandera observado/estimado | No | CDF da nombres de referencia (`is_visible`) [P]. |

### 5.2 Dudas de las notas que quedan cerradas

1. **GIF** (la nota 01 solo tenía el resumen): leído entero; no es un método para partidos enteros, es un enlace con
   galería evaluado hasta 5 min de baloncesto, y pierde frente a GTA-Link sin conexión [P].
2. **Broadcast2Pitch++** (la nota 04 lo tenía sin leer): +1,1 de GS-HOTA en clips; sin código [P, preprint].
3. **Native Association** (la nota 03 tenía «URL no verificada»): los pesos de deporte no se publican [P].
4. **Los cinco seguidores sin leer de la nota 01** (MOTIP2, PI-MOT, SAMIDARE, UniTrack, TAQ-MOTR): todos son de clips;
   el mejor en SportsMOT test es SAMIDARE con 77,3 de HOTA, y LiAM-SAM, nuevo, llega a 81,8 [P].

### 5.3 Recursos que se añaden

1. **SportsShot**: datos de planos de fútbol con clase «plano general». Toca el paso de segmentar planos de la nota 05.
   Antes de contar con él hay que leer su licencia y pedir acceso [P][I].
2. **MuPNIT**: banco externo de identidad a través de cortes. Solo como contraste; es baloncesto y sin licencia
   declarada en el repositorio [P].

### 5.4 Detalles de diseño que conviene recoger en el plan (ninguno es una decisión nueva)

1. Estado «dormido» en el corte de plano y decisión de memoria al volver, en vez de dejar morir la pista (PHALP++) [P].
2. Memoria por identidad protegida: no guardar recortes solapados con otra detección ni actualizar con asociaciones que
   no sean exclusivas (PHALP++); apariencia del fragmento entero y no de sus extremos (windsurf) [P].
3. Absorber la pista joven en la identidad antigua cuando por fin aparece la pista fuerte (PHALP++) [P]; en nuestro
   caso, cuando por fin se lee el dorsal [I].
4. Si se entrena un puntuador de enlaces, que solo pueda vetar o reordenar lo que la regla admite (PHALP++) [P].
5. Informar, además de IDF1 y HOTA, del tiempo recuperado con los k fragmentos mayores de cada jugador (PHALP++) y de
   la precisión y exhaustividad de pares (windsurf) [P].

### 5.5 Lo que el barrido descarta de forma expresa

- Apostar por SAM 2 o SAM 3 como memoria de identidad a largo plazo: PHALP++, NORTH y el coste de LiAM-SAM [P][I].
- Cambiar BoT-SORT por un seguidor de extremo a extremo nuevo: todos se miden en clips y en PHALP++ se quedan en 13 de
  IDF1 a 20 min [P].
- Esperar un modelo de imputación reutilizable: Event2Tracking, el mejor leído, no publica ni datos ni código [P], y
  el trabajo de 2026 de los mismos autores (Hughes et al., CVIU) no se ha podido leer [S].

## 6. Títulos descartados

Son 276 títulos nuevos descartados al leer título y resumen: 252 de los 262 que superaron la criba automática (los
otros 10 tienen ficha en §4) y 24 que no la superaron pero nombran el fútbol en el título o salieron de las listas
genéricas que miré a mano. 225 van uno por línea y los 51 de ruido, resumidos. Los otros 966 nuevos no se listan: no
nombran el deporte o no tocan ninguna tarea; su lista sale de repetir las consultas del anexo A. El motivo de descarte
es el del encabezado de cada grupo; tras la raya va una precisión cuando hace falta [M].

**Seguimiento multiobjeto, reidentificación y segmentación genéricos (clips cortos, sin identidad persistente ni deporte largo)** (36)

- `2611.35140` Consistent Identity Association for Open-Vocabulary Counting in Videos — asociación de identidad para contar objetos; genérico
- `2610.38494` Calibrating Track-Query Updates at Test Time for Multi-Object Tracking
- `2610.27944` In PRAISE of Attributes: Grounding Retrieval Geometry with Query-Conditioned Subspaces for Per…
- `2610.27505` Cross-Visibility-Gap Identity Persistence for 4D Scene Graphs — identidad tras desaparecer dentro de un contenedor, en grafos de escena
- `2609.37801` ByteTraX: Enhancing the ByteTrack Architecture with Optimised Thresholding
- `2609.17427` Tracking the Unseen: An Occlusion-Robust Framework for Target Tracking Under Full and Long-Ter… — oclusión larga con YOLO11n y filtro, para vigilancia
- `2609.14419` A Generative AI Integrated Multimodal Framework for Low-Latency Multi-Camera Person Re-Identif…
- `2609.02318` YesTrack: Referring Multi-Object Tracking via MLLM-based Yes/No Verification
- `2608.10497` SapiensID 2.0: Aligning Human Recognition Foundation Models with Human Perception — reconocimiento humano general (cara y cuerpo)
- `2607.08729` WaspMOT: A Benchmark for Long-Term Multi-Object Tracking of Trichogramma Wasps — seguimiento de avispas a largo plazo; sin relación con personas
- `2606.16161` Multimodal LLM-Empowered Re-Ranking for Generalizable Person Re-Identification — reordenación de ReID con un MLLM; misma idea que VLM-as-a-Judge (§4.6)
- `2606.03875` Seg2Track++: Probabilistic Track Validation and Data Association for Multi-Object Tracking and…
- `2605.26383` Zero-Shot Object Re-Identification in Egocentric Kitchen Videos via Multi-Stage SAM3 Feature F…
- `2604.26353` GateMOT: Q-Gated Attention for Dense Multi-Object Tracking
- `2604.14074` Training-Free Semantic Multi-Object Tracking with Vision-Language Models — MOT semántico con VLM sin entrenar; genérico
- `2604.10527` STORM: End-to-End Referring Multi-Object Tracking in Videos
- `2601.14188` IIR-VLM: In-Context Instance-level Recognition for Large Vision-Language Models
- `2601.09699` SAM3-DMS: Decoupled Memory Selection for Multi-target Video Segmentation of SAM3 — selección de memoria de SAM 3 por objeto; sin cifras de secuencias largas en el resumen
- `2601.08831` 3AM: 3egment Anything with Adaptive Geometric Consistency in Videos
- `2601.01925` AR-MOT: Autoregressive Multi-object Tracking
- `2512.24838` CropTrack: A Tracking with Re-Identification Framework for Precision Agriculture
- `2511.20279` SelfMOTR: Revisiting MOTR with Self-Generating Detection Priors
- `2511.13904` Edge Assisted Multi-Camera Vehicle Tracking Framework for Real-Time and Scalable Deployment
- `2511.00510` OmniTrack++: Omnidirectional Multi-Object Tracking by Learning Large-FoV Trajectory Feedback — cámaras omnidireccionales para robots, no panorámicas de campo
- `2510.12749` SPORTS: Simultaneous Panoptic Odometry, Rendering, Tracking and Segmentation for Urban Scenes…
- `2510.09878` Fast Self-Supervised depth and mask aware Association for Multi-Object Tracking
- `2509.17323` DepTR-MOT: Unveiling the Potential of Depth-Informed Trajectory Refinement for Multi-Object Tr…
- `2509.11772` Seg2Track-SAM2: SAM2-based Multi-object Tracking and Segmentation
- `2508.04998` Attribute Guidance With Inherent Pseudo-label For Occluded Person Re-identification
- `2507.10115` Glance-MCMT: A General MCMT Framework with Glance Initialization and Progressive Association
- `2507.07603` HiM2SAM: Enhancing SAM2 with Hierarchical Motion Estimation and Memory Optimization towards Lo… — seguimiento de un solo objeto a largo plazo con SAM 2
- `2506.01373` No Train Yet Gain: Towards Generic Multi-Object Tracking in Sports and Beyond — versión previa de McByte++, ya citado
- `2504.18025` ShapeSpeak: Body Shape-Aware Textual Alignment for Visible-Infrared Person Re-Identification
- `2504.04519` SAM2MOT: A Novel Paradigm of Multi-Object Tracking by Segmentation — base de SAMIDARE; ya comparado en su ficha
- `2501.11288` PD-SORT: Occlusion-Robust Multi-Object Tracking Using Pseudo-Depth Cues
- `2501.00843` FusionSORT: Fusion Methods for Online Multi-object Visual Tracking

**Cortes de plano, calibración, geometría y trayectorias genéricos o ya cubiertos** (10)

- `2611.36455` Groups Shape Futures, Futures Define Groups: Hypothesis-Conditioned Hypergraph Flow Matching f…
- `2611.10506` SRA: Spatial Reasoning Adapter via Evolving Social Interaction Graphs for Trajectory Prediction
- `2606.31979` Planar-SfM: Camera Pose Estimation via Homography Graph Embeddings — pose de cámara con un grafo de homografías en escenas planas; genérico, sin deporte
- `2605.26475` Comparative Study of Vision-Based Metric Measurement for Large-Scale Planar Scenes
- `2602.15181` Time-Archival Camera Virtualization for Sports and Visual Performances
- `2512.05103` TV2TV: A Unified Framework for Interleaved Language and Video Generation
- `2510.04739` ExposureEngine: Oriented Logo Detection and Sponsor Visibility Analytics in Sports Broadcasts
- `2502.16030` Real Time Offside Detection using a Single Camera in Soccer — fuera de juego con una cámara; calibración clásica
- `2502.09202` Faster than real-time detection of shot boundaries, sampling structure and dynamic keyframes i…
- `2106.04219` Time-series Imputation of Temporally-occluded Multiagent Trajectories — Graph Imputer (2021); las notas 07 y 08 ya lo tratan por su nombre

**Acciones y eventos: detección, anticipación, resúmenes y arbitraje, sin identidad de jugador** (22)

- `2612.07256` SpoTTA: Precise Event Spotting Through Practical Test-Time Adaptation
- `2610.37583` Zero-Shot Multimodal Event Spotting in Soccer Broadcasts — fuera del encargo; puede interesar a la línea de spotting
- `2610.09742` SoccerNet-FoulRet: Retrieving Semantically Similar Soccer Foul Videos
- `2609.39300` BMASH: Ball-Motion-Aware Soccer Header Spotting
- `2609.20768` Semantic Action Graph: A Shared Representation for Agent Grounding and Human Interpretation of…
- `2609.17923` Audio for Sports Highlight Detection: A Comparative Empirical Study — fuera del encargo; puede interesar a la línea de mejores jugadas
- `2608.17060` CAS-FD: Contact-Aware Temporal Sampling for Single-View Foul vs Dive Recognition
- `2606.14730` Hierarchical GRU with Input-Conditioned Slot Queries for Ball Action Anticipation
- `2606.06926` SVHighlights: Towards Extremely Long Sport Video Highlight Detection — fuera del encargo; puede interesar a la línea de mejores jugadas
- `2604.23392` SoccerRef-Agents: Multi-Agent System for Automated Soccer Refereeing
- `2604.16588` MambaKick: Early Penalty Direction Prediction from HAR Embeddings
- `2604.01383` GRAZE: Grounded Refinement and Motion-Aware Zero-Shot Event Localization
- `2602.19170` BriMA: Bridged Modality Adaptation for Multi-Modal Continual Action Quality Assessment
- `2512.01853` COACH: Collaborative Agents for Contextual Highlighting -- A Multi-Agent Framework for Sports…
- `2509.01439` SoccerHigh: A Benchmark Dataset for Automatic Soccer Video Summarization — SoccerHigh; el proyecto ya lo usa (docs/highlights/soccerhigh.md)
- `2508.11569` TrajSV: A Trajectory-based Model for Sports Video Representations and Applications
- `2507.12617` Predicting Soccer Penalty Kick Direction Using Human Action Recognition
- `2507.10969` Women Sport Actions Dataset for Visual Classification Using Small Scale Training Data
- `2507.07381` Multi-Focus Temporal Shifting for Precise Event Spotting in Sports Videos
- `2505.03991` Deep Learning for Sports Video Event Detection: Tasks, Datasets, Methods, and Challenges
- `2504.12021` Action Anticipation from SoccerNet Football Video Broadcasts
- `2501.16100` Automated Detection of Sport Highlights from Audio and Video Sources — fuera del encargo; puede interesar a la línea de mejores jugadas

**Comentario, subtitulado, preguntas y respuestas y modelos de lenguaje sobre deporte (no siguen ni identifican jugadores)** (30)

- `2612.37119` Video2Commentary-Bench: Can MLLMs Generate Clue-Grounded Commentary from Streaming Sports Vide…
- `2612.23783` FIELD: A Prospective Cross-Sport Benchmark for Language-Model Forecasting and Information Use
- `2611.32281` StreamCoach: Proactive Sports Coaching via Continuous Visual Reasoning
- `2611.32153` SoccerNarrate: Event-Grounded Streaming Soccer Commentary with Macro-Window Preference Alignment
- `2609.34710` FromPitch2Board: Benchmarking LLM Agents in Long-Horizon Football Management
- `2608.19723` StreamSoccer: Event-Driven Memory for Streaming Soccer Commentary
- `2608.07932` SportsGrounder: Proposal-Aided Interleaved Grounding for Dense Sports Video Reasoning
- `2608.05560` From Sports to Safety: Benchmarking Proactive Risk Inference in MLLMs
- `2607.14616` SportD: How do VLMs physically strategize?
- `2607.11844` Beyond the Single Camera: Agentic Multi-View Reasoning in Sports Video Understanding
- `2607.10990` TreeSoc: Tree-Structured Dynamic Reasoning and Tool Synergy for Soccer Video Understanding
- `2606.28570` Digitizing Coaching Intelligence: An Agentic Framework for Holistic Athlete Profiling using VL…
- `2606.12106` MSUE: Multi-Modal Soccer Understanding Expert
- `2605.09598` SoccerLens: Grounded Soccer Video Understanding Beyond Accuracy
- `2604.22226` Towards Temporal Compositional Reasoning in Long-Form Sports Videos — razonamiento de un VLM sobre vídeos largos de deporte; no sigue jugadores
- `2511.12908` DeepSport: A Multimodal Large Language Model for Comprehensive Sports Video Reasoning via Agen…
- `2511.09448` MCAD: Multimodal Context-Aware Audio Description Generation For Soccer
- `2511.06499` SportR: A Benchmark for Multimodal Large Language Model Reasoning in Sports
- `2511.00261` Spot The Ball: A Benchmark for Visual Social Inference
- `2510.22535` OFFSIDE: Benchmarking Unlearning Misinformation in Multimodal Large Language Models
- `2508.19295` Large VLM-based Stylized Sports Captioning
- `2508.07543` Commentary Generation for Soccer Highlights
- `2507.17844` SV3.3B: A Sports Video Understanding Model for Action Recognition
- `2507.02904` Enhancing Sports Strategy with Video Analytics and Data Mining: Assessing the effectiveness of…
- `2506.17144` Do We Need Large VLMs for Spotting Soccer Actions?
- `2505.16630` SoccerChat: Integrating Multimodal Data for Enhanced Soccer Game Understanding
- `2505.13860` Domain Adaptation of VLM for Soccer Video Understanding
- `2505.03735` Multi-Agent System for Comprehensive Soccer Understanding
- `2504.17365` TimeSoccer: An End-to-End Multimodal Large Language Model for Soccer Commentary Generation
- `2502.08621` SportsBuddy: Designing and Evaluating an AI-Powered Sports Video Storytelling Tool Through Rea…

**Táctica, valoración y analítica sobre datos de tracking o de eventos que ya vienen dados** (42)

- `2612.30773` Multi-Scale Persistent Homology for Competitive Collective Systems
- `2612.25619` Offensive--Defensive Elo Ratings for Tactical Analytics in International Football
- `2611.17024` Clustering professional football players using Gaussian mixture models: A case study of the En…
- `2610.38308` Does 3D Pose Improve Action Valuation in Football? An Empirical Study of Pose Representations… — pose 3D para valorar acciones; parte de tracking ya dado
- `2610.12775` Credit Attribution in Timestamped Soccer Networks Using Multivariate Hawkes Processes
- `2610.11571` Automated Detection of Match Phases in Football from Spatio-Temporal Tracking Data Using Graph…
- `2610.05961` Strategic Multi-Agent Learning for Interpretable Action Valuation of All Players in Football
- `2609.25569` SambaGraph: Action-Reaction Spatio-Temporal Graphs for Soccer Tactical Response Modeling
- `2609.24040` Graph-to-Grid (G2G): Continuous-Coordinate Feature Painting for Soccer Pass Surfaces
- `2609.04803` Hierarchical Possession-Aware Graph Pointer Network for Pass Receiver Selection
- `2608.12926` H-VAEP and H-xT: Valuing Offensive On-the-Ball Actions in Handball by Estimating Probabilities
- `2608.05971` PoseForge: Editable Pose Analytics for AI-Assisted Sports Coaching
- `2607.28531` AIx4Soccer: A Unified Platform Architecture for Football Club Management and Structured Athlet…
- `2606.19931` Blame is easier than praise: Measuring off-ball defensive performance in football
- `2606.09452` Quantifying defensive pressure on the ball carrier in soccer based on minimum arrival time
- `2606.09289` Intention Driven Identification of In-Possession Match Phases in Association Football through…
- `2605.25696` Evaluating passing decision-making in professional football: An enhanced MPNN approach to Rece…
- `2605.24056` Possession-Level Player Impact in the Pre-Play-by-Play NBA Era: A Video-Reconstructed RAPM Dat… — alineaciones de la NBA reconstruidas a mano desde el vídeo
- `2604.18210` TacticGen: Grounding Adaptable and Scalable Generation of Football Tactics
- `2604.11786` GenTac: Generative Modeling and Forecasting of Soccer Tactics
- `2603.06585` SpaceEval: A Multi-Sport Python Framework for Spatial Evaluation in Invasion Sports
- `2602.18519` Wide Open Gazes: Quantifying Visual Exploratory Behavior in Soccer with Pose Enhanced Position… — orientación de la cabeza a partir de la pose, sobre datos posicionales dados
- `2601.19479` Time-to-Injury Forecasting in Elite Female Football: A DeepHit Survival Approach
- `2601.00748` A Machine Learning Framework for Off Ball Defensive Role and Performance Evaluation in Football
- `2512.17266` EventGPT: Capturing Player Impact from Team Action Sequences Using GPT-Based Framework
- `2512.10355` Better Prevent than Tackle: Valuing Defense in Soccer Based on Graph Neural Networks
- `2511.18730` Large-Scale In-Game Outcome Forecasting for Match, Team and Players in Football using an Axial…
- `2511.06191` Prediction-based evaluation of back-four defense with spatial control in soccer
- `2511.00121` Analysis of Line Break prediction models for detecting defensive breakthrough in football
- `2510.19150` X-Ego: Acquiring Team-Level Tactical Situational Awareness via Cross-Egocentric Contrastive Vi…
- `2508.09238` ELASTIC: Event-Tracking Data Synchronization in Soccer Without Annotated Event Locations — versión previa de ELASTIC (2608.30227), ya citado
- `2506.16696` Interpretable Low-Dimensional Modeling of Spatiotemporal Agent States for Decision Making in F…
- `2506.06666` Through the Gaps: Uncovering Tactical Line-Breaking Passes with Clustering
- `2505.14711` Space evaluation at the starting point of soccer transitions
- `2504.18250` Interplay between pitch control and top speed in soccer: The stamina factor
- `2504.16572` Bridging Data Gaps and Building Knowledge Networks in Indian Football Analytics
- `2504.06163` Action Valuation in Sports: A Survey
- `2503.19809` Simulating Tracking Data to Advance Sports Analytics Research — datos de tracking simulados con Google Research Football
- `2503.09737` Unveiling Hidden Pivotal Players with GoalNet: A GNN-Based Soccer Player Evaluation System
- `2502.02785` OpenSTARLab: Open Approach for Spatio-Temporal Agent Data Analysis in Soccer
- `2502.02565` Revisiting Expected Possession Value in Football: Introducing a Benchmark, U-Net Architecture,…
- `2501.05870` A Neighbor-based Approach to Pitch Ownership Models in Soccer

**Otros deportes (fútbol americano, baloncesto, hockey, raqueta, etc.) sin nada trasladable** (48)

- `2612.37331` CourtCode: When and What - Thinking with a Spatiotemporal Code for VLM-Grounded Basketball Eve…
- `2612.28594` SnookerBench: From Visual Perception to Physical Prediction
- `2612.20641` Birdseye: Full 3D Rally Reconstruction from Monocular Badminton Video
- `2612.10827` NFL-World: A Multimodal World Model for Understanding American Football Plays
- `2611.33820` Shooting for Fit: Risk-Averse Stochastic Roster Construction from Bayesian Shot-Pattern Models
- `2610.38358` Volley3D: Unified 3D Full-Sequence Reconstruction from Monocular Broadcasts
- `2610.38042` Can Event Detectors Leave the Broadcast Camera? Evidence from Tennis — detectores de eventos entrenados con TV y probados con cámara fija y móvil; solo tenis
- `2610.35714` Quantifying and Predicting Pitch Sequence Effectiveness Using Visual Deception Metrics
- `2610.33263` Explaining Basketball Shot Classifications with Grad-CAM: An Investigation of Shortcut Relianc…
- `2609.35562` Revisiting Risky Tackle Detection with Vision Transformers
- `2609.33664` Who Blocks Whom? Probabilistic Pass-Blocking Assignments for Evaluating Blockers and Pass Rush…
- `2609.30026` Training-Free Hold-Usage Detection in Sport Climbing with Foundation Pose Models
- `2609.26923` A 3D Pose-Based Ensemble Framework for Cricket Shot Classification and Automated Biomechanical…
- `2609.23450` Rule-Constrained Assignment for Cue-Ball Identification in Broadcast Snooker — asignación conjunta a un inventario cerrado de bolas; el análogo de la plantilla cerrada, en billar
- `2608.25126` Multimodal Injury Risk Prediction in Tennis
- `2608.21530` Multimodal Injury Risk and Performance Prediction in Tennis Using Weighted Ensemble Learning
- `2608.19646` PL-NBA: A Possession-level Universal Basketball Video Dataset Supporting Multiple Visual Under…
- `2608.12920` TennisVAR: A Stroke-Evidence-Grounded Multimodal Large Language Model for Tactical Reasoning i…
- `2608.09200` NBA_Streaming: A Large-Scale Benchmark for Fine-Grained Basketball Commentary Generation in Co…
- `2607.03633` Probing Identity-Specific Motion Signatures: A Controlled Diagnostic Study — identidad por el movimiento en tiros libres (BALLER120); no aplicable al juego abierto
- `2606.25620` 1000 Rallies: An Event-Camera Dataset and Real-Time Learned Ball-State Estimation for Robotic…
- `2606.15992` Player Disjoint Multi-Task Tennis Stroke Analysis from Monocular Pose Sequences
- `2605.29953` Mesh-Aware Epipolar Matching for Multi-View Multi-Person 3D Pose Estimation in Basketball
- `2605.01234` TT4D: A Pipeline and Dataset for Table Tennis 4D Reconstruction From Monocular Videos
- `2604.17065` BasketHAR: A Multimodal Dataset for Human Activity Recognition and Sport Analysis in Basketbal…
- `2604.01318` ViTs for Action Classification in Videos: An Approach to Risky Tackle Detection in American Fo…
- `2603.25901` Decoding Defensive Coverage Responsibilities in American Football Using Factorized Attention B…
- `2603.17866` NFL step-and-turn: A generative framework for evaluating player movement in American football
- `2602.10784` Integrating Unsupervised and Supervised Learning for the Prediction of Defensive Schemes in Am…
- `2602.08083` A Unified Server Quality Metric for Tennis
- `2601.06647` eSkiTB: A Synthetic Event-based Dataset for Tracking Skiers
- `2512.15386` See It Before You Grab It: Deep Learning-based Action Anticipation in Basketball
- `2512.01478` CourtMotion: Learning Event-Driven Motion Representations from Skeletal Data for Basketball
- `2511.04126` Automated Tennis Player and Ball Tracking with Court Keypoints Detection (Hawk Eye System)
- `2509.05334` A Real-Time, Vision-Based System for Badminton Smash Speed Estimation on Mobile Devices
- `2508.17611` Evaluating Movement Initiation Timing in Ultimate Frisbee via Temporal Counterfactuals
- `2508.15299` BasketLiDAR: The First LiDAR-Camera Multimodal Dataset for Professional Basketball MOT — MOT de baloncesto con LiDAR
- `2508.13507` Bridging the Gap: Doubles Badminton Analysis with Singles-Trained Models
- `2507.14657` AI-Enhanced Precision in Sport Taekwondo: Increasing Fairness, Speed, and Trust in Competition…
- `2507.12905` AthleticsPose: Authentic Sports Motion Dataset on Athletic Field and Evaluation of Monocular 3…
- `2506.08327` Locating Tennis Ball Impact on the Racket in Real Time Using an Event Camera
- `2506.04365` Ice Hockey Puck Localization Using Contextual Cues
- `2504.10035` TT3D: Table Tennis 3D Reconstruction
- `2504.08175` Multi-person Physics-based Pose Estimation for Combat Sports
- `2503.22757` Strategies for decentralised UAV-based collisions monitoring in rugby
- `2503.07789` How do the professional players select their shot locations? An analysis of Field Goal Attempt…
- `2503.01907` Technical Report for ReID-SAM on SkiTB Visual Tracking Challenge 2025
- `2502.21085` BST: Badminton Stroke-type Transformer for Skeleton-based Action Recognition in Racket Sports

**Pose, malla 3D, biomecánica, síntesis de vistas, balón y calidad de imagen** (12)

- `2610.36203` UT-HMR: Uncertainty-Guided Temporal Modeling for Robust 3D Human Mesh Recovery
- `2610.30519` Unified Trajectory and 3D Pose Forecasting for Multi-Agent Sports Analysis
- `2609.02854` MuyBridge: Mobile Human Center-of-Mass Estimation from Monocular Video via Sparse Fusion
- `2608.11203` Capturing Uncertainty in Human Motion for Representation Learning in Soccer
- `2606.26780` Event-based Gaze Control System for Accurate Real-time Spin Estimation in Professional Ball Ga…
- `2606.01419` DENSER: Depth-Guided Ensemble with Staged EFA-GS Reconstruction for Soccer Novel View Synthesis
- `2605.31551` SMART: SMPLest-X Mesh Adaptation and RAFT Tracking for Soccer Pose Estimation
- `2601.09698` COMPOSE: Hypergraph Cover Optimization for Multi-view 3D Human Pose Estimation
- `2508.09650` TOTNet: Occlusion-Aware Temporal Tracking for Robust Ball Detection in Sports Videos
- `2507.08268` Portable Biomechanics Laboratory: Clinically Accessible Movement Analysis from a Handheld Smar…
- `2506.22503` What Makes a Dribble Successful? Insights From 3D Pose Tracking Data
- `2503.11181` Multi-Stage Generative Upscaler: Reconstructing Football Broadcast Images via Diffusion Models — superresolución generativa de 64 a 1.024 px; no evalúa la lectura de dorsales

**Robots, simulación, videojuegos y aprendizaje por refuerzo** (25)

- `2612.14348` Balanced Population Evolution for Coordinated Teamplay in Multi-Agent Robot Soccer
- `2612.14127` SoLO: Single-lookahead Latent Humanoid cOntroller for Robust Trajectory Tracking
- `2612.13376` A Non-Visual, Ego-Centric Predictive World Model for RoboCup Soccer Games
- `2612.12357` One Agent, Many Teams: Learning Pokémon VGC Doubles from Human Replays
- `2612.08939` Learning What Rewards Cannot Teach: A Ball-Conditioned Motion Prior for Humanoid Racket Sports
- `2611.35702` From Watching to Playing: Auto-Playing Video Games with a Self-Constructed Code World Model
- `2611.33011` MESSI: Multi-Expert Soccer Skill Integration for Physics-Based Character Control
- `2611.15602` CoCode-World: Shared 3D Proxy Representation for Multi-Player World Models
- `2610.33626` Allocation Before the Clock: Graph, Set and Game Theory of Professional League of Legends Obje…
- `2610.20811` RIGen: Beyond Action Following with Reciprocal Interaction in Generative Gameplay
- `2610.20240` PAWA: Panoramic Action-conditioned World Modeling for Multiple Agents
- `2607.14809` An LLM-Based Automatic Sportscast Solution for Robot Soccer Matches
- `2606.26970` Computer Vision for MOBA Analytics: A Dataset and Baseline for Visibility Analysis in Dota 2
- `2606.18786` R2D-RL: A RoboCup 2D Soccer Environment for Multi-Agent Reinforcement Learning
- `2606.11092` RoboNaldo: Accurate, Stable and Powerful Humanoid Soccer Shooting via Motion-Guided Curriculum…
- `2512.03166` Multi-Agent Reinforcement Learning and Real-Time Decision-Making in Robotic Soccer for Virtual…
- `2510.23216` Human-Like Goalkeeping in a Realistic Football Simulation: a Sample-Efficient Reinforcement Le…
- `2510.00480` Expandable Decision-Making States for Multi-Agent Deep Reinforcement Learning in Soccer Tactic…
- `2507.19469` Efficient Lines Detection for Robot Soccer
- `2506.16821` Self-supervised Feature Extraction for Enhanced Ball Detection on Soccer Robots
- `2505.12679` Dribble Master: Learning Agile Humanoid Dribbling through Legged Locomotion
- `2504.20808` SoccerDiffusion: Toward Learning End-to-End Humanoid Robot Soccer from Gameplay Recordings
- `2504.02184` Model Predictive Control with Visibility Graphs for Humanoid Path Planning and Tracking Agains…
- `2503.11020` Fast and Robust Localization for Humanoid Soccer Robot via Iterative Landmark Matching
- `2502.13430` Vision-Based Generic Potential Function for Policy Alignment in Multi-Agent Reinforcement Lear…

**Ruido de las consultas (teoría de juegos, física, medicina, etc.)** (51)

No se listan uno a uno: superaron el corte automático por palabras como «players», «game» o «match» y no tienen relación con el vídeo deportivo. Ejemplos: `2612.28241` Monitorability in Multiplayer Partially Observable Stochastic Games; `2612.27842` Can Video Generators Simulate Strategic Behavior?; `2612.06693` Learning to Compile Video Corpora for Agentic Analysis.

## 7. Sin verificar

- **Hughes et al., CVIU 264:104626 (2026)**, «Multimodal transformer–diffusion framework for large-scale
  reconstruction of soccer tracking data» (DOI 10.1016/j.cviu.2025.104626): acceso cerrado, ScienceDirect devuelve
  403, sin copia en Wayback ni en repositorio, y OpenAlex no trae resumen. No sé qué mide ni con qué cifras.
- **Jo et al., CIKM 2025**: solo el resumen (registro de la Universidad de Seúl archivado en Wayback). La ACM devuelve
  403 al PDF aunque figura como acceso abierto híbrido. No sé cómo se reparte el error de 5,84 m ni si hay código.
- **GMC-VRNN (TPAMI 2025)**: solo el resumen por OpenAlex [S]; sin cifras.
- **Broadcast2Pitch++, versión de revista**: no abierta; no sé si las cifras cambian respecto del preprint.
- **SportsShot**: licencia, artículo y reparto por deporte sin leer (dataset restringido en Hugging Face).
- **TransVLM**: no he confirmado que se publiquen pesos ni código.
- **PHALP++**: sin enlace a código en el artículo; no he buscado repositorio fuera de él.
- **NORTH**: solo el resumen (arXiv no ofrece versión HTML).
- **MuPNIT**: condiciones de uso del dataset sin leer; el repositorio no tiene fichero `LICENSE`.
- **Repositorios**: no usé la API de GitHub; no sé la fecha del último cambio ni si el código funciona. No ejecuté nada.
- **UniTrack, NORTH, Multi-THuMBS** y 11 de los 13 artículos de §4.7 (todos menos 2512.19528 y 2502.15462) se leyeron
  en resumen, tablas y disponibilidad de código, no enteros.
- **Lo que no está en arXiv** no se ha barrido: revistas y congresos sin preprint quedan fuera salvo los pendientes.
- **Punto ciego medido**: el barrido no recuperó 5 de los 72 artículos de 2025-2026 que citan las notas; puede haber
  otros métodos genéricos relevantes que no nombran el deporte y que tampoco haya visto.

## Anexo A. Las 48 consultas

Todos los términos van sobre el resumen (`abs:`) salvo que lleven otro prefijo (`ti:`, `all:`, `cat:`, `au:`), que se
deja escrito. «Total» es lo que declara la API y «bajados» lo que se descargó. Ninguna consulta falló ni necesitó
reintento [M]. Hora local del 23 al 24 de diciembre de 2026.

| N.º | Hora | Fam. | Expresión | Total | Bajados | Reintentos |
|---|---|---|---|---|---|---|
| 01 | 23:48 | a | `("multi-object tracking" OR "multiple object tracking" OR "multi-player tracking" OR "player tracking" OR "multi-athlete tracking") AND (sports OR sport OR soccer OR football OR basketball OR hockey OR players OR athletes)` | 34 | 34 | 0 |
| 02 | 23:50 | a | `SportsMOT OR "SoccerNet-Tracking" OR "SoccerNet Tracking" OR TeamTrack OR SoccerTrack OR "SportsMOT" OR "sports MOT"` | 34 | 34 | 0 |
| 03 | 23:50 | a | `(tracklet OR tracklets) AND (association OR linking OR merging OR refinement OR stitching OR clustering OR "re-identification" OR "global")` | 64 | 64 | 0 |
| 04 | 23:51 | a | `("multi-object tracking" OR "multiple object tracking" OR "multi-person tracking" OR "multiple people tracking") AND ("long-term" OR "long term" OR "long videos" OR "identity switches" OR "identity preservation" OR "identity consistency" OR "re-entry" OR reappear OR "out-of-view" OR offline OR "global association" OR "re-identification")` | 90 | 90 | 0 |
| 05 | 23:51 | a | `"player identity" OR "player identities" OR "persistent identity" OR "persistent identities" OR "long-term identification" OR "player tracking" OR "athlete tracking" OR "tracking players" OR "track players" OR "tracking of players" OR "long-term player"` | 109 | 109 | 0 |
| 06 | 23:51 | a | `("multi-object tracking" OR "multiple object tracking") AND (DanceTrack OR "similar appearance" OR "similar appearances" OR "uniform appearance" OR "non-linear motion" OR "nonlinear motion" OR "irregular motion")` | 40 | 40 | 0 |
| 07 | 23:51 | b | `("re-identification" OR reidentification OR "re-id" OR reid) AND (sports OR sport OR soccer OR football OR basketball OR hockey OR players OR player OR athletes OR athlete)` | 11 | 11 | 0 |
| 08 | 23:52 | c | `"jersey number" OR "jersey numbers" OR "jersey recognition" OR "bib number" OR "bib numbers" OR "shirt number" OR "shirt numbers" OR "uniform number" OR "uniform numbers" OR "back number"` | 12 | 12 | 0 |
| 09 | 23:52 | c | `"player identification" OR "player recognition" OR "athlete identification" OR "identify players" OR "identifying players" OR "player re-identification" OR "athlete re-identification" OR "identification of players"` | 16 | 16 | 0 |
| 10 | 23:52 | d | `all:"game state reconstruction" OR "SoccerNet-GSR" OR "GS-HOTA" OR "game state recognition" OR ((minimap OR "bird's eye" OR "birds-eye" OR "top-view" OR "top view" OR "pitch coordinates" OR "field coordinates" OR "2D pitch") AND (soccer OR football OR players))` | 17 | 17 | 0 |
| 11 | 23:52 | d | `SoccerNet` | 25 | 25 | 0 |
| 12 | 23:53 | e | `"field registration" OR "sports field" OR "field localization" OR "pitch registration" OR "court registration" OR "field calibration" OR "pitch localization" OR "field keypoint" OR "field keypoints" OR "pitch keypoints" OR "field lines" OR "field markings" OR "pitch markings" OR "pitch calibration"` (solo la primera página de 625; sustituida por la 35) | 625 | 150 | 0 |
| 13 | 23:53 | e | `("camera calibration" OR homography OR homographies OR "camera pose" OR "camera parameters" OR PTZ OR "pan-tilt-zoom") AND (soccer OR football OR sports OR sport OR pitch OR broadcast OR stadium OR court)` | 24 | 24 | 0 |
| 14 | 23:53 | f | `(imputation OR impute OR imputing OR "missing trajectories" OR "trajectory completion" OR "trajectory reconstruction" OR "trajectory recovery" OR "trajectory inpainting" OR "incomplete trajectories") AND (soccer OR football OR sports OR sport OR players OR "multi-agent" OR basketball)` | 30 | 30 | 0 |
| 15 | 23:53 | f | `("off-screen" OR "off screen" OR "out-of-view" OR "out of view" OR "off-camera" OR "out-of-frame" OR "field of view" OR "unobserved players" OR "partially observed" OR "invisible players" OR "occluded players" OR "unseen players") AND (soccer OR football OR "team sports" OR players)` | 61 | 61 | 0 |
| 16 | 23:54 | f | `("tracking data" OR "positional data" OR "spatiotemporal data" OR "player positions" OR "player trajectories" OR "player locations") AND (broadcast OR video OR videos OR footage OR "computer vision") AND (soccer OR football)` | 12 | 12 | 0 |
| 17 | 23:54 | f | `("trajectory prediction" OR "trajectory generation" OR "trajectory forecasting" OR "trajectory modeling" OR "trajectory modelling" OR "motion forecasting" OR diffusion OR "generative model" OR "foundation model") AND (soccer OR football OR "team sports" OR "team sport") AND (trajectory OR trajectories OR "tracking data")` | 17 | 17 | 0 |
| 18 | 23:54 | g | `"shot boundary" OR "shot boundaries" OR "shot transition" OR "shot transitions" OR "scene cut" OR "scene cuts" OR "shot segmentation" OR "shot change" OR "shot type classification" OR "camera shot" OR "camera shots" OR "view classification" OR "scene boundary" OR "camera switch" OR "camera switches" OR "camera cuts"` (segunda página en la 36) | 267 | 150 | 0 |
| 19 | 23:55 | g | `(replay OR replays OR "slow motion" OR "slow-motion") AND (sports OR sport OR soccer OR football OR broadcast) AND (video OR videos)` | 5 | 5 | 0 |
| 20 | 23:55 | h | `("physical performance" OR "physical metrics" OR "physical demands" OR "distance covered" OR "running distance" OR "total distance" OR "player speed" OR sprint OR sprints OR "high-speed running" OR "player statistics" OR heatmap OR heatmaps OR "heat map" OR "heat maps" OR "speed estimation" OR "player performance") AND (video OR videos OR broadcast OR footage OR "computer vision" OR camera) AND (soccer OR football)` | 2 | 2 | 0 |
| 21 | 23:55 | h | `("action spotting" OR "event detection" OR "event spotting" OR "event data" OR "play-by-play" OR "event recognition" OR "pass detection" OR possession) AND (soccer OR football) AND (player OR players) AND (video OR videos OR broadcast OR tracking)` | 28 | 28 | 0 |
| 22 | 23:55 | h | `FOOTPASS OR (("player-centric" OR "player-level" OR "who performed" OR attribution OR "action attribution" OR "player attribution") AND (soccer OR football) AND (video OR videos OR broadcast OR spotting))` | 8 | 8 | 0 |
| 23 | 23:56 | i | `("SAM 2" OR SAM2 OR "SAM 3" OR SAM3 OR "Segment Anything" OR "SAM-2" OR "SAM-3") AND (sports OR sport OR soccer OR football OR basketball OR hockey OR players OR player OR athletes OR athlete)` | 4 | 4 | 0 |
| 24 | 23:56 | i | `("SAM 2" OR SAM2 OR "SAM 3" OR SAM3 OR "SAM-2" OR "SAM-3" OR "Segment Anything Model 2" OR "Segment Anything Model 3") AND ("multi-object tracking" OR "multiple object tracking" OR "long-term tracking" OR "long videos" OR "re-identification" OR "identity")` | 76 | 76 | 0 |
| 25 | 23:56 | i | `("vision-language" OR "vision language" OR VLM OR VLMs OR MLLM OR MLLMs OR "multimodal large language" OR "foundation model" OR "foundation models") AND (soccer OR football OR "sports video" OR "sports videos" OR "team sports") AND (tracking OR track OR identification OR jersey OR "re-identification" OR players)` | 10 | 10 | 0 |
| 26 | 23:56 | j | `(panoramic OR panorama OR "fixed camera" OR "static camera" OR "stationary camera" OR "wide-angle" OR fisheye OR "single camera" OR "single-camera" OR monocular OR drone OR "4K") AND (soccer OR football OR "team sports") AND (tracking OR player OR players OR detection)` | 16 | 16 | 0 |
| 27 | 23:57 | j | `(amateur OR grassroots OR youth OR "low-cost" OR "low cost" OR "consumer-grade" OR smartphone OR handheld OR "hand-held" OR "non-professional" OR "lower-league" OR "lower league") AND (soccer OR football OR sports) AND (video OR videos OR camera OR tracking OR footage)` | 18 | 18 | 0 |
| 28 | 23:57 | j | `("automatic camera" OR "virtual camera" OR "camera operator" OR "autonomous camera" OR "auto-framing" OR "automated production" OR "automatic production" OR "ball-following" OR "virtual cameraman" OR "automatic broadcasting" OR "camera planning" OR "camera control" OR "automated broadcast" OR "automated camera") AND (sports OR sport OR soccer OR football)` | 4 | 4 | 0 |
| 29 | 23:57 | z | `cat:cs.CV AND (soccer OR football)` | 98 | 98 | 0 |
| 30 | 23:57 | z | `cat:cs.CV AND ("team sports" OR "team sport" OR "sports analytics" OR "sports video" OR "sports videos" OR "sports broadcast" OR "sports broadcasts" OR "sports analysis")` | 113 | 113 | 0 |
| 31 | 23:58 | z | `cat:cs.CV AND (hockey OR basketball OR handball OR rugby OR volleyball) AND (tracking OR identification OR "re-identification" OR jersey OR calibration OR homography)` | 20 | 20 | 0 |
| 32 | 23:58 | z | `(soccer OR football) AND (tracking OR trajectory OR trajectories) AND (cat:cs.LG OR cat:cs.AI OR cat:stat.AP OR cat:stat.ML OR cat:cs.MA OR cat:eess.IV)` | 69 | 69 | 0 |
| 33 | 23:58 | p | `id_list=2610.10391,2611.35479,2604.22162,2602.05037,2611.05205,2609.33450,2611.25283,2612.32863,2609.28049,2303.16005` (sin filtro de fecha) | 10 | 10 | 0 |
| 34 | 23:58 | p | `ti:"Global ID Fusion" OR ti:Broadcast2Pitch OR ti:Event2Tracking OR all:"GC-VRNN" OR ti:"Imputing Multi-Agent Trajectories" OR (au:Hughes AND soccer AND tracking AND broadcast) OR (ti:"incomplete" AND ti:"trajectory" AND au:Xu AND imputation AND prediction)` (sin filtro de fecha) | 1 | 1 | 0 |
| 35 | 00:00 | e | `("field registration" OR "sports field" OR "field localization" OR "pitch registration" OR "court registration" OR "field calibration" OR "pitch localization" OR "field keypoints" OR "pitch keypoints" OR "pitch calibration" OR "court calibration" OR "court keypoints" OR "field lines" OR "field markings" OR "pitch markings" OR "pitch lines") AND (cat:cs.CV OR soccer OR football OR sports)` | 21 | 21 | 0 |
| 36 | 00:00 | g | `"shot boundary" OR "shot boundaries" OR "shot transition" OR "shot transitions" OR "scene cut" OR "scene cuts" OR "shot segmentation" OR "shot change" OR "shot type classification" OR "camera shot" OR "camera shots" OR "view classification" OR "scene boundary" OR "camera switch" OR "camera switches" OR "camera cuts"` (resultados 151-267 de la 18) | 267 | 117 | 0 |
| 37 | 00:01 | a | `(tracking OR "re-identification" OR identity OR identities) AND ("long-form" OR "full-length" OR "entire match" OR "full match" OR "full-match" OR "whole game" OR "full game" OR "entire game" OR "full-game" OR "match-long" OR "whole match" OR "90 minutes" OR "45 minutes" OR "half-time" OR "entire half") AND (sports OR sport OR soccer OR football OR basketball OR hockey OR players OR player OR athletes OR athlete)` | 6 | 6 | 0 |
| 38 | 00:01 | b | `("re-identification" OR "re-id") AND (DINOv3 OR DINOv2 OR SigLIP OR "test-time adaptation" OR "test-time" OR "training-free" OR tracklet OR tracklets OR "online adaptation" OR "per-video" OR "similar appearance" OR "uniform")` | 66 | 66 | 0 |
| 39 | 00:01 | c | `jersey OR jerseys OR "bib number" OR "racing bib" OR "player number" OR "player numbers"` | 37 | 37 | 0 |
| 40 | 00:02 | a | `(broadcast OR "broadcast video" OR "broadcast videos" OR "broadcast footage" OR "television") AND (tracking OR "re-identification" OR identity OR calibration OR homography OR localization) AND (sports OR sport OR soccer OR football OR basketball OR hockey OR players OR player OR athletes OR athlete)` | 54 | 54 | 0 |
| 41 | 00:02 | f | `("broadcast tracking" OR "broadcast-derived" OR "event and tracking" OR "freeze frame" OR "freeze frames" OR "360 data" OR "snapshot data" OR "partial tracking" OR "pitch control" OR "off-ball") AND (soccer OR football)` | 23 | 23 | 0 |
| 42 | 00:02 | h | `(soccer OR football) AND ("distance covered" OR "high-intensity" OR "physical load" OR "external load" OR "running performance" OR "physical output" OR "physical data" OR "speed estimation" OR "velocity estimation" OR "player speed" OR "player velocity" OR "player statistics" OR "match statistics" OR "performance analysis") AND (video OR videos OR tracking OR camera OR broadcast OR vision)` | 4 | 4 | 0 |
| 43 | 00:02 | j | `("full-pitch" OR "full pitch" OR "wide-view" OR "wide view" OR "tactical camera" OR "tactical view" OR "scouting feed" OR stitched OR "multi-camera" OR "multi-view" OR "bird's-eye" OR "top-down" OR "end-zone" OR "all-22" OR "camera operator") AND (soccer OR football) AND (tracking OR players OR detection OR localization)` | 16 | 16 | 0 |
| 44 | 00:03 | z | `(soccer OR football) AND (video OR videos OR broadcast OR camera OR footage OR "computer vision") ANDNOT cat:cs.CV` | 27 | 27 | 0 |
| 45 | 00:03 | z | `cat:cs.CV AND (sports OR sport) AND (tracking OR "re-identification" OR identification OR calibration OR homography OR trajectory OR trajectories OR "field registration")` | 112 | 112 | 0 |
| 46 | 00:03 | f | `("trajectory imputation" AND "trajectory prediction") OR (ti:imputation AND ti:trajectory AND (basketball OR soccer OR football OR sports))` (sin filtro de fecha) | 3 | 3 | 0 |
| 47 | 00:03 | a | `cat:cs.CV AND ("multi-object tracking" OR "multiple object tracking") AND ("identity" OR "association" OR "appearance") AND (sports OR SportsMOT OR DanceTrack OR players OR "team sports" OR soccer)` | 31 | 31 | 0 |
| 48 | 00:04 | i | `("vision-language" OR "vision language" OR VLM OR VLMs OR MLLM OR "large language model" OR "multimodal LLM") AND ("multi-object tracking" OR "re-identification" OR "jersey" OR "player identification" OR "tracklet" OR "tracklets")` | 110 | 110 | 0 |

Suma de resultados bajados: 2.005; únicos tras fusionar: 1.332 [M].
