# 07 · Imputación de la posición de los jugadores fuera de cámara

Notas de investigación (2026-12-23). Ángulo: estimar dónde están los jugadores que la cámara no ve (la TV enseña 6-11 de
22 en nuestros 3 partidos de FOOTPASS). El balón ya está cubierto en
`../Estado del arte posesión de balón/imputacion_balon.md`; aquí solo jugadores.

Marcas de evidencia: **[P]** = leído por mí en la fuente primaria en esta sesión (HTML o PDF de arXiv, PMC, PubMed,
README o API de GitHub); **[S]** = visto solo en buscador, resumen o tabla de otro artículo; **[R]** = dato de nuestro
repositorio; **[E]** = estimación o propuesta mía, no publicada.

Método de búsqueda: lectura íntegra de arXiv 2607.11548 y de su README; texto completo (HTML de arXiv / PMC) de Graph
Imputer, MIDAS, TranSPORTmer, U2Diff, UniTraj, JointDiff, Penn et al., Everett et al., Crang et al., FOOTPASS y TacSIm;
14 consultas a la API de arXiv ordenadas por fecha (la API devolvió 429 durante unos 25 minutos y luego respondió; §4);
9 consultas de fecha a la API de Semantic Scholar (`search/bulk`, `sort=publicationDate:desc`, `year=2025-`) y las citas
2025-2026 de Graph Imputer y MIDAS; WebSearch para proveedores. Páginas descargadas en
`/tmp/claude-1000/s/820946171749/scratchpad/inv/imputacion/`.

---

## 1. Lo más importante

1. **El antecedente directo existe, es de julio de 2026, no entrena nada y su código es MIT.** Choi, *Training-Free
   Off-Screen Player Imputation* (arXiv 2607.11548): escalera de cinco líneas base causales sobre Metrica con una cámara
   simulada. La mejor (B4, voto de centroide anclado al rol) da **9,7-11,6 m de error mediano** en los ocultos frente a
   17,9-19,6 m de «última posición con decaimiento» y 12,5-13,6 m del ancla de formación [P].
   https://arxiv.org/abs/2607.11548 · https://github.com/nowayfootball/offscreen-impute
2. **El error depende sobre todo de cuánto dura el hueco, y la mitad de las muestras ocultas son huecos largos.** B4:
   **3,3-3,7 m** (≤ 2 s), **7,2-8,9 m** (2-9,6 s), **15,6-16,9 m** (> 9,6 s); el 50-57 % de las muestras ocultas caen
   en > 9,6 s, justo fuera del protocolo de todos los métodos aprendidos (ventanas de 8-20 s) [P].
   https://arxiv.org/html/2607.11548v1
3. **Los proveedores comerciales tampoco lo resuelven.** Validación independiente contra TRACAB Gen 5 (un partido del
   Mundial 2022, tres proveedores): jugador detectado **RMSE 1,07-1,14 m**; jugador no detectado (extrapolado)
   **RMSE 4,6-12,2 m**; en la señal de programa solo se detecta el **36-42 %** de las muestras; el sesgo de distancia
   total va de −21,8 % a +24,3 % [P]. https://arxiv.org/abs/2508.19477
4. **Los métodos aprendidos bajan a 1-3 m, pero solo con ventanas cortas, con futuro y con datos limpios.** MIDAS
   (Metrica, 10 Hz, ventanas de 20 s, máscara de cámara): **1,23 m** frente a 3,11 m de la interpolación lineal y 1,92 m
   del spline cúbico; por duración: 0,05 m (3,3 s), 0,70 m (9 s), 2,61 m (17,3 s). Sin velocidades ni aceleraciones
   observadas el mismo modelo sube a **2,55 m** [P]. https://arxiv.org/html/2408.10878v4
5. **El dato que hace falta para entrenar no es público a la escala de los mejores resultados.** TranSPORTmer (1,15 m de
   ADE en huecos de 6,4 s con el extremo final visto) usa 283 partidos de LaLiga; Graph Imputer, 105 de la Premier;
   ninguno libera datos ni código [P]. Con verdad completa de los 22 hay **20 partidos públicos** (3 Metrica, 7 IDSSE,
   10 SoccerTrack v2) y los tres ya están en `datasets/` [R]. https://arxiv.org/html/2410.17785v2
6. **FOOTPASS no sirve de verdad para los ocultos, pero su receta es justo el peldaño 2-3 de la escalera.** Sus
   posiciones fuera de plano salen de «un algoritmo propio que interpola entre instantes visibles, con límites de
   velocidad y aceleración y priors estadísticos de posición relativa según el rol» [P].
   https://arxiv.org/html/2511.16183
7. **Imputar cambia las métricas tácticas y apenas arregla las físicas.** Ignorar a los ocultos deja 25,1-26,9 puntos de
   error de control del campo en la zona oculta y 11,1-13,4 puntos en el reparto; B4 lo baja a 12,2-13,8 y 4,5-4,7 [P].
   En distancia recorrida por jugador, MAPE del 8,5 % con interpolación lineal (se queda corta), 19 % con Graph Imputer
   y 1,6 % con MIDAS [P]; Bassek et al. 2025 concluyen que las métricas físicas son las que se rompen con menos del 50 % de
   visibilidad en TV [P, resumen]. https://pubmed.ncbi.nlm.nih.gov/40671171/
8. **La velocidad de los ocultos no vale nada; la de los visibles sí.** Choi (arXiv 2609.10801): la velocidad «última
   vista» de los ocultos aporta ≤ 0,02 puntos; la velocidad perfecta de los ocultos añade un 2-6 % de la ganancia de los
   visibles; el umbral de ruido útil es σv ≈ 1 m/s y su cadena real mide 1,65 m/s [P]. https://arxiv.org/abs/2609.10801
9. **Usar la posición imputada como prior de re-identificación casi no está publicado.** Lo único explícito: la regla
   de Choi (un fantasma se retira si nace una pista a menos de 3 m de su predicción en los 2 s siguientes) y la
   asignación húngara de Penn et al. con un ARMAX que usa el balón como entrada exógena, que renuncia a la identidad
   individual [P]. Es un hueco aprovechable (§2.8). https://arxiv.org/html/2311.14642v1
10. **Sin homografía no hay imputación.** Todos los métodos trabajan en coordenadas de campo. Con PnLCalib calibrando el
    6-10 % de los fotogramas en amateur [R], esta línea solo es evaluable hoy en TV (FOOTPASS) y en panorámica
    (SoccerTrack v2).

---

## 2. Respuestas al encargo

### 2.1 Training-Free Off-Screen Player Imputation (arXiv 2607.11548), leído entero

**Ficha** [P]. Seongjin Choi (investigador independiente), arXiv 2607.11548v1, 13-07-2026, cs.CV, CC BY 4.0. Sin venue.
Código: https://github.com/nowayfootball/offscreen-impute (MIT, último push 2026-10-09, 1 estrella; todo el banco está
en `src/impute_bench.py`, 20,8 KB, dependencias `numpy` y `matplotlib`). DOI de Zenodo 10.5281/zenodo.21327945.

**Datos** [P]. Metrica Sports open data: 3 partidos, 22 jugadores y balón a 25 fps; usa los primeros 45 min de cada uno,
evaluados a 5 fps. Partidos 1-2 para desarrollo; el 3 (formato EPTS-FIFA, medio partido) se congeló antes de evaluarlo.

**Cámara simulada** [P]. Paneo horizontal que sigue una media exponencial de la x del balón (α = 0,06 por fotograma a
25 fps); la región visible es una ventana de ancho W que cubre toda la anchura del campo. Con W = 44 m se ven 14,6-15,0
jugadores de media. No hay zoom ni inclinación (limitación declarada). Barrido W ∈ {36, 44, 52, 60} m.

**Escalera** [P]. Todo causal, sin datos externos, más rápido que tiempo real en un núcleo de CPU:

| Id | Método | Fórmula |
|---|---|---|
| B0 | ignorar | los ocultos no existen (lo que hace cualquier cadena GSR sin capa de imputación) |
| B1 | última posición con decaimiento | `p̂ = w·p_última + (1−w)·media_visibles`, `w = exp(−Δt/τ)`, τ = 8 s |
| B2 | ancla de formación | mientras se ve: `off_i = p_i − centroide_visibles`; oculto: `centroide_visibles + off_i` |
| B5 | plantilla fija | como B2 con el offset medio acumulado de toda la parte |
| B3 | B2 + EMA + velocidad | offsets con EMA; extrapolación a velocidad constante mezclada con peso `exp(−Δt/1,5 s)` |
| B4 | voto de centroide anclado al rol | cada visible vota el centroide del equipo completo como `p_i − off_i`; `ĉ` = media de votos; `off_i ← EMA(p_i − ĉ)` (peso 0,1 por paso de 5 fps); oculto en `ĉ + off_j`. Con menos de 3 votantes cae a B2 y de ahí a B1 |

**Resultados a W = 44 m** (g1 / g2 / g3) [P]:

| Política | MAE control zona oculta (pp) | Error de reparto (pp) | Error de posición mediano (m) |
|---|---|---|---|
| B0 ignorar | 26,9 / 25,6 / 25,1 | 13,4 / 12,5 / 11,1 | — |
| B1 última + decaimiento | 22,1 / 20,0 / 19,5 | 10,6 / 9,5 / 8,2 | 19,6 / 17,9 / 18,4 |
| B2 ancla de formación | 15,7 / 14,6 / 14,3 | 6,2 / 5,4 / 4,4 | 13,6 / 12,8 / 12,5 |
| B5 plantilla fija | 23,0 / 18,8 / 19,1 | 10,3 / 7,7 / 6,9 | 22,7 / 20,7 / 21,9 |
| B3V solo velocidad | 15,5 / 14,4 / 14,0 | 6,2 / 5,5 / 4,4 | 13,2 / 12,2 / 11,9 |
| B3 EMA + velocidad | 12,8 / 11,8 / 13,2 | 5,7 / 4,6 / 4,7 | 14,6 / 14,0 / 15,1 |
| **B4 voto de centroide** | 13,3 / 12,2 / 13,8 | 4,7 / 4,5 / 4,7 | **11,6 / 10,0 / 9,7** |

**Error de B4 por duración del hueco** (tiempo desde la última observación) [P]:

| Hueco | ≤ 2 s | 2-9,6 s | > 9,6 s |
|---|---|---|---|
| Error mediano | 3,3-3,7 m | 7,2-8,9 m | 15,6-16,9 m |
| Reparto de muestras ocultas | ≤ 9,6 s: 43-50 % | | > 9,6 s: 50-57 % |

Otros datos útiles [P]:
- El salto grande es B1 → B2: «el equipo se movió y el jugador mantuvo su rol». La plantilla fija (B5) es el peor
  método dinámico: los roles derivan dentro de una misma parte.
- La extrapolación por velocidad ayuda poco (13,6 → 13,2 m).
- El voto produce el 70-86 % de las estimaciones de B4; el resto es caída a B2.
- Sensibilidad al ancho: de 13,0 visibles (W = 36 m) a 17,2-17,7 (W = 60 m); B4 deja el error de reparto en el 28-48 %
  del de B0 en todas las celdas. **Ningún ancho simulado baja a los 6-11 visibles que medimos en FOOTPASS** [R]: el
  régimen de TV real es más duro que su banco.
- Los jugadores nunca vistos en la parte no se puntúan en posición.
- Intervalos por bootstrap de bloques de 1 minuto (las muestras de un bloque están autocorrelacionadas).
- Coste: unos 2 min por parte de 45 min a 5 fps en un núcleo Arm Neoverse-N1 (README).

**Su cadena real** [P]: PnLCalib con «puente temporal» + BoT-SORT + equipos por color + detección de cambios de plano,
solo CPU: GS-HOTA 35,2 en 11 secuencias de test de SoccerNet-GSR (no comparable con el 22,26 oficial sobre el test
completo). Capa operativa «inspirada en B4»: fantasmas que se desvanecen en 20 s, completan el equipo hasta 11, y **un
fantasma se retira cuando una pista nueva (en sus 2 primeros segundos) aparece a menos de 3 m de su predicción**. Los
offsets de rol van ligados a la identidad de la pista, así que **una pista fragmentada reinicia su offset**; su OCR de
dorsal cubre ≈ 45 %. La cadena del caso real y el vídeo no están en el repositorio.

**Lo que no hace** [P]: no usa futuro (nosotros analizamos en diferido y sí podemos); no compara numéricamente con
ningún método aprendido; un solo proveedor y 3 partidos; hiperparámetros redondos sin búsqueda.

**Trabajos hermanos del mismo autor**: arXiv 2609.10801 (velocidad, §1.8) [P] y arXiv 2608.09887 (índice de calidad de
posesión que consume la capa de fantasmas) [P, parcial].

### 2.2 Métodos aprendidos

**Advertencia de comparabilidad.** Ninguna pareja de filas de la tabla es comparable sin más: cambian la máscara
(uniforme, por agente, cámara, «último punto visible»), la longitud de ventana (8-20 s), la frecuencia (5-10 Hz), el
estadístico (media, mediana, mínimo de 20 muestras, RMSE), las unidades (m, píxeles, pies) y si el modelo ve el futuro.

| Método | Entradas | Máscara de cámara | Datos | Cifra | Código / licencia |
|---|---|---|---|---|---|
| **Graph Imputer** (Omidshafiei et al., Sci. Rep. 12:8638, 2022; DOI 10.1038/s41598-022-12547-0) | (x, y) de 22 + balón; el balón guía la cámara; sin eventos | cono de visión de una cámara de retransmisión cortado con el plano del campo, apuntando al balón: **12,76 ± 3,70 visibles**, permanencia en plano 4,94 ± 3,49 s | 105 partidos de Premier (privados), secuencias de 240 fotogramas = 9,6 s, a 6,25 Hz | pérdida L2 0,153 frente a 0,193 del spline cúbico y 0,658 del lineal (**unidad no declarada en el texto**); MAE de control del campo 0,0207 frente a 0,0209 del VRNN bidireccional hecho a mano [P] | no publicado; datos «no disponibles por licencia» [P] |
| **NAOMI** (Liu et al., NeurIPS 2019, arXiv 1901.10946) | trayectorias; solo hueco uniforme (todos a la vez) | no | baloncesto STATS | reimplementado en Metrica por MIDAS: **4,53 m** (uniforme), peor que la interpolación lineal (3,84 m) [P vía MIDAS] | github.com/felixykliu/NAOMI, sin licencia, 2019 [P] |
| **NRTSI** (Shan, Li, Oliva; arXiv 2102.03340) | conjunto de puntos tiempo-valor; imputación jerárquica; solo hueco uniforme | no | baloncesto, NFL | en Metrica por MIDAS: **3,18 m** (uniforme); 84 M de parámetros, 893 ms por ventana de 20 s [P vía MIDAS] | github.com/lupalab/NRTSI, sin licencia, 2023 [P] |
| **GC-VRNN** (Xu et al., CVPR 2023, arXiv 2303.16005) | trayectorias incompletas; imputa y predice a la vez (grafo multiespacio + decaimiento temporal) | modos «círculo» y «cámara» en Basketball-TIP | baloncesto, peatones | no leída; TranSPORTmer la usa de referencia en Basketball-TIP (pies) [S] | github.com/colorfulfuture/GC-VRNN, sin licencia, 2024 [P]; versión de revista «Gaussian Mixture CVRNN», TPAMI 2025 [S] |
| **TranSPORTmer** (Capellera et al., ACCV 2024, arXiv 2410.17785) | (x, y) de 22 + balón + tipo de agente; **no necesita identidad**; atención temporal y social separadas; máscara de entrada | fútbol: no simula cámara; oculta a los «agentes de interés» 6,4 s tras 3,2 s vistos | **283 partidos de LaLiga 2022-23** (privados), 60 fotogramas = 9,6 s a 6,25 Hz | imputación 6,4 s con el punto final visto y balón visible: **ADE 1,15 m, error máximo 2,22 m**; solo predicción: ADE 2,42 m, FDE 4,50 m; extrapolar la velocidad: ADE 5,96 m, **FDE 13,33 m** [P] | no publicado [P: sin enlace en el artículo] |
| **UniTraj / Sports-Traj** (Xu y Fu, arXiv 2405.17680; el título pasó a «Sports-Traj») | trayectoria enmascarada cualquiera; CVAE + Mamba bidireccional; 20 muestras | 5 estrategias de máscara sintéticas | Soccer-U: 9.882 + 2.448 secuencias de 50 pasos de **SoccerTrack v1 vista cenital, en píxeles** | minADE20 en píxeles: **no convertible a metros** [P] | github.com/colorfulfuture/UniTraj-pytorch, Apache-2.0, 2025-03 [P] |
| **U2Diff** (Capellera et al., CVPR 2025, arXiv 2503.18589) | como UniTraj; difusión (CSDI + Mamba) con varianza por estado y RankNN para ordenar modos | las 5 máscaras de UniTraj | Soccer-U (píxeles), Basketball-U, Football-U | Soccer-U: ajuste lineal 398 frente a 54 (píxeles) [R: nota del balón]; 50 pasos de difusión al entrenar, 6 con DDIM [P] | no encontrado |
| **U2Diffine** (Capellera et al., TPAMI, arXiv 2605.10717, 05-2026) | extensión: gaussiana bivariada por estado y propagación de Taylor | igual | igual | −44 % de minADE20 frente a UniTraj en Soccer-U (píxeles); U2Diff es ~4× más rápido con error parecido [P] | no encontrado |
| **MIDAS** (Choi H.-J., Kim H. et al., ECML-PKDD 2025, arXiv 2408.10878) | posición + **velocidad + aceleración** de los tramos vistos; Set Transformer por instante + Bi-LSTM por jugador; conjunto que integra derivadas hacia delante y hacia atrás. Sin balón ni eventos | **cámara virtual que sigue al balón** (solo fútbol); tasa de ausencia 0,1-0,9 al entrenar y 0,5 en test; los 5 primeros y 5 últimos fotogramas de cada ventana siempre visibles | Metrica: **2 partidos de train** (65.014 fotogramas), 0,5 de validación, 0,5 de test; 10 Hz; ventanas de 200 fotogramas = 20 s | cámara: **1,23 m** (LI 3,11; spline 1,92; CSDI 3,52; Graph Imputer 3,65; ImputeFormer 2,22); por duración (por agente): 0,05 / 0,70 / 2,61 m con 3,3 / 9,0 / 17,3 s; 3,9 M de parámetros, 24 ms por ventana de 20 s y 8,2 s por media parte en una TITAN RTX [P] | github.com/gkswns95/midas, **sin licencia**, 2 commits, último push 2025-06-20, sin pesos ni datos (894 KB) [P] |
| **JointDiff** (Capellera et al., arXiv 2509.22522) | trayectorias + eventos de poseedor generados a la vez; guía por lista de poseedores o por texto | no | **IDSSE: 2.093 + 524 escenas de 6,4 s a 6,25 Hz de los 7 partidos abiertos** | futuro de 4,8 s de los 23 agentes con 1,6 s vistos: error medio de escena (mín / media de 20 muestras) ≈ 2,5 / 4,2 m para los mejores (MoFlow, MART); U2Diff 2,69 / 4,21 m [P] | página de proyecto citada; no comprobada |
| **TacSIm** (Wen et al., CVPR 2026, arXiv 2603.25199) | cadena GSR sobre retransmisión de la Premier + CVAE (Bi-RNN) para los que salen de plano; splines para huecos < 5 fotogramas | huecos reales | entrena el imputador con Alfheim | ≈ 8,9 m en Alfheim [S: resumen del suplemento; el cuerpo confirma el método, no la cifra] | Hugging Face `pengsc/TacSIm` [S] |

Lecturas de la tabla:
- **Graph Imputer no es competitivo fuera de sus datos**: reimplementado en Metrica pierde con la interpolación lineal
  en los tres escenarios (cámara 3,65 frente a 3,11 m; uniforme 4,65 frente a 3,84; por agente 5,60 frente a 5,08) y
  estima la distancia recorrida con un MAPE del 19,15 % [P vía MIDAS]. MIDAS dice que el propio artículo original ya lo reportaba.
- **MIDAS es el único aprendido reproducible y eficiente en datos** (2 partidos de entrenamiento). Su ablación es la
  cifra clave para nosotros: con solo posiciones como entrada el error en cámara sube de 1,23 a **2,55 m**; con
  posición + velocidad, 1,40 m [P]. Nuestra velocidad tiene 0,47-0,71 m/s de error vectorial mediano [R], así que el
  régimen realista está entre 1,4 y 2,6 m **antes** de añadir el ruido de posición y los fallos de identidad.
- **Todos acotan el hueco con la ventana** (8-20 s) y garantizan observaciones en los extremos. En retransmisión real
  hay huecos de minutos (laterales del lado contrario, repeticiones). Ningún artículo aprendido reporta error más allá
  de 20 s.
- **Con balón visible y el punto final conocido, 6 s de hueco cuestan ≈ 1 m** (TranSPORTmer), pero con 283 partidos.
- Otros 2025-2026 vistos en el barrido y descartados por ser predicción pura: AdaSports-Traj (arXiv 2509.16095),
  CausalTraj (arXiv 2511.18248), PlayGen-MoG (arXiv 2604.02447), Monte Carlo Pass Search (arXiv 2606.11120).

### 2.3 Líneas base sin aprendizaje

| Línea base | Régimen | Error publicado | Fuente |
|---|---|---|---|
| Ignorar a los ocultos | — | 25,1-26,9 pp de MAE de control en la zona oculta | Choi [P] |
| Última posición con decaimiento a la media del equipo (τ = 8 s) | causal | **17,9-19,6 m** mediana | Choi B1 [P] |
| Extrapolar la última velocidad | causal, 6,4 s | ADE 5,96 m, **FDE 13,33 m** | TranSPORTmer [P] |
| Plantilla fija de formación (offset medio de la parte) | causal | 20,7-22,7 m mediana | Choi B5 [P] |
| Ancla de formación (centroide visible + último offset) | causal | 12,5-13,6 m mediana | Choi B2 [P] |
| Voto de centroide anclado al rol | causal | 9,7-11,6 m mediana; 3,3-3,7 / 7,2-8,9 / 15,6-16,9 m por tramo | Choi B4 [P] |
| Interpolación lineal entre la última y la siguiente observación | diferido, ventanas de 20 s | **3,11 m** (cámara), 3,84 m (uniforme), 5,08 m (por agente); MAPE de distancia 8,46 % (a la baja) | MIDAS [P] |
| Spline cúbico | diferido | **1,92 m** (cámara), 2,21 m (uniforme), **11,46 m (por agente: se dispara)**; MAPE de distancia 3,73 % | MIDAS [P] |
| ARMAX con el balón como entrada exógena + asignación húngara + interpolación | diferido, fotogramas a 1 Hz, visibles los que están a < 30 m del balón (10,6 de 20) | **7,33 m** de media en los ocultos; 6,62 m en instantes de evento; 0,22 m si se vio el segundo anterior; < 10 m de media y p97,5 < 25 m a 10 s de la observación más cercana | Penn et al. [P] |
| Interpolación con límites de velocidad y aceleración + priors de posición relativa por rol | diferido | **no publicado** (es la receta de Footovision en FOOTPASS) | FOOTPASS [P] |
| Kalman con retorno a la media del rol (Ornstein-Uhlenbeck) | — | **no encontrado** en fútbol; B1 es su versión sin filtro | búsqueda propia |

Notas:
- **Penn et al.** (arXiv 2311.14642; Royal Society Open Science 12(10):251175, 2025 según la bibliografía de Choi [S]):
  entrena el ARMAX con un solo partido de Metrica y evalúa con el otro; 0,23 s por fotograma en un portátil (20-25 min
  por partido a 1 Hz). Escalan el campo a 120 × 80 m (convención de StatsBomb), así que sus metros están inflados
  un 14 % en x y un 18 % en y respecto a un campo de 105 × 68. **Su error se calcula tras emparejar con el algoritmo húngaro las posiciones estimadas con las
  reales de cada equipo**: es error «sin identidad» y por tanto optimista frente a los demás. Los autores dicen que
  seguir a individuos durante todo el partido es imposible con ese dato (córneres). Las paradas largas son su mayor
  fuente de error. Código: github.com/mpenn114/Football-Tracking-Interpolation (sin licencia, 2025-09) [P].
- **El spline es traicionero**: gana a la lineal cuando los extremos están cerca y pierde por mucho cuando cada jugador
  tiene su propio hueco largo. Para huecos largos hay que acotar con límites físicos.
- **Formación y rol**: Bialkowski et al. (roles por K-means con reasignación por fotograma), SoccerCPD (arXiv
  2206.10926, cambios de formación y de rol), EFPI (arXiv 2506.23843, plantillas + asignación lineal) y Baouan et al.
  (arXiv 2502.03342, matriz de permutación oculta con asignación blanda) estiman roles con los 22 visibles. Ninguno
  evalúa con visibilidad parcial; Bassek et al. 2025 miden que reconocer la formación aguanta bien la visibilidad de TV
  («reducciones menores») [P, resumen]. FOOTPASS ya trae el rol (1-13) por jugador [R].
- **Límites físicos**: nadie publica el efecto aislado. MIDAS mide la plausibilidad con el SCE (diferencia de varianza
  de velocidades) y por número de sprints (MAPE): interpolación lineal 6,3 % (de menos), BRITS 53,6 % e ImputeFormer
  26,3 % (de más: inventan picos de velocidad), MIDAS 5,0 % [P].

### 2.4 Imputación desde eventos y con el contexto del balón

| Trabajo | Entradas | Datos | Error | Código |
|---|---|---|---|---|
| Everett et al., AAMAS 2023, arXiv 2302.06569 (Agent Imputer) | solo eventos (posición del evento, jugador, tipo, marcador); Bi-LSTM compartida + GNN; ventana de 5 eventos | 34 partidos de K League 1 (eventos + tracking) | **6,88 m** de media en test (XGBoost 9,26; LSTM 7,09; líneas base 18,0-18,8); distancia recorrida sobreestimada un 11,5 % antes de posprocesar [P] | no enlazado |
| Jo et al., CIKM 2025 (corto), DOI 10.1145/3746252.3760868 | eventos + instantáneas parciales (tipo StatsBomb 360) | 13 partidos | **5,84 m** de media; aplicado a control del campo [P, resumen] | no encontrado |
| Penn et al. 2025 | instantáneas parciales a ~1 Hz + balón | Metrica 2 partidos; versión para StatsBomb 360 (14,35 de 20 visibles de media) | 7,33 m (ocultos) [P] | sí (arriba) |
| Hughes et al., Event2Tracking, AAAI 2025, DOI 10.1609/aaai.v39i11.33289 (Stats Perform + QUT) | tracking de retransmisión ruidoso + eventos, ventanas de 60 s | no legible | «mejora sustancialmente» a los de ≤ 10 s; **cifras no accesibles** (AAAI bloquea la descarga) [S] | no |
| Hughes et al., CVIU 264:104626, 2026 | Event2Tracking afina la localización gruesa y una **difusión** genera las trayectorias completas, incluidos los agentes ocultos | no legible | «98 % de pases reconstruidos realistas frente a 82 % sin difusión» [S: fragmento de buscador] | no |
| Umemoto y Fujii, arXiv 2505.16199 | completar velocidades a partir de posiciones por evento | — | no leído [S] | — |

- El balón es la señal exógena más barata y más usada: guía la cámara simulada en todos los bancos, es entrada del ARMAX
  y agente condicionante en TranSPORTmer (con balón visible, predecir 6,4 s: ADE 2,42 m; añadiendo el equipo rival
  visible, 1,98-2,06 m) [P].
- Para nosotros los eventos son una **salida** (spotter), no una entrada fiable; con 6-11 visibles tenemos mucha más
  información que estos métodos, que resuelven un problema más pobre y se quedan en 6-7 m. Sirven como cota: **menos de
  6 m de media es lo mínimo exigible a cualquier imputador que vea medio equipo**.

### 2.5 Cómo lo hacen los proveedores de tracking de retransmisión

| Proveedor | Qué declara | Marca de estimado | Precisión declarada / validación |
|---|---|---|---|
| **SkillCorner** | «mapeamos a los 22 incluso fuera de pantalla gracias a una extrapolación inteligente»; «nuestro modelo de extrapolación predice sus posiciones más probables»; más de 150 competiciones [P, página de producto] | **`is_detected`** por jugador y fotograma («detectado en pantalla o extrapolado») en `{id}_tracking_extrapolated.jsonl`, 10 fps [P, README] | «alrededor del 97 % de las identidades son correctas» [P]; ninguna cifra de posición ni validación propia publicada |
| **Stats Perform (Opta Vision)** | difusión generativa que produce tracking continuo de los que quedan fuera de plano, condicionada por eventos y por el tracking anterior y posterior; una cámara remota ve unos 11 de 22; más de 80 competiciones [S: su web devuelve 403] | no consta | sin cifras públicas; artículos del mismo grupo en AAAI 2025 y CVIU 2026 (§2.4) |
| **PFF FC / Gradient** (Mundial 2022) | tracking de retransmisión + eventos de los 64 partidos, bajo formulario [P, blog]; el proceso incluye suavizado [S] | los ficheros traen `homePlayersSmoothed` / `awayPlayersSmoothed` [P: cargador de kloppy]; **no he podido verificar una bandera de visibilidad** | sin cifras públicas |
| **Footovision** (FOOTPASS) | interpolación entre instantes visibles con límites de velocidad y aceleración y priors de posición relativa por rol; 9-12 visibles de media [P] | caja en NaN si no es visible [R] | ninguna para los ocultos |
| **Genius / Second Spectrum, TRACAB** | no he encontrado documentación pública sobre extrapolación en producto de retransmisión | — | — |

**Validación independiente 1: Crang et al.** (arXiv 2508.19477; Journal of Sports Analytics 2026, DOI
10.1177/22150218261445834 [S para el venue]) [P]: un partido del Mundial 2022; tres proveedores comerciales anónimos;
señales táctica, programa y cámara 1 a 720p y 1080p; referencia TRACAB Gen 5 a 25 Hz. Los proveedores entregan una
marca detectado / no detectado; cuando el jugador «debería estar» y no se detecta, un modelo interno genera posición y
velocidad.

| Medida | Detectado | No detectado (extrapolado) |
|---|---|---|
| Muestras detectadas | táctica 89-96 %; cámara 1 56-64 %; **programa 36-42 %** | — |
| Posición (RMSE) | proveedor 1: 1,07-1,14 m (programa); proveedor 2: < 1,13 m | proveedores 1 y 2: **4,62-12,23 m**; en programa, 4,6 m el proveedor 1 frente a 10,0-11,6 m los otros |
| Velocidad (RMSE) | < 0,35 m/s (P1), < 0,46 m/s (P2) | 0,78-1,13 m/s (P1 y P2) |
| Distancia total (sesgo) | −298 a +471 m | programa, P2 y P3: −1.745 a −750 m; P3 en cualquier señal: +804 a +1.794 m |

Global: RMSE de posición 1,68-16,39 m y de velocidad 0,34-2,38 m/s según configuración; sesgo de distancia total de
−1.745 m (−21,8 %) a +1.945 m (+24,3 %). Conclusión de los autores: los proveedores «no son capaces hoy de estimar con
precisión la posición cuando el jugador no se detecta» y los datos no detectados no deben usarse para análisis táctico
de jugadas aisladas.

**Validación independiente 2: Bassek et al.** (Science and Medicine in Football 9(4):467-477, 2025, DOI
10.1080/24733938.2025.2533808) [P, resumen de PubMed]: emulan tracking de retransmisión recortando el tracking oficial
con la visibilidad de dos señales. Se ve el 97 % de la actividad en la señal de scouting y **menos del 50 % en TV**. La
visibilidad afecta de forma significativa a la distancia total y a la de alta velocidad; el reconocimiento de formación
aguanta. Piden transparencia a los proveedores sobre cómo interpolan.

**Qué copiar de la industria**: (1) entregar siempre la marca observado / estimado; (2) dar las estadísticas físicas
solo sobre lo observado o con la marca agregada; (3) asumir que 4-5 m de RMSE en los ocultos es el nivel del mejor
proveedor comercial.

### 2.6 Evaluación: protocolos y datos

**Protocolo estándar** (Graph Imputer, MIDAS, Choi): tracking completo + máscara de cámara simulada guiada por el
balón; se puntúa solo a los ocultos.

| Elemento | Graph Imputer | MIDAS | Choi 2607.11548 |
|---|---|---|---|
| Cámara | cono de visión con campo de visión horizontal y vertical, cortado con el campo | cámara virtual que sigue al balón | ventana de ancho W con retardo de paneo |
| Visibles | 12,76 ± 3,70 | tasa de ausencia 0,5 en test | 14,6-15,0 (W = 44 m) |
| Tiempo | bidireccional, 9,6 s | bidireccional, 20 s, extremos vistos | causal, huecos sin acotar |
| Métrica | L2 medio y mínimo de 6 muestras; MAE de control | error de posición, SCE, distancia, sprints, mapa de pase | error mediano por tramo de hueco, MAE de control en zona oculta, error de reparto |
| Incertidumbre estadística | 5 semillas | — | bootstrap de bloques de 1 min |

**Métricas que conviene reportar** (unión de lo publicado más lo que falta [E]):
1. Error de posición de los ocultos por tramo de hueco (≤ 1, 1-3, 3-10, 10-30, > 30 s): mediana, media y p90. La media
   y la mediana difieren mucho (colas pesadas): hay que dar las dos.
2. El mismo error **con identidad** y **sin identidad** (asignación húngara por equipo, como Penn): la diferencia mide
   cuánto del error es «el jugador equivocado en el sitio correcto».
3. Arranque en frío: jugadores nunca vistos en la ventana.
4. Plausibilidad: fracción de pasos con velocidad > 9-10 m/s o aceleración imposible; SCE.
5. Métricas derivadas: MAPE de distancia y de sprints por jugador normalizado a 90 min (MIDAS); similitud de mapas de
   calor por jugador; MAE de control del campo en la zona oculta y error de reparto (Choi).
6. Intervalos por bootstrap de bloques de 1 min y por partido.
7. Robustez: repetir con el ruido de nuestra cadena sobre los visibles (0,56-0,74 m de mediana, colas de 13-15 m con H
   propagada, 25-31 % de fotogramas sin H, pistas de 5-7 s [R]).

**Datos con tracking completo** (verdad de los 22):

| Dataset | Partidos | Frecuencia | Vídeo sincronizado | Licencia | En disco |
|---|---|---|---|---|---|
| Metrica sample data | 3 (2 enteros + 1 en formato EPTS) | 25 fps | no | sin fichero de licencia [P] | sí [R] |
| IDSSE / DFL (Bassek et al., Sci. Data 2025) | 7 (1.ª y 2.ª Bundesliga) | 25 fps | no | CC-BY 4.0 [R] | sí [R] |
| SoccerTrack v2 (arXiv 2508.01802) | 10 universitarios | 25 fps | **sí, panorámica fija 4K** (no retransmisión) | CC BY 4.0 [R] | sí, con las vistas de cámara virtual `vcam796` [R] |

**Datos derivados de retransmisión** (los ocultos son estimados: no valen de verdad para ellos):

| Dataset | Partidos | Ocultos | Uso posible |
|---|---|---|---|
| FOOTPASS | 54 | imputados por Footovision | patrón real de visibilidad; verdad de los visibles con identidad |
| SkillCorner open data | 10 de la A-League 2024/25 (MIT, push 2026-09) [P] | extrapolados, con `is_detected` | patrón real de visibilidad de otro proveedor; sin vídeo |
| PFF FC Mundial 2022 | 64, bajo formulario | estimados (sin verificar la marca) | ídem; sin vídeo |
| SoccerNet-GSR | 200 clips de 30 s | no anotados | solo visibles |
| StatsBomb 360 | abiertos | ausentes | instantáneas en eventos |

**No he encontrado ningún dataset público con vídeo de retransmisión real sincronizado con tracking completo de los 22.**
Crang et al. lo tienen para un partido (señales de FIFA + TRACAB) y no lo publican. Lo más parecido que podemos usar:
SoccerTrack v2 con nuestra cámara virtual.

**Tres evaluaciones que podemos montar con lo que hay en disco** [E]:
- **A. Máscara simulada sobre los 20 partidos con verdad** (CPU). Portar `impute_bench.py` (MIT) a IDSSE, Metrica y el
  GSR de SoccerTrack v2. Mejorar la cámara: cono trapezoidal (Graph Imputer) en vez de ventana, zoom variable y cortes
  o repeticiones (todos ocultos durante N s), **calibrado con FOOTPASS**: número de visibles 6-11 [R], duración de las
  rachas en plano y de los huecos por jugador (medibles desde las cajas NaN del h5).
- **B. Error en la reentrada sobre FOOTPASS** (CPU, TV real, identidad real). Cuando un jugador reaparece, su primera
  posición visible es verdad: se compara con lo que el imputador causal predecía en ese instante y se agrupa por
  duración del hueco. Para los métodos en diferido, alargar el hueco tapando 1-3 s tras la reentrada o antes de la
  salida. Sesgo: mide la posición en los bordes del plano, no en mitad del hueco.
- **C. De punta a punta en SoccerTrack v2 con `vcam796`**: vídeo de cámara virtual → nuestra cadena → imputación →
  verdad GSR de los que la cámara virtual no ve. Es el único banco con vídeo donde se conoce a los ocultos. Sin
  verificar: que la trayectoria de la cámara virtual esté guardada por fotograma.

### 2.7 Incertidumbre

| Método | Qué devuelve | Cómo se usa |
|---|---|---|
| Graph Imputer | muestras de un VRNN (latente de 16 dimensiones); L2 mínimo de 6 muestras | varias hipótesis; el control del campo se calcula sobre la media [P] |
| UniTraj | CVAE, 20 muestras, minADE20 | mejor de 20 (optimista) [P] |
| U2Diff | media y **varianza por estado** (pérdida NLL sobre el ruido, propagada en el muestreo DDIM) + **RankNN** que da una probabilidad de error por modo | ordenar hipótesis y marcar estados poco fiables [P] |
| U2Diffine | gaussiana bivariada por estado | mejor verosimilitud; 4× más lento [P] |
| JointDiff | 20 modos, mínimo y media | generación controlada [P] |
| Penn et al. | intervalos empíricos del 75 % y el 95 % en función del tiempo a la observación más cercana | la curva error(Δt) es la incertidumbre [P] |
| Choi | fantasmas que se desvanecen en 20 s; IC por bootstrap | opacidad = confianza [P] |
| Proveedores | marca binaria detectado / extrapolado | Crang et al.: no usar lo extrapolado para jugadas aisladas [P] |

Uso aguas abajo que se sostiene con lo leído:
- **Marca binaria + edad del hueco** en cada muestra (lo mínimo, lo que hace la industria).
- **σ(Δt) empírica** de nuestro banco A como radio de puerta en la re-identificación (§2.8) y como peso en los mapas de
  calor (núcleo más ancho cuanto más viejo el hueco).
- **Estadísticas físicas**: distancia y sprints solo sobre lo observado, más una estimación a 90 min por tasa; no
  integrar trayectorias imputadas largas (Crang: sesgo de −750 a −1.745 m en programa; MIDAS: MAPE del 8,5 % con
  lineal).
- La velocidad imputada de los ocultos no aporta (≤ 0,02 pp): no merece modelarla (Choi 2609.10801) [P].
- No he encontrado ningún trabajo que propague varias hipótesis de posición hasta una estadística de jugador con su
  intervalo.

### 2.8 Relación con la identidad

Lo publicado [P]:
- **Choi 2607.11548**: retira el fantasma si nace una pista a < 3 m de su predicción en ≤ 2 s; reconoce que con pistas
  fragmentadas los offsets de rol se reinician y que la re-identificación por apariencia es «el siguiente paso natural».
- **Penn et al.**: asignan cada posición observada (sin identidad, solo equipo y portero / jugador de campo) a una
  trayectoria con el ARMAX como predicción y el algoritmo húngaro como asociación; para el salto de 1 s usan un paseo
  aleatorio gaussiano en vez del ARMAX para no equivocar la asignación de los centrales, que responden poco al balón.
- **SkillCorner**: declara un 97 % de identidades correctas sin explicar el método.
- Trackers centrados en la reentrada (SRITrack, Expert Systems with Applications 2026; GTATrack, arXiv 2602.00484;
  arXiv 2502.21242) usan apariencia y dorsal, no posición de campo imputada [S; los cubre otro ángulo].

**No he encontrado ningún artículo que mida cuánto mejora la re-identificación al añadir el prior de posición
imputada.** Las cifras disponibles permiten dimensionarlo [E]:
- Hueco ≤ 2 s: predicción causal a 3,3-3,7 m de mediana. Los compañeros de equipo distan típicamente más que eso, y
  equipo (96 % nuestro [R]) más rol reducen los candidatos a 2-3: el prior discrimina.
- Hueco de 2-10 s: 7-9 m; discrimina banda y línea (un lateral izquierdo no reaparece como extremo derecho) pero no
  entre dos centrocampistas vecinos: hay que combinarlo con dorsal y apariencia.
- Hueco > 10 s: 15-17 m; solo vale como restricción blanda de rol.
- Forma de usarlo: término de verosimilitud gaussiana con σ(Δt) dentro de una asignación global por equipo (pistas ↔
  11 plazas), no una puerta dura; y exclusión mutua (dos pistas simultáneas no pueden ser la misma plaza).
- Círculo vicioso a vigilar: B4 necesita saber qué rol tiene cada pista para votar, y nuestras pistas duran 5-7 s [R].
  Solución: plazas de rol por equipo persistentes y asignación húngara por fotograma de las pistas visibles a las
  plazas (Bialkowski), con el dorsal como ancla dura cuando se lee.

Coherencia con lo medido en casa: «interpolar huecos de 1-3 s no ayudó porque cose identidades distintas» [R] es lo
esperable. La interpolación entre extremos **presupone** la identidad; el ancla de rol no, y por eso es el primer
peldaño.

---

## 3. Qué nos sirve y cómo (ordenado por valor frente a coste)

**Escalera propuesta, del más factible al mejor.** El error esperado es una extrapolación mía de las cifras publicadas
[E]; no está medido en nuestra cadena.

| Peldaño | Método | Entrena | Error esperado en los ocultos | Datos |
|---|---|---|---|---|
| 0 | Marca observado / estimado + edad del hueco; estadísticas solo con lo observado | no | — | — |
| 1 | Mismo jugador con identidad segura: interpolación entre extremos con límites de velocidad y aceleración (hueco ≤ 3 s) | no | < 1-2 m, dominado por nuestra homografía | — |
| 2 | Ancla de rol con voto de centroide (B4), causal | no | 3-4 m (≤ 2 s), 7-9 m (2-10 s), 15-17 m (> 10 s) | — |
| 3 | B4 en diferido: pasada hacia delante + hacia atrás, mezcla ponderada por la distancia temporal a cada extremo, límites físicos | no | mejor que el 2 en huecos medios; sin cifra publicada | — |
| 4 | Offsets de rol condicionados (posición del balón, centroide y anchura del bloque visible, fase) por regresión o GBM, estilo ARMAX de Penn | sí, CPU | objetivo: < 6 m de media global (cota de los métodos por eventos) y ≈ 4,6 m RMSE (mejor proveedor) | 20 partidos con verdad + visibles de los 54 de FOOTPASS |
| 5 | MIDAS reentrenado con nuestra máscara y nuestro ruido | sí, GPU | 1,2-2,6 m en huecos ≤ 20 s con datos limpios; desconocido más allá | 20 partidos |
| 6 | Transformer o difusión tipo TranSPORTmer / U2Diff con incertidumbre | sí, GPU | ≈ 1 m en 6 s con 283 partidos; no reproducible con 20 | privados |

**Candidatos** (pieza que cambia · datos · coste · licencia · cómo se mide):

1. **Marca de estimado y contabilidad separada** (peldaño 0). Pieza: salida de cinemática y de estadísticas. Datos:
   ninguno. Coste: 0,5 días, CPU. Medida: MAPE de distancia por jugador en el banco A con y sin tramos estimados.
   Justificación: Crang, Bassek, SkillCorner.
2. **Banco de máscara simulada** (evaluación A). Pieza: nueva, junto a `scripts/estado_juego/`. Datos: IDSSE, Metrica y
   SoccerTrack v2 GSR, ya en disco; parámetros de cámara calibrados con FOOTPASS. Coste: 2-3 días, CPU (≈ 2 min por
   parte en el original). Licencia: MIT. Es la condición para decidir todo lo demás con cifras propias.
3. **Distribución real de huecos y error en la reentrada en FOOTPASS** (evaluación B). Pieza: ampliación de
   `tracking_vs_footpass.py`. Datos: h5 táctico de los 3 de val (o de los 54: no necesita nuestra cadena). Coste: 1-2
   días, CPU. Da el peso real de cada tramo de hueco, que hoy solo conocemos por una simulación con 14,6-15 visibles.
4. **Escalera sin entrenar B1 → B2 → B4 y su versión en diferido** (peldaños 2-3). Pieza: módulo nuevo tras la
   homografía y antes de la cinemática. Datos: ninguno. Coste: 2-3 días, CPU, sobre posiciones volcadas una vez.
   Licencia: MIT (aritmética cerrada, reimplementable en una tarde). Medida: bancos A y B; error por tramo, control del
   campo, mapas de calor. Riesgo: necesita asignación pista → plaza de rol estable.
5. **Prior de posición en la re-identificación de reentrada** (§2.8). Pieza: asociación de pistas (después de BoT-SORT,
   en la costura global). Datos: σ(Δt) del banco A. Coste: 3-4 días, CPU. Medida: fragmentos por jugador y parte,
   cambios de identidad por minuto y pureza en los 3 de val [R]. Es la aportación con menos precedentes publicados.
6. **Offsets de rol aprendidos con el balón como exógena** (peldaño 4). Pieza: sustituye el offset EMA de B4. Datos: 20
   partidos con verdad; las posiciones visibles de FOOTPASS también son verdad y cubren 54 partidos de TV. Coste: 3-5
   días, CPU. Medida: banco A dejando partidos enteros fuera. Precedente: Penn (ARMAX con 1 partido) y Footovision.
7. **MIDAS** (peldaño 5). Pieza: imputador en diferido para huecos ≤ 20 s. Datos: 20 partidos (MIDAS entrena con 2).
   Coste: 5-8 días, GPU modesta (3,9 M de parámetros; 8 s de inferencia por media parte; el artículo no da el tiempo de
   entrenamiento). Licencia: **ninguna declarada** en el repositorio: pedir permiso o reimplementar desde el artículo.
   Solo si los peldaños 2-4 dejan claro que el cuello está en los huecos de 3-20 s y no en los largos.
8. **Difusión con incertidumbre (U2Diff / U2Diffine)**. Sin código localizado y entrenado en píxeles o con datos
   privados. No adoptar ahora; solo la idea de varianza por estado, que se cubre con σ(Δt) empírica.

Lo que **no** conviene: Graph Imputer (sin código, y reimplementado pierde con el spline), NAOMI y NRTSI (solo huecos
uniformes), los modelos solo por eventos (resuelven un problema más pobre que el nuestro), integrar distancia sobre
trayectorias imputadas, y modelar la velocidad de los ocultos.

---

## 4. Huecos y dudas

- **Barrido de arXiv**: la API devolvió 429 unos 25 minutos; después respondió y completé 14 consultas ordenadas por
  fecha. El buscador HTML de arxiv.org dio 429 siempre. El barrido se cruzó con 9 consultas de Semantic Scholar y con
  las citas de Graph Imputer y MIDAS. OpenAlex agotó su cuota y no se usó.
- **Sin leer**: Event2Tracking (AAAI 2025) y Hughes et al. (CVIU 2026): bloqueo anti-bot y 403; solo resumen y
  fragmentos. Opta Vision (statsperform.com, 403): lo de «difusión» es [S]. Jo et al. (CIKM 2025): solo resumen.
  Bassek et al. 2025: solo resumen, sin las cifras de distancia. GC-VRNN y su versión TPAMI: no leídas. Suplemento de
  Graph Imputer (sensibilidad a la observabilidad y cómputo): no abierto.
- **Unidad de la L2 de Graph Imputer**: no consta en el texto principal; no citar 0,153 como metros.
- **Tabla 4 de MIDAS** (0,05 / 0,70 / 2,61 m): escenario «por agente», no «cámara», con velocidades y aceleraciones de
  verdad en los extremos. Usar como tendencia con la duración, no como cifra esperable con nuestro ruido.
- **Bandera de visibilidad de PFF**: no verificada.
- **Genius / Second Spectrum, TRACAB**: sin documentación pública hallada sobre extrapolación en retransmisión.
- **No hallado**: Kalman con retorno a la media del rol evaluado en fútbol; efecto aislado de los límites físicos;
  error de cualquier método aprendido con huecos > 20 s; cualquier método evaluado con pistas fragmentadas reales;
  medida del prior de posición en la re-identificación; propagación de hipótesis hasta estadísticas con intervalo;
  dataset público con vídeo de retransmisión y tracking completo.
- **Simulado frente a real**: todos los bancos simulan la cámara con 12,8-15 visibles; nosotros medimos 6-11 y además
  hay repeticiones. Los errores de §2.1 son probablemente optimistas para TV real; la evaluación B lo aclara.
- **Estimaciones mías sin respaldo directo** [E]: los errores esperados de §3, los días de implementación y el poder
  discriminante del prior en §2.8.
- **Por comprobar en el repositorio**: que `vcam796` guarde la huella de la cámara virtual por fotograma y que el GSR
  de SoccerTrack v2 tenga posición de campo de los 22 en todos los fotogramas.

---

## 5. Fuentes

Artículos leídos en fuente primaria:
- Choi S., Training-Free Off-Screen Player Imputation for Broadcast-Based Spatial Football Analytics, arXiv 2607.11548 — https://arxiv.org/abs/2607.11548 · https://arxiv.org/html/2607.11548v1
- Repositorio offscreen-impute (MIT) — https://github.com/nowayfootball/offscreen-impute
- Choi S., How Much Velocity Does Off-Ball Space Value Need? A Broadcast-Viewport Benchmark, arXiv 2609.10801 — https://arxiv.org/abs/2609.10801
- Choi S., Space-Creating versus Dead Possession, arXiv 2608.09887 — https://arxiv.org/abs/2608.09887
- Omidshafiei et al., Multiagent off-screen behavior prediction in football, Sci. Rep. 12:8638 (2022) — https://pmc.ncbi.nlm.nih.gov/articles/PMC9126960/ · https://www.nature.com/articles/s41598-022-12547-0
- Choi H.-J., Kim H. et al., Trajectory Imputation in Multi-Agent Sports with Derivative-Accumulating Self-Ensemble (MIDAS), arXiv 2408.10878 — https://arxiv.org/html/2408.10878v4 · código https://github.com/gkswns95/midas
- Capellera et al., TranSPORTmer, ACCV 2024, arXiv 2410.17785 — https://arxiv.org/html/2410.17785v2
- Capellera et al., Unified Uncertainty-Aware Diffusion (U2Diff), CVPR 2025, arXiv 2503.18589 — https://arxiv.org/html/2503.18589v2
- Capellera et al., Heteroscedastic Diffusion for Multi-Agent Trajectory Modeling (U2Diffine), arXiv 2605.10717 — https://arxiv.org/abs/2605.10717
- Capellera et al., JointDiff, arXiv 2509.22522 — https://arxiv.org/abs/2509.22522
- Xu y Fu, Sports-Traj / UniTraj, arXiv 2405.17680 — https://arxiv.org/abs/2405.17680 · código https://github.com/colorfulfuture/UniTraj-pytorch
- Penn, Donnelly, Bhatt, Continuous football player tracking from discrete broadcast data, arXiv 2311.14642 — https://arxiv.org/html/2311.14642v1 · código https://github.com/mpenn114/Football-Tracking-Interpolation
- Everett et al., Inferring Player Location in Sports Matches, AAMAS 2023, arXiv 2302.06569 — https://arxiv.org/abs/2302.06569
- Crang et al., Concurrent validity of computer-vision artificial intelligence player tracking software using broadcast footage, arXiv 2508.19477 — https://arxiv.org/abs/2508.19477
- Bassek et al., Broadcast analytics: an evaluation of video-based tracking systems with constrained player visibility, Sci. Med. Football 2025 (resumen) — https://pubmed.ncbi.nlm.nih.gov/40671171/
- Ochin et al., FOOTPASS, arXiv 2511.16183 — https://arxiv.org/html/2511.16183
- Wen et al., TacSIm, CVPR 2026, arXiv 2603.25199 — https://arxiv.org/html/2603.25199v1
- SkillCorner open data, README — https://github.com/SkillCorner/opendata
- SkillCorner, XY Tracking Data — https://skillcorner.com/products/football/xy-tracking-data
- kloppy, cargador de tracking de PFF — https://github.com/PySport/kloppy/blob/master/kloppy/infra/serializers/tracking/pff.py
- PFF FC, Enhanced 2022 World Cup dataset — https://www.blog.fc.pff.com/blog/enhanced-2022-world-cup-dataset

Solo resumen, metadatos o buscador:
- Xu et al., GC-VRNN, CVPR 2023, arXiv 2303.16005 — https://arxiv.org/abs/2303.16005 · https://github.com/colorfulfuture/GC-VRNN
- Shan, Li, Oliva, NRTSI, arXiv 2102.03340 — https://arxiv.org/abs/2102.03340 · https://github.com/lupalab/NRTSI
- Liu et al., NAOMI, NeurIPS 2019, arXiv 1901.10946 — https://arxiv.org/abs/1901.10946 · https://github.com/felixykliu/NAOMI
- Jo et al., Imputing Multi-Agent Trajectories from Event and Snapshot Data in Soccer, CIKM 2025 — https://doi.org/10.1145/3746252.3760868
- Hughes et al., Event2Tracking, AAAI 2025 — https://doi.org/10.1609/aaai.v39i11.33289
- Hughes et al., Multimodal transformer-diffusion framework for large-scale reconstruction of soccer tracking data, CVIU 264:104626 (2026) — https://www.sciencedirect.com/science/article/abs/pii/S1077314225003492
- Stats Perform, Opta Vision — https://www.statsperform.com/opta-vision/
- Baouan et al., Statistical analysis of team formation and player roles in football, arXiv 2502.03342 — https://arxiv.org/abs/2502.03342
- Bekkers, EFPI, arXiv 2506.23843 — https://arxiv.org/abs/2506.23843
- Kim et al., SoccerCPD, arXiv 2206.10926 — https://arxiv.org/abs/2206.10926
- Umemoto y Fujii, Velocity Completion Task and Method for Event-based Player Positional Data in Soccer, arXiv 2505.16199 — https://arxiv.org/abs/2505.16199
- Xu y Fu, AdaSports-Traj, arXiv 2509.16095 — https://arxiv.org/abs/2509.16095
- Teoh et al., CausalTraj, arXiv 2511.18248 — https://arxiv.org/abs/2511.18248
- Towards Athlete Fatigue Assessment from Association Football Videos, arXiv 2604.05636 — https://arxiv.org/abs/2604.05636
- SoccerTrack v2, arXiv 2508.01802 — https://arxiv.org/abs/2508.01802 · https://github.com/AtomScott/SoccerTrack-v2
- IDSSE / DFL open data — https://github.com/spoho-datascience/idsse-data
- Metrica sample data — https://github.com/metrica-sports/sample-data
