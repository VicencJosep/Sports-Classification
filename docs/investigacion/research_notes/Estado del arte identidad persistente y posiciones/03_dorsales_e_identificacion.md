# 03 · Dorsales e identificación de jugadores contra la plantilla

Notas de investigación, 2026-12-23. Ángulo: cómo pasar de lecturas de dorsal esporádicas y ruidosas a identidades
(equipo, dorsal) fiables por tracklet y por jugador, y qué hacer cuando el dorsal no se lee.

Marcas de evidencia: **[P]** leído en la fuente primaria en esta sesión · **[S]** visto solo en buscador, resumen o tabla
de otro artículo · **[M]** medido por nosotros (cifras del encargo o de `docs/`) · **[prop]** propuesta nuestra, no
publicada.

---

## 1. Lo más importante

1. **La identidad de FOOTPASS no es «dorsal leído»: es una asignación global con plantilla.** Footovision describe su
   tracking como «varias pasadas con un algoritmo de emparejamiento propio que combina: predicción de equipo, dorsales
   reconocidos **y la plantilla de dorsales presentes en el partido**, perfiles de color por regiones del cuerpo,
   similitud de rasgos profundos, IoU y distancias entre fotogramas, y priors estadísticos de posición y rol» [P]
   (https://arxiv.org/html/2511.16183, §3.1.1). Es la receta que hay que imitar: dorsal como ancla escasa + lista cerrada
   + exclusión + rol/posición. Y es verdad plateada: sale de ese mismo pipeline.
2. **Nadie en PCBAS 2026 lee el dorsal del vídeo.** Los seis equipos y los tres baselines toman equipo, dorsal y rol de los
   datos tácticos del dataset; «atribuir el jugador» es elegir uno de 26 huecos de rol [P]
   (https://arxiv.org/abs/2607.07320 §3 y §8.2; https://arxiv.org/html/2606.09679v1; `docs/estado_del_arte/papers/PAVE-2606.28389v1.md`).
   No hay cifra publicada de exactitud de atribución aislada. Con nuestra cadena, el «quién» es un problema sin resolver
   por ningún participante.
3. **El dorsal se ve en una minoría de fotogramas**: 12,35 % de las imágenes de SoccerNet-Jersey pasan el filtro de
   keyframes (2.052.306 → 253.350; caída del 87,65 %) [P] (https://ar5iv.labs.arxiv.org/html/2309.06285, Tabla 1); ~30 %
   con un detector a umbral bajo en datos propietarios de TV [P] (Grad, CVPRW 2025); 5 % en hockey con cámara fija [P]
   (https://arxiv.org/html/2405.13896v1). Y eso con tracklets de 482 fotogramas de media (~19 s); los nuestros miden
   5-7 s de mediana [M] → muchos tracklets nuestros no tendrán ninguna lectura. **Cobertura por tracklet = lo primero
   que hay que medir.**
4. **Estado del arte por tracklet (SoccerNet-Jersey): 85-88 % en test, 79-86 % en challenge**, con detectores públicos:
   Koshkina y Elder 87,45 / 79,31 [P]; Grad (una etapa, Dirichlet) 86,37 / 83,52 con pesos públicos y 88,27 / 85,41
   afinado [P] (https://github.com/lukaszgrad/uncertainty-jnr). El ganador del reto 2023 dio 92,85 en challenge [P]
   (https://arxiv.org/html/2309.06006 §8), no comparable sin más (15 equipos, 157 envíos, limpieza manual de datos en
   algún equipo). El reto de dorsal solo existió en 2023; en 2024-2025 el dorsal se evalúa dentro de GSR.
5. **SoccerMaster da 80,0 % de exactitud de dorsal por detección** [P] (https://arxiv.org/html/2512.11016v1, Tabla 3),
   pero es una clasificación de 101 clases donde «null» domina; sus etiquetas son pseudo-etiquetas de Qwen2.5-VL filtradas
   con el clasificador de legibilidad de Koshkina (umbral 0,5) y voto por tracklet; **porteros y árbitros se entrenan
   siempre con dorsal null** [P]. Los propios autores admiten que la cabeza falla y que un lector en dos etapas sobre
   recortes a alta resolución sería más exacto [P] (apéndice, «Jersey number recognition»). No es comparable con las
   cifras por tracklet del punto 4.
6. **La agregación importa unos 2-3 puntos; el filtro de «ilegible» y el sesgo a dos dígitos, otros 2-3** [P]
   (Koshkina, Tabla 8): heurística (voto ponderado por confianza + umbral sobre la suma + penalizar lecturas de un
   dígito) 87,45; sin sesgo 86,79; sin sesgo ni umbral 85,38; sin filtrar oclusiones 84,56; suma de log-verosimilitudes
   por dígito con temperatura 85,22. La confusión dominante es leer un número de dos dígitos como de uno (48 % de las
   lecturas frente a 7 % en sentido contrario) [P].
7. **La plantilla cerrada vale ~+5 puntos de identificación** en hockey NHL (la red de dorsal por tracklet da 83,17 %;
   en el sistema completo la plantilla suma +4,9 de media en 13 vídeos, hasta +24 en uno) multiplicando las probabilidades de dorsal por un vector binario de dorsales del equipo
   [P] (https://ar5iv.labs.arxiv.org/html/2110.03090, Tabla VIII). Falla si el equipo está mal clasificado.
8. **Con dorsal + posición relativa se pasa de 0,69 a 0,82** de exactitud de identificación en fútbol (Gerke et al.,
   CVIU 2017: histograma de posiciones relativas entre compañeros + CNN de dorsal, fusionados como problema de
   asignación; 14 planos de 6 partidos de Bundesliga) [S] (https://doi.org/10.1016/j.cviu.2017.04.010). Es el único
   resultado cuantitativo hallado de «posición táctica como prior de identidad».
9. **Los productos amateur no identifican sin ayuda humana.** Veo (documentación de diciembre de 2026): identifica «sobre
   todo por el dorsal visible», exige dorsal único por jugador, alineación enlazada a mano, recomienda que los jugadores
   se pongan de espaldas a la cámara antes del saque inicial, no detecta sustituciones, trata al portero como un elemento
   «GK» sin número, reconoce 0-99 pero rinde peor por encima de 50, y marca los partidos con «Reduced accuracy» [P]
   (https://support.veo.com/hc/en-us/articles/49272029444241). Hudl y Balltime piden plantilla previa; lo no atribuido
   va a «unknown athlete» [S].
10. **Los VLM leen dorsales, pero no resuelven lo ilegible**: en GSR 2025 los usan el ganador (LLaMA-3.2-Vision) y otro
    equipo (Qwen2-VL con función de «zoom») [P] (https://arxiv.org/html/2508.19182); en vídeo amateur (voleibol, una
    cámara fija) nueve lectores comerciales quedan entre 0,46 y 0,59 de exactitud con 140 veces de diferencia de precio,
    y un VLM afinado «casi nunca se abstiene» [P] (https://arxiv.org/html/2609.28049v1, Tabla 3). Florence-2 afinado
    con confianza por campo sube la precisión de dorsal de 0,71 a 0,96 rechazando la mitad de las lecturas [P]
    (https://arxiv.org/html/2609.33450v1).

---

## 2. Preguntas del encargo

### 2.1 Estado del arte en reconocimiento de dorsal

**Dataset de referencia.** SoccerNet Jersey Number (2023): tracklets de jugador recortados de SoccerNet-Tracking con una
etiqueta por tracklet (1-99, o −1 si el dorsal no se ve en ningún fotograma); métrica: exactitud por tracklet incluyendo
el −1 [P] (https://github.com/SoccerNet/sn-jersey; https://arxiv.org/html/2309.06006 §8). Tamaños según Koshkina y Balaji
[P]: train 1.427, test 1.211, challenge 1.426 tracklets (4.064; 2,05 M de imágenes; 482 fotogramas de media por
tracklet); 55 dorsales distintos en train+test y 10 dorsales de test que no aparecen en train. **Contradicción**: el
informe del reto y el README dicen «2.853 tracklets + challenge de 1.211»; Koshkina y Balaji dicen test 1.211 y
challenge 1.426. El dataset tiene ruido: tracklets de balón etiquetados como dorsal «1» [P] (Koshkina §3.2); un equipo
del reto revisó a mano más de 700 carpetas de train y test [P].

| Método | Año / venue | Idea | Test | Challenge | Código / pesos / licencia |
|---|---|---|---|---|---|
| Gerke et al. (CNN holística) | 2015 | CNN por imagen | 32,57 | 35,79 | — [S, vía Koshkina Tabla 9] |
| Vats et al. (multitarea) | 2021 | holística + por dígito | 46,73 | 49,88 | — [S] |
| Li et al. (STN) | 2018 | transformador espacial | 47,85 | 50,60 | — [S] |
| Vats et al. (transformer) | 2022 | temporal + plantilla (hockey) | 52,91 | 58,45 | — [S] |
| Balaji et al., keyframes | MMSports 2023, 2309.06285 | localizar dígitos, filtrar por RoI e histograma (local y global), ResNet-18 + BiLSTM, pérdida por dígito | 68,53 | 73,77 | no hallado |
| **Koshkina y Elder** | CVPRW 2024, 2405.13896 | filtro de sujeto principal (Centroid-ReID, valores atípicos) → legibilidad (ResNet34) → torso por ViTPose → PARSeq afinado → agregación | **87,45** | 79,31 | https://github.com/mkoshkina/jersey-number-pipeline · pesos en Drive (PARSeq original, hockey y SoccerNet; legibilidad hockey y SoccerNet) · **CC BY-NC 3.0** (README) · último push 2024-10 [P] |
| **Grad, «Single-Stage Uncertainty-Aware JNR»** | CVPRW 2025 (pp. 6102-6110) | una etapa sobre el recorte del jugador (ViT-S/16 o ViT-B/8, 224 px), cabeza composicional por dígitos con embeddings de posición (TDA), salida Dirichlet (evidencial) → incertidumbre por fotograma → agregación con umbrales | 86,37 (ViT-B, solo datos SoccerNet) · 85,46 (200M propietario) · **88,27** (200M + afinado) | 83,52 · **85,62** · 85,41 | https://github.com/lukaszgrad/uncertainty-jnr · checkpoints ViT-S (82,74 test) y ViT-B (86,37 / 83,52) en Drive · **CC BY-SA 4.0** · último push 2025-06 [P] |
| ZZPM (ganador del reto 2023) | informe 2309.06006 | DBNet++ para filtrar imágenes sin número, aumento con fusión multifotograma, reconocedor, voto mayoritario | — | **92,85** | no publicado [P] |
| UniBw Munich (2.º, 2023) | ídem | dos CLIP ViT-L/14 afinados sobre pseudo-etiquetas zero-shot del dataset de ReID; voto de imágenes con prob. > 70 % | 90,09 [S] | 90,95 | no hallado [P para challenge] |
| zzzzz (3.º) / MT-IOT / justplay / SAIVA | ídem | DeepSolo + transformer secuencial; video transformer multitarea por dígito; limpieza manual; ESRGAN + pose + orientación | — | 88,08 / 81,70 / 77,77 / 75,18 | [P] |
| Lin et al., multitarea + orientación | arXiv 2406.01033 (2024) | ponderar por ángulo de rotación del cuerpo; nº de dígitos como tarea | no leído (sin HTML) | — | no hallado |

Receta común del reto 2023 [P]: detección de texto (DBNet++, MMOCR, DeepSolo, YOLO) → reconocimiento (PP-OCRv3,
PaddleOCR afinados) → voto mayoritario por tracklet.

**Dentro de GSR (2024-2025)** [P] (https://arxiv.org/html/2409.10587, https://arxiv.org/html/2508.19182,
https://arxiv.org/html/2404.11335v1):

- Baseline `sn-gamestate`: MMOCR (DBNet + SAR) por detección, «el texto con número de mayor puntuación», y voto
  mayoritario por tracklet para rol y dorsal. Con oráculo en todo lo demás, activar solo el módulo de dorsal deja
  GS-HOTA en 56,75 (frente a 87,42 al activar el ReID y 22,26 del baseline completo): el dorsal es de los tres módulos
  más débiles, y de los más lentos (3,8 FPS en una A100) [P].
- Constructor.tech (1.º 2024, 63,81 GS-HOTA; 2504.06357): ResNet-18 sobre recortes de 32×32 de la **mitad superior de
  la caja**, dos cabezas (primer dígito 1-9 o ninguno; segundo dígito 0-9), BinaryFocal + CE, 70.000 recortes propios;
  más un modelo de orientación del jugador en 4 cubos. Código no publicado [P].
- 2024, otros: YOLOv8 con 100 clases o detector de dígitos 0-9; WideResNet sin detección; CLIP en dos etapas [P].
- KIST-GSR (1.º 2025, 63,90): identidad (rol, dorsal, color) como generación autorregresiva con **LLaMA-3.2-Vision**;
  partir tracklets por consistencia de la identidad predicha y fusionar por ReID con restricciones espaciotemporales y
  de identidad; voto mayoritario final. Sin artículo ni código hallados [P para el resumen].
- Playbox & MIXI (4.º 2025, 61,64): receta Koshkina (filtro gaussiano de atípicos sobre embeddings, torso por ViTPose,
  PARSeq) + BoT-SORT + GTA [P].
- Otro equipo 2025: **Qwen2-VL-Instruct con llamada a funciones**: mosaico con muchas detecciones del tracklet y una
  función «zoom» sobre rangos de fotogramas hasta estar seguro [P].
- Otro equipo 2025 (36,90): «propiedad de unicidad»: no más de 24 identidades distintas (22 jugadores + 2 árbitros) [P].
- Los organizadores: «los VLM se aplicaron con éxito al dorsal» [P]; aun así el mejor GS-HOTA subió de 63,81 a 63,90.

**SoccerMaster (lo que ya usamos)** [P] (https://arxiv.org/html/2512.11016v1):

- Cabeza de detección tipo Deformable-DETR con tres capas lineales: caja, rol y dorsal; el dorsal es una clasificación
  de **101 clases (0-99 y null) con pérdida focal**. El logit existe: guardar la distribución es un cambio de código,
  no de modelo.
- Cifra: `jn` = **80,0** de exactitud (Tabla 3, codificador propio con datos del pipeline; SigLIP 2: 78,8 / 78,2;
  DINOv3: 75,6 / 76,1; MatchVision: 74,9). Es por detección emparejada, con «null» mayoritario: no dice cuánto acierta
  cuando hay dorsal.
- De dónde salen sus etiquetas: SoccerFactory = YOLOv8 + StrongSORT + PRTReID; por detección, **Qwen2.5-VL** lee rol y
  dorsal sobre el recorte, se filtra con el clasificador de legibilidad de Koshkina (score < 0,5 → null), voto
  mayoritario por tracklet y fusión de fragmentos por ReID + dorsal. Ese pipeline da 64,1 GS-HOTA en el test de GSR
  (KIST 61,5 en la misma tabla). El README local recomienda Qwen2.5-VL-72B para dorsal (7B en la configuración
  «accelerate») [P] (`Soccer_Master/README.md`, líneas 204-213).
- Limitación declarada: «ocasionalmente produce dorsales incorrectos»; el desbalance hacia null «dificulta el
  reconocimiento en escenarios difíciles»; el enfoque en dos etapas «se beneficia de recortes a alta resolución» [P].
- **Portero y árbitro → null por definición de la tarea** [P] (§3.1 del artículo). El portero hay que identificarlo
  por rol + equipo, no por dorsal.

**VLM y lectores generalistas (2025-2026)**

| Trabajo | Qué mide | Cifra | Nos dice |
|---|---|---|---|
| «Prompt, Probe, Train, or Annotate?» (arXiv 2609.28049, sept. 2026) | 66 partidos amateur de voleibol, una cámara fija, 46.648 contactos; identidad del jugador que toca | 9 lectores comerciales: 0,463-0,585 de exactitud; coste 0,025-3,585 USD por la misma carga; sin razonamiento 0,220; el VLM afinado converge por debajo del especialista entrenado y casi nunca se abstiene [P] | Con dígitos de ~20 px no hay información que extraer: más modelo no ayuda. La arquitectura que gana es detectar → seguir → leer donde el jugador sea más legible → propagar por el track. Dominan la legibilidad el eje de la cámara y la altura en píxeles |
| Native Association (arXiv 2609.33450, WSC Sports, sept. 2026) | Florence-2 (0,77 B) afinado que emite caja + equipo + dorsal por persona en una secuencia con gramática | F1 de detección 0,95 (API: 0,65-0,75); error de asociación de dígitos 0,057 frente a 0,21-0,24 de las API; F1 de dorsal 0,757 (una pasada) y 0,792 (con re-lectura) frente a 0,704-0,737 de Gemini 2.5/3.1 Pro y 0,460-0,520 de las cascadas con cajas oráculo; **precisión de dorsal 0,71 → 0,96 a media cobertura** con la confianza del campo (media geométrica de probabilidades de token); re-lectura con zoom de los jugadores pequeños: +0,14 F1 en el cubo «tiny», 1,93 pasadas por imagen [P] | La confianza del lector sirve como opción de rechazo. «Checkpoint y receta publicados», URL no verificada |
| «Towards Comprehensive Basketball Understanding» (arXiv 2608.23435) | herramienta de dorsal con Qwen3.5-9B: 8 recortes muestreados uniformemente por track, devuelve color + número | no extraída | Los MLLM leen bien el dorsal directo y fallan al ligar evento ↔ jugador [P] |
| SoccerNet 2026 VQA | preguntas de identidad y dorsal en imagen | — | los equipos añaden detección de personas, reconocimiento facial (InsightFace) y lectura de dorsal como herramientas [P] |

**Cobertura (¿qué fracción tiene algún fotograma legible?)**

| Fuente | Dato | Evidencia |
|---|---|---|
| Balaji 2023 | 12,35 % de las imágenes de SoccerNet-Jersey son keyframes (253.350 de 2.052.306) | [P] |
| Grad 2025 | ~30 % de fotogramas «legibles» con detector de dorsal a umbral bajo (datos propietarios de TV, tracklets más cortos y recortes más pequeños que SoccerNet) | [P] |
| Koshkina 2024 | hockey, cámara fija: 5 % de las imágenes legibles; clasificador de legibilidad 94,5 % de exactitud y F1 71,7 (hockey); en SoccerNet por tracklet 91,7 % de exactitud y F1 94,2 (entrenado en fútbol), 91,1 % / 93,7 transferido desde hockey | [P] |
| FOOTPASS | 81,5 % de los eventos tienen caja del ejecutor tras interpolar huecos < 50 fotogramas; saques de banda 43,8 % | [P] |
| Fracción de tracklets de SoccerNet-Jersey etiquetados −1 | **no hallada** en ninguna fuente abierta | hueco |
| Nuestros tracklets (5-7 s, pureza 95-96 %) | sin medir | hueco [M pendiente] |

### 2.2 Agregación temporal

| Técnica | Quién | Detalle | Efecto medido |
|---|---|---|---|
| Voto mayoritario simple | baseline GSR, reto 2023, SoccerFactory | moda de las lecturas por detección | — |
| Voto ponderado por confianza + umbral de suma | Koshkina («heurística») | si la suma de confianzas del tracklet < umbral → ilegible | quitar el umbral: −1,41 (86,79 → 85,38) [P] |
| Sesgo hacia dos dígitos | Koshkina | si hay lecturas de 1 y de 2 dígitos, se rebajan los votos de 1 dígito; en la versión probabilística, prior del 39 % de dorsales de un dígito sobre el «fin de cadena» en la 2.ª posición | −0,66 sin sesgo en la heurística; −0,17 en la probabilística [P] |
| Suma de log-verosimilitudes por posición de dígito | Koshkina («probabilística») | PARSeq da 2 vectores de 11 (10 dígitos + fin); temperatura para recalibrar; independencia entre fotogramas | 85,22, es decir **2,23 por debajo** de la heurística [P] |
| Filtro de sujeto principal | Koshkina | Centroid-ReID + rechazo de atípicos: quita fotogramas donde el dorsal visible es de otro jugador | −2,89 sin filtro [P] |
| Keyframes por histograma | Balaji | correlación de histograma local (RoI del torso) y global (cluster mayoritario del tracklet) | +38 puntos sobre su mejor modelo sin el módulo [P] |
| Incertidumbre evidencial + dos umbrales | Grad | (1) si la **mínima** incertidumbre del tracklet supera τ_invisible → «sin dorsal»; (2) solo votan los fotogramas con incertidumbre < τ_uncertainty; (3) media de probabilidades con prior uniforme de fuerza κ: p = (Σp_i + κ·p_prior)/(n + κ) | Dirichlet frente a softmax con clase «ausente»: +3,09 (80,15 → 83,24) en la cabeza DA; la mejora mayor es en tracklets sin dorsal (71,55 → 77,00) [P] |
| Vector de 100 valores por detección | SportsSUSHI | c(d1 d2) = c1(d1)·c2(d2); un dígito: c1(d)·c2(fin); ilegible si fin en 1.ª posición; similitud coseno entre nodos como rasgo de arista | ver §2.3 [P] |
| Dos cabezas por dígito | Constructor.tech | primer dígito (o ninguno) y segundo dígito; proponen fusionar tracklets exigiendo **un solo dígito coincidente** según la orientación | trabajo futuro, sin cifra [P] |
| Mejores N recortes por zona temporal | PlayerTV (2407.16076) | puntuación = calidad BRISQUE + poco solape con otras cajas; top-20 por tracklet, repartidos en zonas de tiempo | sin cifra útil [P] |
| Confianza de campo + rechazo | Native Association | media geométrica de probabilidades de token | precisión 0,71 → 0,96 a 50 % de cobertura [P] |
| Leer una vez donde sea más legible y propagar | 2609.28049 | la mayor categoría de pérdidas es «dorsal leído bien en algún punto de la jugada pero elegido otro candidato en el instante» | cualitativo [P] |

**Confusiones típicas** [P] (Koshkina, Tabla 3 y Fig. 7): matriz de nº de dígitos sobre las lecturas del STR: verdad de
2 dígitos leída como 2: 40 %; **verdad de 2 leída como 1: 48 %**; verdad de 1 leída como 2: 7 %; verdad de 1 leída como
1: 5 %. Ejemplos: 44 → 4, 34 → 3. Otros: dorsal del jugador que ocluye; dígitos parecidos en desenfoque («8» y «3»,
Grad); números altos peores (Veo: 1-50 mejor, 51-75 algo peor, 76-99 lo peor [P]); rayas, estampados y camisetas blancas
al sol (Veo [P]).

**Cómo tratan «ilegible»**: clase −1 por tracklet (SoccerNet); clasificador binario previo (Koshkina, y SoccerFactory con
umbral 0,5); clase «ausente» 101 en softmax o incertidumbre Dirichlet con KL hacia el prior uniforme (Grad); «fin de
cadena» en primera posición (SportsSUSHI); null como clase 101 (SoccerMaster). Lección repetida en tres fuentes: un
modelo determinista «sigue dando un número por sesgo aprendido» cuando no se ve (Grad), el VLM afinado «casi nunca se
abstiene» (2609.28049) y en SoccerMaster null domina el entrenamiento. **Sin una probabilidad calibrada de «no se ve»,
el voto se contamina.**

### 2.3 De tracklet con dorsal a identidad de partido

| Sistema | Cómo propaga | Cifra | Límite |
|---|---|---|---|
| **Footovision (FOOTPASS)** | varias pasadas; equipo + dorsal + **plantilla del partido** + color por partes + rasgos profundos + IoU/distancia + priors de posición y rol; imputación de invisibles con límites de velocidad y aceleración y priors de posición relativa por rol | «FIFA EPTS certified»; sin métricas de identidad publicadas | propietario, sin código [P] |
| **Constructor.tech** (2504.06357) | (1) **partir** cada tracklet para que tenga un único dorsal y equipo; (2) **fusionar por dorsal** si no se solapan en el tiempo, el salto es físicamente recorrible y el equipo coincide; (3) fusionar el resto por ReID (distancia coseno de la media, más comparación por pares) con las mismas restricciones; (4) interpolar | GS-HOTA 63,81, GS-AssA 82,23 frente a 55,69 del baseline; −90 % de tracklets (dato de `docs/estado_del_arte/tracking.md`) | clips de 30 s; sin código [P] |
| **SportsSUSHI** (2502.21242, WACVW 2025) | GNN jerárquico (SUSHI) con aristas = similitudes de ReID, dorsal (vector de 100), equipo y distancia en metros sobre el campo | SoccerNet-Tracking test con cajas GT: SUSHI 85,79 HOTA / 75,55 AssA → + ReID afinado + campo 89,22 / 84,25 → **+ dorsal 89,78 / 85,35** (9 capas) → 90,92 / 87,51 (10 capas); con YOLOX 71,36 / 69,99 | clips de 30 s: el dorsal aporta **+1,1 AssA**; pesos no hallados; https://github.com/mkoshkina/sports-SUSHI sin fichero de licencia [P] |
| Decaimiento del ReID con el tiempo | SportsSUSHI, Tabla 3 | exactitud de emparejar el mismo jugador a N fotogramas con FastReID: fútbol afinado 99,1 (1) → 79,1 (50) → 72,2 (100) → **62,2 (300)**; sin afinar 98,0 → 51,2 → 35,7 → 33,0; hockey afinado 26,6 a 300 | justifica el dorsal como ancla a largo plazo [P] |
| **Vats et al.** (hockey, 2110.03090) | red temporal por tracklet (86 clases con null); **vectores de plantilla** v_local y v_visitante que anulan los dorsales que no están en el equipo; el equipo sale de un clasificador con voto por tracklet | red de dorsal 83,17 % por tracklet; con plantilla +4,9 de media en el sistema completo; un vídeo +24,4 | fallos: equipo mal clasificado → plantilla equivocada; planos cortos [P] |
| **Lu et al.** (TPAMI 2013) | CRF sobre detecciones con tres pistas visuales débiles, restricción temporal y de **exclusión mutua** (un jugador no aparece dos veces en un fotograma), relajación LP; el play-by-play dice quién está en pista (12 → 5 candidatos) y permite aprender con 200 imágenes etiquetadas en vez de 20.000 | baloncesto: 87 % (Lakers) y 92 % (Celtics) | clasificador por partido; baloncesto, planos cercanos [P] (https://www.cs.ubc.ca/~murphyk/Papers/weilwun-pami12.pdf) |
| Zhang et al. 2020 (multicámara) | identidad unificada con equipo + dorsal + rasgos guiados por pose | APIDIS | entrena por partido [S, vía SportsSUSHI §2] |
| Maglo et al. 2023 (Sensors) | ReID afinado por vídeo con tripletas sacadas de los propios tracklets (sin anotación) + fusión iterativa; veto de «teletransporte» (se reentra por el mismo lado) | 96,57 HOTA / 93,60 AssA en SoccerNet-Tracking con cajas GT [S, vía SportsSUSHI Tabla 4]; 73,29 con YOLOX | clips de 30 s; entrena por vídeo (https://doi.org/10.3390/s23187938) |
| KIST 2025 | partir por inconsistencia de identidad predicha; fusionar por ReID con restricciones de identidad | 63,90 GS-HOTA | sin artículo [P resumen] |
| ContextReID (arXiv 2610.13259, oct. 2026) | embedding del jugador condicionado a los demás jugadores del fotograma y a otros fotogramas, sin etiquetas en inferencia | mejora sobre SOLIDER / TransReID en SportsMOT, DanceTrack y SoccerNet-GSR (cifras no extraídas) | código no verificado [P resumen] |

**La plantilla: de dónde sacarla.**

1. **La da el usuario** (modelo Veo / Hudl / Balltime): lista de dorsales por equipo antes de procesar. Coste: un campo
   de entrada. Es lo único que la industria amateur considera fiable [P Veo].
2. **Inducirla del propio partido** [prop]: acumular evidencia de dorsal por equipo en todo el partido y quedarse con
   los ≤ 11 + suplentes números con más masa; las lecturas fuera de esa lista se reasignan o se descartan. Es lo que
   sugiere la frase de Footovision («roster of numbers present in the match») sin decir cómo lo obtienen. Sin cifra
   publicada.
3. **Datos externos**: el derivado MatchTime de SoccerNet-Caption trae un diccionario `lineup` con `shirt_number` por
   jugador [S] (https://huggingface.co/datasets/im1-23/MatchTime); PlayerTV usa una base de datos de plantillas de la
   Eliteserien [P]. En FOOTPASS los partidos van anonimizados (`game_18_H1`); la plantilla se obtiene de los propios
   datos tácticos (`SHIRT_NUMBER` por `PLAYER_ID`), válida como **oráculo** para medir la cota superior.
4. **OCR de los rótulos de alineación**: no se halló ningún trabajo con cifras (ver §4).

**Sustituciones.** Veo: «todavía no; se gestionan a mano» [P]. En DST y PAVE los huecos de rol absorben el cambio (13
roles para 11 jugadores, relleno con −15) [P] (https://arxiv.org/html/2505.09455v1 §3.3). Con plantilla, una sustitución
es un dorsal que deja de recibir evidencia y otro que empieza [prop]; SoccerCPD detecta cambios de formación y de rol
como puntos de cambio (§2.4).

### 2.4 Identificación sin dorsal

| Señal | Fuente | Qué hace | Cifra | Para nosotros |
|---|---|---|---|---|
| Posición relativa («constelación») | Gerke et al., CVIU 2017 | histograma de posiciones relativas a los compañeros; coste de asignación fusionado con el del dorsal | 0,69 (solo dorsal) → **0,82** [S] | necesita posiciones en el campo de casi todo el equipo: en TV solo con H fiable; en amateur, no |
| Rol por formación | Bialkowski et al., ICDM 2014 (vía SoccerCPD) | asignación húngara jugador ↔ rol por fotograma contra las distribuciones de posición de cada rol, iterada | sin cifra de identidad | da un «hueco» estable por jugador mientras no rote |
| Cambios de formación y rol | SoccerCPD (Kim et al., KDD 2022, 2206.10926) | roles por fotograma + detección de puntos de cambio (matrices de adyacencia de roles; permutaciones) | validado con anotación de expertos (cifras no extraídas) | código en Python + R (`gSeg`): https://github.com/pientist/soccercpd, sin fichero de licencia [P README]; pensado para tracking completo de 22 jugadores |
| Permutación oculta + régimen | Baouan, arXiv 2502.03342 (2025) | modelo estadístico que estima a la vez formación y roles con una matriz de permutación oculta y una variable de régimen | no leído | alternativa a Bialkowski [P resumen] |
| Rol como prior de «quién actúa» | DST (Ochin, 2505.09455) y FOOTPASS | 26 huecos de rol; el decodificador genera (fotograma, acción, rol) | TAAD+DST: 33,4 % de recall en eventos sin caja frente a 3,9 % de TAAD [P] | el rol sustituye al dorsal cuando el jugador no se ve; en FOOTPASS parte es fuga de etiqueta [M, §7.42] |
| Voto de centroide anclado al rol | Choi, arXiv 2607.11548 (jul. 2026) | cada jugador visible vota el centroide del equipo restando su desplazamiento de rol | error mediano 3,3-8,9 m para oclusiones ≤ 9,6 s; 50-57 % de las observaciones ocultas quedan más allá [P resumen] | es del ángulo «fuera de cámara»; confirma que el rol es el prior útil |
| Play-by-play o acta como supervisión débil | Lu et al. 2013 | reduce candidatos y etiquetas | 20.000 → 200 imágenes etiquetadas [P] | exige acta alineada en el tiempo; en amateur no existe |
| Apariencia por partido (cara, pelo, botas, complexión) | Maglo 2022/2023; SportsSUSHI Tabla 3 | ReID afinado por partido | fútbol aguanta mejor que hockey (62 % a 300 fotogramas) | útil dentro de una jugada, débil tras minutos |
| Sensor llevado por el jugador | plataforma de fútbol citada en 2609.28049 | atribución por dispositivo, no por visión | — | fuera de alcance |
| Comentarios y rótulos | FOOTPASS (trabajo futuro: «audio y comentario para recuperar acciones fuera de pantalla») | — | nada medido | hueco |

Síntesis: sin dorsal legible **nadie publica una identificación automática fiable**. Lo publicado combina (a) rol o
posición como prior, que exige una proyección al campo decente, y (b) unas pocas etiquetas humanas por partido (§2.6).

### 2.5 Cómo atribuyen el jugador en PCBAS / FOOTPASS

- **Datos de entrada** [P] (README de FOOTPASS y `docs/datasets_catalogo/4B_util_en_el_futuro.md`): HDF5 por mitad con
  `PLAYER_ID, LEFT_TO_RIGHT, SHIRT_NUMBER, ROLE_ID, X_POS, Y_POS, X_SPEED, Y_SPEED, ROI_*`. Los tracklets ya vienen con
  equipo, dorsal y rol.
- **Baselines** [P]: TAAD clasifica cada tracklet (RoI-Align sobre su caja) y el evento hereda el (equipo, dorsal) del
  tracklet; TAAD+GNN añade a cada nodo posición, velocidad, rol one-hot, **dorsal** y lado; TAAD+DST genera tuplas
  (fotograma, acción, **rol**) y el rol se traduce a (equipo, dorsal) con los metadatos.
- **Participantes** [P] (resúmenes del informe 2607.07320 §8.2 y 2606.09679): PAVE (atención sobre los 26 huecos;
  fusión de eventos agrupando por (equipo, dorsal, clase) a ±12 fotogramas); PC-SSAS (estados tácticos en huecos fijos +
  detecciones de balón + embeddings del fotograma completo, backbone Mamba); USTC (X3D + Swin3D, rasgos geométricos);
  GameChanger (logits de GNN dentro del DST; «reasignación de dorsal»: para cabezazo, entrada y bloqueo el evento se
  mueve al jugador con el pico de logit TAAD más alto a ±12 fotogramas si supera al actual por 0,5). **Ninguno lee el
  dorsal del vídeo ni construye su propio tracking.**
- **Cifras** [P]: F1 micro en el test del artículo: TAAD 35,9; TAAD+GNN 52,1; TAAD+DST 67,5 (precisión 68,2, recall
  66,8); ablación sin razonamiento multiagente 49,1. Recall con caja / sin caja: TAAD 72,9 / 3,9; TAAD+GNN 76,5 / 2,6;
  TAAD+DST 74,6 / 33,4. Reto (Macro-F1@0,15, exige clase + equipo + dorsal): PAVE 58,94; 2.º 56,40; 3.º 55,69; baseline
  46,41; GameChanger 0,548 en test y 0,446 en challenge. En el dataset privado de 240 partidos, DST daba 78,7 de
  precisión y 75,8 de recall.
- **No existe una cifra de «exactitud de atribución» separada** (acierto del jugador dado el evento bien detectado). No
  son comparables el F1 micro del artículo y el Macro-F1 del reto.
- Advertencia propia [M] (`docs/estado_del_arte/pave_valoracion.md`, actualización 2026-12-19): las posiciones imputadas
  de FOOTPASS filtran la etiqueta. Para medir **identidad** hay que usar solo las filas con caja (`ROI_*` no NaN).

### 2.6 Humano en el bucle

| Sistema | Qué pide al usuario | Cuánto | Evidencia |
|---|---|---|---|
| **Veo** (Analytics 2, Player Moments) | plantilla con un dorsal por jugador; alineación por partido (formación y jugadores); enlazar cada «dorsal detectado» con un jugador; confirmar lados y periodos; corregir eventos mal atribuidos uno a uno («Who did it?») | 11-18 asignaciones por partido, reutilizables con la alineación por defecto; sustituciones a mano; portero = elemento «GK» experimental sin número; consejo: jugadores de espaldas a la cámara antes del saque; etiqueta «Reduced accuracy» con diagnóstico (sol de cara, imagen movida, legibilidad de dorsales) | [P] artículos de soporte actualizados el 2026-12-07/16 |
| Hudl Assist | analistas humanos etiquetan cada jugada; plantilla previa; lo que no está en plantilla o no se lee → «unknown athlete», que el entrenador resuelve con un flujo «Identify Unknown Athletes» | manual | [S] (y cita en 2609.28049 [P]) |
| Balltime (voleibol) | dorsales distinguibles y dorsal correcto antes de la temporada («crucial») | — | [S vía 2609.28049] |
| SportsVisio | grabar elevado, estable, «dorsales legibles siempre que se pueda»; dorsal provisional si no se conoce | — | [S vía 2609.28049] |
| Trace, Pixellot, Spiideo | no se halló documentación pública del mecanismo | — | hueco |
| **Maglo et al., CVPRW 2022** (arXiv 2204.04049) | interfaz semiinteractiva: tracklets sin ambigüedad (≥ 10 fotogramas, ~1 s; 346 por cada 40 s de vídeo) en una rejilla con una columna por jugador; el usuario etiqueta unos pocos y un transformer de tracklets se reentrena de forma incremental (0,8 s por anotación con el extractor congelado); luego asociación | **6 tracklets anotados por jugador** → hasta 67,9 % de recall de detección + identidad en un partido entero de rugby a 7; corre en una GPU de portátil (Quadro M2000M). Los autores piden aprendizaje activo como trabajo futuro | [P] |
| PlayerTV (2407.16076) | GUI: el usuario elige equipo y jugador entre los que el OCR ha encontrado; base de datos de plantillas | — | [P] |
| Coste de anotar tracking completo | estudio de hockey: ~10,45 min de anotación por minuto de vídeo | — | [S] |

No se halló ningún trabajo de **aprendizaje activo para identidad** con número de clics por partido en fútbol (§4).

### 2.7 Código, pesos, licencias y coste

| Pieza | URL | Licencia | Pesos | Último push | Coste |
|---|---|---|---|---|---|
| jersey-number-pipeline (Koshkina) | https://github.com/mkoshkina/jersey-number-pipeline | CC BY-NC 3.0 [P] | PARSeq (original, hockey, SoccerNet), legibilidad (hockey, SoccerNet), Centroid-ReID, ViTPose; también los recortes débilmente etiquetados | 2024-10 | 4 modelos por recorte (ReID, ResNet34, ViTPose, PARSeq); FPS no publicado |
| uncertainty-jnr (Grad) | https://github.com/lukaszgrad/uncertainty-jnr | CC BY-SA 4.0 [P] | ViT-S/16 y ViT-B/8 entrenados en SoccerNet; el de 200M no se publica; guía de inferencia; entrenamiento «próximamente» | 2025-06 | 1 pasada de ViT a 224 px por recorte |
| PARSeq | https://github.com/baudm/parseq | Apache-2.0 [P] | sí | 2024-05 | ligero |
| sn-jersey (datos + kit) | https://github.com/SoccerNet/sn-jersey | sin fichero de licencia; datos bajo NDA de SoccerNet | — | 2024-07 | — |
| sn-gamestate / TrackLab (MMOCR + voto) | https://github.com/SoccerNet/sn-gamestate | GPL-3.0 [P] | sí (ya en `Soccer_Master/sn-gamestate`) | 2026-05 | dorsal a 3,8 FPS en A100 [P] |
| SoccerMaster + SoccerFactory | https://github.com/haolinyang-hlyang/SoccerMaster | sin fichero de licencia [P] | sí (HF `xleprime/SoccerMaster`) | 2026-08 | ya lo pagamos; la etapa Qwen2.5-VL es opcional |
| sports-SUSHI | https://github.com/mkoshkina/sports-SUSHI | sin fichero de licencia | no verificados | 2025-03 | GNN, entrenar |
| FOOTPASS (devkit, `evaluation.py`) | https://github.com/JeremieOchin/FOOTPASS | Apache-2.0 (código); anotaciones CC BY-NC 4.0 | baselines | 2026-06 | — |
| SoccerCPD | https://github.com/pientist/soccercpd | sin fichero de licencia | n/a | — | CPU; requiere R |
| Qwen2.5-VL-7B (lector de SoccerFactory) | https://huggingface.co/collections/Qwen/qwen25-vl | por verificar | sí | — | 16 GB justos; solo sobre keyframes |

---

## 3. Qué nos sirve y cómo (ordenado por valor frente a coste)

Banco común [prop]: los 3 partidos de FOOTPASS val, solo filas con caja. Métricas: (a) **cobertura**: % de tracklets
nuestros y % de cajas emparejadas con dorsal asignado; (b) **exactitud de (equipo, dorsal)** por caja emparejada y por
tracklet, separando «asignado y correcto», «asignado y erróneo» y «sin asignar»; (c) **fragmentos por jugador y mitad** y
**cambios de identidad por minuto** después de fusionar por identidad (hoy 122-153 y 9-13 [M]); (d) IDF1 / AssA con la
identidad global; (e) % de eventos del play-by-play cuyo ejecutor recibe el (equipo, dorsal) correcto en ±12
fotogramas. Todo en CPU a partir de un volcado único.

| # | Candidato | Pieza que cambia | Datos | Implementación | Cómputo | Licencia | Cómo se mide |
|---|---|---|---|---|---|---|---|
| 1 | **Volcar la distribución de dorsal de SoccerMaster** (top-k de las 101 clases + p(null)) por detección, junto a caja, rol, track, equipo y embedding | `core/tracking.py` (hoy solo guarda el argmax como `int` o `None`) | ninguno | 0,5-1 d | una pasada de GPU por partido (la que ya se hace) | sin licencia en el repo de SoccerMaster | habilita todo lo demás; medir de entrada la exactitud por caja cuando p(null) es baja, y la cobertura por tracklet |
| 2 | **Agregación por tracklet al estilo Koshkina / Grad**: voto ponderado por confianza, umbral sobre la suma (si no → «sin dorsal»), penalización de lecturas de un dígito cuando hay de dos, y media con prior uniforme | módulo nuevo, CPU | volcado de 1 | 1 d | CPU | método publicado, código propio | exactitud por tracklet frente a voto simple; barrer umbrales en 1 partido y validar en 2 |
| 3 | **Plantilla cerrada por equipo** (oráculo de FOOTPASS; inducida del partido; dada por el usuario) como máscara multiplicativa, à la Vats | ídem | `SHIRT_NUMBER` de FOOTPASS para el oráculo | 0,5-1 d | CPU | — | las tres variantes sobre 2: la distancia entre «inducida» y «oráculo» dice si hace falta pedir la alineación |
| 4 | **Partir y fusionar con dorsal (Constructor.tech)**: partir tracklets con dos dorsales o equipos con evidencia fuerte; fusionar por (equipo, dorsal) sin solape temporal y con velocidad plausible sobre el campo; el resto por ReID con las mismas restricciones | post-proceso offline sobre BoT-SORT | volcado; H para la plausibilidad (donde haya) | 2-3 d | CPU | descrito, sin código | fragmentos por jugador y cambios de identidad por minuto antes y después; pureza tras fusionar. Evita el fallo medido de «interpolar cose identidades distintas» [M] porque la fusión exige dorsal o ReID + física |
| 5 | **Asignación global con exclusión**: por equipo, ≤ 11 identidades simultáneas; húngaro o LP por ventanas con coste = −log p(dorsal) + ReID + continuidad en el campo; portero por rol (SoccerMaster no le da dorsal) | post-proceso | volcado + plantilla | 3-5 d | CPU | Lu 2013, Gerke 2017, KIST: ideas, sin código | exactitud por caja y cobertura frente a 4; es lo que más se acerca al pipeline de Footovision |
| 6 | **Segundo lector solo en keyframes**: uncertainty-jnr (ViT-B) o Koshkina (legibilidad + torso + PARSeq) sobre los N mejores recortes por tracklet a resolución nativa (caja grande, poco solape, de espaldas) | etapa nueva tras el tracking | recortes Full HD (FOOTPASS trae `videos_fullHD`) | 2-3 d | GPU, pocos minutos por partido si N ≤ 20 por tracklet | CC BY-SA 4.0 (Grad) · CC BY-NC 3.0 (Koshkina: **no comercial**) | ganancia de cobertura y exactitud frente a la cabeza de SoccerMaster en los mismos tracklets; decide si el dorsal por detección basta |
| 7 | **Prior de rol y posición para tracklets sin dorsal** (Bialkowski / Gerke): rol táctico por equipo a partir de las posiciones de los ya identificados; los no identificados se asignan al hueco libre más verosímil | post-proceso; depende de H | FOOTPASS da `ROLE_ID` para validar | 3-5 d | CPU | SoccerCPD sin licencia; algoritmo sencillo de reimplementar | exactitud de identidad en tracklets sin dorsal; solo donde H es del modelo (0,56-0,74 m [M]); con H propagada (p90 13-15 m [M]) no es fiable |
| 8 | **Humano en el bucle mínimo**: (a) plantilla y colores antes de procesar; (b) rejilla de tracklets representativos por cluster de identidad sin dorsal (Maglo: ~6 por jugador); (c) consejo de grabación «dorsales a cámara antes del saque» (Veo) | backend + UI | — | 3-5 d con UI mínima | CPU | — | clics por partido frente a cobertura final; es **la única vía con respaldo publicado para amateur** |
| 9 | VLM local (Qwen2.5-VL-7B) como árbitro de tracklets ambiguos, con mosaico de 8-20 recortes | etapa opcional | — | 2 d | GPU 16 GB, lento | por verificar | solo si 6 no basta; 2609.28049 avisa de que no se abstiene: exigir confianza y rechazo |
| 10 | SportsSUSHI (GNN con dorsal) | sustituir el enlace offline | entrenar con SoccerNet-Tracking | > 1 semana | GPU, entrenar | sin licencia | no: +1,1 AssA del dorsal en clips de 30 s no justifica el coste |

Orden recomendado: **1 → 2 → 3 → 4** (unos 5 días, todo en CPU tras un volcado) y medir; **5 y 6** según lo que falte
(cobertura → 6; consistencia → 5); **7** solo en TV; **8** como respuesta al caso amateur.

**Respuesta a la decisión del encargo.**

- *Lecturas esporádicas → identidad por tracklet*: guardar la distribución, no el argmax; rechazar con p(null) y un
  umbral sobre la confianza acumulada; votar con sesgo a dos dígitos (un «7» es compatible con 7, 17, 27, 70-79: la
  propuesta de Constructor.tech de casar por un dígito, combinada con la plantilla, convierte la lectura parcial en
  evidencia para los dorsales de la plantilla que contienen ese dígito [prop]); enmascarar con la plantilla.
- *Tracklet → jugador*: partir por conflicto, fusionar por (equipo, dorsal) con física, luego ReID a corto plazo, y
  cerrar con una asignación global con exclusión. La identidad final es un hueco (equipo, dorsal) de la plantilla, o
  (equipo, portero).
- *Sin dorsal legible (amateur, planos lejanos)*: no hay método automático con cifras. Opciones realistas: dorsal leído
  en los pocos momentos legibles + propagación por track y ReID de corto plazo; plantilla dada por el usuario; unas
  pocas etiquetas por jugador; y entregar las estadísticas con «jugador desconocido» explícito antes que con un dorsal
  inventado (Hudl y Veo hacen exactamente eso).

---

## 4. Huecos y dudas

- **Cobertura por tracklet en nuestras condiciones**: ninguna fuente da la fracción de tracklets con algún fotograma
  legible para tracklets cortos (5-7 s) de un tracker real. Las cifras publicadas son de tracklets GT de ~19 s. Hay que
  medirlo (candidatos 1-2).
- **Fracción de tracklets −1 en SoccerNet-Jersey**: buscada en el README, en el informe del reto, en Koshkina, Balaji y
  Grad; no aparece. Grad da exactitud separada visible / invisible pero no los recuentos.
- **Tamaños de los splits de SoccerNet-Jersey**: contradicción entre el informe y el README (challenge 1.211) y
  Koshkina / Balaji (test 1.211, challenge 1.426).
- **Exactitud de la cabeza de dorsal de SoccerMaster cuando el dorsal es visible**: no publicada (el 80,0 incluye null).
  Tampoco su calibración.
- **Exactitud de atribución en PCBAS** separada de la detección del evento: no publicada por nadie.
- **Métricas de identidad del pipeline de Footovision**: «FIFA EPTS certified» certifica posiciones, no dorsales; no hay
  cifra de identidad ni constancia de revisión humana. Nuestra exactitud contra FOOTPASS tiene ese techo desconocido.
- **OCR de rótulos de alineación**: no se halló ningún trabajo con cifras para sacar la plantilla del propio vídeo. El
  derivado MatchTime con `lineup` y `shirt_number` solo se vio en el buscador [S].
- **Aprendizaje activo para identidad** (qué tracklet preguntar) en deporte: no hallado; Maglo 2022 lo deja como
  trabajo futuro.
- **Trace, Pixellot, Spiideo**: sin documentación pública hallada sobre cómo identifican. Hudl y Balltime solo por
  fuentes secundarias.
- **KIST-GSR 2025** (LLaMA-3.2-Vision): sin artículo ni código; solo el resumen del informe.
- **Gerke 2017** (0,69 → 0,82): solo resumen de agregador; no se abrió el artículo.
- **Lin et al. 2406.01033** (orientación): sin versión HTML; cifras no leídas. **Arora y Afoud** («Jersey Number
  Recognition in Broadcast Soccer Video», PDF personal): visto solo en buscador, sin fecha ni venue.
- **Native Association**: dice publicar checkpoint y receta; URL no verificada. Su test es multideporte por fotograma,
  no por tracklet.
- **Licencias ausentes**: SoccerMaster, sports-SUSHI, sn-jersey y SoccerCPD no tienen fichero LICENSE en la rama
  principal (comprobado por `raw.githubusercontent.com`; la API de GitHub agotó su cuota a mitad de sesión).
- **Barrido de arXiv**: la API devolvió 429 de forma intermitente (IP compartida); se completaron 15 consultas con
  respuesta válida (`ti:jersey` no devuelve ningún título posterior a 2024-06; `roster OR lineup` + jersey, nada
  desde 2024) y quedó sin respuesta una de identidad a largo plazo. La
  búsqueda web de arxiv.org también dio 429. OpenAlex no devolvió resultados para «jersey number recognition» desde
  2025.
- Comparabilidad: las cifras de test y de challenge de SoccerNet-Jersey no son intercambiables (Koshkina pierde 8
  puntos de uno a otro; Grad, 3); GS-HOTA mezcla localización e identidad y no aísla el dorsal; la exactitud por
  detección de SoccerMaster no es comparable con la de tracklet.

---

## 5. Fuentes

Dorsal

- Koshkina y Elder, «A General Framework for Jersey Number Recognition in Sports Video», CVPRW 2024: https://arxiv.org/html/2405.13896v1 · código https://github.com/mkoshkina/jersey-number-pipeline
- Balaji et al., «Jersey Number Recognition using Keyframe Identification from Low-Resolution Broadcast Videos», MMSports 2023: https://ar5iv.labs.arxiv.org/html/2309.06285
- Grad, «Single-Stage Uncertainty-Aware Jersey Number Recognition in Soccer», CVPRW 2025: https://openaccess.thecvf.com/content/CVPR2025W/CVSPORTS/papers/Grad_Single-Stage_Uncertainty-Aware_Jersey_Number_Recognition_in_Soccer_CVPRW_2025_paper.pdf · https://lukaszgrad.github.io/jnr/ · https://github.com/lukaszgrad/uncertainty-jnr
- SoccerNet 2023 Challenges Results (reto de dorsal, §8): https://arxiv.org/html/2309.06006
- SoccerNet Jersey Number, kit: https://github.com/SoccerNet/sn-jersey
- Lin et al., «Generalized Jersey Number Recognition Using Multi-task Learning With Orientation-guided Weight Refinement»: https://arxiv.org/abs/2406.01033
- Balaji et al., «Domain-Guided Masked Autoencoders for Unique Player Identification»: https://arxiv.org/abs/2403.11328
- PARSeq: https://github.com/baudm/parseq

GSR, tracking con dorsal e identidad

- Somers et al., «SoccerNet Game State Reconstruction», CVPRW 2024: https://arxiv.org/html/2404.11335v1 · https://github.com/SoccerNet/sn-gamestate
- SoccerNet 2024 Challenges Results: https://arxiv.org/html/2409.10587
- SoccerNet 2025 Challenges Results: https://arxiv.org/html/2508.19182
- Golovkin et al. (Constructor.tech), «From Broadcast to Minimap», CVPRW 2025: https://arxiv.org/html/2504.06357v1
- Koshkina y Elder, «Towards long-term player tracking with graph hierarchies and domain-specific features» (SportsSUSHI), WACVW 2025: https://arxiv.org/html/2502.21242v1 · https://github.com/mkoshkina/sports-SUSHI
- Yang et al., «SoccerMaster: A Vision Foundation Model for Soccer Understanding», CVPR 2026: https://arxiv.org/html/2512.11016v1 · https://github.com/haolinyang-hlyang/SoccerMaster · README local `Soccer_Master/README.md`
- Vats et al., «Player Tracking and Identification in Ice Hockey»: https://ar5iv.labs.arxiv.org/html/2110.03090
- Lu et al., «Learning to Track and Identify Players from Broadcast Sports Videos», TPAMI 2013: https://www.cs.ubc.ca/~murphyk/Papers/weilwun-pami12.pdf
- Gerke et al., «Soccer player recognition using spatial constellation features and jersey number recognition», CVIU 2017: https://doi.org/10.1016/j.cviu.2017.04.010
- Maglo et al., «Efficient tracking of team sport players with few game-specific annotations», CVPRW 2022: https://arxiv.org/html/2204.04049v1
- Maglo et al., «Individual Locating of Soccer Players from a Single Moving View», Sensors 2023: https://doi.org/10.3390/s23187938
- «PlayerTV: Advanced Player Tracking and Identification for Automatic Soccer Highlight Clips»: https://arxiv.org/html/2407.16076v1
- «Beyond a Single Crop: In-Context Adaptation for Player Re-Identification» (ContextReID): https://arxiv.org/abs/2610.13259
- Yamada et al., «TrackID3x3»: https://arxiv.org/abs/2503.18282

FOOTPASS / PCBAS

- Ochin et al., «FOOTPASS», CVIU 2026: https://arxiv.org/html/2511.16183 · https://github.com/JeremieOchin/FOOTPASS
- Ochin et al., «Beyond Pixels: Leveraging the Language of Soccer to Improve Spatio-Temporal Action Detection in Broadcast Videos» (DST): https://arxiv.org/html/2505.09455v1
- SoccerNet 2026 Challenges Results: https://arxiv.org/abs/2607.07320 (copia local `docs/estado_del_arte/papers/SoccerNet-2026-results-2607.07320v1.md`)
- PAVE: copia local `docs/estado_del_arte/papers/PAVE-2606.28389v1.md`; valoración en `docs/estado_del_arte/pave_valoracion.md`
- Rawat, «SoccerNet 2026 PCBAS: Retraining and Post-Processing Extensions to the FOOTPASS Baselines»: https://arxiv.org/html/2606.09679v1

Roles y formaciones

- Kim et al., «SoccerCPD», KDD 2022: https://arxiv.org/abs/2206.10926 · https://github.com/pientist/soccercpd
- Baouan, «Statistical analysis of team formation and player roles in football»: https://arxiv.org/abs/2502.03342
- Choi, «Training-Free Off-Screen Player Imputation for Broadcast-Based Spatial Football Analytics»: https://arxiv.org/abs/2607.11548

VLM y amateur

- «Prompt, Probe, Train, or Annotate? Single-camera sports video understanding in amateur settings»: https://arxiv.org/html/2609.28049v1
- «Native Association: Confidence-Aware Human Perception in the Wild with a Foundation VLM»: https://arxiv.org/html/2609.33450v1
- «Towards Comprehensive Basketball Understanding»: https://arxiv.org/html/2608.23435
- «CourtNet: From Basketball Broadcast to Tactic Recognition»: https://arxiv.org/abs/2612.25695
- «AI Driven Soccer Analysis Using Computer Vision»: https://arxiv.org/abs/2604.08722

Productos

- Veo, «How to get the best results with Veo Analytics 2»: https://support.veo.com/hc/en-us/articles/49272029444241
- Veo, «Veo Player Moments: how to track and follow players»: https://support.veo.com/hc/en-us/articles/27698176364817
- Veo, «How to fix a Match Event assigned to the wrong player»: https://support.veo.com/hc/en-us/articles/49504411443857
- Veo, «How to set up your roster, lineup, and formation»: https://support.veo.com/hc/en-us/articles/22257664675217
- Hudl Assist (fútbol): https://www.hudl.com/products/assist/soccer
- SportsVisio, dorsal provisional: https://intercom.help/sportsvisio/en/articles/9875779-what-happens-if-there-s-a-player-in-my-roster-whose-number-i-don-t-know-yet
- MatchTime (derivado de SoccerNet-Caption con alineaciones): https://huggingface.co/datasets/im1-23/MatchTime
