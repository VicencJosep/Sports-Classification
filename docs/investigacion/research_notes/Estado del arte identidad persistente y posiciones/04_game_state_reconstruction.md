# 04 · Game State Reconstruction de punta a punta

Notas de investigación (2026-12-23). Ángulo: recetas completas detección → tracking → calibración → identidad, qué
componente explica el salto del baseline (GS-HOTA 22-29) al estado del arte (61-64) y qué hacen para sostener la
identidad. Complementa `docs/estado_del_arte/tracking.md` §1.3 y §3.3 (no se repite lo que ya está allí).

Marcas de evidencia: **[P]** leído en la fuente primaria en esta sesión (HTML de arXiv, PDF de CVF, README o código del
repositorio, ficha de Hugging Face); **[S]** visto solo en un buscador, un resumen o la tabla de otro artículo;
**[I]** inferencia mía a partir de lo leído (no lo dice ninguna fuente). Las estimaciones de días son mías.

---

## 1. Lo más importante

1. **SoccerNet convoca en 2027 «Long Form Game State Reconstruction»: una mitad entera (con el añadido) anotada de
   forma continua, misma métrica GS-HOTA, plazo 25-04-2027.** El baseline oficial es Broadcast2Pitch (ganador de 2025)
   adaptado a mitades enteras y publicado como cadena modular y reanudable. Es exactamente nuestra línea y trae código
   de referencia. [P] https://github.com/SoccerNet/sn-gsr-2027 · https://huggingface.co/datasets/SoccerNet/SN-GSR-2027
2. **La única medida publicada de GSR a longitud de partido dice que la exactitud se hunde: GS-HOTA medio 31,35 en los
   primeros 30 s frente a 12,25 en la mitad entera (20 mitades de SoccerTrack v2, factor 1,8-3,9), con AssA 18,24 y
   123-422 tracklets por mitad para 22-35 identidades.** La pérdida principal no es fragmentación sino *reutilización
   de identidades a través de huecos*. Reejecutando sobre prefijos: 47,59 a 1 min → 30,97 a 5 min → 18,09 en la mitad.
   [P] https://arxiv.org/html/2508.01802 (v2, 05-10-2026)
3. **Lo que explica el salto de 22 a 61-64 es, por este orden: reconocer bien los atributos (sobre todo el dorsal),
   calibrar mejor y detectar con un detector afinado; la asociación ya está en 78-85.** En Broadcast2Pitch, cambiar solo
   el bloque de identificación (PRTReID + EasyOCR + ResNet-18 → cabezas CLIP) lleva GS-HOTA de 18,11 a 60,13; pasar de
   homografía por puntos clave a líneas + círculo + puntos suma 10,3; el refinado de tracklets suma 3,0. [P]
   https://openaccess.thecvf.com/content/WACV2026/papers/Oo_Broadcast2Pitch_Game_State_Reconstruction_from_Unconstrained_Soccer_Videos_WACV_2026_paper.pdf
4. **El dorsal sigue siendo el cuello: con solo posición, Broadcast2Pitch tendría 79,52; al exigir rol 79,20; equipo
   73,58; dorsal 64,70; todo junto 61,48.** A longitud de mitad (SoccerTrack v2, mejor mitad de test): rol 97,92 %,
   equipo 76,17 %, dorsal 45,95 % de aciertos sobre pares emparejados. [P] (mismas dos fuentes)
5. **Todos los sistemas punteros sostienen la identidad con la misma receta offline de tres pasos: partir tracklets
   donde los atributos votados se contradicen, fusionar por dorsal + equipo sin solape temporal y con desplazamiento
   físicamente posible, y fusionar el resto por ReID bajo las mismas restricciones.** Constructor.tech dice reducir un
   90 % el número de tracklets. Hay tres implementaciones públicas (dos ya están en nuestro disco). [P]
   https://arxiv.org/html/2504.06357 · https://github.com/haolinyang-hlyang/SoccerMaster · https://github.com/SoccerNet/sn-gsr-2027
6. **SoccerMaster no da GSR completo como modelo: su 64,1 de GS-HOTA (test) es de SoccerFactory, una cadena TrackLab
   clásica (YOLOv8 afinado + StrongSORT + PRTReID + Qwen2.5-VL + SAM2 + PnL + fusión por dorsal y ReID).** El modelo
   fundacional aporta detección con rol y dorsal por fotograma (AP50 91,5; dorsal 79,7 %; rol 99,1 %), puntos y líneas
   de campo y una cabeza MOTIP (HOTA 59,1 en SoccerNet-Tracking, AssA 53,9, por debajo de YOLOv8 + PRTReID en
   asociación: 58,6). [P] https://arxiv.org/html/2512.11016
7. **Coste real a longitud de partido: unas 32 h por mitad el baseline 2027 (NVIDIA GB10, antes de sus optimizaciones) y
   unas 37 h por mitad la cadena TrackLab de SoccerTrack v2 en una GPU de 16 GB.** Nuestras 4,3-5,5 h por partido son
   del orden de 12 a 17 veces menos (64-74 h por partido frente a 4,3-5,5 h; hardware distinto, no es una comparación
   limpia) [I]; hay margen de cómputo para añadir un verificador de dorsal por tracklet.
   [P] https://github.com/SoccerNet/sn-gsr-2027/blob/main/baselines/README.md · https://arxiv.org/html/2508.01802
8. **Interpolar sin identidad segura empeora, también en la literatura:** en CourtNet (baloncesto, 541 clips) la
   interpolación lineal baja GS-HOTA de 61,58 a 59,86 y el completado aprendido solo sube a 62,47; con tracklets
   reconectados a mano el mismo completado sube 3,90 puntos (65,67 → 69,56). El trabajo de fatiga solo interpola huecos
   de 3 fotogramas o menos. Coincide con nuestra medida (interpolar 1-3 s cose identidades distintas). [P]
   https://arxiv.org/html/2612.25695 · https://arxiv.org/html/2604.05636
9. **Los tracklets y posiciones de FOOTPASS salen de una cadena comercial (Footovision, certificada FIFA EPTS), no de
   anotación manual, y las posiciones fuera de cámara están imputadas** (interpolación con límites de velocidad y
   aceleración más priors de rol). Su seguimiento usa justo lo que nos falta: la *lista de dorsales presentes en el
   partido*, perfiles de color por zona del cuerpo y priors de posición por rol, en varias pasadas. Sirve de referencia
   de identidad; como verdad de la posición fuera de cámara, solo con reservas. [P] https://arxiv.org/html/2511.16183
10. **Métricas físicas derivadas de GSR: fiables solo para los jugadores bien seguidos.** Sobre el test de SN-GSR con
    Broadcast2Pitch, el 30 % más fiable da MAE de velocidad 0,234 m/s (r = 0,975) y el 30 % menos fiable 1,078 m/s
    (r = 0,489); un estudio con tres proveedores comerciales y TRACAB mide sesgos de distancia total de −21,8 % a +24,3 %.
    [P] https://arxiv.org/html/2604.05636 · https://arxiv.org/abs/2508.19477

---

## 2. Respuestas al encargo

### 2.1 Resultados de los retos (pregunta 1)

GS-HOTA: HOTA con similitud `LocSim × IdSim`; `LocSim = exp(ln 0,05 · d² / τ²)` con τ = 5 m e `IdSim = 1` solo si rol,
equipo y dorsal coinciden. Un atributo mal convierte la detección en falso positivo y falso negativo. [P] 2508.19182 §5.2

**2024 (primera edición; split *challenge*; 16 equipos, 34 envíos)** [P] https://arxiv.org/html/2409.10587

| Puesto | Equipo | GS-HOTA | GS-DetA | GS-AssA |
|---|---|---|---|---|
| 1 | Constructor.tech | 63,81 | 49,52 | 82,23 |
| 2 | UPCxMobius | 43,15 | 30,46 | 61,16 |
| 3 | JAM | 34,40 | 19,38 | 61,08 |
| 4 | XJTU_MM (JNR) | 33,57 | 20,44 | 55,16 |
| 5 | VIPLab | 29,82 | 16,16 | 55,03 |
| — | Baseline | 23,36 | 9,80 | 55,69 |
| 14 | playbox x NUSG | 21,26 | 7,55 | 59,90 |

**2025 (segunda edición; split *challenge*; 14 equipos, 66 envíos)** [P] https://arxiv.org/html/2508.19182

| Puesto | Equipo | GS-HOTA | GS-DetA | GS-AssA |
|---|---|---|---|---|
| 1 | KIST-GSR (Broadcast2Pitch) | 63,90 | 51,36 | 79,55 |
| 2 | Constructor.Tech | 63,81 | 49,52 | 82,23 |
| 3 | lianyou | 62,76 | 46,17 | 85,33 |
| 4 | Playbox & MIXI | 61,64 | 45,04 | 84,36 |
| 5 | tyler_durden | 57,08 | 41,52 | 78,48 |
| 6 | SJTU Multi-Modal Perception | 50,06 | 32,98 | 75,99 |
| 7 | eidos.ai | 46,24 | 31,06 | 68,85 |
| 8 | UTokyo Football Lab | 40,13 | 21,33 | 75,51 |
| 9 | hjkim | 36,90 | 17,56 | 77,58 |
| — | Baseline (mejorado en 2024) | 29,01 | 13,71 | 61,41 |
| 13 | Lab. for Biosignal Processing (HTWK Leipzig) | 28,45 | 13,50 | 59,99 |

**Sobre el split *test* (49 clips), no comparable con el *challenge*** [P salvo indicación]

| Sistema | GS-HOTA | GS-DetA | GS-AssA | IDF1 | Fuente |
|---|---|---|---|---|---|
| Baseline TrackLab | 22,26 | 10,67 | 46,46 | — | tabla 2 de Broadcast2Pitch; 22,26 también en 2404.11335 |
| Constructor.tech (Golovkin) | 55,82 | 41,67 | 74,86 | — | [S] tabla 2 de Broadcast2Pitch; el artículo de Golovkin no da cifra de test |
| Playbox & MIXI | 58,1 | 41,3 | 81,6 | — | [S] tabla 1 de SoccerMaster |
| «Metrica-Sports» | 58,2 | 44,4 | 76,2 | — | [S] tabla 1 de SoccerMaster; no figura en el informe de 2025 |
| Broadcast2Pitch (KIST) | 61,48 | 48,47 | 78,00 | 64,20 | WACV 2026, tabla 2 |
| SoccerFactory (SoccerMaster) | 64,1 | 51,5 | 79,9 | — | 2512.11016, tabla 1 |

- Los informes de los retos **no publican LocA ni exactitud de dorsal, equipo o rol**: solo GS-HOTA, DetA y AssA [P].
  Los desgloses por atributo que existen están en §2.3.
- Lectura: los cuatro primeros de 2025 tienen AssA 79,55-85,33 y DetA 45,04-51,36. En GSR, DetA absorbe los errores de
  posición en el campo y de atributos, así que el techo es localización + dorsal, no asociación (en clips de 30 s).
- **2026: no hubo GSR ni tracking.** Tareas: Ball Action Anticipation, Player-Centric Ball Action Spotting (PCBAS, sobre
  FOOTPASS: acción + equipo + dorsal del autor, con los tracklets y el estado de juego ya dados), Novel View Synthesis,
  Spiideo SynLoc (localización métrica por fotograma, mejor mAP-LocSim 97,67) y VQA. El informe señala que en PCBAS el
  progreso exige «manejar mejor los huecos de los tracklets y mantener la identidad a través de oclusiones». [P]
  `docs/estado_del_arte/papers/SoccerNet-2026-results-2607.07320v1.md`
- **2027: Long Form GSR.** Una mitad entera como único conjunto *challenge* (`challenge.zip`, 74 003 ficheros,
  49,4 GB, unos 49 min a 25 fps [I]); train, valid y test son los de SN-GSR-2025 sin cambios; ranking por GS-HOTA con el
  evaluador del paquete `SoccerNet`; un envío al día; plazo 25-04-2027; responsables Anthony Cioppa y Cedric Gavage;
  clasificación en Codabench (competición 18628). Reglas relevantes: se pueden usar todos los fotogramas de la mitad
  en cualquier orden (offline); **prohibido usar metadatos del partido (alineaciones, plantillas, descripción de
  equipaciones) y la otra mitad del mismo partido**; prohibidos datos privados y anotación manual adicional; hay que
  entregar código, pesos e informe con el cómputo por mitad. Acceso con NDA de SoccerNet. [P]
  https://github.com/SoccerNet/sn-gsr-2027/blob/main/RULES.md

### 2.2 La cadena de cada sistema (pregunta 2)

| Pieza | Baseline TrackLab (2024) | Constructor.tech (2024) | Broadcast2Pitch / KIST (2025) | Playbox & MIXI (2025) | lianyou (2025) | SoccerFactory (SoccerMaster) | Baseline Long Form 2027 |
|---|---|---|---|---|---|---|---|
| Detector | YOLOv8 sin afinar | YOLOv5 afinado (66k imágenes propias), 1920×1080 | YOLOX entrenado en SoccerNet-Tracking | RF-DETR | YOLOv12 | YOLOv8x6 afinado | YOLOX (pesos de KIST), 800×1440 |
| Tracker online | StrongSORT | DeepSORT **en coordenadas de campo**, con restricciones de orientación y equipo | Deep-EIoU + OSNet | BoT-SORT | IOF-Tracker + flujo Farneback en el Kalman | StrongSORT | Deep-EIoU, `TRACK_BUFFER` 60 |
| ReID | PRTReID | ResNet-50 propio (280k recortes, 370 jugadores) | OSNet entrenado en SportsMOT | CLIP-ReID | CLIP-ReIdent, umbral coseno 0,5 | PRTReID | OSNet (`sports_model`) |
| Calibración | TVCalib (o NBJW / PnLCalib desde 07-2024) | SegFormer que regresa 7 parámetros de cámara + refinado con 74 puntos clave por fuerza bruta | EfficientNetV2-S + U-Net con atención: 97 puntos y 18 líneas; optimización LM conjunta de líneas, círculo y puntos | BroadTrack propagado por flujo óptico desde varios fotogramas estables | RT-DETR propio (27 líneas × 16 puntos) + corrección radial + PnLCalib; pan/tilt/roll/focal suavizados | detectores de puntos y líneas + módulo PnL (config pública: NBJW) | la de KIST, una pasada; `FRAME_STRIDE` opcional; fotograma inválido reutiliza la última H válida |
| Dorsal | MMOCR (DBNet + SAR) | ResNet modificado 32×32, dos cabezas (primer dígito 1-9 o ninguno; segundo 0-9), 70k recortes de la mitad superior de la caja | LLaMA-3.2-Vision con LoRA (o cabeza CLIP) | torso por ViTPose + PARSeq, rechazo gaussiano de atípicos | CLIP ViT-L/14 afinado | Qwen2.5-VL (72B o 7B) + filtro de legibilidad de Koshkina | CLIP por fotograma + **verificación por tracklet con Qwen3-VL-8B** |
| Equipo | K-Means (k = 2) sobre la media PRTReID del tracklet + lado por posición media | OSNet «TeamID» (111 equipaciones); 5 clústeres; lado por voto de fotogramas | color de camiseta del VLM, clústeres y posición media en x | — | K-Means | K-Means sobre media ReID del tracklet + posición | color (CLIP/Qwen) → equipo |
| Rol | cabeza PRTReID | por clúster y posición (porteros dentro del área) | VLM | heurística espacial + optimización voraz que penaliza configuraciones inválidas (dos porteros) | — | Qwen2.5-VL-7B | CLIP |
| Refinado offline | voto mayoritario por tracklet | partir por dorsal y equipo → fusionar por dorsal → fusionar por ReID → interpolar | IDATR (GTA-Link con atributos) + voto + filtros | GTA-Link + interpolación lineal + Savitzky-Golay | Transformer de 6 capas que agrega rasgos del tracklet | SAM2 → voto con filtro → fusión por dorsal → fusión por ReID → voto | IDATR indexado para una mitad + voto |

Fuentes [P]: 2404.11335 §6; 2504.06357 §3; PDF de WACV de Broadcast2Pitch §3-4; 2508.19182 apéndice 7.4 (Playbox & MIXI,
lianyou: solo el resumen de un párrafo, no hay informe técnico localizable); 2512.11016 §4.1 y
`gsr_step_3_example_accelerate.yaml`; `baselines/README.md` y `THIRD_PARTY_NOTICES.md` de sn-gsr-2027.

#### Cómo parten y fusionan tracklets

**Constructor.tech** (clips de 30 s) [P 2504.06357 §3.3]:
1. *Partir*: cada tracklet debe contener un único dorsal y un único equipo; donde no, se corta.
2. *Fusionar por dorsal*: mismo dorsal, mismo equipo, sin solape temporal y «físicamente factible» (la distancia entre
   el final de uno y el comienzo del otro debe poder recorrerse en el hueco). No publican la velocidad límite.
3. *Fusionar por ReID* los que quedan sin dorsal, con las mismas tres restricciones y dos comparaciones combinadas:
   coseno entre vectores medios, y máximo de la matriz N×M de similitudes por pares (el par más parecido).
4. *Interpolación lineal* de huecos al final. Resultado declarado: −90 % de tracklets. Sin ablación.
5. Mejora que dejan apuntada: como el dorsal sale en dos cabezas, relajar la fusión a «coincide un dígito» según la
   orientación del jugador.

**Broadcast2Pitch — IDATR** (ID-Aware Tracklet Refinement) [P PDF WACV §3.3 y `refine_tracklets.py`]:
- Deriva de GTA-Link (Sun et al., ACCV 2024, MIT), pero **parte por atributos, no por ReID**: corta el tracklet donde
  hay un hueco de más de τ_gap = 25 fotogramas y solo mantiene el corte si el voto mayoritario de rol, dorsal o color
  difiere entre los dos trozos. Motivo que dan: partir por ReID genera cortes falsos en oclusiones.
- Fusión jerárquica aglomerativa: distancia = media de los cosenos por pares entre los rasgos OSNet de ambos tracklets;
  se pone a 1 (imposible) si hay solape temporal o difieren rol, equipo o dorsal votados; umbral τ_cos = 0,4.
- Restricción espacial: |Δx| y |Δy| en **píxeles de imagen** entre la salida de un trozo y la entrada del siguiente,
  menor que una fracción del rango observado (0,8 en el artículo; `SPATIAL_FACTOR: 1` en el baseline 2027, es decir,
  prácticamente desactivada [I, leído en `baseline.yaml` y en `get_spatial_constraints`]). **No usa coordenadas de
  campo ni tiempo transcurrido.**
- Después: voto mayoritario por tracklet de dorsal, rol y equipo; se descartan tracklets de menos de 20 detecciones y
  detecciones fuera del campo.
- En el voto, el dorsal «100» es el centinela de «no legible» y se excluye salvo que sea lo único que hay.

**SoccerFactory** [P código en `codes/sn-gamestate/sn_gamestate/`, que ya tenemos en `Soccer_Master/sn-gamestate/`]:
- `tracklet_agg/majority_vote_filter_api.py`: antes de votar el dorsal elimina las lecturas que no coinciden con al
  menos una vecina en una ventana de 3 detecciones; luego voto ponderado por confianza.
- `concat_tracklets_by_jn`: agrupa los tracklets por su dorsal más frecuente y los fusiona **solo si ningún par del
  grupo se solapa en el tiempo**. No comprueba equipo ni distancia: válido en 30 s, peligroso en un partido [I].
- `concat_tracklets_by_reid`: aglomerativo voraz sobre el embedding medio del tracklet; fusiona el par más cercano si la
  distancia coseno es menor que 0,05 (0,1 en la config acelerada) y no hay solape; el embedding fusionado es la media
  ponderada por número de fotogramas.
- Orden de la cadena: reid → pitch → calibration → legibility → jersey_and_role → remove_outside → tracklet_agg →
  concat_by_jn → concat_by_reid → tracklet_agg → team → team_side.

**Playbox & MIXI y SoccerTrack v2**: BoT-SORT + GTA-Link tal cual (partir por DBSCAN de ReID, fusionar por coseno medio)
+ interpolación lineal + Savitzky-Golay [P 2508.19182; 2508.01802 §4.7]. Es la cadena que en mitades enteras da AssA 18.

**CourtNet (baloncesto, trasladable)** [P 2612.25695 ap. B]: el tracker (McByte++) **se reinicia en cada corte de plano**
y tras cada intervalo sin vista de pista; por tracklet, Qwen3.5-9B lee color y dorsal de hasta 10 recortes muestreados
uniformemente, con los dos colores de equipo dados a mano; se unen los tracklets con el mismo color y dorsal conocido,
también a través de los huecos sin vista; los restantes solo si todos los pares cruzados tienen el mismo color, dorsales
compatibles, ningún fotograma común y coseno OSNet ≥ 0,9.

#### Cómo votan dorsal, equipo y rol

| Sistema | Dorsal por tracklet | Equipo | Rol |
|---|---|---|---|
| Baseline | mayoría simple de MMOCR | K-Means sobre media del tracklet | mayoría |
| Constructor.tech | (implícito en el partido de tracklets) | mínima distancia coseno a 5 clústeres estimados con jugadores a < 30 m del centro; izquierda/derecha por **voto de fotogramas** de la x media (más robusto que la media global en clips cortos) | clúster de árbitros; porteros = clúster aparte dentro del área |
| Broadcast2Pitch | mayoría de lecturas del VLM | mayoría; color → equipo | mayoría |
| SoccerFactory | filtro de legibilidad (ResNet-34 de Koshkina, < 0,5 → nulo) + filtro de 3 consecutivas + voto por confianza | K-Means | voto por confianza |
| Baseline 2027 | muestreo **dicotómico** de recortes (centro, cuartos, octavos…), parada en cuanto un par (dorsal, color) reúne `MIN_AGREEMENT` = 3 votos; si no, el más votado tras `MAX_ATTEMPTS` = 96; el prompt obliga a devolver «100,Unknown» ante vista lateral o dígito tapado («Do NOT guess») | color verificado → equipo | CLIP + mayoría |
| eidos.ai (7.º, 2025) | Qwen2-VL con *function calling*: ve una rejilla con la secuencia de recortes y puede pedir «zoom» a rangos de fotogramas hasta estar seguro | — | también por VLM |
| hjkim (9.º, 2025) | restricción de unicidad: como mucho 24 identidades (22 + 2 árbitros) | — | — |

#### Cómo usan las coordenadas del campo en la asociación

- **Constructor.tech**: el único que sigue directamente en el campo. DeepSORT con estado en metros, puerta por
  orientación (4 clases; impide giros de 180° en un fotograma) y por embedding de equipo; fusiones con factibilidad
  física en metros. [P]
- **Broadcast2Pitch**: el campo solo entra para el lado del equipo y para descartar detecciones fuera del terreno. [P]
- **SoccerFactory**: campo para el equipo (clustering sobre ReID + posición) y `remove_outside`. [P]
- **Footovision (FOOTPASS)**: varias pasadas con equipo, dorsales reconocidos, **plantilla de dorsales del partido**,
  color por zonas del cuerpo, similitud profunda, IoU y distancia entre fotogramas y **priors estadísticos de posición
  y rol**. Sin código ni detalle. [P 2511.16183]
- Nadie publica una ablación de «seguir en el campo frente a seguir en la imagen» en GSR (buscado, no hallado).

#### Cómo filtran las calibraciones malas

| Sistema | Mecanismo | Cifra |
|---|---|---|
| Constructor.tech | Savitzky-Golay sobre los parámetros de cámara, con corrección máxima de ±2° y ±2 m y retardo de 15 fotogramas; en el refinado descarta puntos clave que se salen de su recta | sin ablación [P] |
| playbox x NUSG (2024) | **roll como indicador de error** (una cámara de TV no debe tener roll) + filtrado temporal; arreglo de un error de TVCalib que excluía el círculo central | +4 % en test, no superó al baseline en challenge [P] |
| HTWK Leipzig (13.º, 2025) | fotogramas fiables = IoU alto entre la segmentación U-Net del campo y la proyectada con la H de NBJW; desde ellos propaga puntos por Lucas-Kanade y reestima H con RANSAC | hasta +4 % en GS-HOTA y LocSim sobre NBJW [P] |
| Playbox & MIXI | BroadTrack inicializado en varios fotogramas estables y propagado por flujo óptico | — [P] |
| lianyou | cámara reducida a [pan, tilt, roll, focal] con posición fija y suavizado temporal | — [P] |
| Broadcast2Pitch | sin filtro temporal: LM conjunta por fotograma, inicializada con DLT (≥ 4 puntos) o identidad; puntos clave solo como respaldo si faltan líneas; CR 100 % | JaC5 69,38 en el test de GSR [P] |
| Baseline 2027 | fotograma inválido reutiliza la última H válida (relleno hacia atrás al comienzo) | — [P] |
| SoccerTrack v2 | el evaluador oficial aborta con coordenadas no finitas (hasta el 0,78 % de las predicciones en una mitad, cerca del horizonte); su evaluador las descarta y las cuenta | [P] |

Nuestra receta (anclas fiables + propagación por flujo) es la misma familia que HTWK y Playbox & MIXI. Lo que no
tenemos y ellos sí: un criterio de fiabilidad independiente de los puntos clave (IoU de máscara de campo, roll, salto
máximo de parámetros entre fotogramas).

### 2.3 Ablaciones publicadas (pregunta 3)

**(a) Baseline con oráculos** — test, se sustituye todo por la verdad salvo el módulo indicado y los que dependen de él
[P 2404.11335, tabla 2]:

| Módulo real (resto oráculo) | GS-HOTA | FPS (A100) |
|---|---|---|
| Lado del equipo | 92,00 | 1,5K |
| ReID PRTReID (+ tracking, rol, equipo) | 87,42 | 14,5 |
| Dorsal MMOCR | 56,75 | 3,8 |
| Calibración TVCalib | 51,39 | 7,6 |
| Localización de campo TVCalib | 49,99 | 2,9 |
| Detector YOLOv8 (+ casi todo) | 35,28 | 16,5 |
| Baseline completo | 22,26 | 1,1 |

Y quitando atributos de la métrica [P tabla 1]: HOTA en imagen 57,64 → con posición en campo 42,65 → + rol 40,76 →
+ equipo 37,03 → + dorsal 25,65 (por separado) → todo 22,26. El artículo ordena las dificultades: dorsal, localización
en el campo, equipo, rol.

**(b) Broadcast2Pitch** — test [P tablas 4, 5 y 7]:

| Configuración | GS-HOTA | GS-DetA | GS-AssA | IDF1 |
|---|---|---|---|---|
| H solo con puntos clave (DLT + RANSAC) | 48,23 | 34,77 | 66,91 | 51,68 |
| H solo con líneas + círculo (LM) | 56,39 | 42,77 | 74,40 | 61,31 |
| H con líneas + círculo + puntos | 58,51 | 44,63 | 76,72 | 61,57 |
| + IDATR | **61,48** | 48,47 | 78,00 | 64,20 |
| Identificación: PRTReID + EasyOCR + ResNet-18 | 18,11 | 6,54 | 50,14 | 10,62 |
| Identificación: CLIP con cabezas | 60,13 | 46,88 | 77,15 | 62,20 |
| Identificación: LLaMA-3.2-Vision | 61,48 | 48,47 | 78,00 | 64,20 |

| Atributos exigidos en la métrica | GS-HOTA | GS-DetA | GS-AssA | IDF1 |
|---|---|---|---|---|
| solo posición | 79,52 | 85,97 | 73,60 | 83,40 |
| + rol | 79,20 | 85,18 | 73,68 | 83,14 |
| + equipo | 73,58 | 74,46 | 72,77 | 76,97 |
| + equipo, sin SNGS-126/131/197 (mal anotadas) | 77,39 | 81,35 | 73,66 | 81,17 |
| + dorsal | 64,70 | 53,96 | 77,59 | 68,97 |
| todo | 61,48 | 48,47 | 78,00 | 64,20 |

Calibración en el test de GSR [P tabla 3; las tres primeras filas las toman del artículo de BroadTrack]:

| Método | JaC5 | JaC10 | MRE (px) | MedRE | CR % |
|---|---|---|---|---|---|
| TVCalib | 19,88 | 50,42 | 12,40 | — | 99,93 |
| NBJW | 37,14 | 68,24 | 10,28 | — | 93,67 |
| BroadTrack | 56,88 | 79,79 | 5,02 | 2,37 | 100 |
| Oo et al. (previo de KIST) | 40,44 | 68,34 | 9,36 | 3,70 | 99,98 |
| Broadcast2Pitch | 69,38 | 92,84 | 4,47 | 2,21 | 100 |

No incluyen PnLCalib en esa tabla: **no hay comparación directa Broadcast2Pitch frente a PnLCalib** (hueco).

**(c) SoccerTrack v2 a longitud de mitad** — M7, primera mitad (la mejor del test) [P 2508.01802, tabla 4]:

| Configuración | GS-HOTA | DetA | AssA | Coste marginal |
|---|---|---|---|---|
| geometría y asociación (atributos desactivados) | 26,04 | 51,21 | 13,41 | techo |
| + rol | 25,64 | 49,36 | 13,48 | −0,40 |
| + rol, equipo | 22,36 | 35,12 | 14,37 | −3,27 |
| + rol, equipo, dorsal (oficial) | 18,09 | 14,67 | 22,32 | −4,27 |

Con detección perfecta el techo subiría a 36,6; **con asociación perfecta, a 71,6**. De 345 tracklets predichos para 23
identidades, quitar todos los de menos de 100 detecciones deja 65 y cambia GS-HOTA en 0,01; 41 de los 154 tracklets
con al menos 10 detecciones abarcan más del triple de fotogramas de los que contienen: identidades reutilizadas a
través de huecos. Ejecutar sobre un clip de 30 s en lugar de recortar la predicción de la mitad gana unos 8 puntos
(31,35 frente a 23,21), casi todo en atributos (se asignan por tracklet y por clustering sobre toda la secuencia).

**Síntesis: qué pieza aporta más**

| Pieza | Evidencia | Tamaño del efecto en GS-HOTA |
|---|---|---|
| Reconocedor de atributos (dorsal sobre todo) | (b) 18,11 → 60,13; (a) dorsal es el oráculo más caro tras el detector | decenas de puntos en 30 s |
| Calibración | (b) 48,23 → 58,51; (a) 51,39 con todo lo demás perfecto | ~10 |
| Detector afinado al fútbol | (a) 35,28; informes 2024 y 2025: «estándar» | no aislado en los sistemas punteros |
| Refinado offline de tracklets | (b) +2,97; Constructor: −90 % de tracklets | ~3 en 30 s; **dominante en 45 min** (c) |
| Modelo de dorsal más grande (VLM frente a CLIP) | (b) 60,13 → 61,48 | ~1,3 |

En clips de 30 s la identidad se sostiene casi sola (AssA ~80). A longitud de mitad se invierte: la asociación pasa a
ser el factor limitante (c). Nuestro banco (122-153 fragmentos por jugador y mitad, 9-13 cambios por minuto) está en
ese segundo régimen. [I]

### 2.4 Código, pesos, licencias, hardware y tiempo (pregunta 4)

| Sistema | Código | Licencia | Pesos | Último push | Hardware y tiempo declarados |
|---|---|---|---|---|---|
| sn-gamestate (baseline) | https://github.com/SoccerNet/sn-gamestate | GPL-3.0 | se descargan solos; estados del tracker en Zenodo | 2026-05-02 | A100: 1,1 FPS en conjunto, **11 min por clip de 30 s** |
| TrackLab | https://github.com/TrackingLaboratory/tracklab | MIT | — | 2026-05-01 | — |
| sn-trackeval (GS-HOTA) | https://github.com/SoccerNet/sn-trackeval | MIT (según avisos de sn-gsr-2027) | — | no consultado | — |
| Constructor.tech | **no publicado** (ni el artículo ni la búsqueda dan repositorio) | — | — | — | entrenado en A100 40 GB; seguimiento bruto hasta **80 FPS en una RTX 3080 Ti de portátil** (DeepStream + TensorRT FP16); datos de entrenamiento propios |
| Broadcast2Pitch | https://github.com/yinmayoo185/SoccernetGSR | **sin fichero de licencia** | Google Drive (`download_properties.py`): YOLOX, OSNet, EfficientNet de campo, CLIP_Jersey, LoRA de LLaMA | 2026-06-02 | una RTX 4090; sin tiempos |
| Baseline Long Form 2027 | https://github.com/SoccerNet/sn-gsr-2027 | repositorio sin licencia global; componentes MIT / Apache-2.0; lo de KIST «reutilizado con permiso de los autores» | 4 checkpoints en el dataset con NDA; CLIP ViT-L/14 y Qwen3-VL-8B (Apache-2.0) del Hub | 2026-11-25 | **~32 h por mitad en NVIDIA GB10** antes de las optimizaciones de esa versión; Qwen3-VL-8B FP8 pide ≥ 16 GB y *compute capability* ≥ 8.9; 50 GB de fotogramas + 10 GB de salidas por mitad |
| SoccerMaster + SoccerFactory | https://github.com/haolinyang-hlyang/SoccerMaster | **sin licencia en GitHub**; pesos en HF `xleprime/SoccerMaster` con etiqueta Apache-2.0 | backbone, cabezas, `yolo_v8x6_finetuned.pt`; dataset SoccerFactory (7 000 clips, ~126 GB) en Dropbox | 2026-08-22 | preentrenamiento en 16 H800; inferencia sin tiempos; Qwen2.5-VL-72B recomendado para dorsal, 7B en la config acelerada |
| SoccerTrack v2 (baseline GSR a mitad entera) | https://github.com/AtomScott/SoccerTrack-v2 | MIT (código), CC BY 4.0 (datos) | — | 2026-10-05 | **~37 h por mitad en una GPU de 16 GB**; cuatro arreglos de escala documentados |
| GTA-Link | https://github.com/sjc042/gta-link | MIT | — | no consultado | — |
| Fatiga (2604.05636) | no enlazado en el artículo | — | — | — | — |
| CourtNet (2612.25695) | no enlazado en el artículo | — | — | — | — |
| Imputación fuera de cámara (2607.11548) | https://github.com/nowayfootball/offscreen-impute | MIT | sin entrenar | — | todo en CPU |

Todas las filas [P] (API de GitHub o fichero LICENSE leído), salvo las marcadas «no consultado» (la API de GitHub
agotó la cuota). Aviso del README de sn-gamestate: el 01-05-2026 se corrigió una **evaluación GS-HOTA rota** (TrackLab
1.3.24); cifras locales calculadas con versiones intermedias pueden no ser comparables. [P]

Los cuatro arreglos de escala de SoccerTrack v2 valen para cualquier cadena TrackLab que se pase a 45 min [P §4.8]:
fusión de resultados por lote cuadrática; comprobación de consistencia O(N²) sobre valores en vez de ids únicos; GTA
materializaba tensores n1×n2 en GPU (la media de cosenos por pares es exactamente el producto escalar de las medias de
embeddings unitarios); y memoria de arenas de glibc retenida entre etapas (`malloc_trim` periódico).

### 2.5 Limitaciones y partidos enteros (pregunta 5)

- **Todo SN-GSR se mide en 200 clips de 30 s** (57 train, 58 valid, 49 test, 36 challenge según Broadcast2Pitch [P];
  la web de SoccerNet dice 57 / 59 / 50 [S]: discrepancia menor sin resolver). El dorsal se anota a nivel de tracklet:
  si se ve en un fotograma vale para toda la secuencia [P 2404.11335].
- **SoccerTrack v2** es la primera evaluación a 45-49 min (§2.3 c), pero en panorámica fija: nadie sale de plano. En TV
  se suman cortes, repeticiones y jugadores fuera de cuadro, así que sus cifras son una cota optimista del problema
  de asociación en TV [I].
- **Baseline Long Form 2027**: mantiene identidades en toda la mitad fusionando con IDATR sin límite de hueco; no hay
  cifra publicada de GS-HOTA del baseline en la mitad (no la da el README ni la página del reto; Codabench no se pudo
  leer). El código no trata repeticiones ni cortes de plano: ninguna mención en `tracking.py`, `run_baseline.py`,
  `export.py` ni `refine_tracklets.py` [P, búsqueda de texto]. Orden de etapas: calibración → tracking → verificación
  de dorsal con Qwen → eliminar duplicados → tracklets → IDATR → proyección al campo → exportación; es decir, IDATR
  fusiona ya con el dorsal verificado.
- **FOOTPASS** excluye las repeticiones de la calibración; el 46,8 % de los saques de banda cae dentro de una repetición
  y el 20 % de los eventos no tiene caja del autor (9 % por repeticiones); interpola tracklets en huecos de menos de 50
  fotogramas para dar cobertura de cajas. [P 2511.16183]
- **CourtNet** reinicia el tracker en cada corte y reconecta por (color, dorsal): la única receta publicada que trata
  los cortes explícitamente. [P]
- **McByte++** (2608.15688, el tracker que usa CourtNet; sin entrenamiento: propagación de máscaras con EdgeTAM, CMC
  condicional y ReID online) [P]: en SoccerNet-Tracking 2022 test con detecciones oráculo, el ReID online sube HOTA de
  84,1 a 87,5 e IDF1 de 78,9 a 84,5, y GTA-Link encima llega a 88,6 / 87,2, a 10-15 FPS. Sigue midiéndose en clips de
  30 s; con umbral de similitud 0,6 ya fusiona jugadores distintos. Código anunciado en
  https://github.com/tstanczyk95/McBytePlusPlus (lo detalla el ángulo de tracking).
- **Fatiga (Towards Athlete Fatigue Assessment, 2604.05636)** [P]: sobre las trayectorias de Broadcast2Pitch en el test
  de SN-GSR (49 clips, 773 atletas; 578 de 746 predichos emparejados). Postproceso: interpolar solo huecos ≤ 3
  fotogramas (0,12 s), filtro de Kalman de velocidad constante (mejor correlación que Savitzky-Golay 9/2), velocidad
  por diferencia sobre una ventana de ±l_n muestras con l_n = 20 (1,64 s). Fiabilidad `R = r · 1/(1+MAE) · cobertura`.
  Top 30 %: 537 fotogramas visibles de media, velocidad r = 0,975, MAE 0,234; aceleración r = 0,896. Peor 30 %: 351
  fotogramas, r = 0,489, MAE 1,078. En la mitad de 45 min (liga suiza) solo hay resultado cualitativo, sin verdad:
  los perfiles aceleración-velocidad se calculan por separado para dos tramos de 23 min. Problemas que citan: ruido de
  trayectoria, errores de calibración, discontinuidades temporales, picos inflados en la segunda derivada, y que la
  verdad de velocidad sale de las mismas trayectorias anotadas (sesgo). Piden un banco público con GPS.
- **Validez frente a TRACAB** (Crang et al., 2508.19477; un partido del Mundial 2022, tres proveedores comerciales)
  [P resumen]: RMSE de posición 1,68-16,39 m; RMSE de velocidad 0,34-2,38 m/s; sesgo de distancia total del partido de
  −1 745 m (−21,8 %) a +1 945 m (+24,3 %); recomiendan la señal táctica; 720p y 1080p valen igual.
- **Bassek et al. 2025** (Science and Medicine in Football, 10.1080/24733938.2025.2533808) [S, resumen automático; no
  se pudo abrir]: con datos de tracking de TV algunas métricas tácticas son fiables y las físicas sufren por los datos
  que faltan.
- **Fuera de cámara** (lo cubre otro ángulo; solo lo que toca a GSR): en 2607.11548 una cadena GSR de componentes
  abiertos da GS-HOTA 35,2 en 11 secuencias del test, con cobertura de OCR de dorsal de un 45 %; ignorar a los ocultos
  infla el error de control de campo en zona oculta a 25,1-26,9 puntos y un voto de centroide anclado al rol lo
  reduce a 12,2-13,8. [P]

### 2.6 SoccerMaster (pregunta 6)

[P] https://arxiv.org/html/2512.11016 (Yang, Rao, Wu, Xie; CVPR 2026 oral)

- **Qué unifica**: un codificador (SigLIP 2 L/16 a 512 px con atención espacial y temporal) preentrenado de forma
  supervisada en (i) detección de atletas con rol y dorsal, (ii) puntos clave y líneas de campo, (iii) clasificación
  de eventos y (iv) alineación vídeo-comentario. Tareas aguas abajo con cabezas ligeras: calibración (PnL sobre sus
  puntos y líneas), MOT (cabeza tipo MOTIP: asociación como clasificación de un diccionario de ids) y generación de
  comentario.
- **Cifras del modelo** (codificador congelado + cabezas): detección AP50 91,5 / mAP 49,5; dorsal 79,7 %; rol 99,1 %;
  puntos clave 95,3 % de exactitud; líneas 95,7 %. Calibración a 512×512: FS 75,8 en SN22-test-center y 56,2 en
  SN23-test tras afinar, frente a 67,6 y 51,8 de PnLCalib **a esa misma resolución**; PnLCalib en su resolución nativa
  (960×540) da 78,6 y 60,9, es decir, SoccerMaster no supera a PnLCalib nativo. MOT en SoccerNet-Tracking: HOTA 59,1,
  DetA 65,2, AssA 53,9, IDF1 74,6, frente a YOLOv8 + PRTReID 59,8 / 61,1 / 58,6 / 74,5.
- **GSR**: el modelo **no** produce el estado de juego. El 64,1 (DetA 51,5, AssA 79,9; test) es de SoccerFactory, la
  cadena de anotación automática (§2.2), que no usa el modelo fundacional sino YOLOv8 afinado, StrongSORT, PRTReID,
  Qwen2.5-VL, SAM2 y calibración por puntos y líneas. Con ella anotan los clips de cámara principal de 500 partidos de
  SoccerNet-v2 (7 000 clips publicados). El dorsal de SN-GSR (por tracklet) lo convierten a etiqueta por fotograma
  con el filtro de legibilidad (< 0,5 → nulo).
- **Para nosotros**: ya usamos su cabeza de detección. Lo aprovechable que no usamos son los módulos de SoccerFactory
  que están en `Soccer_Master/sn-gamestate/sn_gamestate/` (`tracklet_agg`, `concat_tracklets_by_jn`,
  `concat_tracklets_by_reid`, `legibility`, `jersey_and_role`) y el Qwen2.5-VL-7B local. Faltan en disco el
  clasificador de legibilidad, PRTReID de su carpeta y el YOLO afinado [P, `ls` local].

---

## 3. Qué nos sirve y cómo

Ordenado por valor frente a coste. Todo lo marcado CPU se itera sobre rasgos volcados una vez (cajas, dorsal y rol por
fotograma, embedding OSNet, equipo, H y posición en campo).

### 3.1 Cosido offline de tracklets con restricciones de identidad (partir → fusionar por dorsal → fusionar por ReID)

- **Pieza que cambia**: etapa nueva después de BoT-SORT; no toca el tracker.
- **Receta propuesta** (combinación de Constructor.tech, IDATR y CourtNet) [I]:
  1. cortar tracklets en cada corte de plano y en huecos > 1 s; mantener el corte solo si el voto de dorsal, equipo o
     rol cambia entre trozos (IDATR);
  2. fusionar por (equipo, dorsal) sin solape temporal y, cuando haya H fiable en ambos extremos, con velocidad
     implícita por debajo de un máximo (Constructor.tech); sin H, no vetar;
  3. fusionar el resto por ReID con coseno de medias y máximo por pares, mismas restricciones, umbral conservador;
  4. **no interpolar** en este paso.
- **Datos**: los que ya volcamos. FOOTPASS da identidad (equipo + dorsal) por tracklet para medir.
- **Coste**: 3-4 días; CPU. Código de partida: los dos módulos `concat_*` ya en disco (90 líneas cada uno) e
  `idatr/refine_tracklets.py` de sn-gsr-2027 (GTA-Link, MIT).
- **Cómo medir**: fragmentos por jugador y mitad (122-153 hoy), cambios de identidad por minuto (9-13), pureza del
  tracklet (95-96 %, no debe bajar) y, nuevo, **fracción del tiempo visible de cada jugador asignada a su identidad
  correcta**.
- **Riesgo**: en un partido el dorsal mal leído crea identidades fantasma y la fusión por dorsal sin comprobar equipo ni
  distancia (como hace SoccerFactory) une jugadores distintos; SoccerTrack v2 muestra que GTA a 45 min reutiliza
  identidades a través de huecos (AssA 13-18).

### 3.2 Voto de dorsal por tracklet con filtro de consistencia y verificación selectiva

- **Pieza que cambia**: hoy el dorsal de SoccerMaster es por fotograma, sin voto.
- **Qué adoptar**: (a) filtro de 3 lecturas consecutivas + voto ponderado por confianza (SoccerFactory); (b) centinela
  «no legible» que nunca vota; (c) verificación por tracklet al estilo del baseline 2027 solo para tracklets largos
  sin acuerdo: muestreo dicotómico, parada con 3 coincidencias, prompt que prohíbe adivinar.
- **Datos**: FOOTPASS da el dorsal por tracklet → exactitud de dorsal por tracklet y por tiempo visible.
- **Coste**: (a) y (b) 1 día, CPU. (c) 2-3 días y GPU solo para unos pocos recortes por tracklet; Qwen2.5-VL-7B ya está
  en disco; Qwen3-VL-8B FP8 pide 16 GB justos (habría que descargar antes el modelo de Ollama).
- **Riesgo**: (c) multiplica el tiempo si se aplica a todos los tracklets (es lo que lleva el baseline 2027 a 32 h).
  Broadcast2Pitch mide que un VLM grande solo gana 1,35 puntos sobre una cabeza CLIP.

### 3.3 Plantilla cerrada de (equipo, dorsal) del propio partido

- **Idea**: acumular en todo el partido los pares (equipo, dorsal) con soporte alto, quedarse con ≤ 11 + suplentes por
  equipo y reasignar las lecturas raras al par válido más cercano (o a «desconocido»). Evidencia: Footovision usa «la
  lista de dorsales presentes en el partido» [P]; hjkim usa la unicidad de 24 identidades [P]. Ningún sistema GSR
  público lo implementa (en 30 s no hace falta) [I].
- **Coste**: 1-2 días, CPU. **Medición**: identidades distintas predichas por equipo frente a las reales; exactitud de
  dorsal por tracklet.
- **Riesgo**: en el reto 2027 no se pueden usar alineaciones externas (sí inferirla del vídeo). En producto sí.

### 3.4 Evaluador GS-HOTA con «atributos desactivados» sobre FOOTPASS y SoccerTrack v2

- **Qué**: exportar predicciones y referencia al JSON de SoccerNetGS y puntuar con `SoccerNet` + sn-trackeval; añadir
  la variante sin atributos de SoccerTrack v2 (separa geometría + asociación de dorsal/equipo/rol) y la puntuación
  sobre ventanas crecientes (30 s, 1, 2, 5, 10 min, mitad).
- **Coste**: 1-2 días, CPU. El evaluador de SoccerTrack v2 (MIT) ya tolera coordenadas no finitas y longitud de mitad.
- **Valor**: nos pone en la misma escala que el reto 2027 y que la tabla de SoccerTrack v2 (12,25 a mitad entera).
- **Riesgo**: en FOOTPASS la referencia es otra cadena automática y las posiciones ocultas son imputadas: puntuar
  solo fotogramas con caja.

### 3.5 Criterio de fiabilidad de H independiente de los puntos clave

- **Qué**: IoU entre máscara de césped/campo y la plantilla proyectada con H (HTWK), roll y salto máximo de parámetros
  entre fotogramas (playbox 2024, Constructor.tech: ±2°, ±2 m), para decidir anclas y cortar la propagación por flujo.
- **Coste**: 2-3 días; CPU salvo la máscara de campo (segmentación ligera o umbral de color).
- **Medición**: error de posición con H propagada (hoy mediana 1,1-2,6 m, p90 13-15 m) y % de fotogramas con H; en
  amateur, % de H válidas que son falsas (54 % hoy).
- **Riesgo**: en amateur el modelo de base calibra el 6-10 %; un filtro mejor reduce falsos pero no da cobertura.

### 3.6 Probar la calibración de Broadcast2Pitch frente a PnLCalib

- **Qué**: modelo de 97 puntos + líneas (EfficientNetV2-S, 384×384) y optimización LM conjunta de líneas, círculo y
  puntos. JaC5 69,38 en el test de GSR (BroadTrack 56,88) y +10 GS-HOTA sobre H por puntos.
- **Coste**: 2-3 días de integración; GPU por fotograma (entrada pequeña, barato). Sin reentrenar.
- **Medición**: nuestro error de posición en FOOTPASS (0,56-0,74 m de mediana con H del modelo) y cobertura (69-75 %).
- **Riesgo**: repositorio **sin licencia** y pesos en Google Drive o tras el NDA de SoccerNet; no hay comparación
  publicada con PnLCalib; entrenado solo con SN-GSR (cámara principal), sin garantía en amateur.

### 3.7 Postproceso cinemático del trabajo de fatiga + índice de fiabilidad por jugador

- **Qué**: Kalman de velocidad constante, derivada sobre ventana de ±0,8 s, interpolación solo ≤ 3 fotogramas, y
  publicar cada estadística con su cobertura (fracción de fotogramas vistos).
- **Coste**: 1 día, CPU. **Medición**: distancia y velocidad frente a las posiciones de FOOTPASS en tramos visibles.
- **Riesgo**: bajo; ya suavizamos. El valor está en el índice de fiabilidad para las estadísticas finales.

### 3.8 Ejecutar el baseline Long Form 2027 sobre una mitad de FOOTPASS como referencia externa

- **Coste**: 1-2 días de puesta en marcha + decenas de horas de GPU por mitad; requiere firmar el NDA para los pesos.
- **Valor**: medio. Da una cifra externa en nuestro banco y es el punto de partida si se decide ir al reto.
- **Riesgo**: ocupa la 4060 Ti compartida más de un día por mitad.

### Qué no adoptar

- SAM2 como refinador de tracking (paso 2 de SoccerFactory): GPU pesada y sin ablación de su aporte.
- VLM por recorte en todos los fotogramas (LLaMA-3.2-Vision de KIST, Qwen2.5-VL-72B): ganancia de 1-2 puntos.
- La cabeza MOTIP de SoccerMaster como tracker: AssA 53,9, por debajo de una cadena con PRTReID (58,6).
- GTA-Link sin restricciones de atributos a longitud de partido (§2.3 c).

---

## 4. Huecos y dudas

- **Barrido de arXiv**: la API devolvió 429 gran parte de la sesión (varios agentes desde la misma IP). Completadas 12
  consultas ordenadas por fecha («game state reconstruction» dos veces, «SoccerNet-GSR», «GS-HOTA», «game state» +
  soccer, broadcast + tracking + «jersey number», «player tracking» + broadcast, minimap, «full match» + tracking,
  «player identification» + broadcast, tracklet + soccer, SoccerNet + tracking + identity); falló una («tracking data» +
  broadcast). Complementado con las 80 citas de 2404.11335 en Semantic Scholar. La segunda y tercera búsqueda de
  Semantic Scholar y la API de GitHub agotaron cuota: fechas de último push de GTA-Link, sn-trackeval y
  offscreen-impute sin consultar.
- **Broadcast2Pitch++** (Hwang et al., Machine Vision and Applications 37(6), 20-08-2026, 10.1007/s00138-026-01895-w):
  confirmado título, autores y revista en Crossref [P metadatos]; Springer bloqueó el texto. No sé qué aporta la
  profundidad ni sus cifras.
- **GS-HOTA del baseline 2027 en la mitad de reto** y clasificación en Codabench: no accesibles.
- **Playbox & MIXI y lianyou**: solo el párrafo del informe de 2025; no hay informe técnico ni código localizables.
- **Constructor.tech**: sin código, sin ablaciones y con datos de entrenamiento privados; no replicable tal cual.
  Contradicción interna de fuentes: el resumen del reto dice ResNet-50 para los puntos clave y el artículo ResNet-18.
- **«Metrica-Sports» 58,2 en test**: aparece solo en la tabla de SoccerMaster; origen desconocido.
- **La cifra 55,82 de Constructor.tech en test** la da Broadcast2Pitch sin decir cómo la obtuvo.
- Por qué el baseline subió de 23,36 a 29,01 entre retos: el informe solo dice que «se mejoró»; el README añade
  PnLCalib y NBJW en 07-2024, así que probablemente es el cambio de calibración [I].
- No hay ablación publicada de seguimiento en coordenadas de campo frente a imagen, ni de la fusión por dorsal frente a
  la fusión por ReID por separado, ni ninguna medida de GSR en TV a longitud de partido con verdad manual.
- Constructor.tech no publica la velocidad máxima que usa en la factibilidad física. El baseline 2027 no trata
  repeticiones ni cortes (comprobado en el código), así que cómo se comporta en ellos queda sin medir.
- Licencias por resolver antes de integrar: Broadcast2Pitch (sin licencia), SoccerMaster en GitHub (sin licencia; pesos
  Apache-2.0 en HF), Deep-EIoU (sin licencia), sn-gamestate (GPL-3.0).

---

## 5. Fuentes

Artículos
- SoccerNet Game State Reconstruction (Somers et al., CVPRW 2024) — https://arxiv.org/html/2404.11335
- SoccerNet 2024 Challenges Results — https://arxiv.org/html/2409.10587
- SoccerNet 2025 Challenges Results — https://arxiv.org/html/2508.19182
- SoccerNet 2026 Challenges Results (2607.07320) — `docs/estado_del_arte/papers/SoccerNet-2026-results-2607.07320v1.md`
- From Broadcast to Minimap (Golovkin et al., CVPRW 2025) — https://arxiv.org/html/2504.06357
- Broadcast2Pitch (Oo et al., WACV 2026, pp. 4483-4493) —
  https://openaccess.thecvf.com/content/WACV2026/papers/Oo_Broadcast2Pitch_Game_State_Reconstruction_from_Unconstrained_Soccer_Videos_WACV_2026_paper.pdf
- Broadcast2pitch++ (Hwang et al., MVA 2026) — https://doi.org/10.1007/s00138-026-01895-w (no abierto)
- SoccerMaster (Yang et al., CVPR 2026) — https://arxiv.org/html/2512.11016
- SoccerTrack v2 (Scott et al., v2 de 05-10-2026) — https://arxiv.org/html/2508.01802
- FOOTPASS (Ochin et al.) — https://arxiv.org/html/2511.16183
- Towards Athlete Fatigue Assessment from Association Football Videos — https://arxiv.org/html/2604.05636
- CourtNet: From Basketball Broadcast to Tactic Recognition — https://arxiv.org/html/2612.25695
- Training-Free Off-Screen Player Imputation — https://arxiv.org/html/2607.11548
- How Much Velocity Does Off-Ball Space Value Need? — https://arxiv.org/abs/2609.10801
- Concurrent validity of computer-vision AI player tracking software using broadcast footage — https://arxiv.org/abs/2508.19477
- Beyond a Single Crop: In-Context Adaptation for Player Re-Identification (evalúa en SN-GSR) — https://arxiv.org/abs/2610.13259
- Training-Free Long-Term Multi-Object Tracking for Sports Video Analytics (McByte++) — https://arxiv.org/html/2608.15688
- Prompt, Probe, Train, or Annotate? (cámara única amateur, voleibol) — https://arxiv.org/abs/2609.28049
- Broadcast analytics (Bassek et al., 2025) — https://doi.org/10.1080/24733938.2025.2533808 (solo resumen automático)
- Extracting Player Speed from Football Videos (ISM 2025) — https://doi.org/10.1109/ISM66958.2025.00058 (solo resumen)

Código, datos y reto
- Reto Long Form GSR 2027 — https://github.com/SoccerNet/sn-gsr-2027 (README, RULES, baselines, evaluation, data)
- Dataset SN-GSR-2027 — https://huggingface.co/datasets/SoccerNet/SN-GSR-2027
- Página del reto 2027 — https://www.soccer-net.org/challenges/2027 · Codabench https://www.codabench.org/competitions/18628/
- sn-gamestate — https://github.com/SoccerNet/sn-gamestate · TrackLab — https://github.com/TrackingLaboratory/tracklab
- sn-trackeval — https://github.com/SoccerNet/sn-trackeval
- Broadcast2Pitch — https://github.com/yinmayoo185/SoccernetGSR
- SoccerMaster — https://github.com/haolinyang-hlyang/SoccerMaster · pesos https://huggingface.co/xleprime/SoccerMaster
- SoccerTrack v2 — https://github.com/AtomScott/SoccerTrack-v2
- GTA-Link — https://github.com/sjc042/gta-link
- offscreen-impute — https://github.com/nowayfootball/offscreen-impute
