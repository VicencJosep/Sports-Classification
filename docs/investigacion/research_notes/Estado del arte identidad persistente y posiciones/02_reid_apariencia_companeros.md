# 02 · ReID y rasgos de apariencia para distinguir compañeros de equipo

> Notas de investigación (2026-12-23). Ángulo: qué embeddings volcar por detección en la pasada de GPU y cómo usarlos
> para separar jugadores con la misma equipación durante 90 minutos. Marcas: **[P]** cifra leída en la fuente primaria en
> esta sesión; **[S]** vista solo en un buscador, resumen o tabla de otro artículo; **[L]** comprobado en el código local
> del repositorio; **[E]** estimación propia. No repite `docs/estado_del_arte/tracking.md` (§1.1, §1.3, §4) ni §7.10.

## 1. Lo más importante

1. **El ReID que usamos en el tracker es el más débil de los disponibles y el que peor licencia tiene.** El OSNet
   "sports" de Deep-EIoU parte de Market-1501 y se afina 60 épocas con entropía cruzada sobre **31.279 recortes** de
   SportsMOT (fútbol, baloncesto y voleibol mezclados) [P] (https://arxiv.org/html/2306.13074); su repositorio sigue sin
   licencia [P] (https://api.github.com/repos/hsiangwei0903/Deep-EIoU). Hay sustituto directo: `osnet_x1_0_soccernet` y
   `osnet_x1_0_sportsmot` del paquete `reid` de Roboflow, **Apache-2.0**, misma arquitectura (512-d), con un protocolo de
   evaluación de "re-asociación a N fotogramas" ya escrito [P] (https://github.com/roboflow/re-ID). Sin cifras publicadas.
2. **Entrenar en el dominio vale decenas de puntos; el modelo concreto, pocos.** Recuperación dentro del clip en
   SoccerNet-GSR test (49 clips de 30 s, 1 fps): PRTReID publicado 69,96 mAP / 85,91 R-1; R50-IBN reentrenado 76,64 /
   89,87; TransReID 79,26 / 91,34; SOLIDER Swin-B 82,41 / 92,75; ContextReID (VLM de 2B con contexto) 86,64 / 93,37 [P]
   (https://arxiv.org/html/2610.13259v2, tabla 2). El mismo SOLIDER entrenado sin fútbol cae a 55,00 mAP en fútbol [P]
   (tabla 3). Es decir: **+12 mAP sobre PRTReID con un extractor corriente reentrenado en el dominio.**
3. **La apariencia se degrada deprisa con el tiempo, y afinar la frena.** Acierto al emparejar al mismo jugador a N
   fotogramas (FastReID R50-IBN, SoccerNet-Tracking): Market-1501 98,0 / 51,2 / 35,7 / 33,0 % a 1 / 50 / 100 / 300
   fotogramas; afinado en fútbol 99,1 / 79,1 / 72,2 / 62,2 % [P] (https://arxiv.org/html/2502.21242, tabla 3). A 12 s
   falla 4 de cada 10 con el modelo afinado: por eso todos los sistemas de 2024-2026 anclan con el dorsal.
4. **La adaptación por vídeo sin entrenar (HAT) es lo más rentable que hay publicado**: un discriminante lineal de Fisher
   ajustado con los tracklets del propio vídeo como clases, combinado con la similitud original. SportsMOT test:
   FastReID-MOT 67,3 → 78,1 HOTA y **AssA 52,3 → 69,9**; OC-SORT-ReID 74,1 → 81,2 HOTA y AssA 63,3 → 75,6; en MOT17 solo
   +2,0 HOTA porque allí la ropa ya distingue [P] (https://arxiv.org/html/2503.12562, tabla 2 y apéndice B.1). Código
   Apache-2.0 (https://github.com/MCG-NJU/HATReID-MOT). Es CPU puro (`scipy.linalg.eigh`) sobre rasgos volcados.
5. **Afinar la red de ReID por clip con pseudo-etiquetas de co-ocurrencia existe en fútbol y gana poco en 30 s**:
   Kalisteo (Maglo et al.) afina una MGN con triplet (positivos del mismo tracklet, negativos de tracklets simultáneos)
   10 épocas por vídeo; la ablación sobre SoccerNet test con detecciones oráculo da **+0,45 HOTA** y cuesta 7 min 25 s de
   los 16 min 21 s por clip en una A100 [P, leído vía WebFetch] (https://www.mdpi.com/1424-8220/23/18/7938). Ganaron el
   reto de tracking de SoccerNet 2022 y 2023 con esa receta [P] (https://arxiv.org/html/2210.02365,
   https://arxiv.org/html/2309.06006). En un partido entero hay 180 veces más datos; nadie lo ha medido.
6. **Un clasificador cerrado por partido con muy pocas etiquetas funciona**: Maglo et al. (CVPRW 2022) dejan fija la red
   de ReID y entrenan un Transformer que clasifica tracklets en las identidades del partido con ~3,5 anotaciones humanas
   por jugador: IDF1 medio 75 % (red fija, 28 s de entrenamiento) y +3 pp afinando la red (25 min); +26 pp de IDF1 sobre
   ByteTrack en rugby a 7 [P] (https://arxiv.org/html/2204.04049). **El dorsal leído puede hacer de anotador**; no he
   encontrado a nadie que lo publique así (hueco real, ver §6).
7. **SoccerNet-ReID no mide lo que necesitamos.** Sus identidades solo valen dentro de una acción (fotograma de la
   acción frente a sus repeticiones desde otras cámaras); el 93,26 mAP del ganador (conjunto de 3 CLIP) es ReID entre
   vistas del mismo instante, no a lo largo del partido [P] (https://github.com/SoccerNet/sn-reid,
   https://arxiv.org/html/2309.06006). Sí es la mejor evidencia de ReID plano general ↔ repetición cerrada.
8. **SoccerMaster no tiene cabeza de ReID ni publica cifras de ReID** [P] (https://arxiv.org/html/2512.11016v1). Da
   dorsal 80,0 % y rol 99,2 % por detección (tabla 3) y tracking con MOTIP 59,1 HOTA / 53,9 AssA / 74,6 IDF1 frente a
   58,6 AssA de YOLOv8 + PRTReID (tabla 5). Su propia cadena de anotación usa PRTReID + StrongSORT. Pero el token de
   consulta del decodificador (256-d, del que salen rol y dorsal por una capa lineal) **ya se calcula y el código local
   lo expone** en `out["outputs"]` [L]: es un embedding gratis por detección que nadie ha evaluado como ReID.
9. **Modelos fundacionales congelados no sirven como ReID; afinados, sí.** Qwen3-VL-Embedding-2B sin afinar: 39,97 mAP en
   SN-GSR frente a 80,04 afinado [P] (2610.13259, tabla 2). CLIP ViT-L/14 sin afinar 66,8 mAP frente a ViT-L ImageNet
   52,9 en el reto de baloncesto de DeepSportradar, y 98,44 afinado [P] (https://arxiv.org/html/2303.11855). DINOv2
   congelado 0,3-4,7 mAP en un estudio de 9 datasets de peatones [P, estudio de calidad dudosa]
   (https://arxiv.org/html/2601.20598). Ningún trabajo mide DINOv3 o SigLIP 2 como ReID de jugadores.
10. **PRTReID, BPBreID y KPR llevan Licencia Hipocrática 3.0** (no MIT) [P]
    (https://raw.githubusercontent.com/VlSomers/prtreid/main/LICENSE): revisar antes de producto. GTA-Link figura hoy como
    **MIT** [P] (https://api.github.com/repos/sjc042/gta-link); `tracking.md` §4 lo daba por "sin licencia".

## 2. Respuestas a las preguntas del encargo

### 2.1 ReID específico de deporte: cifras y efecto en la asociación

**Recuperación (mAP / rank-1). Las filas de bloques distintos NO son comparables entre sí** (protocolo y galería distintos).

| Bloque / protocolo | Modelo | mAP | R-1 | Fuente |
|---|---|---|---|---|
| SoccerNet-ReID challenge (dentro de la acción, entre cámaras) | Baseline ResNet-50 | 59,11 | 48,41 | [P] 2210.02365 |
| ídem, challenge | Inspur 2022 (ResNeSt269, fusión multi-resolución, UDA sobre el challenge) | 91,68 | 89,41 | [P] 2210.02365 |
| ídem, challenge | CLIP-ReIdent 2023 (3 CLIP ViT, InfoNCE imagen-imagen, re-ranking por acción) | 93,26 | 91,26 | [P] 2309.06006 |
| ídem, test | OSNet x1.0, muestreo aleatorio + triplet | 76,4 | 69,2 | [P] 2206.02373 |
| ídem, test | OSNet x1.0, muestreo jerárquico + pérdida de centroides | 83,4 | 78,0 | [P] 2206.02373 |
| ídem, test | ViT-B/16, ídem | 86,0 | 81,5 | [P] 2206.02373 |
| ReID derivado de SoccerNet-Tracking (PRTReID, 1.146 consultas / 13.719 galería) | BoT | 62,63 | 80,24 | [P] 2401.09942 |
| ídem | PCB | 63,61 | 80,39 | [P] 2401.09942 |
| ídem | BPBreID | 71,43 | 89,31 | [P] 2401.09942 |
| ídem | PRTReID (multitarea; equipo 92,89 mAP, rol 94,27 % acc.) | 72,59 | 89,57 | [P] 2401.09942 |
| SN-GSR test, dentro del clip, 1 fps (ContextReID) | PRTReID publicado (HRNet-W32, sin reentrenar) | 69,96 | 85,91 | [P] 2610.13259 |
| ídem | R50-IBN-a reentrenado (SportsMOT + DanceTrack + SN-GSR, triplet) | 76,64 | 89,87 | [P] 2610.13259 |
| ídem | TransReID ViT-B/16 reentrenado | 79,26 | 91,34 | [P] 2610.13259 |
| ídem | SOLIDER Swin-B reentrenado | 82,41 | 92,75 | [P] 2610.13259 |
| ídem | ContextReID Qwen3-VL-2B, recorte aislado | 80,04 | 90,93 | [P] 2610.13259 |
| ídem | ContextReID, compañeros del mismo fotograma como contexto | 83,16 | 92,40 | [P] 2610.13259 |
| ídem | ContextReID, 3 fotogramas de contexto | 86,64 | 93,37 | [P] 2610.13259 |
| SportsMOT, fútbol excluido del entrenamiento | SOLIDER Swin-B | 55,00 | 77,96 | [P] 2610.13259 tabla 3 |
| ídem | ContextReID recorte aislado / 3 fotogramas de contexto | 60,30 / 64,39 | 80,99 / 84,30 | [P] 2610.13259 tabla 3 |

Lecturas:
- PRTReID gana solo +1,2 mAP sobre BPBreID en ReID puro; su valor es el equipo y el rol en el mismo vector. La
  configuración publicada del baseline GSR usa **solo el embedding global de 256-d** (`test_embeddings: ["globl"]`, pesos
  de partes a 0 en la pérdida) [P] (https://raw.githubusercontent.com/SoccerNet/sn-gamestate/main/sn_gamestate/configs/modules/reid/prtreid.yaml):
  lo "por partes" no está activo en los pesos que usamos.
- La multitarea con equipo mete al equipo en el embedding: bueno para separar equipos, y los autores avisan de que un
  ReID entrenado solo con identidad "puede considerar más parecidos a jugadores con atributos similares, como el color
  de piel, que a compañeros" [P] (2401.09942). Para separar compañeros interesa justo esa señal: conviene medir PRTReID
  **restringido a candidatos del mismo equipo**, que es donde puede estar por debajo de un ReID de identidad pura.

**Efecto medido en la asociación**

| Qué se cambia | Dataset / split | Antes → después | Fuente |
|---|---|---|---|
| Añadir ReID (OSNet sports) a Deep-EIoU | SportsMOT test | +3,8 HOTA | [P] 2306.13074 §4.7 |
| Solo apariencia (EMA de BPBreID del dataset) frente a solo Kalman | SportsMOT val | 76,0 HOTA / 80,8 IDF1 frente a 72,1 / 72,6 | [P] 2505.01257 tabla 5 |
| Codificador temporal aprendido sobre los rasgos en vez de EMA | SportsMOT val | 76,0 → 79,2 HOTA; 80,8 → 84,7 IDF1 | [P] 2505.01257 tabla 5 |
| Rasgos globales → por partes en la fusión offline de tracklets (PRT-Track) | SoccerNet test, oráculo | 85,7 → 90,84 HOTA; AssA 77,25 → 82,03 | [P] 2401.09942 tabla 4 |
| StrongSORT++ → PRT-Track | SoccerNet test, YOLOv8 | 56,21 → 59,77 HOTA; AssA 50,27 → 58,55; IDF1 66,53 → 74,44 | [P] 2401.09942 tabla 3 |
| ReID de Market → afinado, dentro de SUSHI | SoccerNet test, oráculo | 85,79 → 85,37 HOTA; AssA 75,55 → 79,36 | [P] 2502.21242 tabla 2 |
| + coordenadas de campo / + dorsal (10 niveles) | ídem | AssA 84,25 / 87,51; HOTA 89,22 / 90,92 | [P] 2502.21242 tabla 2 |
| ReID OSNet solo al nacer un tracklet (McByte++), umbral 0,8 | SoccerNet test, oráculo | 84,1 → 87,5 HOTA; IDF1 78,9 → 84,5; con GTA 88,6 / 87,2 | [P] 2608.15688 tabla 1 |
| HAT (LDA por vídeo) | SportsMOT test | AssA 52,3 → 69,9 (solo ReID); 63,3 → 75,6 (OC-SORT-ReID) | [P] 2503.12562 tabla 2 |
| Afinar la red de ReID por clip (Kalisteo) | SoccerNet test, oráculo | +0,45 HOTA | [P] Sensors 23(18):7938 |
| OSNet frente a SOLIDER con Deep-EIoU | SoccerTrack 2025 (ojo de pez fijo, jugadores diminutos) | OSNet mejor en todas las combinaciones; mejor HOTA 0,511 | [P] 2602.00484 §5.4.2 |
| Nuestro banco: OSNet sports frente a PRTReID en BoT-SORT | SoccerNet test | 59,1 frente a 58,7 HOTA; con cajas oráculo el ReID no aporta (86,4 frente a 86,6) | §7.10 [M] |

Nadie publica AssA o IDF1 **restringidos a confusiones entre compañeros** ni a escala de partido entero: todas las
cifras son de clips de 30 s (SoccerNet) o de pocos minutos (SportsMOT). Es el hueco que FOOTPASS permite cubrir.

No evaluados en deporte con cifra de asociación: SOLIDER y TransReID (solo recuperación, arriba), KPR (su valor es la
ambigüedad multi-persona dentro de la caja; hay pesos entrenados con DanceTrack + SportsMOT + PoseTrack21 en TrackLab,
512-d [P] https://raw.githubusercontent.com/TrackingLaboratory/tracklab/main/tracklab/configs/modules/reid/kpr.yaml),
CLIP-ReID de Li et al. (lo usó Playbox&MIXI en GSR 2025 con BoT-SORT + GTA, sin ablación [P] 2508.19182), MixSort.

### 2.2 Qué distingue a compañeros con la misma equipación

No hay ningún estudio que cuantifique la contribución de cada rasgo (botas, medias, mangas, pelo, piel, complexión)
a la separación de compañeros en fútbol. Lo que sí está publicado:

| Señal | Evidencia | Fuente |
|---|---|---|
| Cara, color de piel, color y estilo de pelo | Explicación de los autores de por qué el ReID rinde en fútbol (62,2 % a 300 fotogramas) y no en hockey (26,6 %), donde el equipamiento lo tapa | [P] 2502.21242 §5.1 |
| Dorsal, botas, cara | Lo que los autores señalan como discriminante; Score-CAM del modelo afinado marca cabeza, camiseta y botas | [P] 2303.11855 §1 y §4.3.3 |
| Dorsal dentro del embedding | CLIP ViT-L/14 **sin afinar** lee el dorsal: top-1 0,87 y top-3 0,99 en 100 recortes de baloncesto con el número visible (recorte medio 209×100 px); piel 0,87, color de camiseta 0,73 | [P] 2303.11855 tabla 5 |
| Partes del cuerpo | +5,1 HOTA y +4,8 AssA al fusionar tracklets con rasgos por partes frente a globales (con visibilidad por parte) | [P] 2401.09942 tabla 4 |
| Pose / keypoints | **No ayudan** en SportsMOT (81,8 → 81,9 HOTA; sí en DanceTrack 62,4 → 65,1): la vista lejana da poses ruidosas | [P] 2505.01257 tabla 5 |
| Compañeros presentes en el mismo fotograma como contexto | +3,1 mAP en SN-GSR (80,04 → 83,16) sin tocar pesos; el modelo aprende qué rasgo separa al objetivo de los que tiene al lado | [P] 2610.13259 tabla 2 |
| Atributos de color de la equipación (vector de 10-d por segmentación) | Usado por un equipo de GSR 2025, sin ablación | [P] 2508.19182 |
| Leyenda VLM por tracklet como refinamiento del ReID de vídeo (CG-CLIP) | Datasets nuevos SportsVReID y DanceVReID; solo resumen leído, sin cifras | [S] 2604.07740 |

Consecuencia práctica: los rasgos estables en 90 minutos (piel, pelo, botas, medias, mangas, complexión) están en la
cabeza y en las extremidades, justo lo que un embedding global diluye y lo que se pierde por debajo de ~60 px de
altura. El dorsal es la única señal que identifica y solo aparece en una fracción de los recortes.

### 2.3 Adaptación por partido

| Método | Qué adapta y con qué señal | Ganancia medida | Coste | Código |
|---|---|---|---|---|
| **HAT** (Gao et al., ECCV 2026, arXiv 2503.12562) | Proyección LDA cerrada con los tracklets históricos como clases (centroides ponderados en el tiempo, dimensión ≤ nº de tracks − 1), fusionada con la similitud original (α) | SportsMOT test: AssA +17,6 (solo ReID) y +12,3 (OC-SORT-ReID); DanceTrack también; MOT17 +2,0 HOTA | Sin entrenamiento. 46,5 → 22,7 fps por el `eigh` generalizado en CPU con rasgos de 2.048-d; con 256-512-d es mucho menor | Apache-2.0, https://github.com/MCG-NJU/HATReID-MOT [P] |
| **Kalisteo / TrackMerger** (Maglo et al., Sensors 2023; ganador SoccerNet tracking 2022 y 2023) | Afina la red (MGN R50, 128×384) por vídeo: triplet, positivos del mismo tracklet, negativos de tracklets simultáneos; antes parte los tracklets que se cruzan; 10 épocas, AdamW 1e-4 | +0,45 HOTA (oráculo, clips de 30 s). Fusión: media de 20 fotogramas, distancia euclídea, sin solapes, sin teletransporte | 7 min 25 s por clip de 30 s en A100 | No publicado [P] |
| **Maglo et al. CVPRW 2022** (arXiv 2204.04049) | Transformer que clasifica tracklets en la galería cerrada del partido, con ~3,5 anotaciones humanas por jugador en 3 rondas | IDF1 75 % con ReID fijo; +3 pp afinándolo; +26 pp sobre ByteTrack; de la ronda 1 a la 3, +11 pp IDF1 e IDSW ÷ 5 | 28 s (red fija) o 25 min (red afinada) por 120 épocas | Solo datos (kalisteo.cea.fr) [P] |
| Inspur, SoccerNet-ReID 2022 | Adaptación de dominio no supervisada sobre el propio conjunto de evaluación | Sin ablación publicada | — | No [P] 2210.02365 |
| **ContextReID** (Luo et al., arXiv 2610.13259, oct-nov 2026) | Sin actualizar pesos: el VLM recibe los recortes del fotograma y de 1-3 fotogramas más, sin etiquetas | SN-GSR +6,6 mAP (80,04 → 86,64); fútbol no visto +4,1 mAP | Qwen3-VL-Embedding-2B + LoRA; 2,9-3,0 TFLOPs por recorte con caché de prefijo; 4,7-5,2 GiB de VRAM | **No publicado** (busqué repositorio; no hay) [P] |
| Koshkina et al. CVPRW 2021 (arXiv 2104.10068) | Red de embedding entrenada por contraste **dentro del partido**, sin etiquetas, para el equipo | 94 % con un fotograma, 97 % con 500 (hockey) | Minutos | [P, solo resumen] |
| SSR-C (Meng et al., TIFS 2025, arXiv 2406.14261) | ReID de vídeo no supervisado: parte tracklets ruidosos en sub-tracklets, agrupa y fusiona con pseudo-etiquetas progresivas | Peatones (MARS, etc.); no deporte | Entrenamiento completo | [P, solo resumen] |
| Cluster Contrast (Dai et al., arXiv 2103.11568) | Contraste a nivel de clúster con memoria; base de casi todo el ReID no supervisado | Peatones | Entrenamiento completo | [P, solo resumen] |

Lo que no existe publicado (buscado con cuatro consultas web y cuatro de arXiv): pseudo-etiquetas **ancladas por
dorsal** para entrenar o adaptar el embedding por partido; contraste dentro del partido para identidad (no equipo);
test-time adaptation de ReID medida en deporte. SportsSUSHI cita a Maglo como método que "requiere reentrenar en cada
partido" y lo evita con el dorsal como rasgo de arista [P] (2502.21242 §2).

Lectura para nosotros: con pureza de tracklet del 95-96 % y 122-153 fragmentos por jugador y mitad tenemos justo los
ingredientes de HAT y de Maglo: muchas clases ruidosas pero puras, negativos gratis por co-ocurrencia y, además,
positivos entre tracklets por dorsal + equipo. HAT se ajusta en CPU sobre el volcado; el clasificador cerrado también.

### 2.4 Escala, desenfoque, cortes y planos cerrados

- **Plano general ↔ repetición cerrada**: es exactamente la tarea de SoccerNet-ReID (340.993 recortes, 400 partidos;
  "gran diversidad de resolución") [P]. De 59,1 mAP (baseline) a 83,4 con el mismo OSNet cambiando muestreo y pérdida, y
  a 93,3 con CLIP ViT afinado. El ganador de 2022 atribuye la dificultad a la **resolución de entrada múltiple** y
  fusiona modelos de varias resoluciones [P] (2210.02365). Los pesos de esos ganadores no están publicados (el
  repositorio de CLIP-ReIdent, MIT, trae el checkpoint del reto de baloncesto [P] https://github.com/KonradHabel/clip_reid).
- **Jugadores diminutos (panorámica fija)**: en SoccerTrack 2025 OSNet supera a SOLIDER con todas las combinaciones de
  detector [P] (2602.00484). Con poca resolución un CNN omni-escala aguanta mejor que un Swin: relevante para
  SoccerTrack v2 y para los jugadores de 30-50 px de TV.
- **Pose**: ruidosa a distancia (CAMELTrack, arriba). KPR y los rasgos por partes solo compensan con jugadores grandes.
- **Desenfoque**: dos equipos de GSR 2025 aplican deblurring (DeblurGAN-v2) antes de detectar y leer dorsales, sin
  ablación sobre ReID [P] (2508.19182). McByte++ y el estudio que cita concluyen que el ReID aplicado a recortes
  ocluidos, movidos o pequeños empeora la asociación a corto plazo y lo reservan para reconectar al nacer un tracklet [P].
- **Resolución como dirección en el espacio de rasgos** (VPFA, Liu et al., arXiv 2510.00936): la diferencia entre
  rasgos de alta y baja resolución sigue una dirección consistente; un módulo post-hoc desplaza el rasgo de baja
  resolución a lo largo de ella. Solo peatones; leído el resumen [P, solo resumen]. Idea barata derivada [E]: estimar por
  partido la componente del embedding que correlaciona con la altura de la caja y con el desenfoque, y proyectarla
  fuera antes de comparar tracklets.
- **Cortes de plano**: no he encontrado ningún trabajo que mida ReID a través de cortes. CourtNet (baloncesto,
  dic-2026) reinicia el tracker en cada corte y une tracklets con el dorsal y el color leídos por un VLM sobre hasta 10
  recortes por tracklet, sin ReID [P] (https://arxiv.org/html/2612.25695v1). KIST-GSR / Broadcast2Pitch parten por
  inconsistencia de identidad (VLM) y fusionan por ReID con restricciones [P] (2508.19182; el PDF de WACV devolvió 403).
- **Decaimiento temporal**: tabla de SportsSUSHI (punto 3 de §1). Es la única curva publicada de acierto frente a hueco.

### 2.5 Agregación por tracklet y distancias entre tracklets

| Sistema | Representación del tracklet | Distancia entre tracklets | Restricciones |
|---|---|---|---|
| DeepSORT / StrongSORT / BoT-SORT (ya en `tracking.md`) | Galería de últimos rasgos o EMA | Coseno mínimo o al EMA | Puerta por IoU / Mahalanobis |
| PRT-Track | EMA por parte del cuerpo ponderada por visibilidad | Distancia por partes promediada sobre las partes visibles en ambos | Matriz de coste offline, fusión por apariencia [P] 2401.09942 |
| **GTA-Link** | Todos los rasgos por caja | **Media del coseno entre todos los pares** de instancias; 1 si se solapan en el tiempo. Antes, DBSCAN (ε 0,6, mín. 5, máx. 3 clústeres) para partir tracklets impuros; fusión jerárquica hasta α = 0,4 | Salida y entrada cercanas (β) [P] 2411.08216 |
| Constructor.tech (GSR 2024) | Media, y además todos los rasgos | **Dos criterios**: coseno entre medias y **mínimo** del coseno par a par (N×M) | Sin solape temporal, velocidad plausible en el campo, mismo equipo; antes se parte por dorsal y equipo y se fusiona por dorsal [P] 2504.06357 |
| Kalisteo | Media de 20 fotogramas muestreados uniformemente | Euclídea, fusión voraz del par más cercano hasta r_max | No coexistir; no "teletransporte" (10 px si el hueco es < 2 s) [P] |
| SportsSUSHI | Media | Coseno como una componente del rasgo de arista, junto a dorsal, equipo y metros en el campo; lo decide una GNN jerárquica | Aprendido [P] 2502.21242 |
| McByte++ | Media de rasgos normalizados de detecciones fiables | Coseno ≥ 0,8, solo al nacer un tracklet | Banco de identidades terminadas [P] 2608.15688 |
| CAMELTrack | Codificador temporal Transformer por pista | Coseno entre embeddings aprendidos | Entrenado con identidades [P] 2505.01257 |
| GSR 2025, un equipo | Transformer ligero de 6 capas que agrega los rasgos CLIP-ReIdent del tracklet | — | Sin ablación [P] 2508.19182 |
| GSR 2025, Playbox&MIXI | Rechazo gaussiano de atípicos antes de agregar | — | Sin ablación [P] 2508.19182 |
| HAT | Centroides con decaimiento temporal | Coseno en el subespacio LDA, mezclado con el original | [P] 2503.12562 |

Nadie compara de forma controlada media, mediana, medoides y banco de memoria para tracklets de jugadores. Lo que sí
se repite: (a) depurar antes de agregar (DBSCAN, atípicos, solo detecciones fiables); (b) dos escalas a la vez, media y
mejor par; (c) el coste de apariencia nunca decide solo, siempre bajo vetos de co-ocurrencia, equipo y velocidad.
Nuestro resultado ("interpolar huecos de 1-3 s cose identidades distintas") coincide: enlazar por tiempo sin veto de
apariencia e identidad es lo que estos sistemas evitan.

### 2.6 Coste, pesos y licencias

| Extractor | Dim. | Parámetros / coste | Entrada | Pesos de deporte publicados | Licencia |
|---|---|---|---|---|---|
| OSNet x1.0 | 512 | 2,2 M; 0,98 GFLOPs [P] (MODEL_ZOO de torchreid) | 256×128 | "sports" de Deep-EIoU (SportsMOT; sin licencia); `osnet_x1_0_soccernet` y `_sportsmot` de Roboflow | torchreid MIT; Roboflow `reid` Apache-2.0 [P] |
| PRTReID (BPBreID + equipo + rol) | 256 global (la configuración publicada); por partes disponible en BPBreID | HRNet-W32; 16 ms por fotograma el BPBreID en CAMELTrack [P] | 256×128 | `prtreid-soccernet-baseline` (Zenodo), el que ya usamos | **Hipocrática 3.0** [P] |
| BPBreID / KPR | 256 por parte / 512 | HRNet-W32 / Transformer con prompt de keypoints (backbone no verificado) | 384×128 (BPBreID) | KPR con DanceTrack + SportsMOT + PoseTrack21 (TrackLab) | **Hipocrática 3.0** [P] |
| SOLIDER-ReID Swin-T / S / B | 768-1024 (arquitectura; no verificado) | MSMT17 67,4 / 76,9 / 77,1 mAP [P] | no verificado | No (solo peatones); los de 2610.13259 no se publican | MIT [P] |
| TransReID ViT-B/16 | 768 (arquitectura; no verificado) | — | 256×128 | No | MIT [P] |
| CLIP-ReID (Li et al., AAAI 2023) | no verificado | ViT-B/16 o R50 de CLIP | — | No | MIT [P] |
| CLIP-ReIdent (Habel et al.) | 768 (ViT-L/14) | ViT-L/14, del orden de 300 M | 224×224 | Baloncesto (DeepSportradar) | MIT [P] |
| FastReID SBS-S50 (el de HAT y BoT-SORT) | 2.048 | ResNeSt-50 | 384×128 | SportsMOT (los usa HAT "tal cual" de trabajos previos) | no verificada |
| ContextReID | — | Qwen3-VL-2B, ~3 TFLOPs por recorte | 128×256, 32 tokens | No | — |
| **Token de consulta de SoccerMaster** | 256 | **0 extra**: ya se calcula | fotograma 512×512 | Es nuestro detector | La de SoccerMaster |

**Tamaño del volcado [E].** Un partido son ~135.000 fotogramas y, con ~18 personas visibles, ~2,5 M de detecciones:

| Qué se guarda | float16 | Si se guarda 1 de cada 5 fotogramas |
|---|---|---|
| 256-d (PRTReID o token de SoccerMaster) | 1,3 GB | 0,26 GB |
| 512-d (OSNet) | 2,6 GB | 0,5 GB |
| 256 + 256 + 512 (los tres que ya calculamos) | 5,1 GB | 1,0 GB |
| 1.024-d (Swin-B, ViT-L) | 5,1 GB | 1,0 GB |
| Recortes JPEG 128×256 (~6 KB) | 15 GB | 3 GB |

Los recortes JPEG a 5 fps (más todos los de dorsal legible) son lo que permite probar después cualquier extractor
nuevo, o afinar uno por partido, sin repetir la pasada de 4-5 h: extraer OSNet de 0,5 M de recortes son minutos de GPU.

### 2.7 SoccerMaster (CVPR 2026, arXiv 2512.11016)

- **No expone embeddings de identidad ni tiene cabeza de ReID** [P]. La cabeza de detección es un decodificador tipo
  Deformable-DETR cuyas características por objeto pasan por tres capas lineales: caja, rol y dorsal (clasificación de
  101 clases: 0-99 y nulo).
- **Cifras** (tabla 3, tareas de preentrenamiento, codificador congelado + cabezas): detección AP@50 92,3 y mAP 50,5;
  **dorsal 80,0 %; rol 99,2 %**; SigLIP 2 con los mismos datos 78,2 / 97,3; DINOv3 76,1 / 98,1 [P]. Los autores
  reconocen que el dorsal falla por el desequilibrio de la clase nula y porque un modelo en dos etapas trabajaría con
  recortes de más resolución [P].
- **Tracking** (tabla 5, SoccerNet-Tracking test): SoccerMaster + MOTIP 59,1 HOTA / 65,2 DetA / **53,9 AssA** / 74,6
  IDF1; YOLOv8 + PRTReID 59,8 / 61,1 / **58,6** / 74,5 [P]. La asociación con sus tokens y un decodificador de
  identidades aprendido queda **4,7 puntos de AssA por debajo** de un ReID dedicado: indicio de que el token solo no
  basta.
- **Su cadena de anotación** (SoccerFactory) sí usa ReID: StrongSORT + PRTReID, equipo por clustering de la media de
  ReID por tracklet y la posición en el campo, SAM 2 para corregir, voto por tracklet del dorsal y del rol (Qwen2.5-VL)
  y fusión de fragmentos por ReID + consistencia de dorsal; 64,1 GS-HOTA y 79,9 GS-AssA en SN-GSR test [P].
- **En nuestro código** [L]: `Soccer_Master/SoccerMaster/models/deformable_detr/deformable_detr.py` calcula `hs[-1]`
  (`DETR_HIDDEN_DIM: 256`, 300 consultas) y lo devuelve en `out["outputs"]` cuando el backbone es de vídeo ("We need
  these outputs to generate the embeddings for objects"). No hay decodificador de identidades de MOTIP en el código
  publicado (solo restos en `runtime_option.py` y en el mapeo de claves de `models/utils/misc.py`).
- CAMELTrack propone como trabajo futuro justo esto: asociar sobre los tokens de detección de un DETR en vez de sobre
  recortes [P] (README, https://github.com/TrackingLaboratory/CAMELTrack).

## 3. Qué nos sirve y cómo (ordenado por valor frente a coste)

**Decisión sobre el volcado (lo que hay que fijar antes de la pasada de GPU).** Por detección: (1) token de consulta de
SoccerMaster, 256-d, coste cero; (2) embedding global de PRTReID, 256-d, ya calculado para los equipos; (3) OSNet,
512-d, ya calculado para el tracker (mejor con los pesos Apache de Roboflow, o los dos si la GPU da); (4) metadatos
para ponderar y estratificar: alto de la caja en píxeles, confianza, IoU máximo con otra caja, nitidez (varianza del
laplaciano del recorte), logits del dorsal, rol, identificador de plano, posición en el campo y si H es del modelo o
propagada; (5) recortes JPEG 128×256 a 5 fps y siempre que el dorsal sea legible. Total ≈ 5 GB + 3 GB por partido en
float16 [E]. Con eso todo lo de abajo, salvo A4 y A6, se itera en CPU.

| # | Candidato | Pieza que cambia | Datos | Implementación | Cómputo | Licencia | Cómo medir |
|---|---|---|---|---|---|---|---|
| A1 | **Banco de re-asociación sobre FOOTPASS** (curva de SportsSUSHI): rank-1 y MRR al emparejar un jugador con sus candidatos **del mismo equipo** a huecos de 1 s, 4 s, 12 s, 1 min, 10 min y entre partes; estratificado por alto de caja y nitidez | Nada de la cadena: es la regla de medir | Identidad de FOOTPASS casada con nuestras detecciones (ya lo hacemos para la pureza) | 1 d | CPU sobre el volcado | propia; el protocolo existe en `reid` (Apache-2.0) | Es la medida; compara OSNet sports, OSNet soccernet, PRTReID, token de SoccerMaster y su concatenación |
| A2 | **HAT por partido y por equipo**: LDA con los tracklets como clases, ajustada solo con los de un mismo equipo, y distancia fusionada con la original | Distancia entre tracklets del enlace offline (GTA-Link) | Ninguno extra: tracklets propios (pureza 95-96 %) | 1-2 d (el núcleo son ~50 líneas con `scipy.linalg.eigh`) | CPU, segundos por partido con 256-512-d | Apache-2.0 | A1 antes y después; luego fragmentos por jugador, IDF1 y cambios por minuto tras enlazar |
| A3 | **Agregación depurada**: media ponderada por nitidez, tamaño y aislamiento + K medoides por tracklet; distancia = mezcla de coseno entre medias y mejor par (Constructor.tech) y media de pares (GTA) | Representación del tracklet | Metadatos del volcado | 1 d | CPU | — | mAP de recuperación tracklet-a-tracklet dentro del equipo, por longitud de tracklet |
| A4 | **Cambiar los pesos de OSNet** a `osnet_x1_0_soccernet` (Roboflow) | `core/osnet.py` (misma arquitectura, carga directa) | — | 0,5 d | Igual que hoy; se puede medir reextrayendo sobre los recortes guardados | Apache-2.0 (resuelve la falta de licencia actual) | A1 y la fila §7.10 (HOTA / AssA / IDF1 en SoccerNet test) |
| A5 | **Clasificador cerrado por partido con el dorsal como anotador** (Maglo 2022 sin humano): tracklets con dorsal legible y equipo fiable = clases etiquetadas; se entrena una cabeza ligera (lineal o MLP, o el Transformer de tracklets) sobre los rasgos congelados; negativos por co-ocurrencia; se propagan etiquetas a los tracklets sin dorsal con asignación húngara por fotograma | Paso nuevo tras el voto de dorsal; da identidad de plantilla, no solo enlaces | Dorsal por detección (ya lo da SoccerMaster); FOOTPASS da la verdad para validar | 3-4 d | CPU o minutos de GPU | propia | Exactitud de identidad por detección y por minuto jugado; fragmentos por jugador; comparar con "solo dorsal" y "dorsal + GTA" |
| A6 | **Reentrenar un ReID en el dominio** (OSNet y un ViT-B o Swin-B tipo SOLIDER) con SoccerNet-GSR + SoccerNet-Tracking + SportsMOT fútbol + **tracklets de FOOTPASS train con identidad de partido entero**, triplet con muestreo por secuencia y negativos del mismo equipo | Extractor del volcado | FOOTPASS train (los 3 partidos de val quedan fuera); SN-GSR | 3-5 d | 1-2 d de GPU de 16 GB [E]; después hay que reextraer (sobre recortes guardados, minutos) | propia; SOLIDER y torchreid MIT | A1; referencia externa: 82,4 mAP de SOLIDER frente a 70,0 de PRTReID en SN-GSR |
| A7 | **Token de SoccerMaster como rasgo** (solo o concatenado, tras HAT) | Volcado; nada más | — | 0,5 d para volcarlo, 0,5 d para evaluarlo | Cero | — | A1; riesgo: que codifique posición y escala más que identidad |
| A8 | **Corrección de escala y desenfoque por partido** [E]: quitar del embedding la dirección que predice el alto de caja o la nitidez | Preprocesado del rasgo | Metadatos del volcado | 1 d | CPU | — | A1 estratificado: pares con alturas muy distintas (30 frente a 150 px) |
| A9 | Afinar la red entera por partido (Kalisteo) | Extractor, por partido | Recortes guardados | 3 d | 30-60 min de GPU por partido [E] | propia | Solo si A2 + A5 dejan margen; su ganancia publicada es +0,45 HOTA en clips |
| — | ContextReID | — | — | — | VLM de 2B por recorte | sin código | Descartado por ahora; la idea (contexto de compañeros) ya la capturan A2 y A5 |

Orden propuesto: A1 → A7 y A4 (cuestan medio día y fijan qué se vuelca) → A3 → A2 → A5 → A6. A1-A3, A5, A7 y A8 no
necesitan GPU una vez hecho el volcado.

Nota de dominio: todo lo anterior es TV. En cámara amateur (zoom, punto de vista bajo, jugadores grandes y cercanos)
la apariencia debería valer más que en TV (más píxeles, cara y botas visibles) y el dorsal también; A2 y A5 no
dependen de la homografía, a diferencia de los vetos por velocidad en el campo.

## 4. Huecos y dudas

- **API de arXiv**: seis consultas respondieron (`re-identification` + soccer; `player re-identification`;
  `re-identification` + sports; + `jersey number`; + tracklet + `pseudo labels`; `game state reconstruction`). Las
  siguientes (`team sports`, DINOv3, `test-time adaptation`, `player identification`) devolvieron HTTP 429 de forma
  sostenida, igual que la búsqueda web de arxiv.org, OpenAlex y Semantic Scholar (cuota agotada, probablemente por las
  consultas en paralelo). Las cubrí con WebSearch; el barrido de 2025-2026 de esos cuatro términos queda incompleto.
- **Sin cifras publicadas**: los OSNet de Roboflow (`soccernet`, `sportsmot`); el OSNet "sports" de Deep-EIoU en
  cualquier protocolo de recuperación; KPR y CLIP-ReID en fútbol; el token de SoccerMaster como ReID.
- **No encontrado**: ReID de jugadores medido a escala de partido entero; ReID a través de cortes de plano; ablación de
  qué rasgo físico separa compañeros; DINOv2, DINOv3 o SigLIP 2 afinados como ReID de jugadores; pseudo-etiquetas por
  dorsal para adaptar el embedding; test-time adaptation de ReID en deporte; comparación controlada de agregadores de
  tracklet.
- **No abierto**: Broadcast2Pitch (WACV 2026; el PDF de CVF devolvió 403), solo su resumen en el informe de SoccerNet
  2025 [P] y un extracto de buscador [S]. CG-CLIP (2604.07740), SSR-C, Cluster Contrast, VPFA, Koshkina 2021: solo el
  resumen. La ablación de Kalisteo (tabla 6 de Sensors 2023) es una imagen: la cifra de +0,45 HOTA sale del texto, leído
  a través de WebFetch (resumen automático de la página), no del PDF.
- **Dudas de comparabilidad**: el 69,96 mAP de PRTReID en 2610.13259 es el checkpoint publicado sin reentrenar frente a
  competidores reentrenados con SN-GSR train; mide "lo que tenemos frente a lo que se puede tener", no arquitecturas.
  Las cifras de SportsSUSHI a N fotogramas son sobre "un subconjunto del test", sin detallar los candidatos.
- **Estudio 2601.20598**: da a CLIP sin afinar 0,1-0,5 mAP en peatones, incompatible con el 66,8 de CLIP-ReIdent en
  jugadores; lo cito solo como indicio de que DINOv2 congelado no es un ReID.
- **Licencia Hipocrática 3.0** de PRTReID / BPBreID / KPR: no he analizado sus cláusulas; hay que leerlas antes de
  producto. El OSNet "sports" actual sigue sin licencia.
- **Coste del volcado y de A6 / A9**: estimaciones propias, sin medir.
- **SoccerMaster**: no confirmé si el repositorio oficial publica ya el decodificador de identidades; el buscador solo
  devolvió la página del proyecto. La dimensión 256 y la clave `out["outputs"]` son del código local.

## 5. Fuentes

Artículos (arXiv salvo indicación):
- Beyond a Single Crop: In-Context Adaptation for Player Re-Identification (ContextReID), Luo et al., 2026 — https://arxiv.org/abs/2610.13259 (texto: https://arxiv.org/html/2610.13259v2)
- History-Aware Transformation of ReID Features for Multiple Object Tracking (HAT), Gao et al., ECCV 2026 — https://arxiv.org/abs/2503.12562 ; código https://github.com/MCG-NJU/HATReID-MOT
- Towards long-term player tracking with graph hierarchies and domain-specific features (SportsSUSHI), Koshkina et al., 2025 — https://arxiv.org/abs/2502.21242
- Multi-task Learning for Joint Re-identification, Team Affiliation, and Role Classification for Sports Visual Tracking (PRTReID), Mansourian et al., MMSports 2023 — https://arxiv.org/abs/2401.09942 ; código https://github.com/VlSomers/prtreid
- Body Part-Based Representation Learning for Occluded Person Re-Identification (BPBreID), Somers et al., 2022 — https://arxiv.org/abs/2211.03679 ; https://github.com/VlSomers/bpbreid
- Keypoint Promptable Re-Identification (KPR), Somers et al., 2024 — https://arxiv.org/abs/2407.18112 ; https://github.com/VlSomers/keypoint_promptable_reidentification
- CAMELTrack: Context-Aware Multi-cue ExpLoitation for Online Multi-Object Tracking, Somers et al., 2025 — https://arxiv.org/abs/2505.01257 ; https://github.com/TrackingLaboratory/CAMELTrack
- SoccerMaster: A Vision Foundation Model for Soccer Understanding, Yang et al., CVPR 2026 — https://arxiv.org/abs/2512.11016
- Individual Locating of Soccer Players from a Single Moving View, Maglo et al., Sensors 23(18):7938, 2023 — https://www.mdpi.com/1424-8220/23/18/7938
- Efficient tracking of team sport players with few game-specific annotations, Maglo et al., CVPRW 2022 — https://arxiv.org/abs/2204.04049
- SoccerNet 2022 Challenges Results — https://arxiv.org/abs/2210.02365
- SoccerNet 2023 Challenges Results — https://arxiv.org/abs/2309.06006
- SoccerNet 2025 Challenges Results — https://arxiv.org/abs/2508.19182
- Sports Re-ID: Improving Re-Identification Of Players In Broadcast Videos Of Team Sports, Comandur, 2022 — https://arxiv.org/abs/2206.02373
- CLIP-ReIdent: Contrastive Training for Player Re-Identification, Habel et al., MMSports 2022 — https://arxiv.org/abs/2303.11855 ; https://github.com/KonradHabel/clip_reid
- Player Re-Identification Using Body Part Appearences, Bhosale et al., 2023 — https://arxiv.org/abs/2310.14469
- Iterative Scale-Up ExpansionIoU and Deep Features Association for Multi-Object Tracking in Sports (Deep-EIoU), Huang et al., WACV-W 2024 — https://arxiv.org/abs/2306.13074 ; https://github.com/hsiangwei0903/Deep-EIoU
- GTA: Global Tracklet Association for Multi-Object Tracking in Sports, Sun et al., ACCV-W 2024 — https://arxiv.org/abs/2411.08216 ; https://github.com/sjc042/gta-link
- From Broadcast to Minimap: Achieving State-of-the-Art SoccerNet Game State Reconstruction, Golovkin et al., CVPRW 2025 — https://arxiv.org/abs/2504.06357
- Training-Free Long-Term Multi-Object Tracking for Sports Video Analytics (McByte++), Stanczyk et al., 2026 — https://arxiv.org/abs/2608.15688 ; https://github.com/tstanczyk95/McBytePlusPlus
- GTATrack: Winner Solution to SoccerTrack 2025 with Deep-EIoU and Global Tracklet Association, Jian et al., 2026 — https://arxiv.org/abs/2602.00484
- CourtNet: From Basketball Broadcast to Tactic Recognition, Hu et al., 2026 — https://arxiv.org/abs/2612.25695
- Person Re-ID in 2025: Supervised, Self-Supervised, and Language-Aligned. What Works?, Balasubramanian et al., 2026 — https://arxiv.org/abs/2601.20598
- Resolution as a Direction: Vector-Panning Feature Alignment for Cross-Resolution Re-Identification, Liu et al., 2025 — https://arxiv.org/abs/2510.00936
- Beyond Pedestrians: Caption-Guided CLIP Framework for High-Difficulty Video-based Person Re-Identification (CG-CLIP), Hamano et al., 2026 — https://arxiv.org/abs/2604.07740
- Unleashing the Potential of Tracklets for Unsupervised Video Person Re-Identification (SSR-C), Meng et al., TIFS 2025 — https://arxiv.org/abs/2406.14261
- Cluster Contrast for Unsupervised Person Re-Identification, Dai et al., 2021 — https://arxiv.org/abs/2103.11568
- Contrastive Learning for Sports Video: Unsupervised Player Classification, Koshkina et al., CVPRW 2021 — https://arxiv.org/abs/2104.10068
- CLIP-ReID, Li et al., AAAI 2023 — https://arxiv.org/abs/2211.13977 ; https://github.com/Syliz517/CLIP-ReID
- SOLIDER, Chen et al., CVPR 2023 — https://arxiv.org/abs/2303.17602 ; https://github.com/tinyvision/SOLIDER-REID
- SportsMOT / MixSort, Cui et al., 2023 — https://arxiv.org/abs/2304.05170
- Domain-Guided Masked Autoencoders for Unique Player Identification, Balaji et al., 2024 — https://arxiv.org/abs/2403.11328 (solo resumen)
- Broadcast2Pitch, Oo et al., WACV 2026 — https://openaccess.thecvf.com/content/WACV2026/papers/Oo_Broadcast2Pitch_Game_State_Reconstruction_from_Unconstrained_Soccer_Videos_WACV_2026_paper.pdf (no abierto: 403)

Código, pesos y documentación:
- Roboflow `reid` (OSNet soccernet / sportsmot, protocolo de re-asociación) — https://github.com/roboflow/re-ID ; guías en `docs/guides/evaluation.md` y `docs/guides/loading.md`
- torchreid MODEL_ZOO — https://github.com/KaiyangZhou/deep-person-reid/blob/master/docs/MODEL_ZOO.md
- SoccerNet ReID (protocolo y clasificación) — https://github.com/SoccerNet/sn-reid
- Configuración de PRTReID en el baseline GSR — https://github.com/SoccerNet/sn-gamestate/blob/main/sn_gamestate/configs/modules/reid/prtreid.yaml
- Configuraciones de KPR y BPBreID en TrackLab — https://github.com/TrackingLaboratory/tracklab/tree/main/tracklab/configs/modules/reid
- Licencia de PRTReID / BPBreID / KPR — https://raw.githubusercontent.com/VlSomers/prtreid/main/LICENSE
- Local: `Soccer_Master/SoccerMaster/models/deformable_detr/deformable_detr.py` (líneas 232-320), `Soccer_Master/SoccerMaster/configs/default.yaml` (`DETR_HIDDEN_DIM`), `core/osnet.py`, `core/classification.py`
