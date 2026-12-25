# 05 · Calibración con coherencia temporal y tracking en el plano del campo

> Notas de investigación del 2026-12-23. Ángulo: pasar de «una H por fotograma, independiente, con 69-75 % de cobertura y
> una H propagada con p90 de 13-15 m» a una cámara continua con incertidumbre, y usar el plano del campo al asociar.
> No repite `Estado del arte procesado de cámara/calibracion_normalizacion_geometrica.md` (retos, NBJW, PnLCalib y
> BroadTrack a alto nivel) ni las notas hermanas 04 (GSR) y 06 (cámaras amateur): baja a lo temporal y a lo implementable.
>
> **Marcas de evidencia.** [P] leído en la fuente primaria en esta sesión (HTML o PDF del artículo, README, LICENSE).
> [S] visto solo en un buscador, en la tabla de otro artículo o en el documento previo del repositorio sin reabrir la fuente.
> [M] medido en nuestro repositorio (§7.34 y §7.44). [L] leído en el código local (`models/homography/PnLCalib`,
> `core/homography.py`). «Inferencia» = razonamiento propio, sin fuente que lo mida.
>
> **Aviso de comparabilidad.** JaC@5 depende de la resolución: 5 px a 1920×1080 (SN-GSR) es cuatro veces más estricto en
> área que a 960×540 (SN22/SN23). Ninguna cifra de SN-GSR es comparable con una de SN23.

## 1. Lo más importante

1. **No hay un calibrador por fotograma abierto que mejore a PnLCalib «tal cual».** Los tres que lo superan en 2026 no
   tienen código: Broadcast2Pitch (JaC@5 69,38 en SN-GSR test a 1080p frente a 56,88 de BroadTrack y 37,14 de NBJW [P]),
   Theiner 2026 (SN22-center 82,8 frente a 75,3 de NBJW con los mismos segmentos [P]; «el código se publicará») y
   TacticalCalib (SN23 FS 64,1 frente a 60,9 [P]). Nadie ha medido PnLCalib en SN-GSR: solo NBJW.
   <https://openaccess.thecvf.com/content/WACV2026/papers/Oo_Broadcast2Pitch_Game_State_Reconstruction_from_Unconstrained_Soccer_Videos_WACV_2026_paper.pdf>
2. **Lo temporal rinde más que cambiar de detector.** BroadTrack usa los mismos puntos clave de NBJW y pasa de JaC@5 37,14
   a 56,88, de 10,28 a 5,02 px de error medio y de 93,67 % a 100 % de cobertura en SN-GSR [P]. De esa ganancia, el
   coeficiente radial k1 aporta +12 puntos (42,09 → 54,1), el flujo óptico +1,9 y el trípode +0,8 [P]. Su licencia es de
   EVS, solo investigación no comercial y las obras derivadas pasan a EVS [P]: sirve la idea, no el código.
   <https://arxiv.org/html/2412.01721v1> · <https://raw.githubusercontent.com/evs-broadcast/BroadTrack/main/LICENSE>
3. **Fijar el centro de la cámara por plano es la receta estándar, y es barata.** La propia verdad de SoccerNet-GSR se
   construyó así: mediana de la posición 3D de la secuencia y método de dos puntos (pan, tilt, focal) en los fotogramas
   con pocas líneas [P]. Theiner 2026 estima el centro optimizando 5 fotogramas al azar con posición compartida y coincide
   con el trípode de BroadTrack a 0,1-0,3 m [P]. BroadTrack con centro fijo da 50,97 (aún +13,8 sobre NBJW) [P].
   <https://arxiv.org/html/2404.11335v1> (suplemento A) · <https://openaccess.thecvf.com/content/CVPR2026W/CVsports/papers/Theiner_Unified_Sports_Field_Registration_with_Lens_Distortion_Modeling_CVPRW_2026_paper.pdf>
4. **Con el centro fijo bastan 2 puntos, no 4.** El modelo queda en 3 incógnitas (pan, tilt, focal; roll ≈ 0). El método de
   dos puntos de Chen, Zhu y Little aguanta ruido de σ = 3 px con error de rotación < 0,02° y de focal < 2,5 px en
   sintético [P]; la reinicialización de dos puntos de BroadTrack da JaC@5 75,25 en SN23 (NBJW 73,7) con CR 69,8 [P].
   Además convierte el fallo que medimos en amateur (4-6 puntos, reproyección 0 px, 54 % de H falsas [M]) en un problema
   sobredeterminado en el que el residuo sí discrimina (inferencia).
   <https://ar5iv.labs.arxiv.org/html/1801.09005>
5. **PnLCalib ya trae un calibrador secuencial sin documentar.** `utils/utils_calib_seq.py` (clase `SequentialCalib`) de
   nuestra copia local (commit 8c87391, 2026-03-17) optimiza por mínimos cuadrados no lineales (`least_squares`, método
   trf) puntos + líneas + correspondencias de flujo Lucas-Kanade + k1, partiendo de la cámara del fotograma anterior y
   enmascarando las cajas de jugadores (`build_person_mask`) [L]. Ni el README ni el
   artículo v5 lo mencionan o lo evalúan [P]. GPL-2.0-or-later.
   <https://github.com/mguti97/PnLCalib>
6. **Nuestra caché solo guarda la H.** `core/homography.py` llama a `get_homography_from_ground_plane` (DLT + RANSAC sobre
   puntos del suelo, `pnl_refine=False`) y escribe `homography`, `num_keypoints` y `reprojection_error` [L]. No se guardan
   puntos clave, líneas ni parámetros de cámara: todo lo temporal obliga hoy a repetir la pasada de GPU. Volcarlos una vez
   deja el resto iterable en CPU.
7. **La calibración mueve la asociación, no solo la posición.** Broadcast2Pitch, con el mismo detector y tracker: H por
   puntos (DLT + RANSAC) GS-HOTA 48,23 y GS-AssA 66,91; H por líneas + círculo + puntos 58,51 y 76,72 [P]. SportsSUSHI, en
   SoccerNet-Tracking test con cajas reales: añadir la posición en el campo (H de NBJW por fotograma) sube HOTA de 85,37 a
   89,22 y AssA de 79,36 a 84,25 [P].
   <https://arxiv.org/html/2502.21242>
8. **Tracking con Kalman en el plano y cámara móvil: hay indicios, no una prueba en fútbol de TV.** Constructor.tech
   (GS-HOTA 63,81) asocia con DeepSORT en coordenadas del campo, sin ablación [P]. FieldMOT gana solo cuando hay cambios
   de cámara (IDF1 0,482 frente a 0,219 de Deep-EIoU, en un dataset sintético) y empata con BoT-SORT en una sola cámara
   (0,625 frente a 0,660) [P]. UCMCTrack exige una H fija por secuencia; IMM-JHSE mete la H en el estado de cada track
   (+2,64 HOTA en DanceTrack sobre UCMCTrack+) pero no se ha probado en deporte [P].
   <https://openaccess.thecvf.com/content/CVPR2025W/CVSPORTS/papers/Chen_FieldMOT_A_Field-Registered_Multi-Object_Tracking_for_Sports_Videos_CVPRW_2025_paper.pdf> · <https://arxiv.org/html/2409.02562>
9. **La incertidumbre de la posición proyectada tiene forma cerrada.** Σ_campo ≈ J_z Σ_z J_zᵀ + J_h Σ_h J_hᵀ (ruido del pie
   de la caja + ruido de la cámara) [P]; UCMCTrack usa el primer término con Σ_z = diag((σ·ancho)², (σ·alto)²) [P]; el error
   de distancia crece aproximadamente con el cuadrado de la distancia a la cámara [P]. Coincide con nuestra medida: 2,2 m
   con cajas de menos de 60 px frente a 0,7-0,9 m con el resto [M].
   <https://arxiv.org/html/2312.08952v2> · <https://arxiv.org/html/2604.10805v2>
10. **Planos y repeticiones: no hay detector moderno con código; la receta vigente es TransNetV2 + estabilidad de la
    cámara.** TransNetV2 sin afinar da F1 0,89 en cortes de fútbol (tolerancia de 2 fotogramas) y clasificar «plano de
    cámara principal» por el cambio medio de la H dentro del plano da F1 0,88 [P]. En SoccerNet-v2 hay un cambio de cámara
    cada 9 s, el 14,2 % con cortinilla de logo, y el 13,3 % de los planos son repetición [P].
    <https://ar5iv.labs.arxiv.org/html/2110.11107> · <https://ar5iv.labs.arxiv.org/html/2011.13367>

## 2. Calibradores por fotograma 2023-2026 (pregunta 1)

Cifras de JaC@5 / JaC@10 / CR. «SN-GSR» = 49 secuencias de 30 s de test a 1920×1080.

| Método (autor, sede) | Idea | SN22-center (540p) | SN23 (540p) | SN-GSR (1080p) | Velocidad | Código y licencia (último commit) |
|---|---|---|---|---|---|---|
| TVCalib (Theiner y Ewerth, WACV 2023, 2207.11709) | Segmentación + descenso de gradiente sobre el error de reproyección de segmentos | 54,8-57,6 / — / 100-93,7 [S] | 52,9 / 73,4 / 66,5 [P vía BroadTrack] | 19,88 / 50,42 / 99,93; MRE 12,4 px [P vía BroadTrack] | 7,6 FPS el módulo en la línea base de GSR [S] | MIT [P]; 2023-12-02 |
| Sportlight (Falaleev y Chen, MMSports 2024, 2410.07401) | 57 puntos + líneas, HRNetV2-w48, `calibrateCamera` por subconjuntos | — | 76,7 / — / 73,4 [P vía Theiner 2026] | — | 44 + 34 ms por imagen en RTX 3090 [S] | Sin fichero de licencia [P]; 2024-12-30 |
| soccersegcal (Spiideo, reto 2023) | Segmentación en 6 clases + optimización por renderizado diferenciable (pytorch3d) | — | 54,3 / — / 100 [P vía Theiner 2026] | — | sin dato | MIT [P]; 2023-08-03 |
| NBJW (Gutiérrez-Pérez y Agudo, CVPRW 2024, 2404.08401v2) | Puntos clave + extremos de líneas, RANSAC + DLT + LM | 75,3 / 89,4 / 97,8 [P vía Theiner 2026] | 73,7 / 86,7 / 77,5 [P vía BroadTrack] | 37,14 / 68,24 / 93,67; MRE 10,28 px [P vía BroadTrack] | sin dato publicado | GPL-2 [P]; 2024-10-25 |
| **PnLCalib** (ídem, CVIU 2026, 2404.08401v5) | NBJW + refinado no lineal con puntos y líneas (PnL), peso α = 0,6 | 80,6 / — / — ; FS 79,5 [P] | FS 61,8 [P] | **sin medir** | 164-439 ms por fotograma según votación y PnL [P]; 26 ms por fotograma las dos redes en fp16 [M] | Código GPL-2.0-or-later, pesos CC BY 4.0 [P]; 2026-10-26 |
| KpSFR (Chu, CVPRW 2022) | Rejilla de puntos como segmentación de instancias | — | — | — | 1,5 FPS en RTX 3090, 73 M de parámetros [P vía Claasen 2023] | MIT [P]; 2022-10-10 |
| SoccerMaster, cabeza de registro (CVPR 2026, 2512.11016) | Mapas de calor de puntos y líneas + PnL de PnLCalib | FS 75,8 afinado a 512×512 (PnLCalib 78,6 a 960×540) [S] | FS 56,2 (PnLCalib 60,9) [S] | — | sin dato | ver `docs/comparativa_benchmark.md` |
| Vistas centrales (Magera, 2504.20052; cap. 5 de su tesis) | 8 puntos + 8 líneas a partir del círculo central y la línea de medio campo | — | — | subconjunto central: PnLCalib 22,4, TVCalib 10,2 [S] | — | no localizado |
| **Broadcast2Pitch** (Oo et al., KIST, WACV 2026 oral) | EfficientNetV2-S + U-Net con atención a 384×384: 97 puntos y 18 líneas; LM conjunta de líneas, círculo y puntos sobre la H | — | — | **69,38 / 92,84 / 100**; MRE 4,47, mediana 2,21 px [P] | sin dato (una RTX 4090) | **No publicado** (ni en el artículo ni en buscadores) |
| **Theiner 2026** (Theiner, Müller-Budack, Ewerth, CVPRW 2026) | LM sobre segmentos (no puntos) con cámara completa + k1; un fotograma, varios o vídeo «sin tracking» | 82,8 / 92,5 / 98,0 con k1; 80,0 / 92,4 / 96,8 sin k1 (segmentos de NBJW) [P] | 76,0 / 85,5 / 74,1 [P] | 47,8 / 77,6 / 94,0 a 1 FPS (67,0 / 91,6 / 92,8 con segmentos anotados) [P] | sin dato | «Se publicará»; no localizado |
| TacticalCalib (Fan et al., WACV 2026) | Regresión directa de la pose 6-DoF para cámara táctica | — | 78,2 / 88,4 / 80,7; FS 64,1 (PnLCalib 76,7 / 87,2 / 79,5; 60,9) [P] | — | sin dato | No publicado |

Lectura:

- **Respuesta a la pregunta: no.** El único claramente mejor en vídeo a 1080p (Broadcast2Pitch) no tiene código y entrena
  con el train de SN-GSR. Lo que enseña es reproducible: el salto viene de optimizar la H con **líneas y círculo como
  residuos densos**, no de un detector mejor (48,23 → 56,39 de GS-HOTA al pasar de puntos a líneas + círculo, 58,51 con
  los tres [P]). PnLCalib ya tiene ese refinado (`pnl_refine`, +3,2 % de FS en SN23 [P]) y nosotros lo llevamos
  **desactivado** [L].
- En SN-GSR, Theiner 2026 sin tracking (47,8) queda por debajo de BroadTrack (56,9) con los mismos segmentos de NBJW, y sube
  a 67,0 con segmentos anotados: el techo lo pone el localizador de marcas, que falla en la franja entre el área y el
  centro del campo (pocas marcas, desenfoque de movimiento) [P]. Es la misma franja en la que nosotros perdemos cobertura.
- Novedades del repositorio de PnLCalib desde nuestra integración [P README]: peso α en el refinado PnL («mejora en todos
  los bancos», 2026-03-10), optimización de distorsión de lente en `utils/utils_calib_wp.py` y pesos afinados en WorldPose
  (`SV_FT_WP_kp`, `SV_FT_WP_lines`; Mundial 2022, cámara principal). Ninguno medido por nosotros.
- Licencias: TVCalib, KpSFR, soccersegcal, UCMCTrack e IMM-JHSE son MIT; NBJW y PnLCalib GPL-2; sn-gamestate y PTZ-Calib
  GPL-3; BroadTrack no comercial; Sportlight, PTZ-SLAM, FieldTrack y sports-SUSHI sin fichero de licencia [P].

## 3. Seguimiento temporal de la cámara (pregunta 2)

### 3.1 Métodos y cifras

| Método | Estado y parámetros | Señales | Optimización | Deriva y cómo la corrige | Cifra frente a calibrar por fotograma | Código |
|---|---|---|---|---|---|---|
| **BroadTrack** (Magera et al., WACV 2025, 2412.01721) | f, k1, pan, tilt, roll, C (8); trípode: punto T fijo en todo el partido, distancia δ del eje óptico a T, C = T − δ·r₂ + λ·r₃ | Segmentación de marcas (TVCalib) resumida con *mean shift*; flujo Lucas-Kanade piramidal con jugadores enmascarados (RTMDet) y solo dentro del campo; puntos de NBJW para reiniciar | LM por fotograma desde κ(t−1) con pérdida de Cauchy: marcas + flujo (puntos del suelo del fotograma anterior reproyectados) + ω·trípode | Las marcas entran en la misma LM en cada fotograma. Confianza s = IoU entre marcas segmentadas y plantilla proyectada; s < 0,5 → reinicio de dos puntos (C = T, roll = 0) y se descarta el flujo | SN-GSR: 56,88 / 79,79 / CR 100, MRE 5,02 px frente a NBJW 37,14 / 68,24 / 93,67, 10,28 px. 33 reinicios en 49 secuencias, 15 fotogramas perdidos de media. 16 FPS [P] | Docker; licencia EVS no comercial [P]; 2025-02-17 |
| **PnLCalib `SequentialCalib`** [L] | K (f), k1, posición, rotación; estado del fotograma anterior (`prev_*`) | Puntos y líneas de las HRNet; flujo Lucas-Kanade (`compute_semantic_optical_flow`) con sus puntos 3D del suelo; máscara de cajas de jugadores | `scipy.optimize.least_squares` (trf) sobre `optimizer_seq`: residuos de puntos + distancia punto-línea + flujo, con `cv2.projectPoints` y k1 | `reinit_prev()`; sin criterio de confianza documentado | Sin cifras publicadas | En nuestra copia; GPL-2.0-or-later |
| **Theiner 2026**, vídeo «sin tracking» | Cámara completa + k1; posición regularizada hacia t_ref (sin penalización dentro de r₀ = 0,3 m, cuadrática fuera, λ = 0,5) | Segmentos de marcas | LM desde el fotograma anterior | Si la pose o la pérdida no son plausibles (τ = 0,01): reinicio con rejilla de FoV de 10° a 110° | SN-GSR: 47,8 / 77,6 / CR 94,0 frente a NBJW 37,1 / 68,2 / 93,7 [P] | No publicado |
| **BHITK** (Claasen y de Villiers, arXiv 2311.10361) | Puntos clave en imagen (Kalman lineal) + H y puntos del campo (Kalman extendido) | Afín entre fotogramas (GMC de OpenCV) como dinámica H_t = A_t·H_{t−1}; cualquier detector de puntos | Filtro de Kalman en dos etapas; covarianzas de proceso y medida estimadas con el train | El filtro predice cuando no hay puntos; sin reinicio explícito | CARWC (series): IoU_entero medio 85,77 → 92,29; error de proyección medio 0,32 → 0,25 m y mediano 0,28 → 0,22 m; supera a KpSFR (89,52; 0,42 m) con una red 30 veces más rápida [P] | Código del filtro no localizado (sí la herramienta de anotación) |
| **PTZ-SLAM** (Lu, Chen y Little, 1907.08816) | pan, tilt, focal; posición y primera pose conocidas | SIFT; rayos como *landmarks*; detector de jugadores | EKF + bosque aleatorio en línea para relocalizar | Relocalización con el mapa de *keyframes* | Fútbol, 333 fotogramas a 720p: error medio pan 0,08°, tilt 0,08°, focal 63,7 px; EKF sobre H: 0,74°, 0,13°, 179 px [P]. En SN-GSR: 25,87 / 45,28, y el código se cae a los ~200 fotogramas (CR 26,67) [P vía BroadTrack] | Sin licencia; 2020-07-18 |
| Constructor.tech (Golovkin, CVPRW 2025, 2504.06357) | 7 parámetros por fotograma (red) | — | Savitzky-Golay con 15 fotogramas de retardo; corrige como mucho ±2° y ±2 m | Solo suaviza | GS-HOTA 63,81; sin ablación [P] | No |
| lianyou, GSR-3 (SoccerNet 2025) | [pan, tilt, roll, focal] con el resto fijo | PnLCalib + corrección radial | Suavizado temporal | — | 3.º, GS-HOTA 62,76 [S]; sin ablación | No |
| Playbox & MIXI, GSR-4 | BroadTrack | Flujo óptico | Propaga parámetros desde «varios fotogramas estables» | — | 4.º, 61,64 [P]; sin ablación | No |
| GSR-13 (SoccerNet 2025) | H | NBJW + puntos auxiliares seguidos con Lucas-Kanade | RANSAC sobre los puntos seguidos | Anclas fiables = IoU entre la segmentación de campo de una U-Net y la que da la H de NBJW | «Hasta +4 %» en GS-HOTA y LocSim sobre NBJW, sobre todo sin marcas [P] | No |
| Citraro et al. (2003.14109) | Cámara por descomposición de H | Puntos semánticos + posiciones de jugadores conocidas por multicámara | Filtro de partículas | — | 20-30 FPS; no aplicable sin posiciones externas [P] | — |
| PTZ-Calib (Guo et al., 2502.09075) | PTZ + k1, k2, p1, p2 | Rasgos genéricos | Ajuste de haces incremental sobre imágenes de referencia; relocalización en línea | Sin deriva: cada fotograma se relocaliza contra el mapa | Evalúa en un subconjunto de WC14 [P] | GPL-3 [P]; 2025-10-15 |
| pitchtrack (ginzburg-dev, sin artículo) | H(t) en un plano continuo | Observaciones del campo + flujo enmascarado + RANSAC | Propaga y reinicia; cada fotograma `valid`, `predicted` o `invalid` | Reinicio | Sin cifras [P README] | MIT [P]; 2026-10-16 |
| **Nuestro `core/camera_motion.py`** [M] | H | Flujo disperso a 480×270 + RANSAC | Encadena H_t = H_a·W(t→a) desde anclas fiables, hasta 5 s | Ninguna dentro del tramo | 1,2 m a 0-2 s, 2,5 m a 2-5 s, 4,4 m a 5-15 s, 18 m a 15-30 s (La Roca); en FOOTPASS 1,1-2,6 m de mediana y 13-15 m de p90 | propio |

### 3.2 Qué explica nuestro p90 de 13-15 m y qué hacen distinto los que no derivan

- **Encadenamos; ellos reoptimizan.** `H_t = H_a·W` acumula el error de cada par y no usa ninguna evidencia del campo dentro
  del tramo. BroadTrack y `SequentialCalib` usan el flujo solo como residuo adicional de una optimización que en cada
  fotograma también ve las marcas; cuando la confianza cae, reinician. El flujo aporta poco a la métrica por fotograma
  (+1,9 de JaC@5) pero suaviza la focal [P].
- **Estimamos 8 grados de libertad; ellos 3-5.** Una H libre puede absorber cualquier error. NBJW, que no restringe la
  cámara, mueve el punto focal hasta 20 m dentro de una misma secuencia de 30 s [P]. Con el centro fijo y roll ≈ 0 quedan
  pan, tilt y focal, que en una cabeza profesional varían con suavidad [P].
- **No modelamos k1.** En SN-GSR es el componente que más pesa (+12 de JaC@5 [P]); en SoccerNet-calibration el *pinhole*
  con un coeficiente radial sube de 78,7 a 83,1 [S]. Theiner 2026: k1 = 0,05 equivale a unos 12 px en el borde largo a
  1920×1080 [P]. Sportlight, en cambio, no mejoró al optimizar la distorsión con puntos ruidosos [S]: funciona con
  residuos de líneas o segmentos, no con pocos puntos.
- **Limitación física conocida («efecto vértigo»):** con la escena lejos, posición y focal se compensan; BroadTrack
  sigue viendo variaciones de alta frecuencia en la focal [P]. Es otro motivo para fijar el centro y suavizar la focal.
- El refinado en línea de Nie et al. (2021) no mejoró nada en CARWC porque su autoverificación casi nunca falla [P vía
  Claasen 2023]; Theiner 2022 descartó un suavizado de H por coste (< 1 FPS) y ganancia menor [P].

### 3.3 Ajuste por lotes y suavizado (lo que proponemos montar)

Ningún trabajo abierto hace el ajuste por lotes de un plano entero; BroadTrack y Theiner son causales, Constructor.tech
suaviza con 0,5 s de retardo, y Theiner sugiere Savitzky-Golay como posproceso [P]. Como nosotros procesamos en diferido,
podemos hacer el equivalente fuera de línea (inferencia, piezas estándar):

- Incógnitas por plano: C compartido (o tomado del partido), k1 en función de la focal, y (pan, tilt, f) por fotograma.
- Residuos: (i) reproyección de puntos y líneas donde el detector los da, con pérdida robusta; (ii) correspondencias de
  flujo entre fotogramas consecutivos — para una cámara que solo rota y hace zoom, el *warp* entre fotogramas es
  K_t·R_t·R_{t−1}ᵀ·K_{t−1}⁻¹ y **no depende de la escena**, así que restringe la rotación y el zoom relativos incluso sin
  ninguna línea visible; (iii) suavidad (segundas diferencias de pan, tilt y log f).
- Es un problema de mínimos cuadrados disperso (tridiagonal por bloques): `scipy.optimize.least_squares` con jacobiano
  disperso, o un Kalman con suavizador RTS sobre (pan, tilt, log f). Su covarianza a posteriori es la incertidumbre de
  cámara que pide la pregunta 7.
- Advertencia: BroadTrack mide que suponer el punto focal exactamente fijo cuesta 6 puntos de JaC@5 (50,97 frente a
  56,88) [P]; una regularización suave al estilo de Theiner (r₀ = 0,3 m) queda entre ambos.

## 4. Parametrización PTZ con centro fijo (pregunta 3)

| Cuestión | Qué dicen las fuentes |
|---|---|
| Modelo | P = K·Q_tilt·Q_pan·S·[I | −C]: C y la rotación de la base S fijos; f único (píxel cuadrado, punto principal en el centro) [P PTZ-SLAM, dos puntos]. BroadTrack añade roll, k1 y el trípode (T, δ, λ) [P] |
| Puntos mínimos | H libre: 4 puntos (8 grados de libertad). Centro y base conocidos, roll = 0: **2 puntos** (3 incógnitas, 4 ecuaciones) [P]. Con roll libre, 2 puntos exactos; con k1, 3. Con la focal heredada del vecino, 1 punto fija pan y tilt (inferencia). Una línea aporta 2 restricciones; el círculo central + la línea de medio campo dan 8 puntos y 8 líneas [P Magera 2025] |
| Algoritmo de dos puntos | Focal por las ecuaciones de Gedikli, pan y tilt iniciales apuntando al baricentro, ≤ 5 iteraciones, RANSAC si hay más puntos y LM final [P BroadTrack]; variante original: focal con 2 puntos, pan/tilt con 1 y LM con ambos [P Chen 2018] |
| Robustez | Sintético: σ = 3 px de ruido → rotación < 0,02° y focal < 2,5 px; tolera error en la posición y rotación de la base; real: > 85 % de las imágenes con error de rotación < 1° [P Chen 2018] |
| Estimar el centro | (a) Mediana de la posición 3D de los fotogramas bien calibrados de la secuencia (así se hizo la verdad de SN-GSR) [P]. (b) Optimización conjunta de k = 5 fotogramas al azar (p. ej. del primer minuto) con posición compartida y orientación y focal propias: coincide con BroadTrack a 0,1-0,3 m [P Theiner 2026]. (c) Correr el seguimiento sin restricción y ajustar T y δ después; en el clip de Bundesliga, con los primeros 5 000 fotogramas [P BroadTrack]. (d) Valores por defecto: cámara principal (0, 55, −12) m, 16 m (±36, 55, −12), detrás de portería alta (−65, 0, −15); estadio grande (0, 90, −18) [P BroadTrack] |
| ¿Por partido o por plano? | La cámara principal no se mueve en todo el partido (T «fijo durante todo el partido» [P]). Práctica segura: estimar el centro por plano y agrupar los planos cuyo centro coincide (principal, 16 m izquierda y derecha, detrás de portería); un plano cuyo centro no cae en ningún grupo no es de una cámara útil (inferencia) |
| Distorsión radial | Un solo coeficiente k1 en coordenadas normalizadas basta; órdenes superiores y tangencial son superfluos [P BroadTrack]. Theiner 2026 desacopla k1 de la focal para que converja (sin desacoplar, CR 98,0 → 87,0) y regulariza con λ = 0,001 [P] |
| Pocos puntos, sin líneas | BroadTrack reinicia con 2 puntos y sostiene con flujo; aun así las pérdidas coinciden con marcas escasas [P]. Theiner 2026 no calibra bien entre el área y el centro del campo [P]. En vistas centrales los calibradores caen a JaC@5 10-22 [S] |

Para **cámara amateur** el supuesto de centro fijo vale por tramo (la cámara de La Roca cambia de sitio [M]), no por
partido; el punto de vista bajo y el zoom cerrado dejan a menudo menos de 2 marcas: ahí solo sostiene el flujo, con
incertidumbre creciente. Detalle en la nota 06.

## 5. Detección de H malas (pregunta 4)

| Criterio | Fuente | Umbral publicado | Coste para nosotros |
|---|---|---|---|
| Jugadores proyectados dentro del campo con margen ρ | Theiner et al. 2022 (autoverificación) [P] | ρ = 3 m (probaron 2-5 m: más estricto descarta más sin mejorar) | Ya lo hacemos: ≥ 3 jugadores y ≥ 90 % dentro [M] |
| IoU entre marcas segmentadas y plantilla proyectada | BroadTrack [P] | s < 0,5 → reinicio | Necesita el mapa de líneas (lo tenemos en la pasada de PnLCalib) |
| IoU entre la segmentación del césped y el campo que predice la H | GSR-13 [P] | no publicado | Una U-Net ligera o un umbral de color |
| Pérdida de reproyección normalizada | TVCalib, Theiner 2026 [P] | τ = 0,01 (Theiner) | Ya filtramos por 25 px; **no sirve con 4-6 puntos y 8 grados de libertad** (0,0 px en las H falsas [M]) |
| Posición de cámara plausible | BroadTrack (priors por tipo de cámara) [P]; NBJW se desplaza hasta 20 m [P] | distancia al centro del plano; Theiner tolera 0,3 m | Requiere parámetros de cámara (`heuristic_voting` de PnLCalib los da [L]) |
| Roll ≈ 0 | BroadTrack reinicia con roll = 0 [P]; GSR-14 (2024) usa el roll como indicador de error [S] | no publicado | Igual que el anterior |
| Focal y FoV plausibles y continuos | Theiner 2026: rejilla de 10° a 110° [P]; PTZ-SLAM: la focal pasa de 4 000 a 2 000 px en 2 s a 720p [P] | cotas por partido | Igual |
| Cambio de H entre fotogramas consecutivos del plano | Theiner et al. 2022 [P] | media por plano ≤ τ → cámara principal (F1 0,88) | Solo las H ya volcadas |
| Coherencia con el *warp* de flujo | Nuestro validador (dejar fuera cada H y predecirla desde su vecina) [M] | 1-2,5 m hasta 5 s | Ya existe; falta usarlo como filtro y no solo como validación |
| Corrección del suavizador demasiado grande | Constructor.tech limita a ±2° y ±2 m [P] | lo que exceda es un atípico (inferencia) | Sale gratis del ajuste por lotes |
| Lado del campo (simetría) | PnLCalib distingue izquierda y derecha por el protocolo de evaluación [P]; ambigüedad documentada [S] | — | Con el centro fijo, una H reflejada coloca la cámara al otro lado del campo: se descarta sola (inferencia) |

Orden recomendado, de barato a caro: centro, roll y focal plausibles → coherencia temporal → jugadores dentro → IoU de marcas.

## 6. Tracking en coordenadas del campo (pregunta 5)

| Trabajo | Dónde asocia | Cámara | Evidencia | Código |
|---|---|---|---|---|
| UCMCTrack (Yi et al., AAAI 2024, 2312.08952) | Kalman de velocidad constante en el suelo, estado [x, ẋ, y, ẏ]; distancia de Mahalanobis «mapeada» D = εᵀS⁻¹ε + ln\|S\| con S = HPHᵀ + R_k y R_k = C·R_uv·Cᵀ | **Una H por secuencia** (anotada a mano en el primer fotograma); el movimiento de cámara entra como ruido de proceso Q = G·diag(σx, σy)·Gᵀ | DanceTrack test HOTA 63,4 (UCMCTrack+ 63,6) [P vía IMM-JHSE]; MOT17 test 65,8 con CMC [P]. Pasar de IoU a distancia en el suelo sin la covarianza correlacionada **empeora**; con ella supera al IoU [P]. > 1 000 FPS dadas las detecciones [P] | MIT; 2024-03-26 |
| IMM-JHSE (Claasen y de Villiers, 2409.02562) | Suelo + caja: mezcla la distancia de Mahalanobis en el suelo con el BIoU en imagen según la probabilidad del modelo | La H va **en el estado de cada track** y evoluciona con el afín entre fotogramas; dos modelos (cámara estática y dinámica) en un IMM; ruido de proceso y de medida dinámicos | DanceTrack test: +2,64 HOTA, +6,72 IDF1, +4,11 AssA sobre UCMCTrack+; KITTI coches +2,11 HOTA. Ablación (val): sin ruido de medida dinámico 63,81 → 60,80; sin el modelo de cámara dinámica 61,19; sin BIoU 63,03 [P]. Necesita una H inicial | MIT; 2024-11-25 |
| Constructor.tech (2504.06357) | DeepSORT en coordenadas del campo; veta giros de 180° en un fotograma y usa la incrustación de equipo | Cámara por fotograma + Savitzky-Golay | GS-HOTA 63,81, GS-AssA 82,23 [P]; sin ablación del plano. Fusión posterior con no solape temporal, **distancia recorrible en el hueco** y equipo coherente: «90 % menos de tracklets» (cifra genérica, sin tabla) [P] | No |
| FieldMOT (Chen et al., CVPRW 2025) | Kalman [x, y, ẋ, ẏ] en el campo, sin IoU, con ORU y apariencia; **dos trackers por track**: campo (principal) e imagen (Deep OC-SORT) cuando falla la proyección (< 4 puntos) | H por fotograma con puntos en rejilla; pensado para cambios de cámara | Dataset **sintético** con cambios de cámara: IDF1 0,482 y 10 540 cambios de identidad frente a 0,219 y 24 063 de Deep-EIoU y 0,175 y 17 879 de BoT-SORT; MOTA 0,805 frente a 0,831 de BoT-SORT (más falsos negativos). **Una sola cámara:** 0,625 y 4 879 frente a 0,660 y 4 545 de BoT-SORT [P] | github.com/maomao726/FieldTrack, sin licencia; 2024-12-07 |
| SportsSUSHI (Koshkina y Elder, 2502.21242) | Grafo jerárquico fuera de línea; la arista lleva la distancia en metros entre nodos, además de ReID, dorsal y equipo | H de NBJW por fotograma | SoccerNet-Tracking test, cajas reales: SUSHI con ReID afinado 85,37 HOTA / 79,36 AssA → + posición en el campo 89,22 / 84,25 → + dorsal 89,78 / 85,35 (9 capas) [P] | github.com/mkoshkina/sports-SUSHI, sin licencia; 2025-03-03 |
| Broadcast2Pitch | Deep-EIoU en imagen; el plano entra en la fusión (τ_spatial = 0,8) | H por fotograma | Solo con mejor H: GS-AssA 66,91 → 76,72 [P] | No |
| Línea base de SN-GSR | StrongSORT en imagen | TVCalib | Sus experimentos con oráculo señalan calibración y localización como las piezas que más hunden el GS-HOTA [P, sin cifra extraída] | GPL-3 |

Lectura para nuestra cadena:

- **No sustituir el IoU por la distancia en el suelo.** UCMCTrack empeora si quita el IoU sin modelar la covarianza [P];
  FieldMOT pierde detección y empata en una sola cámara [P]; IMM-JHSE pierde 0,8 HOTA sin el término de caja [P]. Lo que
  suma es **añadir** el plano como coste o como puerta.
- **Dónde está la ganancia medida:** en la asociación a largo plazo (SportsSUSHI +4,9 de AssA; Broadcast2Pitch +9,8 de
  GS-AssA con mejor H). Encaja con nuestro diagnóstico: el fallo es la fragmentación (122-153 fragmentos por jugador y
  mitad [M]), no el emparejamiento fotograma a fotograma.
- **Qué exige:** posición con incertidumbre. Interpolar huecos de 1-3 s no nos ayudó porque cosía identidades distintas
  [M]; una puerta de Mahalanobis con covarianza realista (grande en el fondo del campo y con H propagada) permite
  rechazar esas uniones en vez de aceptarlas a ciegas.
- **Suavizado en metros:** con Broadcast2Pitch en SN-GSR test, la velocidad derivada tiene un error absoluto medio de
  0,485 m/s y correlación 0,878 con ventana de 1,64 s; Kalman y Savitzky-Golay solo ayudan con ventanas cortas; descartan
  velocidades > 15 m/s [P, arXiv 2604.05636]. Nuestro estimador da 0,47-0,71 m/s de error vectorial mediano [M]: mismo
  orden, métricas distintas, no comparables.
- No se encontró ningún trabajo que compare, en fútbol de TV y con HOTA, un Kalman en el plano frente a uno en imagen.

## 7. Planos y tipo de cámara (pregunta 6)

| Recurso | Qué da | Cifra | Código |
|---|---|---|---|
| TransNetV2 (Souček y Lokoč) | Cortes y fundidos, genérico | En 20 partidos de SSET sin afinar: F1 0,71 / 0,83 / 0,89 con tolerancia de 0 / 1 / 2 fotogramas (precisión 0,86, exhaustividad 0,92 a 2 fotogramas) [P vía Theiner 2022] | MIT; 2021-07-28 |
| AutoShot (Zhu et al., CVPRW 2023, 2304.06116) | Sucesor por búsqueda de arquitectura, vídeo corto | +4,2 % de F1 sobre TransNetV2 en su dataset SHOT [S] | MIT; 2023-04-18 |
| OmniShotCut (arXiv 2604.24762) | Transformer con consultas de plano; 34,5 M de parámetros, entrada 128×96 | F1 de rango 0,881 (TransNetV2 0,814 [S]) en su banco [P] | Página de proyecto; código sin verificar |
| PERSIST (arXiv 2608.29287) | Variante de TransNetV2 con discriminador de persistencia | sin leer [S] | sin verificar |
| SoccerNet-v2, segmentación de cámara (Deliège et al., 2011.13367) | 13 clases de cámara por fotograma en 200 partidos; 116 687 cambios (583 por partido, uno cada 9 s); transición: corte 71,4 %, fundido 14,2 %, **logo 14,2 %**; directo 86,7 %, repetición de acción 10,9 %, otra repetición 2,4 % | Segmentación: CALF 47,3 mIoU (modelo básico 35,8). Fronteras (mAP a 1 s): histograma 78,5 (corte 83,2, fundido 54,1, logo 82,2), intensidad 64,0 (logo 28,5), contenido 62,2 (logo 35,5), CALF 59,6 (logo 61,8) [P] | `SoccerNet/sn-spotting` (2024-02-07), sin fichero de licencia visible |
| SoccerNet-v2, *replay grounding* | 32 932 planos de repetición enlazados a su acción | Es recuperar la acción repetida, no detectar la repetición | `SoccerNet/sn-grounding` |
| Theiner et al. 2022 (2110.11107) | Cortes con TransNet y «cámara principal» si el cambio medio de H dentro del plano ≤ τ | F1 0,88 (precisión 0,90, exhaustividad 0,87) [P] | no localizado |

Cómo excluyen las repeticiones los sistemas de tracking:

- **SN-GSR no lo necesita:** cada secuencia de 30 s es de una sola cámara [P]. Por eso ningún ganador de GSR publica un
  módulo de planos, y Broadcast2Pitch, pese al «unconstrained» del título, no describe ninguno [P].
- Theiner 2022: cortes + clasificación de cámara principal por estabilidad de la H [P].
- FieldMOT: no excluye; asume cambios de cámara y confía en el plano para conservar identidades [P].
- FOOTPASS no trae cajas en las repeticiones [M]: da gratis la etiqueta «plano útil» para medir un clasificador.
- La consulta de buscador devolvió «69,0 mIoU y 90,2 mAP» para SoccerNet-v2; **no coincide** con la tabla 3 leída (47,3 y
  78,5). Queda como no verificado.

Propuesta derivada (inferencia): cortes con TransNetV2; cortinilla de logo como pareja de fronteras con transición no
abrupta (el histograma ya las detecta con 82,2 mAP [P]); y tipo de plano con lo que ya calcula la calibración: centro de
cámara en el grupo «principal», focal en rango y pan/tilt suaves. Un plano entre dos logos es repetición.

## 8. Incertidumbre de una posición proyectada (pregunta 7)

Con u = (u, v, 1)ᵀ el pie de la caja y H la homografía imagen → campo: X = h₁·u, Y = h₂·u, W = h₃·u; x = X/W, y = Y/W.

- **Ruido de detección** (jacobiano respecto al píxel; es la matriz C de UCMCTrack [P]):
  J_z = (1/W)·[[h₁₁ − x·h₃₁, h₁₂ − x·h₃₂], [h₂₁ − y·h₃₁, h₂₂ − y·h₃₂]], con Σ_z = diag((σ_m·ancho)², (σ_m·alto)²).
- **Ruido de la cámara** (jacobiano respecto a los 9 elementos de H):
  J_h = (1/W)·[[uᵀ, 0, −x·uᵀ], [0, uᵀ, −y·uᵀ]].
- **Total:** Σ_x ≈ J_z·Σ_z·J_zᵀ + J_h·Σ_h·J_hᵀ, la descomposición habitual para Kalman en el suelo, puertas de Mahalanobis
  y cuantificación de la deriva [P, arXiv 2604.10805, que la cita como práctica común].
- **De dónde sale Σ_h:** (a) de la LM: σ²·(JᵀJ)⁻¹ sobre los residuos de puntos y líneas; con el modelo PTZ es una matriz
  de 3-5 parámetros que se propaga con un jacobiano numérico de la proyección (inferencia estándar); (b) del filtro: BHITK
  mantiene la covarianza de H en el Kalman extendido y estima proceso y medida con datos de entrenamiento [P]; (c) del
  suavizador RTS o del ajuste por lotes de §3.3; (d) empírica para la H propagada: nuestro error por distancia al ancla
  (1,2 / 2,5 / 4,4 / 18 m [M]) da directamente un ruido de proceso por segundo.
- **Forma del error:** crece aproximadamente con el cuadrado de la distancia a la cámara, y una perturbación de la H afecta
  sobre todo a la profundidad y poco a la posición lateral [P 2604.10805, simulación de más de 19 millones de muestras con
  homografías fijadas a mano; no es deporte]. Consecuencia: la elipse es alargada en la dirección cámara → jugador, y una
  puerta circular en metros es demasiado laxa de lado y demasiado estricta en profundidad.
- **Calibración de la incertidumbre con FOOTPASS** (propuesta): el banco de §7.44 ya da el error por tamaño de caja y por
  origen de la H; ajustar σ_m y la escala de Σ_h hasta que la distancia de Mahalanobis al cuadrado de las posiciones
  emparejadas siga una χ² de 2 grados de libertad (mediana ≈ 1,39).
- Referencias clásicas (covarianza de la H estimada, Criminisi et al.; Hartley y Zisserman) no reabiertas en esta sesión.

## 9. Qué nos sirve y cómo (ordenado por valor frente a coste)

Medida común: `scripts/estado_juego/tracking_vs_footpass.py` en los 3 partidos de val. Indicadores: fotogramas con H
(hoy 69-75 %), error de posición por origen de la H (modelo 0,54-0,62 m de mediana y 1,7-2,5 m de p90; propagada 1,1-2,6 m
y 13-15 m), fuera del campo, cambios de identidad por minuto (9-13) y fragmentos por jugador y mitad (122-153) [M].
FOOTPASS no hace falta para entrenar nada de lo que sigue: solo para medir.

| # | Qué | Pieza que cambia | Datos | Implementación | Cómputo | Licencia | Cómo se mide |
|---|---|---|---|---|---|---|---|
| 1 | **Volcar puntos clave, líneas y confianza por fotograma** (y los parámetros de cámara de `heuristic_voting`) | `core/homography.py`: caché nueva junto a `.homography.jsonl` | Ninguno | 0,5-1 día | La pasada de GPU que ya hacemos (≈ 1 h por partido a paso 5 [M]); después todo en CPU | GPL de PnLCalib, como hoy | Habilita 2-6; sin métrica propia |
| 2 | **Centro de cámara por plano + reajuste PTZ por fotograma** (dos puntos + LM con centro regularizado, roll ≈ 0) | Sustituye el `_solve` de H libre; H = función de (pan, tilt, f) | Ninguno | 2-3 días | CPU | Propia (ideas de Chen 2018, BroadTrack y Theiner 2026) | Cobertura (fotogramas con 2-3 puntos que hoy se descartan); error p90 con H del modelo; en amateur, porcentaje de H falsas (hoy 54 % [M]) |
| 3 | **Filtro de H malas en cascada** (§5) | `trusted_frames` ampliado | Ninguno | 1 día (tras 2) | CPU | Propia | Precisión y exhaustividad de «H buena» usando como verdad el error contra FOOTPASS |
| 4 | **Ajuste por lotes o RTS sobre (pan, tilt, log f) con el flujo como restricción** (§3.3), en lugar de encadenar | Sustituye `propagate` de `core/camera_motion.py` | Ninguno | 3-4 días | CPU; el flujo ya se calcula (≈ 0,25× tiempo real a 1080p [M]) | Propia | Error con H propagada (objetivo: p90 de 13-15 m hacia el de la H del modelo); cobertura; error por distancia al ancla |
| 5 | **Segmentar planos y marcar cámara principal** (TransNetV2 + grupo de centro de cámara + logos) | Etapa nueva antes de calibrar; reinicia cámara y tracker en cada corte | Ninguno (FOOTPASS da la etiqueta «sin cajas = no útil» para medir) | 1-2 días | GPU ligera (TransNetV2) | MIT | Cajas nuestras donde FOOTPASS no ve a nadie (hoy 58 701-89 455 por partido [M]); precisión de detección |
| 6 | **Covarianza de la proyección y puerta de Mahalanobis en el plano** al fusionar tracklets y al interpolar | Nueva función en `project_tracks`; la usa la asociación global (nota 01) | FOOTPASS para calibrar σ | 2-3 días | CPU | Propia (fórmula de UCMCTrack, MIT) | Pureza al fusionar; fragmentos por jugador; repetir «huecos ≤ 1 s / ≤ 3 s» de §7.44 con puerta |
| 7 | **k1 dentro del modelo** | Dentro de 2 y 4 | Ninguno | 1 día | CPU | Propia | Error en jugadores cerca de los bordes de la imagen; JaC si se monta SN-GSR |
| 8 | **Probar `SequentialCalib` de PnLCalib** como atajo a 2 + 4 | Llamada alternativa en `core/homography.py` | Ninguno | 1-2 días | Necesita el fotograma y las cajas: GPU de PnLCalib + optimización por fotograma en CPU (sin medir) | GPL-2.0-or-later | Mismos indicadores; compararlo con 2 + 4 |
| 9 | **`pnl_refine=True` y pesos WorldPose** | Config | Ninguno | 0,5 días | GPU: una pasada por variante; el refinado añade CPU (164 → 439 ms en su tabla, hardware distinto [P]) | GPL / CC BY 4.0 | Error con H del modelo y cobertura |
| 10 | **Coste de plano en la asociación en línea** (segunda pasada de BoT-SORT con distancia de Mahalanobis en el campo, al estilo IMM-JHSE: mezclada con el IoU, no en su lugar) | `core/tracking` | Ninguno | 4-6 días | CPU sobre detecciones volcadas | MIT (IMM-JHSE, UCMCTrack) | Cambios de identidad por minuto; duración mediana del tracklet |

Descartado o aplazado:

- **Código de BroadTrack:** licencia no comercial y obras derivadas propiedad de EVS [P]. Usarlo solo como referencia de
  lectura; si se quisiera como techo de comparación interna, consultarlo antes con el usuario.
- **Código de PTZ-SLAM:** sin licencia, sin mantenimiento desde 2020 y se cae a los 200 fotogramas [P].
- **UCMCTrack tal cual:** H fija por secuencia [P]; sí su fórmula de covarianza.
- **Reentrenar el detector de marcas** (lo que haría falta para acercarse a Broadcast2Pitch): requiere SN-GSR train y GPU;
  después de 1-4, que no necesitan entrenar.
- **PTZ-Calib** (mosaico de referencia + relocalización): atractivo para cámara amateur con pocas líneas, pero GPL-3 y sin
  prueba en campo de fútbol con césped sin textura; ver la nota 06.

Idea adicional para el banco (inferencia, sin medir): FOOTPASS da en cada fotograma la caja y la posición de campo de 6-11
jugadores visibles. Esas parejas pie de caja ↔ posición son «puntos clave de jugador» (como en Citraro et al. [P]) con los
que ajustar una cámara PTZ de referencia por fotograma. Daría una pseudo-verdad de pan, tilt y focal para medir cobertura y
error de la cámara directamente, y para calibrar Σ_h. Límite: la precisión del pie de la caja y la propia de FOOTPASS.

## 10. Huecos y dudas

- **PnLCalib en SN-GSR a 1080p:** nadie lo publica; no sabemos si está más cerca de 37 (NBJW) o de 57 (BroadTrack).
- **`SequentialCalib`:** sin documentación ni cifras; no se ha ejecutado. No sé si el autor lo considera estable.
- **Código de Broadcast2Pitch, Theiner 2026 y TacticalCalib:** buscado en el PDF y en buscadores, no localizado. El
  artículo de fatiga (2604.05636) dice apoyarse en «métodos GSR de código abierto» y usa Broadcast2Pitch: puede que exista
  un repositorio que no encontré.
- **Código de BHITK:** el artículo solo enlaza la herramienta de anotación; no verifiqué si IMM-JHSE (MIT) incluye el
  filtro de homografía reutilizable.
- **Efecto de la coherencia temporal en GS-HOTA:** solo hay la cifra vaga de GSR-13 («hasta +4 %»). Ni BroadTrack, ni
  Playbox & MIXI, ni lianyou, ni Constructor.tech publican ablación.
- **Kalman en el plano frente a imagen en fútbol de TV con cámara móvil:** no existe comparación publicada.
- **Detector de repeticiones o de cortinilla de logo con código (2023-2026):** no encontrado. La segmentación de cámara
  de SoccerNet-v2 no tiene sucesores localizados.
- **Tabla de oráculos de la línea base de SN-GSR:** leí el texto, no pude extraer las cifras de la tabla 2.
- **Sedes no verificadas en fuente primaria:** AAAI 2024 (UCMCTrack), BMVC 2019 (PTZ-SLAM), sede de BHITK e IMM-JHSE.
- **Tesis de Magera (ULiège, 2026):** abierta; contiene ProCC, BroadTrack, vistas centrales y un capítulo de focal a
  partir de planos de profundidad y líneas paralelas que no leí. Pide como trabajo futuro un banco temporal de calibración:
  hoy no existe métrica estándar de coherencia temporal.
- **Barrido de arXiv:** 16 consultas ordenadas por fecha (calibración, registro, homografía, GSR, plano del suelo, CMC,
  PTZ, cortes de plano, repeticiones, cámara de retransmisión, MOT en fútbol). La API devolvió 429 varias veces y la
  consulta de «shot boundary detection» falló dos veces: esa parte se cubrió solo con buscador. Semantic Scholar y OpenAlex
  estaban sin cuota, así que no pude listar quién cita a BroadTrack y PnLCalib.
- Cifras marcadas [S] de SoccerMaster, Sportlight, TVCalib en SN22, GSR-14 y vistas centrales: vienen del documento previo
  del repositorio, no reabiertas.

## 11. Fuentes

Calibración por fotograma
- PnLCalib v5 (CVIU 2026): <https://arxiv.org/html/2404.08401v5> · repositorio <https://github.com/mguti97/PnLCalib> · README <https://raw.githubusercontent.com/mguti97/PnLCalib/main/README.md>
- NBJW: <https://arxiv.org/html/2404.08401v2> · <https://github.com/mguti97/No-Bells-Just-Whistles>
- TVCalib: <https://arxiv.org/abs/2207.11709> · <https://github.com/MM4SPA/tvcalib>
- Sportlight: <https://arxiv.org/html/2410.07401v1> · <https://github.com/NikolasEnt/soccernet-calibration-sportlight>
- soccersegcal (Spiideo): <https://github.com/Spiideo/soccersegcal>
- KpSFR: <https://github.com/ericsujw/KpSFR>
- Broadcast2Pitch (WACV 2026): <https://openaccess.thecvf.com/content/WACV2026/papers/Oo_Broadcast2Pitch_Game_State_Reconstruction_from_Unconstrained_Soccer_Videos_WACV_2026_paper.pdf>
- Theiner, Müller-Budack, Ewerth, «Unified Sports Field Registration with Lens Distortion Modeling» (CVPRW 2026): <https://openaccess.thecvf.com/content/CVPR2026W/CVsports/papers/Theiner_Unified_Sports_Field_Registration_with_Lens_Distortion_Modeling_CVPRW_2026_paper.pdf>
- TacticalCalib (WACV 2026): <https://pure.ulster.ac.uk/ws/files/241155731/wacv_final.pdf>
- Can Geometry Save Central Views for Sports Field Registration?: <https://arxiv.org/html/2504.20052v1>
- ProCC, A Universal Protocol to Benchmark Camera Calibration for Sports: <https://arxiv.org/html/2404.09807v1>
- Tesis de F. Magera (ULiège, 2026): <https://orbi.uliege.be/bitstream/2268/349720/1/Magera2026Thesis.pdf>

Seguimiento temporal y PTZ
- BroadTrack: <https://arxiv.org/html/2412.01721v1> · <https://github.com/evs-broadcast/BroadTrack> · licencia <https://raw.githubusercontent.com/evs-broadcast/BroadTrack/main/LICENSE>
- Video-based Sequential Bayesian Homography Estimation for Soccer Field Registration (BHITK): <https://arxiv.org/html/2311.10361v2>
- Pan-tilt-zoom SLAM for Sports Videos: <https://ar5iv.labs.arxiv.org/html/1907.08816> · <https://github.com/lulufa390/Pan-tilt-zoom-SLAM>
- A Two-point Method for PTZ Camera Calibration in Sports: <https://ar5iv.labs.arxiv.org/html/1801.09005>
- Real-Time Camera Pose Estimation for Sports Fields (Citraro et al.): <https://ar5iv.labs.arxiv.org/html/2003.14109>
- PTZ-Calib: <https://arxiv.org/html/2502.09075> · <https://github.com/gjgjh/PTZ-Calib>
- pitchtrack: <https://github.com/ginzburg-dev/pitchtrack>
- SoccerNet Game State Reconstruction (suplemento A: cómo se calibró la verdad): <https://arxiv.org/html/2404.11335v1>
- SoccerNet 2025 Challenges Results (GSR-1, 3, 4, 13): <https://arxiv.org/html/2508.19182>
- From Broadcast to Minimap (Constructor.tech): <https://arxiv.org/html/2504.06357>

Tracking en el plano e incertidumbre
- UCMCTrack: <https://arxiv.org/html/2312.08952v2> · <https://github.com/corfyi/UCMCTrack>
- IMM-JHSE: <https://arxiv.org/html/2409.02562> · <https://github.com/Paulkie99/imm-jhse>
- FieldMOT (CVPRW 2025): <https://openaccess.thecvf.com/content/CVPR2025W/CVSPORTS/papers/Chen_FieldMOT_A_Field-Registered_Multi-Object_Tracking_for_Sports_Videos_CVPRW_2025_paper.pdf> · <https://github.com/maomao726/FieldTrack>
- SportsSUSHI: <https://arxiv.org/html/2502.21242> · <https://github.com/mkoshkina/sports-SUSHI>
- Analytical Modeling and Correction of Distance Error in Homography-Based Ground-Plane Mapping: <https://arxiv.org/html/2604.10805v2>
- Towards Athlete Fatigue Assessment from Association Football Videos: <https://arxiv.org/html/2604.05636>
- Field Converter (usa la calibración como entrada; no aporta a este ángulo): <https://arxiv.org/abs/2609.10498>
- Training-Free Off-Screen Player Imputation (monta un GSR con PnLCalib; ángulo de otra nota): <https://arxiv.org/abs/2607.11548>

Planos y cámara
- SoccerNet-v2: <https://ar5iv.labs.arxiv.org/html/2011.13367> · <https://github.com/SoccerNet/sn-spotting>
- Extraction of Positional Player Data from Broadcast Soccer Videos (Theiner et al. 2022): <https://ar5iv.labs.arxiv.org/html/2110.11107>
- TransNetV2: <https://github.com/soCzech/TransNetV2> · AutoShot: <https://arxiv.org/abs/2304.06116>, <https://github.com/wentaozhu/AutoShot>
- OmniShotCut: <https://arxiv.org/html/2604.24762v2> · PERSIST: <https://arxiv.org/abs/2608.29287>

Repositorio (lo ya medido)
- `docs/comparativa_benchmark/7.44_posiciones_tracking_footpass.md`, `docs/comparativa_benchmark/7.34_camaras_amateur_homografia_velocidades.md`, `docs/uso/homografia.md`
- `docs/investigacion/research_notes/Estado del arte procesado de cámara/calibracion_normalizacion_geometrica.md`
- `core/homography.py`, `core/camera_motion.py`, `models/homography/PnLCalib/utils/utils_calib_seq.py`
