# 06 · Cámaras amateur y cámara única que sigue el balón (calibración, tracking e identidad)

Notas de investigación, 2026-12-23. Ángulo: qué es viable en amateur (cámara única operada o automática, punto de vista
bajo, zoom variable, líneas poco visibles, dorsales pequeños), qué exige cámara fija panorámica y qué hacen los productos.
No repite lo ya escrito en `docs/investigacion/reports/Estado del arte procesado de cámara.md` ni en sus notas
(`calibracion_normalizacion_geometrica.md`, `sistemas_comerciales_patentes.md`, `produccion_automatica_camara_virtual.md`);
lo actualiza y lo baja a identidad, tracking y calibración.

Marcas de evidencia: **[P]** leído en la fuente primaria en esta sesión (HTML o PDF del artículo, README, artículo de
soporte del fabricante); **[S]** visto solo en un buscador, un resumen o la tabla de otro artículo; **[M]** medido por
nosotros (`docs/comparativa_benchmark/7.34_*.md`); *Inferencia* = razonamiento propio, no resultado publicado.

---

## 1. Lo más importante

1. **La identidad persistente a partido entero tampoco está resuelta en cámara fija panorámica, y la calibración no es
   el cuello de botella allí.** SoccerTrack v2 (versión 2 del artículo, 5-10-2026) corre una cadena casi idéntica a la
   nuestra (RF-DETR, PRTReID, BoT-SORT, ViTSTR, TrackLab) sobre 20 mitades completas: GS-HOTA **12,25** a mitad entera
   frente a **31,35** en los primeros 30 s; con atributos desactivados 21,66 frente a 55,72; AssA 3,3-18,6; **123-422
   tracklets por mitad para 22-35 identidades**; 37 h de GPU por mitad [P]. Mismo síntoma que nuestras cifras de
   FOOTPASS. <https://arxiv.org/html/2508.01802v2>
2. **En panorámica el dorsal casi no sirve**: caja mediana de jugador 25×55 px y torso 12×11 px; el filtro por defecto
   (500 px²) solo admite el 6,9 % de las detecciones; relajado a 100 px², el dorsal acierta el **45,95 %** de los pares
   emparejados (equipo 76,17 %, rol 97,92 %) [P]. Mismo resultado en cámara táctica única (LTPI, CVPRW 2026): con cajas de
   24,9×54,2 px de media, el dorsal solo cubre el **15,1 %** de los fragmentos; la apariencia afinada con el propio
   partido cubre el 82,5 % [P]. <https://openaccess.thecvf.com/content/CVPR2026W/CVsports/papers/Dusov_LTPI_A_Benchmark_for_Long-term_Player_Identification_from_Single-Camera_Football_CVPRW_2026_paper.pdf>
3. **Nuestras cámaras amateur son el caso opuesto**: 107-200 px de altura de jugador [M], es decir, dorsal legible
   cuando se ve la espalda, pero H en el 6-10 % de los fotogramas [M]. La disyuntiva es real: la panorámica fija da
   posición el 100 % del tiempo y los 22 jugadores siempre en cuadro (no hay nada que interpolar fuera de cámara) pero
   sin dorsal; la cámara que sigue el balón da dorsal pero ni posición ni jugadores fuera de cuadro.
4. **Hay por fin un método de calibración pensado para «otras cámaras»** (Theiner, Müller-Budack y Ewerth, CVPRW 2026):
   optimiza por Levenberg-Marquardt cámara completa + distorsión radial sobre segmentos del campo (manuales o
   predichos), prueba varias posiciones candidatas de cámara (tribuna, detrás de la portería) y varios FoV (10°-110°), y
   en vídeo **estima una única posición de cámara por partido con 5 fotogramas** y penaliza desviarse más de 0,3 m.
   SN22-center JaC@5 82,8 frente a 75,3 de NBJW/PnLCalib con los mismos segmentos predichos; SN-GSR 47,8 frente a 37,1;
   código «se publicará» (no localizado) [P]. <https://openaccess.thecvf.com/content/CVPR2026W/CVsports/papers/Theiner_Unified_Sports_Field_Registration_with_Lens_Distortion_Modeling_CVPRW_2026_paper.pdf>
5. **La descarga de Veo es solo la follow-cam**: «You can only download the follow-cam view of a match. It is not
   possible to download: Panoramic or interactive views» [P]. Cierra la incógnita que el informe anterior dejó abierta:
   de un club con Veo recibiremos un recorte virtual sin sus parámetros. <https://support.veo.com/hc/en-us/articles/4451733961361>
6. **Los productos que dan estadística por jugador lo hacen con panorámica fija que ve todo el campo, alineación
   introducida por el usuario y lectura de dorsal, y ninguno publica precisión.** Veo: «Veo AI detects players mainly
   from the jersey numbers», etiqueta «Reduced accuracy», reasignación manual, y pide a los jugadores ponerse de
   espaldas a la cámara antes de cada mitad [P]. Spiideo: «If numbers are obscured or not visible in the footage, we
   will only be able to tag team-level events» [P]. <https://support.veo.com/hc/en-us/articles/49272029444241>,
   <https://support.spiideo.com/en/articles/7238348-how-to-order-autodata>
7. **Fuera de dominio, afinar el detector lo es casi todo y afinar el ReID casi nada** (fútbol americano con cámara de
   mano, Otsubo et al. 2025): BoT-SORT pasa de HOTA 29,6 a 44,9 afinando solo el detector, a 29,9 afinando solo el ReID
   y a 45,7 con ambos [P]. <https://arxiv.org/html/2511.09455v1>
8. **Sigue sin existir ningún banco público de calibración amateur de fútbol** (punto de vista bajo, líneas
   superpuestas, dimensiones no reglamentarias) ni ningún dataset grabado con Veo, Pixellot o Hudl. Lo más cercano de
   2026 es fútbol americano amateur con cámara de mano (Sawafuji et al., CVPRW 2026), con evaluación solo cualitativa
   [P]. <https://openaccess.thecvf.com/content/CVPR2026W/CVsports/papers/Sawafuji_3D_Reconstruction_of_American_Football_Game_Situations_from_Handheld_Monocular_CVPRW_2026_paper.pdf>
9. **En localización con cámara fija calibrada el techo ya es alto**: SynLoc en SoccerNet 2026, 88 equipos, ganador
   97,67 mAP-LocSim (τ = 1 m) frente a 77,30 de la línea base; la ganancia viene de teselar la imagen 4K y de regresar
   el punto de apoyo en el suelo, no de la calibración (que se da como entrada) [P].
   <https://arxiv.org/html/2607.07320v1>
10. *Inferencia con más valor práctico para nosotros*: en una cámara sobre trípode (operada o recorte virtual de una
    panorámica fija) la posición de la cámara es constante; cada fotograma tiene 3 grados de libertad (paneo,
    inclinación, focal) y no 8. Eso da (a) un filtro de H falsas que no depende de los jugadores —la posición de cámara
    que implica cada H debe caer en el mismo punto— y (b) una propagación restringida que no deriva en escala. Se puede
    probar en CPU sobre las H ya volcadas. Respaldos: Theiner 2026 [P], BroadTrack (en el repositorio) y el método de dos
    puntos de Chen, Zhu y Little (WACV 2018) [P, solo resumen]. <https://arxiv.org/abs/1801.09005>

---

## 2. Calibración en campos amateur y cámaras no televisivas (pregunta 1)

### 2.1 Qué hay publicado de 2025-2026

| Trabajo | Qué es | Entradas y algoritmo | Cifra exacta | Código y licencia | Límite para nosotros |
|---|---|---|---|---|---|
| **Theiner, Müller-Budack, Ewerth — «Unified Sports Field Registration with Lens Distortion Modeling»**, CVPRW 2026 (CVsports) | Calibrador por optimización, agnóstico al deporte y a la cámara | Segmentos del campo como polilíneas (manuales o de un localizador ya entrenado: NBJW/PnLCalib, TVCalib). LM sobre (f, pan, tilt, roll, t) + k1 reparametrizado; distancia punto-segmento finito; inicialización multi-posición (tribuna, detrás de portería) y multi-FoV (10°…110°, paso 20°); rechazo si la pérdida no baja de 0,01. Vídeo: posición única por partido con k = 5 fotogramas, penalización fuera de 0,3 m, reinicialización desde el fotograma anterior | SN22-center (1 454 img, 540p), segmentos predichos por NBJW: JaC@5 **82,8** / JaC@10 92,5 / CR 98,0 frente a NBJW 75,3 / 89,4 / 97,8 y TVCalib 57,6 / 81,7 / 93,2. Con segmentos anotados a mano: 86,2 / 95,5 / 95,5. SN23 (multivista): 76,0 / 85,5 / CR 74,1 frente a NBJW 73,7 / 86,7 / 77,5. WC14: 82,1 / 96,1 / 93,5. SN-GSR (49 secuencias, 1 fps): **47,8** / 77,6 / 94,0 frente a NBJW 37,1 / 68,2 / 93,7 y BroadTrack 56,9 / 79,8 / 100 (cifra del artículo de BroadTrack); con segmentos anotados 67,0 / 91,6 / 92,8. Posición de cámara a 0,1-0,3 m de la de BroadTrack. MultiSports-Calib (10 imágenes por deporte, segmentos manuales): voleibol 89,3, baloncesto 90,7, balonmano 80,8, hockey hielo 42,0 de JaC@5, CR 100 [P] | «The source code will be made available»: no localizado. Sin licencia conocida | No evalúa amateur (lo cita como caso poco explorado). El fallo pasa del resolvedor al localizador de segmentos: con segmentos predichos pierde 19 puntos de JaC@5 en SN-GSR. Sin tiempos de cómputo |
| **Sawafuji, Otsubo, Saito, Mikami — «3D Reconstruction of American Football Game Situations from Handheld Monocular Video»**, CVPRW 2026 | Primer GSR para fútbol americano **amateur con cámara de mano** | Red con dos mapas de calor (líneas de yarda y *hash marks*); homografía por **búsqueda combinatoria de hipótesis de correspondencia** y energía con tres restricciones físicas (perpendicularidad, espaciado uniforme en metros, *hash marks* rectas y paralelas): no usa marcas absolutas (números de yarda ilegibles) sino la rejilla relativa. Suavizado de trayectorias guiado por la pose 3D | Solo validación cualitativa y un conjunto propio de 100 fotogramas; «standardized datasets for rigorous quantitative evaluation do not yet exist» [P] | No publicado | Otro deporte y sin cifras. Idea trasladable: enumerar hipótesis y puntuarlas por plausibilidad física cuando faltan marcas absolutas |
| **Guo et al. — «PTZ-Calib: Robust Pan-Tilt-Zoom Camera Calibration»**, arXiv 2502.09075 (2025) | Calibración PTZ en dos fases con rasgos genéricos, no líneas | Fuera de línea: 30-50 imágenes de referencia, SuperPoint+SuperGlue, ajuste de haces solo de rotación (PTZ-IBA) con focal y distorsión (k1, k2, p1, p2); georreferencia con 2-4 imágenes anotadas 2D-3D. En línea: relocalización contra la mejor referencia | WorldCup14: IoU_part 96,8 media / 97,8 mediana; IoU_whole 93,1 / 94,4 (KpSFR 96,7 / 97,6 y 92,5 / 94,2). 29,8 s la fase fuera de línea (30 imágenes) y 0,68 s por imagen en línea (CPU + T4) [P] | <https://github.com/gjgjh/PTZ-Calib>, **GPL-3.0** [P, fichero LICENSE] | Supone rotación pura y fondo con textura estable; no admite centro de rotación desplazado; no probado en campos amateur (césped sin textura, público que se mueve) |
| **PnLCalib** (lo que usamos), actualización del README de 2025-06-06 | — | Añade entrenamiento distribuido e integración de WorldPose como banco adicional; pesos CC BY 4.0, código GPL-2.0-or-later [P] | — | <https://github.com/mguti97/PnLCalib> | El código de entrenamiento existe: afinar sus detectores de puntos y líneas es posible, pero hacen falta etiquetas |
| **Qin, Fang, Fujii — SoccerSynth-Field**, arXiv 2503.13969 (ACIVS 2026) | 20 000 imágenes sintéticas (Unreal Engine 5) para preentrenar el segmentador de líneas de TVCalib; incluye **líneas falsas** como aleatorización | Preentrenar con sintético y afinar con 14 512 imágenes reales de SoccerNet-Calibration | En WC14 (186 img): 98,5 % de exactitud de segmentación frente a 98,3 % sin preentrenar; con 9 000 imágenes reales, 98,3 frente a 97,8 [P] | Simulador de SoccerSynth-Detection; disponibilidad del conjunto de campo no comprobada | Ganancia de 0,2-0,5 puntos y evaluada en retransmisión: **no demuestra nada sobre punto de vista bajo** |
| Działowski y Forczmański — «Football Players Movement Analysis in Panning Videos», ICCS 2021 | Cámara única con paneo para equipos amateur; calibración **semiautomática** | Flujo óptico denso para elegir 2-3 fotogramas clave; el usuario marca 4 pares de puntos en cada uno; homografía interpolada | Solo SSIM de mapas de calor (0,83-0,88) en tres clips de 7-30 s [P] | No publicado | Escala de juguete; confirma que la vía «clics + propagación» existe pero sin evidencia útil. Cierra el «sin verificar» de la nota anterior |

Sin novedad respecto al informe anterior: BroadTrack, «Can Geometry Save Central Views?» (2504.20052), Sportlight,
SoccerMaster. Broadcast2Pitch (Oo et al., WACV 2026) añade un detector multitarea de puntos y líneas con optimización y
declara JaC@5 69,38 / JaC@10 92,84 y GS-HOTA 61,48 en SoccerNet-GSR test [P], pero es retransmisión pura.
<https://openaccess.thecvf.com/content/WACV2026/papers/Oo_Broadcast2Pitch_Game_State_Reconstruction_from_Unconstrained_Soccer_Videos_WACV_2026_paper.pdf>

### 2.2 Adaptar un calibrador de TV sin anotar (sintético, pocas etiquetas, auto-entrenamiento)

- **Sintético**: lo único de fútbol es SoccerSynth-Field y la ganancia es marginal (tabla). No encontré ningún trabajo
  que genere vistas bajas o de detrás de la portería y mida la transferencia.
- **Pocas anotaciones**: el dato sigue siendo el de SoccerMaster (+11,4 FS en SN23 al afinar; ya en el repositorio). La
  lección nueva es de Theiner 2026: con segmentos anotados a mano el mismo resolvedor sube de 47,8 a 67,0 de JaC@5 en
  SN-GSR [P]; es decir, **el error dominante está en localizar las líneas, no en resolver la cámara**.
- **Auto-entrenamiento con pseudoetiquetas para registro de campo**: no encontré ningún artículo deportivo de
  2025-2026. Un trabajo de hockey de 2023 (MMSports, DOI 10.1145/3606038.3616161: adaptación de dominio,
  semisupervisado y sintético de pistas NHL a no NHL) solo lo vi en el buscador y ACM devolvió 403: **[S], sin
  verificar**.
- *Inferencia*: nuestra propia cadena ya produce el filtro que haría falta para auto-entrenar (anclas fiables por
  coherencia con los jugadores). El riesgo es el sesgo de confirmación: el 54 % de las H «válidas» son falsas [M] y un
  tercio de las de ≥ 10 puntos también; sin un segundo criterio independiente (la posición de cámara, §2.4) las
  pseudoetiquetas amplificarían el error.

### 2.3 Cámara fija panorámica: una calibración por partido, con distorsión

| Fuente | Cómo calibra | Cifra | Nota |
|---|---|---|---|
| SoccerTrack v2 (v2 del artículo) | 65 correspondencias anotadas a mano por partido entre el campo y la panorámica corregida; *thin-plate spline* y luego homografía | Residuo mediano 2,9-6,9 px en 9 de 10 partidos; 34,5 px en M1 (costura central desalineada); coherencia en el campo de 2-3 m frente a las posiciones del proveedor, dominada por la mitad lejana [P] | Las 65 correspondencias se publican con el dataset: **podemos reproducir la calibración sin anotar nada** |
| Spiideo SynLoc / `sskit` | Cámara estática con modelo estenopeico + distorsión radial (`camera_matrix`, `dist_poly`), funciones `image_to_ground`, `world_to_image`, `undistort` | La tarea da la calibración como entrada; cada imagen cubre medio campo [P] | <https://github.com/Spiideo/sskit> (licencia no comprobada: la API de GitHub devolvió límite de peticiones) |
| Veo (producto) | El usuario coloca el trípode a 3-5 m de la banda, alineado con el centro del campo y a máxima altura; las **cuatro esquinas deben verse**; «Moving the Veo Cam after starting the recording will cause issues with AI tracking… and affect Veo Analytics 2» [P] | Sin cifra | Calibración única por grabación, apoyada en las cuatro esquinas |
| Hudl Focus Flex (producto) | Desde el 24-3-2025 «simply select your sport and the 11v11 field size, and Focus Flex does the rest»; otras medidas «coming»; la cámara admite cuatro tamaños de campo (entrada de 2023) [P] | Sin cifra | El usuario aporta el tamaño del campo: es un dato previo, no una estimación |
| Theiner 2026 | k1 conjunto con la cámara; a 1920×1080 y k1 = 0,05 el desplazamiento es de unos 12 px en el borde largo [P] | Voleibol (distorsión fuerte): JaC@5 80,0 → 89,3 al activar la distorsión [P] | Un solo coeficiente radial basta en lo que evalúan; una panorámica cosida necesita más (TPS en SoccerTrack v2) |

### 2.4 Cámara sobre trípode que panea y hace zoom: posición fija, 3 grados de libertad

- Con la posición y la orientación base conocidas, bastan **dos correspondencias** por fotograma (Chen, Zhu y Little,
  WACV 2018; el resumen no da cifras) [P, solo resumen]. <https://arxiv.org/abs/1801.09005>
- Theiner 2026 estima la posición común con 5 fotogramas al azar del primer minuto y la mantiene con una penalización
  suave (tolerancia 0,3 m, peso 0,5); declara parámetros «temporally coherent and physically plausible… even without an
  explicit tracking component» [P]. Deja sin calibrar las subsecuencias con pocos segmentos visibles «between the
  penalty box and pitch center», que según los autores «require additional visual cues (e.g. from per-frame tracking)».
- *Inferencia*: entre dos fotogramas de una cámara que solo rota y hace zoom la transformación imagen-imagen es
  exactamente una homografía `K_t R_t R_a⁻¹ K_a⁻¹`, sin paralaje. Nuestra propagación por flujo óptico
  (`core/camera_motion.py`) estima 8 parámetros libres por par y por eso deriva en escala (1,15 m a 0-2 s, 4,4 m a
  5-15 s [M]); restringirla a 3 parámetros debería reducir la deriva. No es un resultado publicado en amateur.
- *Inferencia*: hoy `core/homography.py` pide a PnLCalib solo la homografía del plano
  (`get_homography_from_ground_plane`). De cada H se puede recuperar (f, R, C) suponiendo píxel cuadrado y punto
  principal centrado; las H falsas («con 4-6 puntos el solve cierra siempre» [M]) deberían dar posiciones de cámara
  dispersas o absurdas (bajo tierra, dentro del campo, a 500 m). Es un criterio independiente de los jugadores.
- Límite: nuestras dos cámaras amateur **cambian de sitio** («lateral baja, detrás de la portería a través de la valla»
  [M]); habrá varios grupos de posición por partido. Una cámara de mano o sobre monopié rompe la hipótesis.

### 2.5 Auto-calibración por la altura o el movimiento de los jugadores

- No encontré ningún trabajo de 2025-2026 que calibre una cámara deportiva única en movimiento con la altura o las
  trayectorias de los jugadores. Lo verificado es multicámara: Yang et al. (arXiv 2604.17567, 19-4-2026) calibran
  extrínsecos con poses humanas y fijan la escala con un palo de longitud conocida porque los puntos del cuerpo tienen
  «unknown metric scale» [P, resumen]. <https://arxiv.org/abs/2604.17567>
- SynLoc 2026 (equipo JuMiLe, 5.º) usa el punto de fuga vertical de la cámara calibrada como pérdida auxiliar y como
  corrección posterior de la pose [P]: la geometría ayuda a localizar al jugador, no a calibrar.
- *Inferencia*: la altura de los jugadores (≈ 1,75 m ± 7 cm, menos en categorías inferiores) sirve como comprobación
  de escala de una H (la altura en píxeles que predice la cámara en el punto de apoyo frente a la altura de la caja),
  no como calibrador: con H sola no hay altura; hace falta la cámara completa de §2.4.

---

## 3. Datasets no televisivos con posiciones o identidad (pregunta 2)

| Dataset | Año, venue | Cámara | Tamaño | Posición en el campo | Identidad | Licencia y acceso | ¿Nos sirve? |
|---|---|---|---|---|---|---|---|
| **SoccerTrack v2** (Scott et al.) | arXiv 2508.01802, v2 de 5-10-2026 | Panorámica fija cosida (BePro), 3840-4096 px de ancho | 10 partidos universitarios enteros, 20 mitades de 45-49 min | Sí, 105×68 m, del proveedor (EPTS) con corrección; 65 puntos de calibración por partido | Dorsal, identidad persistente, rol y equipo por fotograma; 12 clases de acción con ejecutor (99,5 % nombran al jugador) | **CC BY 4.0, uso comercial permitido**; código MIT; Hugging Face `atomscott/soccertrack-v2` tras aceptar términos [P] | Sí, ya lo tenemos: único banco público de identidad a partido entero con cámara no televisiva |
| **LTPI** (Dusov et al.) | CVPRW 2026 | Cámara **táctica única** tipo PTZ, 1920×1080, 30 fps | 1 partido de 101 min, 3 087 fragmentos con identidad, alineación y cambios | No | Identidad por fragmento; cajas de 24,9×54,2 px de media | Código CC BY-NC 4.0; datos «non-commercial research use only», en OneDrive [P] | Como referencia de protocolo y métrica (CSIS con abstención); un solo partido |
| **TeamTrack** (Scott et al.) | arXiv 2404.13868 (2024) | Ojo de pez lateral (8K) y dron (4K) | Fútbol: 30 min por vista, 1,24 M de cajas por vista; total 279 900 fotogramas | No publica homografía en lo leído | IDs persistentes, **sin dorsales** [P] | Kaggle y Google Drive; licencia no comprobada | Poco: clips, sin dorsal ni posición. ByteTrack HOTA 59,3 / AssA 54,7 en fútbol lateral, 53,7 / 56,5 en dron [P] |
| **Spiideo SoccerNet SynLoc** | VISAPP 2025; reto SoccerNet 2026 | Estática 4K, medio campo, instalaciones reales con atletas sintéticos | — | Sí (pelvis proyectada al suelo), calibración por imagen | No | `sskit`; licencia por pedir (ya anotado en `docs/datasets.md`) | Para localización en panorámica, no para identidad |
| **SoccerNet-v3D** (arXiv 2504.10106) | 2025 | Retransmisión + repeticiones sincronizadas (multivista) | — | Balón 3D por triangulación, calibración con PnLCalib | No | — | No para amateur: es balón 3D en TV [P] |
| **AFMOT** (Otsubo, Sawafuji, Saito) | arXiv 2511.09455, MMSports 2025 | **Cámara de mano** (trípodes prohibidos), vistas *wide* y *tight* | 20 vídeos (10 jugadas × 2 vistas), 11 411 fotogramas, 188 711 cajas, 505 pistas | No | Solo IDs de pista | Hugging Face `rinost081/AFMOT`, CC BY-NC-SA 4.0 con formulario [S] | Evidencia de qué afinar; otro deporte |
| **TrackID3x3** (Yamada et al.) | arXiv 2503.18282, MMSports 2025 | Fija (interior 720p, exterior 4K) y dron; baloncesto 3×3 amateur | 277 926 fotogramas | Sí, con homografía manual sobre **una imagen** por vídeo | IDs; dorsal en petos de color en exterior, **petos sin número** en interior | `open-starlab/TrackID3x3` (disponibilidad por comprobar) [P] | Receta mínima de cámara fija: TI-HOTA (τ = 1 m) 85,53 interior y 71,03 exterior |
| Cabado et al. «Beyond the Premier» | CVPRW 2024 | Cámara única pilotada por IA: 1 partido BGL (Luxemburgo) y 1 partido amateur de Sevilla **producido por Cinfo** | 2 vídeos y 165 / 164 eventos | No | No | — | Solo acciones; cierra el «sin verificar» anterior: son 1 + 1 partidos [P] |
| SoccerTrack v1 | 2022 | Ojo de pez + dron | — | — | — | — | No abierto en esta sesión |

Buscado y no hallado: nada publicado con vídeo de **Veo, Pixellot o Hudl Focus** (ni dataset ni artículo); ningún
dataset amateur de fútbol con cámara que sigue el balón y posiciones o identidad.

---

## 4. Tracking e identidad en amateur (pregunta 3)

### 4.1 Tamaño del jugador y legibilidad del dorsal

| Cámara | Altura o caja del jugador | Dorsal | Fuente |
|---|---|---|---|
| Panorámica fija 4K cosida (BePro) | mediana 25×55 px; torso 12×11 px (132 px²) | 6,9 % de detecciones pasan el filtro por defecto; con 100 px², 45,95 % de acierto en pares emparejados; «wrong rather than missing»: solo 3,4 % nulos | SoccerTrack v2 [P] |
| Táctica única Full HD | media 24,9×54,2 px, área 1 385 px² | cobertura 15,1 % de fragmentos; MisID 7,4 % sobre el total | LTPI [P] |
| Estática 4K de medio campo | «distant athletes challenging»; todos los equipos de cabeza teselan o reescalan | — | SoccerNet 2026 [P] |
| Amateur que sigue el balón (La Roca, Vandalia) | ~200 px y 107 px de altura a 1080p | no medido | §7.34 [M] |
| Veo (panorámica 180°) | — | reconoce 0-99; «numbers between 1 and 50 typically perform better… least accurate for numbers between 76 and 99»; pide números grandes, lisos, con contraste, únicos por equipo | Soporte de Veo [P] |

### 4.2 Qué funciona, con cifra

| Palanca | Evidencia | Cifra | Comparable con lo nuestro |
|---|---|---|---|
| **Afinar el detector** al dominio | AFMOT, BoT-SORT (YOLOv10m + OSNet), 50 épocas a 640 px | HOTA 29,6 → 44,9; MOTA 28,0 → 58,2; IDF1 34,3 → 55,3 [P] | No directamente: otro deporte, 20 clips. Nuestro *recall* en TV ya es 90-97 %; en amateur no está medido |
| Afinar el **ReID** genérico | AFMOT | solo ReID: 29,6 → 29,9; OSNet afinado +0,8 HOTA; CLIP afinado −0,2 [P] | Coincide con nuestro diagnóstico: el ReID genérico no arregla la asociación |
| **ReID afinado con el propio partido** (inscripción) | LTPI: PRTReID afinado con los primeros 60 s de fragmentos de cada jugador **con su identidad real**; resto del partido como consulta; candidatos restringidos al equipo y a quién está en el campo según alineación y cambios; abstención por margen | Sin afinar: CSIS 0,531, cobertura 26,7 %. Afinado (60 s): **CSIS 0,704, cobertura 82,5-82,6 %, MisID 20,8 %**. Con alineación: 0,716 / 78,1 % / 17,4 % (segunda mitad, test). Con 30 s: 0,652; con 120 s: 0,712 [P] | Un partido. La inscripción usa identidad anotada: en producto habría que obtenerla del dorsal fiable o del usuario |
| Dorsal como primera etapa | LTPI | Añadirlo delante de la apariencia **no mejora** (0,709 frente a 0,716): un dorsal mal leído pisa una coincidencia visual correcta [P] | Aviso para la fusión: el dorsal debe votar con su confianza, no mandar |
| Relajar el filtro de región del dorsal | SoccerTrack v2 | de 6,9 % de detecciones admitidas a acierto del 45,95 % [P] | El reconocedor «is starved of candidates rather than failing on those it sees» |
| Asignar equipo **por detección** y no por media de tracklet | SoccerTrack v2 | Ninguna variante domina en los prefijos; la media por tracklet se degrada cuando los tracklets se fragmentan [P] | Nuestro equipo va al 96 % en TV |
| Teselado y resolución en panorámica | SynLoc 2026: FC AllClip sube el AP50:95 de detección de 0,517 a 0,878 con entrenamiento e inferencia coherentes por teselas; NMS en el espacio del campo [P] | mAP-LocSim 94,70 (+17,4 sobre la línea base) | Aplica si se trabaja sobre panorámica |
| Usar la posición | TrackID3x3: fusión de tracklets por solapamiento temporal sin ReID, homografía manual, tope de 6 jugadores por fotograma | TI-HOTA exterior 66,20 → 71,03 con la fusión [P] | Clips de 9-40 s y 6 jugadores |

- **La longitud es lo que rompe la identidad** (SoccerTrack v2, mitad M7-1, misma cámara y configuración): GS-HOTA
  47,59 a 1 min, 39,88 a 2, 30,97 a 5, 25,60 a 10 y 18,09 a mitad entera; tracklets de 26 a 345 para 22-23 identidades.
  Con atributos desactivados: detección perfecta subiría el techo a 36,6 y **asociación perfecta a 71,6**. Y no es solo
  fragmentación: descartar los tracklets de menos de 100 detecciones deja 65 y cambia el GS-HOTA en 0,01; 41 de los 154
  tracklets con ≥ 10 detecciones abarcan más del triple de fotogramas de los que contienen: «identities are reused
  across gaps rather than following one player» [P]. Es el mismo fallo que vimos al interpolar huecos de 1-3 s.
- **Equipaciones no homogéneas y petos**: no encontré nada medido. TrackID3x3 incluye petos sin número (interior) y los
  resuelve con equipo + posición inicial, solo válido en clips cortos [P].
- Coste: la línea base de SoccerTrack v2 necesita ~37 h de GPU por mitad y tuvo que corregir cuatro problemas de
  escala de TrackLab (fusiones cuadráticas, memoria de la asociación global) para terminar una mitad [P]. Nuestras
  4,3-5,5 h por partido son baratas en comparación; las cifras no son comparables (otra resolución y otra cadena).

---

## 5. Qué hacen los productos (pregunta 4)

| Producto | Cámara | ¿Estadística por jugador desde el vídeo? | Cómo resuelve la identidad | Qué pide al usuario | Precisión declarada |
|---|---|---|---|---|---|
| **Veo** (Cam 3 + Analytics 2) | Panorámica fija 180° en trípode alto; entrega follow-cam 1080p | Sí: distancia, velocidad media y máxima, sprints, «minutes tracked», mapa de calor de posición, tiros; pases y % de acierto; radar 2D con jugadores, árbitros y balón; Veo Vision (velocidad y distancia sobre el vídeo). Según zone14 (competidor), «since August 2026» [P] | «Powered by Veo AI, it automatically detects shirt numbers»; «Veo AI detects players mainly from the jersey numbers visible in your footage»; jugador sin enlazar aparece como «Jersey #X» [P] | Confirmar lados y periodos; plantilla, alineación y formación; enlazar jugadores con dorsales detectados; dorsales únicos; **ponerse de espaldas a la cámara antes de cada mitad** y tras las pausas; no mover el trípode | Ninguna cifra. Etiqueta automática «Reduced accuracy» no removible y sin causa detallada; las físicas «are AI-generated and can't be manually edited»; los eventos mal atribuidos se reasignan a mano [P] |
| **Spiideo** (AutoData) | Panorámica fija; también acepta «any footage» subido | Activity: posición y velocidad de jugadores y árbitro, distancia, sprints «(only with Player Identification data)»; Standard: pases, tiros, centros por jugador [P] | «Clear visibility of jersey numbers is required for player-specific tagging»; si no, solo eventos de equipo [P] | Nombres de equipos, colores, alineación con dorsales y nombres; créditos por partido | Ninguna. Entrega en 24 h; fallos por «poor quality footage, missing or incorrect lineup information» [P]. Advanced lo etiquetan analistas (ya en el repositorio) |
| **zone14** (TWO + STATS) | Fija 4K de 180° instalada | Sí: distancias, sprints, carreras de alta intensidad, velocidades, mapas de calor, informes PDF por jugador; en 24 h [P] | No lo explica («KI analysiert Bewegungen») | — | Ninguna; admite que el GPS es mejor para ciencia del deporte [P] |
| **Trace** | Panorámica portátil en trípode alto en el centro | Vídeo y resúmenes por jugador; gráficos de posesión y pases [P] | «You tell us the jersey colors… and your player's jersey number. PlayerFocus AI combines that data with hundreds of other signals» [P]. Antes usaba sensores GPS en la pierna y los retiró, con pérdida de precisión, según el comentario de un usuario en Core77 [S, testimonio] | Colores y dorsal del jugador | Ninguna |
| **Hudl Focus Flex** | Portátil multilente con seguimiento | Las estadísticas las produce Hudl Assist: «our analysts break down your games… within 24 hours» (2023) [P]. La web de club habla de «advanced athlete identification and precise location data» y «physical and off-ball metrics for any player» sin decir de qué fuente [S] | No documentado | Deporte y tamaño de campo (calibración automática solo 11v11) [P] | Ninguna |
| **Pixellot** | Panorámica multisensor | Mapas de tiros y de calor automáticos; los datos físicos por jugador vienen de la pulsera de bota **Playermaker** (acuerdo de 9-1-2023) [P, prensa]. La comparativa de zone14 no le atribuye datos de carrera por jugador desde vídeo [P, fuente parcial] | «Highlights based on jersey numbers» según un blog de NVIDIA de 2023 [S] | — | «98 %» sin métrica (ya en el repositorio) |
| **XbotGo** (Chameleon, Falcon) | Cabezal que gira: solo graba lo que encuadra | No hay estadística de equipo; sigue a **un** jugador (FollowMe) | Reidentificación por «appearance, body shape, jersey number»; el usuario introduce el dorsal; modo dorsal solo en baloncesto en la Chameleon [S, páginas del fabricante vistas en buscador] | Dorsal objetivo | Ninguna |
| BePro, Once Sport, Staige | — | Sin novedad respecto al informe anterior; no abiertos en esta sesión | — | — | — |

Lecturas para el producto:
- Todos los que dan datos por jugador **ven el campo entero todo el partido**; ninguno estima jugadores fuera de
  cámara porque no los tiene. Con cámara que sigue el balón no hay producto que dé distancia por jugador.
- La identidad es **semiautomática por diseño**: alineación cerrada introducida por el usuario + dorsal + corrección
  manual. El nombre de las métricas («Distance tracked», «Minutes tracked») declara que solo cuentan el tiempo seguido.
- El protocolo de grabación forma parte del sistema: dorsales únicos y legibles, pase de lista de espaldas a la cámara,
  cámara inmóvil, cuatro esquinas visibles, tamaño de campo elegido por el usuario.
- Certificación FIFA EPTS: el programa publica informes por proveedor con la precisión de posición y velocidad por
  tramos de velocidad [P, página general de FIFA], medidos contra Vicon en 30×30 m [S]; no localicé los informes de BePro,
  Spiideo ni Veo. Queda como hueco.

---

## 6. Reencuadre o zoom digital frente a PTZ físico (pregunta 5)

| Caso | Geometría | Qué hay que estimar por fotograma | Evidencia |
|---|---|---|---|
| Recorte plano de una panorámica fija calibrada | Cada píxel del recorte es un píxel de la panorámica (escala + traslación). Los puntos de apoyo se llevan a la panorámica, se corrige la distorsión y se aplica la H única | Nada, si se conserva el rectángulo de recorte | *Inferencia* geométrica; SoccerNet 2026: «Utilizing static cameras eliminates frame-by-frame camera estimation and captures the entire pitch for the entire game» [P] |
| PTZ virtual (reproyección en perspectiva desde la panorámica) | Rotación pura + focal alrededor del centro óptico de la panorámica: `K_v R_v`; con los extrínsecos de la panorámica, rayo → plano del suelo | Nada, si el producto guarda (pan, tilt, zoom) virtuales | Patente de Spiideo ya citada en el repositorio; modelo de cámara de `sskit` [P] |
| **Follow-cam descargada sin metadatos (Veo)** | Igual que el anterior, pero los parámetros del recorte no se entregan. Centro fijo garantizado (el fabricante exige no mover el trípode) | 3 parámetros (pan, tilt, focal) con posición única por grabación; distorsión residual desconocida | Veo: solo se descarga la follow-cam [P]. *Inferencia*: es el mejor caso para el modelo de posición fija de §2.4, mejor que un operador humano; la costura entre lentes rompe ligeramente el centro único |
| PTZ físico en trípode (operador o cabezal XbotGo) | Rotación + zoom con centro casi fijo; el centro de rotación no coincide con el óptico | 3 parámetros + pequeñas desviaciones del trípode | BroadTrack (repositorio); Theiner 2026 [P]; PTZ-Calib declara no soportar centro de rotación desplazado [P] |
| Cámara de mano, monopié o que cambia de sitio | Posición variable | Cámara completa por fotograma, o una posición por tramo | Sawafuji 2026 (cualitativo) [P]; nuestras dos cámaras amateur cambian de sitio [M] |

Consecuencias:
- Si se controla la captura (cámara propia o producto que exporta la panorámica: BePro, Pixellot, AutomaticTV, Spiideo
  en su plataforma, según la tabla del informe anterior), la homografía deja de ser un problema por fotograma y pasa a
  ser un trámite por partido; el reencuadre para el espectador se hace después y hereda la calibración.
- Si llega una follow-cam ya producida, se pierde la panorámica y los jugadores fuera de cuadro, y solo queda el
  beneficio del centro fijo.
- El zoom digital no añade información: el dorsal de 12×11 px de la panorámica sigue siendo de 12×11 px en el recorte.

---

## 7. Qué línea es viable sin anotar un dataset amateur (pregunta 6)

| Línea | Viable sin anotar | Qué da | Qué no da |
|---|---|---|---|
| A. **Cámara que sigue el balón (lo que hay hoy)** con modelo de posición fija, filtro de H por posición de cámara y propagación de 3 parámetros | Sí: todo se valida en FOOTPASS (TV, cámara principal en trípode: misma geometría) y se comprueba en amateur con el indicador sin etiquetas que ya usamos (jugadores dentro del campo, velocidades plausibles) | Más cobertura de posición y menos H falsas; dorsal legible (107-200 px) | Posición de quien no está en cuadro; estadísticas completas por jugador |
| B. **Calibración semiautomática por tramo de cámara**: el usuario marca líneas en ~5 fotogramas por posición de cámara | Sí (el usuario calibra, no anota un dataset) | Posición de cámara fiable donde el automático falla (6-10 % hoy) | Sigue necesitando algo visible en cada fotograma para pan, tilt y zoom |
| C. **Panorámica fija** con calibración única | Sí: SoccerTrack v2 trae vídeo, 65 puntos por partido, posiciones e identidad | Posición el 100 % del tiempo, 22 jugadores siempre en cuadro, sin interpolación fuera de cámara | Dorsal (46 % de acierto); identidad a partido entero sigue en GS-HOTA 12; 37 h de GPU por mitad en la línea base |
| D. Afinar el calibrador con sintético o auto-entrenamiento | Dudoso: sin evidencia en punto de vista bajo; ganancia sintética medida de 0,2-0,5 puntos en TV | — | — |
| E. Auto-calibrar con la altura o el movimiento de los jugadores | No hay evidencia deportiva monocular | — | — |

Recomendación: **A y B ahora** (CPU, días, medibles con FOOTPASS) y **C como línea de producto para las estadísticas
por jugador**, que es lo que hacen todos los fabricantes; D y E, descartadas por ahora. Para la identidad, en
cualquiera de las tres: alineación cerrada + inscripción por partido + abstención, no dorsal a secas.

---

## 8. Qué nos sirve y cómo (ordenado por valor frente a coste)

| # | Candidato | Pieza de la cadena que cambia | Datos que necesita (¿los da FOOTPASS?) | Implementación | Cómputo | Licencia | Cómo se mide |
|---|---|---|---|---|---|---|---|
| 1 | **Filtro de H por posición de cámara** (§2.4): descomponer cada H en (f, R, C), agrupar C por partido y descartar las H cuya cámara cae fuera del grupo o con f o altura absurdas | `core/homography.py` (posproceso) y selección de anclas fiables | Solo las H ya volcadas. FOOTPASS da posiciones reales → error en metros con y sin filtro | 1-2 días | CPU, sin reentrenar | Código propio | FOOTPASS val: error de posición mediano y p90 con H del modelo (0,56-0,74 m hoy) y % de fotogramas con H; amateur: % de H válidas con ≤ 50 % de jugadores dentro (54 % hoy) como indicador sin etiquetas |
| 2 | **Propagación restringida a 3 parámetros** entre anclas (rotación + focal con C fija), en lugar de encadenar homografías libres | `core/camera_motion.py` | Flujo óptico ya calculado + C del punto 1 | 3-5 días | CPU | Código propio | FOOTPASS: error con H propagada (1,1-2,6 m de mediana, p90 13-15 m hoy) por distancia al ancla; objetivo: alargar los 5 s de `propagate_max_gap_s` |
| 3 | **Alineación cerrada + protocolo de grabación** (Veo, Spiideo, Trace): el usuario da colores, dorsales y lados; el OCR de dorsal se restringe a los números de la alineación; pase de lista de espaldas antes de cada mitad | Fusión de dorsal por tracklet; backend y frontend | FOOTPASS trae identidad y dorsal → la alineación se deriva de la verdad | 2-3 días | CPU | Código propio | FOOTPASS: exactitud de dorsal por tracklet con y sin restricción; cambios de identidad por minuto |
| 4 | **Inscripción por partido** (LTPI): centroides de apariencia por jugador a partir de fragmentos con dorsal fiable (o del pase de lista), candidatos limitados al equipo y a quién está en el campo, abstención por margen; opcionalmente afinar el ReID con esos fragmentos | Asociación global de tracklets (después de BoT-SORT) | Rasgos ReID volcados una vez por tracklet; FOOTPASS da la identidad para puntuar | 3-5 días sin afinar; +2-3 con afinado | Sin afinar: CPU sobre rasgos volcados. Afinar PRTReID u OSNet por partido: GPU, minutos-1 h (estimación propia) | La idea es libre; el código de LTPI es CC BY-NC (no reutilizar) | FOOTPASS: fragmentos por jugador y mitad (122-153 hoy), pureza, cobertura y MisID al estilo CSIS. LTPI: 0,531 → 0,704 de CSIS al afinar |
| 5 | **Calibración semiautomática** (Theiner 2026 + anotación en el frontend): ~5 fotogramas por posición de cámara → C compartida; el resto, 3 parámetros | Nuevo modo en `core/homography.py` + pantalla de anotación | Para validar el resolvedor: segmentos anotados de SoccerNet-Calibration (ya públicos); FOOTPASS para el error final | 4-6 días (reimplementar LM con `scipy` y la pérdida de segmentos de TVCalib, MIT) | CPU | Código de Theiner no publicado; TVCalib MIT | JaC@5 en SN22-center con segmentos reales (su cifra: 86,2); en amateur, % de fotogramas con posición |
| 6 | **Banco de panorámica fija con SoccerTrack v2**: calibración única con sus 65 puntos, nuestra cadena encima, detección por teselas | Modo «cámara fija» de la cadena | Todo incluido en el dataset (CC BY 4.0) | 3-5 días | GPU: su línea base gasta 37 h por mitad; habrá que submuestrear o recortar | MIT + CC BY 4.0 | GS-HOTA a mitad entera frente a 12,25 (con atributos) y 21,66 (sin ellos); AssA frente a 3,3-18,6 |
| 7 | **Honestidad de la métrica** (Veo): «distancia seguida», «minutos seguidos» y etiqueta de fiabilidad por partido | `core/kinematics.py`, backend, frontend | Nada | 0,5-1 día | CPU | — | No es una mejora medible; evita vender una distancia total que no tenemos |
| 8 | Afinar el detector al punto de vista amateur (AFMOT: +15 HOTA) | Detector de personas | **Etiquetas amateur que no hay**; el sintético (SoccerSynth-Detection) solo demuestra transferencia con YOLOv8n | — | GPU | — | Aparcado: sin etiquetas no se puede ni medir el *recall* amateur |

Riesgos comunes: (a) los puntos 1, 2 y 5 suponen cámara sobre trípode; en nuestros dos partidos amateur la cámara cambia
de sitio; (b) la descomposición de una H en cámara es inestable cuando el eje óptico es casi perpendicular a una banda
y sin inclinación (un punto de fuga en el infinito) o con muy pocos puntos; (c) FOOTPASS es TV: mejora allí no
garantiza mejora en amateur, donde solo tenemos indicadores sin etiquetas.

---

## 9. Huecos y dudas

- **Barrido de arXiv**: 14 consultas por fecha de envío completadas (la API devolvió HTTP 429 durante buena parte de
  la sesión y hubo que reintentarlas): «amateur + soccer + camera», «sports field registration», «field registration +
  sports», «camera calibration + soccer / sports / football», «single camera + soccer + tracking», «game state
  reconstruction», «homography + soccer», «soccer + tracking + dataset», «panoramic + soccer», «player tracking +
  jersey number», «virtual camera + sports» y «amateur + football + video». Desde 2025-01 no devuelven ningún trabajo
  de calibración amateur ni de cámara fija que no esté ya en estas notas; Theiner 2026, LTPI y Sawafuji 2026 no
  aparecieron en ese barrido y salieron del índice de CVsports 2026 en CVF. OpenAlex y Semantic Scholar devolvieron 429 y la API de
  GitHub agotó el límite: no pude leer la fecha del último commit de ningún repositorio.
- Código de Theiner 2026 no localizado; sin tiempos de cómputo publicados.
- Ningún fabricante publica precisión de identidad ni de posición. No localicé los informes FIFA EPTS de BePro,
  Spiideo o Veo. La retirada de los sensores de Trace es el testimonio de un usuario, no una fuente oficial.
- Hudl: no queda claro si las métricas físicas por jugador salen de la Focus Flex, de los chalecos Titan o de StatsBomb.
- Pixellot: sin documentación de identidad por dorsal en fútbol; la mención es de un blog de NVIDIA de 2023 [S].
- XbotGo: todo lo recogido es [S] (páginas del fabricante vistas en el buscador).
- Trabajo de hockey con adaptación de dominio y semisupervisado (DOI 10.1145/3606038.3616161): no abierto (403).
- Licencias no comprobadas: `sskit`, TeamTrack, TrackID3x3, datos de AFMOT (visto en buscador).
- SoccerTrack v1: no abierto. SoccerSynth-Detection: solo el resumen.
- No encontré nada medido sobre petos, equipaciones no homogéneas, líneas de fútbol 7 superpuestas ni dimensiones de
  campo como parámetro libre. Tampoco un banco de calibración con cámara a 3-5 m de altura.
- La validez de la descomposición H → cámara en nuestras H amateur (4-6 puntos) es una hipótesis: hay que medirla.
- Las cifras de SoccerTrack v2 son de una línea base «adaptada con datos publicados, incluidos prefijos de una mitad de
  test»: los autores avisan de que no es una medida de transferencia limpia.
- Contradicciones anotadas: AFMOT da 17,4 cajas por fotograma en su tabla y 15,5 / 11,0 en el texto; TrackID3x3
  declara «over 77 %» de PDJ y su tabla interior da 73-76 %; el JaC no está normalizado por resolución (5 px a 1080p es
  más estricto que a 540p), así que SN-GSR y SN22-center no son comparables entre sí.

---

## 10. Fuentes

Artículos y datasets
- Theiner, Müller-Budack, Ewerth. Unified Sports Field Registration with Lens Distortion Modeling. CVPRW 2026. <https://openaccess.thecvf.com/content/CVPR2026W/CVsports/papers/Theiner_Unified_Sports_Field_Registration_with_Lens_Distortion_Modeling_CVPRW_2026_paper.pdf>
- Scott et al. SoccerTrack v2 (v2, 5-10-2026). <https://arxiv.org/html/2508.01802v2> · datos <https://huggingface.co/datasets/atomscott/soccertrack-v2> · código <https://github.com/AtomScott/SoccerTrack-v2>
- Dusov et al. LTPI: A Benchmark for Long-term Player Identification from Single-Camera Football Video. CVPRW 2026. <https://openaccess.thecvf.com/content/CVPR2026W/CVsports/papers/Dusov_LTPI_A_Benchmark_for_Long-term_Player_Identification_from_Single-Camera_Football_CVPRW_2026_paper.pdf> · <https://github.com/FrontierSport/ltpi-benchmark>
- Sawafuji, Otsubo, Saito, Mikami. 3D Reconstruction of American Football Game Situations from Handheld Monocular Video. CVPRW 2026. <https://openaccess.thecvf.com/content/CVPR2026W/CVsports/papers/Sawafuji_3D_Reconstruction_of_American_Football_Game_Situations_from_Handheld_Monocular_CVPRW_2026_paper.pdf>
- Otsubo, Sawafuji, Saito. Hand Held Multi-Object Tracking Dataset in American Football. arXiv 2511.09455. <https://arxiv.org/html/2511.09455v1>
- SoccerNet 2026 Challenges Results. arXiv 2607.07320. <https://arxiv.org/html/2607.07320v1>
- Spiideo `sskit` (SynLoc). <https://github.com/Spiideo/sskit>
- Scott et al. TeamTrack. arXiv 2404.13868. <https://arxiv.org/html/2404.13868v1>
- Yamada et al. TrackID3x3. arXiv 2503.18282. <https://arxiv.org/html/2503.18282v2>
- Guo et al. PTZ-Calib. arXiv 2502.09075. <https://arxiv.org/html/2502.09075v1> · <https://github.com/gjgjh/PTZ-Calib>
- Chen, Zhu, Little. A Two-point Method for PTZ Camera Calibration in Sports. WACV 2018. <https://arxiv.org/abs/1801.09005>
- Qin, Fang, Fujii. SoccerSynth Field. arXiv 2503.13969. <https://arxiv.org/html/2503.13969>
- Qin et al. SoccerSynth-Detection. arXiv 2501.09281. <https://arxiv.org/abs/2501.09281>
- Gutiérrez-Pérez et al. SoccerNet-v3D. arXiv 2504.10106. <https://arxiv.org/html/2504.10106v1>
- Oo et al. Broadcast2Pitch. WACV 2026. <https://openaccess.thecvf.com/content/WACV2026/papers/Oo_Broadcast2Pitch_Game_State_Reconstruction_from_Unconstrained_Soccer_Videos_WACV_2026_paper.pdf>
- Cabado et al. Beyond the Premier. CVPRW 2024. <https://openaccess.thecvf.com/content/CVPR2024W/CVsports/papers/Cabado_Beyond_the_Premier_Assessing_Action_Spotting_Transfer_Capability_Across_Diverse_CVPRW_2024_paper.pdf>
- Działowski, Forczmański. Football Players Movement Analysis in Panning Videos. ICCS 2021. <https://www.iccs-meeting.org/archive/iccs2021/papers/127460188.pdf>
- Yang et al. Multi-Camera Self-Calibration in Sports Motion Capture. arXiv 2604.17567. <https://arxiv.org/abs/2604.17567>
- PnLCalib, README. <https://github.com/mguti97/PnLCalib>
- Índice de CVsports 2026. <https://openaccess.thecvf.com/CVPR2026_workshops/CVsports>
- Vistos de pasada (otros ángulos del encargo): Choi, Training-Free Off-Screen Player Imputation, arXiv 2607.11548 <https://arxiv.org/abs/2607.11548>; Khan et al., Field Converter, arXiv 2609.10498 <https://arxiv.org/abs/2609.10498>; Vorobev et al., arXiv 2506.07981 <https://arxiv.org/abs/2506.07981>

Productos (documentación oficial salvo que se indique)
- Veo, Player Moments. <https://support.veo.com/hc/en-us/articles/27698176364817>
- Veo, How to get the best results with Veo Analytics 2. <https://support.veo.com/hc/en-us/articles/49272029444241>
- Veo, Player Stats in Analytics Studio. <https://support.veo.com/hc/en-us/articles/26638373131409>
- Veo, stats glossary. <https://support.veo.com/hc/en-us/articles/50032070339217>
- Veo, 2D radar. <https://support.veo.com/hc/en-us/articles/11465073725585>
- Veo Vision. <https://support.veo.com/hc/en-us/articles/48096919751313>
- Veo, How to fix a Match Event assigned to the wrong player. <https://support.veo.com/hc/en-us/articles/49504411443857>
- Veo, How to download your Veo recordings. <https://support.veo.com/hc/en-us/articles/4451733961361>
- Veo, How to set up your Veo Cam for recording. <https://support.veo.com/hc/en-us/articles/5922516538897>
- Spiideo, How to Order AutoData. <https://support.spiideo.com/en/articles/7238348-how-to-order-autodata>
- Spiideo, AutoData Soccer: Activity. <https://support.spiideo.com/en/articles/13368675-autodata-soccer-activity>
- Spiideo, AutoData Soccer: Standard. <https://support.spiideo.com/en/articles/8028279-autodata-soccer-standard>
- zone14 STATS. <https://zone14.ai/fussball-tracker-ohne-gps/>
- zone14, comparativa de cámaras 2026 (fuente de parte). <https://zone14.ai/en/blog/football-cameras/the-5-best-cameras-for-football-video-analysis-2026/>
- Trace, How it works. <https://traceup.com/how-it-works>
- Core77, artículo y comentario de usuario sobre Trace. <https://www.core77.com/posts/136929/Good-or-Bad-This-System-Records-Entire-Sporting-Matches-But-Highlights-Just-Your-Child>
- Hudl, Focus Flex Automatic Calibration (24-3-2025). <https://www.hudl.com/blog/get-in-the-game-faster-with-new-focus-flex-automatic-calibration>
- Hudl, Focus Flex Doesn't Stop at Recording (18-8-2023). <https://www.hudl.com/blog/hudl-focus-flex-doesnt-stop-at-recording>
- SportsPro, Pixellot + Playermaker (9-1-2023). <https://www.sportspro.com/news/broadcast-ott/pixellot-playermarker-video-analytics-tech/>
- XbotGo, páginas de producto (solo buscador). <https://xbotgo.com/pages/xbotgo-chameleon>
- FIFA, programa de calidad EPTS. <https://inside.fifa.com/technical/football-technology/standards/epts/fifa-quality-programme-for-epts>
