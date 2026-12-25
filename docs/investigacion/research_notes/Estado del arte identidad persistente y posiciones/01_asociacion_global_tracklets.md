# 01 · Asociación global de tracklets e identidad a largo plazo

Notas de investigación a 2026-12-23. Ángulo: qué algoritmo **offline** usar para pasar de ~130 fragmentos por jugador y
mitad (tracklets puros al 95 %, 5-7 s de mediana; `docs/comparativa_benchmark/7.44_*.md`) a una identidad por jugador
en 90 minutos, con mundo cerrado y estas señales: apariencia, dorsal esporádico, equipo, rol, posición en metros y
exclusión temporal. No repite `docs/estado_del_arte/tracking.md`; lo amplía, lo corrige en dos puntos y baja al detalle.

Marcas de evidencia: **[P]** leído por mí en la fuente primaria en esta sesión (HTML de arXiv, PDF, README, LICENSE o
API de GitHub); **[S]** visto solo en un buscador, un resumen o la tabla de otro artículo; **[M]** medido por nosotros
(cifra del repositorio, no reverificada aquí). Las cifras de artículos distintos solo son comparables si comparten
dataset, split y detector; se avisa cuando no.

---

## 1. Lo más importante

1. **La única medida pública en mitades enteras dice que la receta «tracker online + GTA-Link» no escala.** SoccerTrack
   v2 (versión de octubre de 2026 del artículo, 2508.01802) corre en TrackLab RF-DETR + PRTReID + BoT-SORT + GTA-Link +
   voto por tracklet sobre 20 mitades de 45-49 min: GS-HOTA **12,25** en la mitad entera frente a **31,35** en sus
   primeros 30 s (55,72 → 21,66 sin atributos); AssA 3,3-18,6; **123-422 tracklets por mitad para 22-35 identidades**;
   la nota alcanza el máximo al minuto (47,59) y cae sin parar (39,88 a 2 min, 30,97 a 5, 25,60 a 10, 18,09 la mitad)
   [P]. Diagnóstico de los autores: no es solo fragmentación, es **reutilización de identidades a través de huecos**
   (fusiones falsas). Es panorámica fija, no TV, pero es exactamente nuestro síntoma (interpolar huecos «cose
   identidades distintas»). https://arxiv.org/html/2508.01802
2. **El dorsal y el equipo como nivel previo a la apariencia doblan la ganancia del enlace offline.** SAM-Deep-EIoU /
   SMP (2606.13033) antepone al conector de GTA un nivel «mismo dorsal + mismo equipo» y deja la apariencia para el
   resto, con vetos por solape temporal, bordes opuestos e identidades en conflicto: en SportsMOT-val Deep-EIoU 78,9 →
   **86,7 HOTA, AssA 70,7 → 83,6, IDF1 81,3 → 93,3** solo con esa asociación global (+7,8 / +12,9 / +12,0) [P]; el GTA
   original, solo apariencia, daba +3,8 / +6,9 / +6,7 en test [P] (splits distintos: orientativo). En fútbol el sistema
   completo suma +12,0 HOTA, +18,6 AssA y +19,0 IDF1 sobre Deep-EIoU [P]. https://arxiv.org/html/2606.13033
3. **La apariencia sola se degrada con el hueco temporal**: con un FastReID afinado en SoccerNet, acertar la identidad
   por similitud coseno baja de 99,1 % (1 fotograma) a 79,1 % (50), 72,2 % (100) y **62,2 % (300 fotogramas = 12 s)**;
   sin afinar, 33 % [P]. A 45 minutos nadie lo ha medido. Por eso el orden correcto es dorsal → posición → apariencia.
   https://arxiv.org/html/2502.21242
4. **La posición en el campo vale más que el dorsal como rasgo de enlace en clips, y ambos suman.** SportsSUSHI en el
   test de SoccerNet-Tracking con detecciones GT: SUSHI con ReID afinado 85,37 HOTA / 79,36 AssA → + coordenadas de
   campo **89,22 / 84,25** → + dorsal 89,78 / 85,35 (9 niveles) → 90,92 / 87,51 (10 niveles, huecos de hasta 1.024
   fotogramas) [P]. Con YOLOX propio: 71,36 HOTA / 69,99 AssA frente a ByteTrack 60,56 / 52,45 [P]. Su hockey «de
   secuencias largas» son 20 clips de ~1.100-1.300 fotogramas (≈ 40 s): no es partido entero. https://arxiv.org/html/2502.21242
5. **El mejor resultado publicado en SoccerNet-Tracking con detecciones propias sigue siendo el de Kalisteo (Maglo et
   al., Sensors 2023): 73,29 HOTA / 73,42 AssA / 90,12 IDF1**, frente a BoT-SORT 61,12 / 57,16 / 77,92 con el mismo
   YOLOX [P]. Receta: tracklets deliberadamente cortos y puros (corte cuando dos cajas se solapan con IoU > 0,7), un
   ReID **afinado por vídeo de forma autosupervisada** (positivos dentro del tracklet, negativos de tracklets
   concurrentes) y fusión iterativa por distancia mínima con exclusión temporal y veto de teletransporte. Es la receta
   que mejor casa con «rasgos volcados una vez + iterar en CPU». https://pmc.ncbi.nlm.nih.gov/articles/PMC10534887/
6. **Asignar tracklets a una plantilla cerrada (clasificar, no agrupar) ya se ha hecho en partido entero**: Maglo et al.
   (2204.04049, rugby a siete, cámara única móvil) entrenan un transformer sobre rasgos ReID congelados con ~6 tracklets
   anotados por jugador (28 s de entrenamiento) y asignan cada tracklet a una de Np identidades con exclusión temporal;
   en el partido entero, recall total 53,6 % (67,9 % en cajas grandes) [P]. En nuestro caso las «anotaciones» las da el
   dorsal leído por SoccerMaster. https://arxiv.org/html/2204.04049
7. **La restricción de mundo cerrado tiene formulación exacta desde 2014**: el flujo multi-mercancía de Ben Shitrit et
   al. usa un grupo de identidad por jugador (o por equipo) con el tope Σᵢ mˡᵢ(t) ≤ Nˡ y funciona con dorsales leídos
   «una vez cada varios cientos de fotogramas, en ráfagas de ~15»; la versión sobre tracklets (T-MCNF) corre a
   187-1.370 fps [P]. https://www.fleuret.org/papers/benshitrit-et-al-tpami2013.pdf
8. **Aprender la fusión de señales bate a las reglas con las mismas señales**: CAMELTrack, en SportsMOT-val, EMA + Kalman
   a pesos fijos 75,8 HOTA / 80,7 IDF1 → fusión aprendida 79,4 / 85,1 → codificadores temporales 81,8 / 87,9; el
   oráculo de fusión lineal marca 84,1 / 91,0 [P]. Entrena en 1 h en una GPU de consumo sobre rasgos volcados.
   NOOUGAT (GNN jerárquico, heredero de SUSHI) llega offline a **85,6 HOTA / 83,0 AssA / 92,3 IDF1** en el test de
   SportsMOT, +4,6 HOTA sobre su modo online [P]; sin código localizado. https://arxiv.org/html/2505.01257 ·
   https://arxiv.org/html/2509.02111
9. **Corrección al repositorio: GTA-Link sí tiene licencia (MIT)** desde al menos el último push (2025-12-12) [P];
   `tracking.md` §4 decía «sin licencia». Siguen sin licencia Deep-EIoU, GTATrack y sports-SUSHI [P].
   https://raw.githubusercontent.com/sjc042/gta-link/main/LICENSE
10. **Las ganancias de asociación sobreviven a las detecciones propias, pero encogidas**: GTA sobre McByte++ da +4,5
    HOTA con detecciones oráculo (84,1 → 88,6) y +3,3 con YOLOX (62,4 → 65,7) [P]; nosotros medimos +1,9 HOTA / +4,5
    IDF1 [M]. La AssA absoluta cae 15-20 puntos al pasar de oráculo a detector propio (Maglo 93,6 → 73,4; SportsSUSHI
    87,5 → 70,0) [P]. https://arxiv.org/html/2608.15688

---

## 2. Preguntas del encargo

### 2.1 Asociación global u offline de tracklets en deportes de equipo

| Método (1.er autor, año, venue) | Entradas y señales | Algoritmo | Qué se entrena | Cifra (dataset, split, detector) | Duración medida |
|---|---|---|---|---|---|
| **GTA-Link** (Sun, ACCV-W 2024, 2411.08216) | salida MOT de cualquier tracker + OSNet por caja | splitter DBSCAN + clustering jerárquico sobre distancia coseno media por pares; veto por solape temporal y por distancia en imagen β·Δmax | nada (OSNet de SportsMOT) | SportsMOT test, YOLOX: Deep-EIoU 77,21 / 67,63 / 79,81 → **81,04 / 74,51 / 86,51** (HOTA/AssA/IDF1); ByteTrack 63,46 → 69,74; SORT 56,28 → 66,52. SoccerNet test, oráculo: Deep-EIoU 79,41 / 71,55 / 78,40 → **83,11 / 78,38 / 84,66**; ByteTrack 67,30 → 71,97; SORT 65,89 → 72,73 [P] | clips de 30 s (SoccerNet) y ~20-60 s (SportsMOT) |
| **SMP / SAM-Deep-EIoU** (Holmberg, arXiv 2026, 2606.13033) | tracklets de Deep-EIoU corregidos con SAM 3 + dorsal por OCR en torso + equipo + apariencia | conector de GTA por niveles: (1) mismo dorsal y equipo; (2) apariencia con vetos (solape, bordes opuestos, identidades en conflicto); sin splitter; interpolación lineal | nada | SportsMOT val: DE 78,9 / 70,7 / 81,3 → DE + GTA **86,7 / 83,6 / 93,3**; con SAM 3: 80,4 → 88,5 / 87,0 / 95,7. Test: **87,2 / 84,2 / 93,6** [P] | clips |
| **SportsSUSHI** (Koshkina, WACV-W 2025, 2502.21242) | detecciones + FastReID afinado + dorsal (vector de 100 confianzas PARSeq) + equipo (one-hot de 3) + posición en metros (PnLCalib, interpolando parámetros en fallos) | jerarquía de grafos SUSHI: MLP por nivel sobre rasgos de arista + GNN de paso de mensajes + LP; K = 10 vecinos por nodo | GNN y MLP, en el train del dataset (250 épocas) | SoccerNet test, GT: **90,92 / 87,51** (HOTA/AssA); YOLOX: **71,36 / 69,99** frente a ByteTrack 60,56 / 52,45. Hockey (propio, cámara fija): 71,24 / 72,82 frente a ByteTrack 67,51 / 64,63 [P] | 750 fotogramas (fútbol), ~1.100-1.300 (hockey) |
| **SUSHI** (Cetintas, CVPR 2023, 2212.03038) | detecciones + ReID + geometría de caja | jerarquía de subclips; GNN compartido entre niveles | GNN | hasta +4,7 IDF1 en MOT17, +9,1 en MOT20, +9,5 en DanceTrack [P, resumen] | secuencias MOT; 9 niveles cubren huecos de 512 fotogramas (según SportsSUSHI) y lo más largo se cose por ventanas |
| **NOOUGAT** (Missaoui, arXiv 2025-26, 2509.02111) | detecciones YOLOX + ReID | GNN sobre subclips no solapados + capa ALT autorregresiva que une historial y subclip; un mismo modelo online u offline | GNN + ALT en el train | SportsMOT test, mismas detecciones: online **81,0 / 74,3 / 85,3**; offline **85,6 / 83,0 / 92,3** (HOTA/AssA/IDF1) [P] | clips; 340 fps offline con rasgos precalculados (V100, DanceTrack-val) [P] |
| **Kalisteo** (Maglo, Sensors 2023, PMC10534887) | YOLOX afinado; tracklets SORT con compensación de cámara por homografía; MGN-R50 (FastReID) | corte de tracklets ambiguos; **ReID afinado por vídeo** con triplet (10 épocas); fusión iterativa por mínima distancia con exclusión temporal y veto de teletransporte | ReID en train + afinado autosupervisado por clip | SoccerNet test: oráculo **96,57 / 93,60 / 96,16**; YOLOX **73,29 / 73,42 / 90,12** frente a BoT-SORT 61,12 / 57,16 / 77,92. SportsMOT val: 86,04 / 86,35 / 95,33 [P] | clips de 30 s |
| **Tracklets → plantilla** (Maglo, arXiv 2022, 2204.04049; venue sin verificar) | tracklets no ambiguos (IoU, corte si IoU > 0,5, ≥ 10 fotogramas) + ReID Market congelado | transformer (16 capas de codificador, 32 consultas) que clasifica cada tracklet en 1 + Np clases; asignación iterativa (mejor IDF1) o RNMF (mejor MOTA) con exclusión temporal | el transformer, con ~3,5-6 tracklets anotados por jugador del propio partido | rugby a siete, 3 clips de 40 s: IDF1 ~75 %, +3 con ReID afinado; partido entero (2 × 7 min): recall total 53,6 %, 67,9 % en cajas grandes [P] | **partido entero** (14 min) |
| **From Broadcast to Minimap** (Golovkin, CVPR-W 2025, 2504.06357) | tracklets de DeepSORT en campo + dorsal (2 cabezas de dígito) + equipo + ReID + posición | 4 etapas: partir por dorsal/equipo, fusionar por dorsal (sin solape, alcanzable físicamente, mismo equipo), fusionar por ReID (media y máximo de la matriz N × M), interpolar | detector, dorsal, ReID | SN-GSR challenge: GS-HOTA **63,81**, GS-AssA **82,23**, GS-DetA 49,52; «−90 % de tracklets» [P] | clips de 30 s |
| **KIST-GSR** (ganador SN-GSR 2025, 2508.19182) | Deep-EIoU + OSNet; identidad (rol, dorsal, color) con LLaMA-3.2-Vision | partir por incoherencia de la identidad predicha; fusionar por ReID bajo restricciones espaciotemporales y de identidad; voto por tracklet | — | GS-HOTA 63,90 [S en `tracking.md`; el método, P] | clips |
| **Playbox&MIXI** (SN-GSR 2025, 4.º) | RF-DETR + CLIP-ReID + BoT-SORT + **GTA** + PARSeq | GTA + portero por posición + *hill-climbing* voraz que penaliza configuraciones inválidas (varios porteros) | — | GS-HOTA 61,64 [P] | clips |
| **McByte++ + GTA** (Stanczyk, arXiv 2026, 2608.15688) | ByteTrack + máscaras EdgeTAM + memoria de identidad OSNet | memoria online con mejor pareja mutua (cos ≥ 0,8) y, opcional, GTA offline | nada | SoccerNet 2022 test, oráculo: 84,1 → online 87,5 → GTA **88,6 HOTA / 87,2 IDF1**. Split 2023 con YOLOX de SportsMOT: 62,4 → 64,3 → **65,7 / 80,7**. SportsMOT test: 75,8 → 79,9 → 81,5 / 86,0 [P] | clips |
| **ARC-SORT** (Adari, arXiv 2026, 2610.22306) | Deep-EIoU + fusión offline por apariencia | quitar la puerta de movimiento de la fusión («la restricción que ata»); compromiso diferido | nada | SportsMOT test con detecciones y embeddings públicos: 75,67 → **80,31** al quitar la puerta (+4,64); pila propia 81,82 / 76,24 / 88,47 [P] | clips |
| **GTATrack** (Jian, MMSports 2025, 2602.00484) | Deep-EIoU + GTA en ojo de pez fijo | — | detector con pseudoetiquetas | SoccerTrack Challenge 2025: HOTA 0,60 [P, resumen] | clips |
| **TrackID3x3** (Yamada, MMSports 2025, 2503.18282) | CAMELTrack + homografía manual, cámara fija | fusión «ID nuevo a mitad de clip → ID inicial» si conviven menos de T fotogramas (10 / 50); exige todos visibles | nada | TI-HOTA exterior 66,20 → **71,03**; interior 84,45 → 85,53 [P] | 9 s y 40 s |
| **T-MCNF** (Ben Shitrit, TPAMI 2014) | mapas de ocupación + color de equipación + dorsal esporádico | flujo multi-mercancía (un grupo por identidad) relajado a LP, sobre grafo de tracklets | nada | APIDIS, FIBA (4.000-5.500 fotogramas), ISSIA (fútbol, 25 personas, 5-11 grupos): menos cambios globales de identidad (GMOTA) que KSP; cifras solo en gráficas [P] | 1-4 min, casi todo multicámara |
| **Multicut elevado / caminos disjuntos elevados** (Tang, CVPR 2017; Hornakova, ICML 2020, 2006.14550; ApLift, ICCV 2021, 2108.10606) | detecciones o tracklets + ReID | clustering por correlación con aristas de largo alcance | costes de arista | MOT16/17/20; sin datos de deporte [S] | secuencias MOT (≤ 1 min) |

**Cuánto mejoran AssA e IDF1 sobre el tracker online** (todo en clips ≤ 60 s):

| Base → con enlace offline | ΔHOTA | ΔAssA | ΔIDF1 | Dataset, detector | Fuente |
|---|---|---|---|---|---|
| Deep-EIoU → + GTA | +3,83 | +6,88 | +6,70 | SportsMOT test, YOLOX | [P] 2411.08216 |
| Deep-EIoU → + GTA | +3,70 | +6,83 | +6,26 | SoccerNet test, oráculo | [P] 2411.08216 |
| ByteTrack → + GTA | +6,28 / +4,67 | +10,80 / +8,65 | +12,40 / +9,45 | SportsMOT / SoccerNet | [P] 2411.08216 |
| Deep-EIoU → + GTA con dorsal y equipo | +7,8 | +12,9 | +12,0 | SportsMOT val, YOLOX | [P] 2606.13033 |
| McByte++ sin ReID → + GTA | +4,5 / +3,3 | — | +8,3 / +6,6 | SoccerNet oráculo / YOLOX | [P] 2608.15688 |
| NOOUGAT online → offline | +4,6 | +8,7 | +7,0 | SportsMOT test, YOLOX | [P] 2509.02111 |
| Deep-EIoU → + GTA (nuestras cajas) | +1,9 | +3,5 | +4,5 | SoccerNet test, SoccerMaster | [M] §7.10 |
| BoT-SORT → Kalisteo (otro sistema entero) | +12,2 | +16,3 | +12,2 | SoccerNet test, YOLOX afinado | [P] PMC10534887 |

**¿Hay algo medido en partidos enteros?** Casi nada, y lo que hay es malo o cualitativo:

- SoccerTrack v2 (punto 1 de §1): 20 mitades enteras con GT de identidad; es la referencia. Además: **37 h de GPU por
  mitad** en una de 16 GB, y cuatro arreglos de escala para que TrackLab termine (fusión de resultados y comprobación
  de coherencia cuadráticas, tensores n₁ × n₂ de GTA que no caben, memoria retenida por glibc) [P].
- Maglo 2022: un partido de rugby a siete evaluado sobre 32 fotogramas muestreados (128 cajas) [P].
- Bou et al. (2604.05636, «fatiga»): GSR de Broadcast2Pitch sobre una mitad de 45 min de TV, sin métrica de identidad;
  concluyen que los perfiles aceleración-velocidad son sensibles a discontinuidades e identidad [P].
- Ben Shitrit: partidos del Mundial FIBA, pero secuencias evaluadas de 4.000-5.500 fotogramas y multicámara [P].
- Validación de proveedores comerciales sobre TV frente a TRACAB (2508.19477, un partido del Mundial 2022): RMSE de
  posición 1,68-16,39 m y sesgo de distancia total de −21,8 % a +24,3 % según proveedor [P, resumen].

Conclusión: **nadie ha publicado IDF1 o AssA de un enlace offline sobre 45 min de TV con identidad anotada; nuestro
banco sobre FOOTPASS sería el primero**, y la curva «nota frente a longitud evaluada» de SoccerTrack v2 es el
experimento que conviene copiar.

### 2.2 División de tracklets impuros antes de fusionar

| Splitter | Criterio | Ganancia medida | Fuente |
|---|---|---|---|
| GTA-Link | DBSCAN sobre embeddings por caja (ε = 0,6 coseno, mín. 5 muestras, máx. k = 3 grupos; los atípicos van al grupo más cercano) | sobre el conector solo: +0,56 HOTA / +1,01 AssA / +0,75 IDF1 (Deep-EIoU), +0,23 (ByteTrack), +1,09 (SORT) en SportsMOT | [P] 2411.08216, tabla 3 |
| Kalisteo 2023 | cortar los dos tracklets al inicio de cada tramo con IoU mutuo > τ = 0,7; los recortes ambiguos no entrenan el ReID | no aislado; con oráculo lo desactivan | [P] PMC10534887 |
| Maglo 2022 | terminar ambos tracklets si IoU > 0,5 y descartar los de menos de 10 fotogramas (queda el 30 % de los tracklets y el 89 % de las cajas) | no aislado | [P] 2204.04049 |
| Constructor.tech | partir donde cambia el dorsal reconocido o el equipo | no aislado | [P] 2504.06357 |
| KIST-GSR | partir por incoherencia de la identidad predicha por el VLM | no aislado | [P] 2508.19182 |
| SMP | **omite el splitter**: la pureza la da SAM 3 en las ventanas dudosas | — | [P] 2606.13033 |
| Tracklet Booster (Wang, 2105.02426) | red de convoluciones dilatadas que predice la posición del corte; conector con autoatención | «grandes mejoras de IDF1» en MOT17/20, sin deporte | [P, resumen] |

Lectura: el splitter por apariencia aporta **menos de 1 punto** cuando el tracker ya es puro. Con pureza del 95-96 %
[M] lo rentable es el corte semántico (dorsal o equipo en conflicto dentro del tracklet) y el corte geométrico en los
cruces, porque protegen las «semillas» de identidad; el 5 % de impureza importa sobre todo porque un tracklet impuro
actúa de puente entre dos identidades al fusionar.

### 2.3 Trackers online 2025-2026: SportsMOT y SoccerNet-Tracking

SportsMOT test (YOLOX; «Ent.» = entrena un componente de asociación, movimiento o apariencia; «Off.» = con reasociación
offline). Las filas [S] proceden de la tabla 1 de ARC-SORT, que las copia de cada artículo.

| Método | Ent. | Off. | HOTA | AssA | IDF1 | Fuente |
|---|---|---|---|---|---|---|
| ByteTrack | – | – | 64,1 | 52,3 | 71,4 | [S] |
| DiffMOT | sí | – | 76,2 | 65,1 | 76,1 | [S] tabla de 2505.01257 |
| McByte | – | – | 76,9 | – | 77,5 | [P] 2608.15688 |
| Deep-EIoU | – | – | 77,2 | 67,7 | 79,8 | [P] |
| SportMamba | sí | – | 77,3 | 66,8 | 77,7 | [S] |
| DeepMoveSORT | sí | – | 78,7 | 70,3 | 81,7 | [S] |
| McByte++ (online) | – | – | 79,9 | – | 83,6 | [P] 2608.15688 |
| Deep HM-SORT | – | – | 80,1 | 72,7 | 85,2 | [S] |
| CAMELTrack | sí | – | 80,4 | 72,8 | 84,8 | [P] 2505.01257 |
| NOOUGAT (online) | sí | – | 81,0 | 74,3 | 85,3 | [P] 2509.02111 |
| GTA sobre Deep-EIoU | – | sí | 81,0 | 74,5 | 86,5 | [P] 2411.08216 |
| McByte++ + GTA | – | sí | 81,5 | – | 86,0 | [P] 2608.15688 |
| ARC-SORT | – | sí | 81,82 | 76,24 | 88,47 | [P] 2610.22306 |
| TDLP | sí | – | 81,9 | 76,3 | 87,5 | [S] |
| MeMoSORT | sí | – | 82,1 | 75,6 | 86,4 | [S] |
| NOOUGAT (offline) | sí | sí | 85,6 | 83,0 | 92,3 | [P] 2509.02111 |
| SAM 2-Deep-EIoU + GTA | – | sí | 85,5 | 81,7 | 91,2 | [P] 2606.13033 |
| SAM 3-Deep-EIoU + GTA (dorsal, equipo) | – | sí | **87,2** | **84,2** | **93,6** | [P] 2606.13033 |

SoccerNet-Tracking (test de 49 clips). **Tres regímenes de detección que no se pueden mezclar.**

| Método | Detecciones | HOTA | AssA | IDF1 | Fuente |
|---|---|---|---|---|---|
| Kalisteo (Maglo 2023) | oráculo | 96,57 | 93,60 | 96,16 | [P] |
| SportsSUSHI | oráculo | 90,92 | 87,51 | – | [P] |
| C-BIoU | oráculo | 89,2 | 80,0 | 86,1 | [S] tabla de Maglo 2023 |
| McByte++ + GTA / online / sin ReID | oráculo | 88,6 / 87,5 / 84,1 | – | 87,2 / 84,5 / 78,9 | [P] |
| Deep-EIoU + GTA / Deep-EIoU | oráculo | 83,11 / 79,41 | 78,38 / 71,55 | 84,66 / 78,40 | [P] |
| **Kalisteo (Maglo 2023)** | YOLOX afinado en SoccerNet | **73,29** | **73,42** | **90,12** | [P] |
| SportsSUSHI | YOLOX afinado | 71,36 | 69,99 | – | [P] |
| BoT-SORT / ByteTrack / OC-SORT | el mismo YOLOX de Maglo | 61,12 / 61,05 / 62,05 | 57,16 / 53,04 / 53,62 | 77,92 / 71,44 / 70,34 | [P] |
| McByte++ + GTA / online / sin ReID | YOLOX de SportsMOT (split 2023) | 65,7 / 64,3 / 62,4 | – | 80,7 / 78,6 / 74,1 | [P] |
| TDLP / CAMELTrack / ByteTrack | YOLOX «del dataset» | 56,3 / 54,2 / 50,3 | 54,2 / 50,3 / 43,1 | 70,4 / 67,5 / 57,2 | [P] 2512.22105, tabla 11 |
| Deep-EIoU + GTA / Deep-EIoU / BoT-SORT + GMC + OSNet | SoccerMaster (nuestras) | 64,3 / 62,4 / 59,4 | 59,2 / 55,7 / – | 81,3 / 76,8 / – | [M] §7.10 |

**¿Se mantiene la ganancia con detecciones propias?** Sí en signo, no en tamaño:

- GTA: +3,7 HOTA con oráculo [P] → +3,3 con YOLOX sobre McByte++ [P] → +1,9 con nuestras cajas [M].
- La memoria de identidad online de McByte++ (solo al nacer un tracklet, mejor pareja mutua, cos ≥ 0,8): +3,4 HOTA /
  +5,6 IDF1 con oráculo y **+1,9 / +4,5 con YOLOX** [P]. Barata y sin entrenar.
- La asociación aprendida gana a ByteTrack con detector flojo (TDLP +6,0 HOTA, CAMELTrack +3,9 en SoccerNet) [P], pero
  queda 17 puntos por debajo de Kalisteo, que afina detector y ReID: confirma que DetA manda.
- Lo basado en SAM (SMP): el 94,7 % de las ventanas que abre en SportsMOT deja la salida del tracker igual; su
  aportación aislada es +1,5-1,8 HOTA frente a +7,8 de la asociación global [P]. **No compensa el cómputo para
  nosotros**: el problema son las salidas de plano, no los cruces.
- Sin verificar en fuente primaria en esta sesión: MOTIP2 (2610.10391), PI-MOT (2611.35479), SAMIDARE (2604.22162),
  UniTrack (2602.05037), TAQ-MOTR (2611.05205): aparecen en el barrido de arXiv sobre SportsMOT; ninguno publica
  resultados de partido entero según sus títulos y resúmenes de buscador [S].

### 2.4 Mundo cerrado y posición en el campo: quién lo usa y cómo

| Sistema | Restricción | Fórmula o umbral publicado | Fuente |
|---|---|---|---|
| Ben Shitrit (T-MCNF) | L grupos de identidad (uno por jugador, o equipos + árbitros); tope por grupo | conservación de flujo por grupo; **∀t, l: Σᵢ mˡᵢ(t) ≤ Nˡ** (ec. 4); sin arcos entre grupos; el dorsal fija el grupo de la trayectoria, la ocupación fija su forma | [P] |
| Maglo 2022 | 1 + Np clases; un jugador no aparece dos veces en un fotograma | iterativo: se toma la mayor puntuación (tracklet, identidad) y se acepta si la identidad no tiene ya un tracklet en esos fotogramas | [P] |
| Maglo 2023 | exclusión temporal + no teletransporte | parar la fusión si distancia ReID > r_max = 42 (euclídea, MGN); veto si la distancia en imagen entre fin e inicio supera d_max = 1.500 px **solo cuando el hueco es < t_max = 2 s** | [P] |
| GTA-Link | exclusión temporal + mismo lado de salida y entrada | D = 1 si hay solape o si Δhor > β·Δmax,hor o Δver > β·Δmax,ver; β = 1 en SportsMOT (inactivo), **0,7 en SoccerNet**; fusionar hasta α = 0,4 | [P] |
| ARC-SORT | lo contrario: la puerta espacial estorba en las reentradas | quitarla da +4,64 HOTA con entradas idénticas | [P] |
| SMP | dorsal + equipo como clave dura; vetos | niveles: mismo dorsal y equipo → apariencia; vetos de solape, bordes opuestos e identidades en conflicto (sin umbrales numéricos) | [P] |
| Constructor.tech | alcanzable físicamente en metros | «la distancia entre el final de un tracklet y el inicio del otro debe poder recorrerse en el hueco»; mismo equipo; sin solape. **No dan la velocidad máxima** | [P] |
| SportsSUSHI | posición en metros como rasgo aprendido | distancia absoluta en metros entre última y primera detección; la decide el MLP + GNN, no un umbral | [P] |
| Vats et al. (hockey, 2110.03090) | plantilla conocida del partido | multiplicar las probabilidades de dorsal del tracklet por el vector binario de dorsales de la plantilla de su equipo: **+4,9 puntos de identificación, hasta 82,8 %** (+24 en un vídeo) | [P] |
| PlayerTV (2407.16076) | base de datos de plantillas (Eliteserien) | un dorsal por jugador y equipo; las colisiones se resuelven comparando la confianza del dorsal con la del equipo | [P] |
| Playbox&MIXI | un portero por equipo | portero = el más retrasado en el área; *hill-climbing* voraz que penaliza varios porteros | [P] |
| TrackID3x3 | número de jugadores fijo y todos visibles | todo ID nuevo es un cambio de ID de uno inicial si conviven < T fotogramas; fuera: > 3 m de las líneas, < 10 fotogramas | [P] |
| SoccerTrack v2 | equipo por detección, no por tracklet, en secuencias largas | agrupar embeddings por detección sube el acierto de equipo a 5 min de 51,6 % a 86,6 %; a ≤ 2 min gana la media por tracklet | [P] |
| Eliminación de no-jugadores (2612.32863) | quién pertenece al juego | XGBoost sobre proporción de observación, proporción dentro del área de actividad e histograma de movimiento relativo al grupo: HOTA 44,41 → 54,87 (baloncesto) | [P, resumen] |

Tres observaciones que condicionan el diseño:

- **La exclusión temporal es una restricción débil en TV.** FOOTPASS ve 6-11 jugadores por fotograma [M]: dos jugadores
  del mismo equipo pasan minutos sin coincidir en plano, así que el «no pueden ser el mismo porque se ven a la vez»
  apenas separa. Es la razón estructural de las fusiones falsas a 45 min (SoccerTrack v2, con campo completo, ya sufre).
  Hacen falta anclas positivas (dorsal) y el tope de K identidades.
- **La puerta espacial depende del hueco.** Con huecos cortos y H fiable, la velocidad implícita en metros es un veto
  casi gratis (Maglo solo lo aplica por debajo de 2 s). Con huecos largos no dice nada y, mal puesta, bloquea
  reentradas correctas (ARC-SORT). Con nuestra H propagada (p90 de 13-15 m [M]) el veto debe ensancharse con el error
  de la H de cada extremo o no aplicarse.
- **Formación y rol** como señal de asociación: no he encontrado ningún sistema de TV que use la plantilla táctica
  (posición media por rol) para reasignar identidades; solo el portero (Playbox&MIXI). Es hueco de la literatura.

### 2.5 Afinidad entre tracklets aprendida con supervisión

| Trabajo | Datos de entrenamiento | Rasgos | Modelo | Ganancia frente a reglas |
|---|---|---|---|---|
| CAMELTrack (2505.01257) | train de cada dataset (SportsMOT: 45 clips); detecciones propias etiquetadas con el GT por IoU; rasgos volcados a disco; ReID de entrenamiento por validación cruzada en dos mitades para no usar embeddings sobreajustados | apariencia (BPBreID), caja, puntos clave; historial de 50 detecciones | 2 transformers de 4 capas (42,6 M de parámetros), InfoNCE; aumentos: intercambio de identidad, pérdida de detecciones, pérdida de señal | SportsMOT val: 75,8 → 79,4 HOTA con fusión aprendida, → 81,8 con codificadores temporales; sin aumentos, −3,7. Oráculo de fusión 84,1; de asociación 90,8. 1 h en una GPU de consumo [P] |
| TDLP (2512.22105) | igual que CAMELTrack | caja, pose, apariencia | predicción de enlaces pista-detección | SoccerNet test: +2,1 HOTA, +3,9 AssA sobre CAMELTrack; solo con cajas, +1,9 sobre ByteTrack [P] |
| SportsSUSHI (2502.21242) | 57 clips de SoccerNet train; 14 de hockey | similitud coseno de ReID, dorsal y equipo + distancia en metros | MLP por nivel + GNN + LP | +3,9 HOTA / +4,9 AssA por las coordenadas de campo; +0,6-1,7 por el dorsal (GT) [P] |
| NOOUGAT (2509.02111) | train de cada dataset | ReID, geometría, velocidad adelante y atrás | GNN + ALT | +9,2 AssA online y +17,9 offline (resta mía: 83,0 − 65,1) sobre DiffMOT en SportsMOT test [P] |
| Maglo 2022 | ~70 tracklets anotados del propio partido | 10 rasgos ReID por tracklet | transformer que clasifica en Np identidades | +11 IDF1 de la 1.ª a la 3.ª ronda de anotación; 0,8 s por anotación [P] |
| GSR-3, Lian y Wang (SN-GSR 2025) | — | rasgos CLIP-ReIdent por tracklet | transformer de 6 capas que agrega el tracklet | no aislada [P] |
| Registro con SVM (2611.25283) | recortes GT del 20 % de los fotogramas del propio vídeo | rasgos ReID congelados | SVM RBF multiclase por vídeo | 95,72 % IDF1 frente a 83-85 % de las galerías online en 11 vídeos (usa apariciones futuras) [P, resumen] |
| ContextReID (2610.13259) | SportsMOT, DanceTrack, SN-GSR | el recorte más los demás jugadores del fotograma y otros fotogramas | VLM (Qwen) con contraste | +5,3 a +6,9 mAP sobre el recorte aislado; sin código [P, parcial] |

Lo que **no** he encontrado: un clasificador de pares «mismo / distinto jugador» con árboles o un MLP sobre rasgos de
tracklet (coseno, hueco, distancia en metros, dorsal, equipo) con su ablación frente a reglas en deporte. Lo más
cercano es el MLP de aristas de SportsSUSHI, que no se evalúa sin el GNN. Es un hueco y es lo más barato de probar con
FOOTPASS (emparejando nuestros tracklets con los ids del h5, como ya hace `tracking_vs_footpass.py`).

### 2.6 Coste de cómputo y código

| Código | URL | Licencia | Último push | Coste declarado |
|---|---|---|---|---|
| GTA-Link | https://github.com/sjc042/gta-link | **MIT** [P] | 2025-12-12 [P] | CPU más OSNet por caja; a 45 min su tensor de pares por caja no cabe en GPU (SoccerTrack v2) |
| SUSHI | https://github.com/dvl-tum/SUSHI | MIT [P] | 2024-12-22 | entrenar el GNN; inferencia rápida |
| sports-SUSHI | https://github.com/mkoshkina/sports-SUSHI | **sin licencia** [P] | 2025-03-03 | 250 épocas en SoccerNet train |
| jersey-number-pipeline | https://github.com/mkoshkina/jersey-number-pipeline | NOASSERTION [P] | 2024-10-07 | — |
| CAMELTrack | https://github.com/TrackingLaboratory/CAMELTrack | Apache-2.0 [P] | 2026-11-10 | 1 h de entrenamiento; 18 ms por fotograma; pesos de SportsMOT y conjunto en Hugging Face |
| TrackLab | https://github.com/TrackingLaboratory/tracklab | MIT [P] | 2026-05-01 | no termina una mitad sin parches |
| sn-gamestate | https://github.com/SoccerNet/sn-gamestate | GPL-3.0 [P] | 2026-05-02 | — |
| TDLP | https://github.com/Robotmurlock/TDLP | MIT [P] | no consultado | — |
| McByte++ | https://github.com/tstanczyk95/McBytePlusPlus | Apache-2.0 [P] | 2026-09-08 | 8,7-11 fps con ReID |
| Deep-EIoU | https://github.com/hsiangwei0903/Deep-EIoU | sin licencia [P] | 2024-08-22 | — |
| GTATrack | https://github.com/ron941/GTATrack-STC2025 | sin licencia [P] | 2026-01-29 | — |
| NOOUGAT, SMP / SAM-Deep-EIoU, ARC-SORT | no publicado (sin enlace en el artículo ni en buscadores) | — | — | NOOUGAT offline 340 fps con rasgos precalculados; ARC-SORT ~50 fps en una RTX 3060 portátil |
| Kalisteo (Maglo 2022 y 2023) | no publicado; solo datos de rugby en https://kalisteo.cea.fr/index.php/free-resources/ | — | — | 10 épocas de afinado de ReID por clip; 28 s el transformer con ReID congelado |
| Multicut elevado | LifT_Solver, LPMP, ApLift [S]; el de Tang 2017 no es público («bajo solicitud de patente») [S] | sin comprobar | — | — |

Coste a escala de partido de lo que proponemos: ~25 identidades × ~130 fragmentos ≈ **3.000-3.500 tracklets por mitad**,
unos 5 millones de pares; con el embedding medio normalizado por tracklet la matriz de similitud es un producto de
3.500 × 512 por su traspuesta (milisegundos en CPU). SoccerTrack v2 da la identidad útil: la media de los cosenos por
pares es exactamente el producto escalar de las medias de los embeddings unitarios [P].

---

## 3. Qué nos sirve y cómo (por valor frente a coste)

Respuesta a la decisión: **no un clustering aglomerativo por umbral (GTA-Link tal cual), sino una asignación a plantilla
cerrada anclada en el dorsal, con la apariencia y la posición como relleno bajo restricciones**. La evidencia: GTA se
hunde a 45 min (SoccerTrack v2); el nivel de dorsal y equipo dobla la ganancia (SMP); la apariencia cae al 62 % a 12 s
(SportsSUSHI); el ganador de GSR 2024 fusiona primero por dorsal (Constructor.tech); y clasificar tracklets contra Np
identidades con unas pocas semillas por jugador ya funcionó en partido entero (Maglo 2022). El orden que sigue es mi
síntesis; ningún artículo la publica entera ni la mide a 45 min.

| # | Candidato | Pieza de la cadena que cambia | Datos (¿los da FOOTPASS?) | Implementación | Cómputo | Licencia | Cómo se mide |
|---|---|---|---|---|---|---|---|
| 0 | **Volcado por tracklet y banco de identidad a escala de mitad** | salida de `tracking_val.py`: por tracklet, embedding medio y 10-20 muestras, votos de dorsal con confianza, de equipo y de rol por fotograma, posición en metros de inicio y fin con el origen de la H, cajas y tiempos | sí: ids, dorsal, equipo y rol del h5 por IoU ≥ 0,5 | 1-2 d | GPU solo si los embeddings por caja no se guardaron (repasar recortes: horas, sin reentrenar) | propia | IDF1 y AssA de partido sobre cajas visibles; fragmentos por jugador; **pureza de la identidad final** (fusiones falsas); curva a 30 s, 1, 2, 5, 10 y 45 min |
| 1 | **Corte semántico y geométrico** (Constructor.tech + Maglo) | nuevo paso tras BoT-SORT: partir donde cambia el dorsal votado o el equipo, y en cruces con IoU > 0,7 | no necesita GT | 1 d | CPU | propia | pureza 95 % → ?; tracklets con dos ids de FOOTPASS |
| 2 | **Semillas por dorsal + asignación a plantilla** (SMP, Constructor.tech, Vats, Maglo 2022, Ben Shitrit) | paso offline nuevo: (a) semilla = tracklet con voto de dorsal y equipo fiable, enmascarado con la plantilla; (b) prototipo de apariencia por identidad desde las semillas; (c) asignación iterativa del resto por mayor puntuación con exclusión temporal, mismo equipo, ≤ 11 por equipo y velocidad plausible si las dos H son del modelo; (d) clase «sin asignar» en vez de forzar | la plantilla (dorsales por equipo) sale del h5; en producción, de la alineación o de los dorsales más votados | 3-5 d | CPU | propia; GTA-Link (MIT) como referencia del conector | fragmentos por jugador y mitad 122-153 → objetivo < 10; fracción del tiempo visible con el dorsal correcto; fusiones falsas |
| 3 | **Filtro de tracklets que no son jugadores** (2612.32863, TrackID3x3) | antes del enlace: fuera repeticiones, público y banquillo (59-89 mil cajas nuestras donde FOOTPASS no ve a nadie [M]) | etiqueta «jugador / no» por emparejamiento con el h5 | 1 d | CPU (XGBoost o reglas: rol, posición fuera del campo, duración) | propia | precisión de cajas 77-91 % → ?; tracklets huérfanos |
| 4 | **Afinidad de pares aprendida** (hueco de la literatura; CAMELTrack y SportsSUSHI como aval) | sustituye las reglas de puntuación del paso 2 | pares mismo / distinto de los 3 partidos de val: ~20.000 tracklets, millones de pares | 2-3 d | CPU (árboles de gradiente); validación dejando un partido fuera | propia | AUC de pares por tramo de hueco; IDF1 del paso 2 con y sin |
| 5 | **Clasificador de identidad por partido sobre rasgos congelados** (Maglo 2022; SVM de 2611.25283) | sustituye el prototipo medio del paso 2 por un clasificador de K clases entrenado con las semillas | no necesita GT (las semillas hacen de etiqueta) | 2-3 d | CPU o minutos de GPU por partido | propia | acierto en tracklets con dorsal retenido como validación |
| 6 | **ReID afinado por partido, autosupervisado** (Kalisteo 2023) | PRTReID/OSNet afinado con tripletes: positivos del tracklet, negativos de tracklets concurrentes y de dorsal o equipo distinto | no necesita GT | 3-4 d | GPU: decenas de minutos por partido; hay que releer recortes | código no publicado; FastReID Apache-2.0 [S] | acierto de identidad a 50, 100, 300 y 3.000 fotogramas (tabla 3 de SportsSUSHI) |
| 7 | **Memoria de identidad online tipo McByte++** | `BotSortTracker`: al nacer un tracklet, mejor pareja mutua con los terminados (cos ≥ 0,8), sin tocar la asociación fotograma a fotograma | — | 1 d | despreciable | Apache-2.0 | fragmentos de entrada al paso 2; +1,9 HOTA / +4,5 IDF1 publicados con YOLOX |
| 8 | **Flujo por identidad o LP** (Ben Shitrit) si la asignación voraz deja conflictos | sustituye (c) del paso 2: un camino mínimo por identidad sobre el grafo de tracklets, K identidades, tope por equipo | — | 4-6 d | CPU (OR-Tools o similar) | propia | mismas medidas; solo si el paso 2 se queda corto |
| — | SportsSUSHI / NOOUGAT (GNN) | todo el enlace | GT de tracking de decenas de partidos | > 2 semanas | GPU para entrenar | sin licencia / sin código | descartado por ahora |
| — | CAMELTrack o TDLP como tracker online | BoT-SORT | train con nuestras detecciones (48 partidos de FOOTPASS = 9 días de GPU [M]) | 1 semana + TrackLab | GPU | Apache-2.0 / MIT | aplazado: no ataca la reentrada a minutos |

Notas de diseño para el paso 2, con su respaldo:

- **Semillas estrictas, relleno prudente.** Los umbrales bajos fusionan jugadores parecidos (McByte++ ve el efecto a
  0,6 frente a 0,8 [P]) y a 45 min cada fusión falsa contamina el resto. Mejor dejar tracklets sin asignar: nuestro
  propio resultado dice que el hueco cuesta menos que la identidad equivocada [M].
- **Equipo por detección, no por media del tracklet**, cuando el tracklet es corto (SoccerTrack v2 [P]).
- **Veto de velocidad solo con H del modelo en ambos extremos** y huecos cortos; con H propagada, ensanchar o anular.
- **Dorsal de un dígito coincidente como evidencia blanda** (lo propone Constructor.tech como mejora [P]); la plantilla
  resuelve las lecturas parciales (Vats: +4,9 puntos [P]).
- **Sustituciones y expulsiones**: K cambia en el tiempo; el tope es ≤ 11 por equipo en cada instante, no 11 identidades
  por partido (SoccerTrack v2 cuenta 22-35 identidades por mitad [P]).
- **Árbitros**: sin dorsal y uniformados; SportsSUSHI los señala como fallo típico [P]. Tratarlos por rol y posición.

Qué ganancia esperar (extrapolación mía, a contrastar): los pasos 1-3 deberían llevar los fragmentos por jugador y mitad
de ~130 a una o dos decenas en los jugadores con dorsal leído varias veces; la cola serán tracklets cortos sin dorsal,
lejanos o con H propagada, donde solo la afinidad aprendida (4) y el ReID por partido (6) pueden ayudar.

---

## 4. Huecos y dudas

- **Ninguna cifra de asociación offline en 45-90 min de TV** con GT de identidad. Lo más cercano es SoccerTrack v2
  (panorámica, mala) y Maglo 2022 (rugby, 14 min, 32 fotogramas). No sé cuánto de la caída de SoccerTrack v2 es de GTA
  y cuánto del tracker o del dorsal a 12 × 11 px (acierto de dorsal 45,95 % [P]).
- **Sin umbrales de plausibilidad física publicados** (velocidad máxima, margen por error de H) en Constructor.tech,
  KIST-GSR ni SMP.
- **Sin código**: NOOUGAT, SMP / SAM-Deep-EIoU, ARC-SORT, Kalisteo, Broadcast2Pitch. No encontré preprint de
  Broadcast2Pitch (solo la página de WACV 2026 [S]).
- **Ben Shitrit**: los resultados numéricos están en gráficas; no doy cifras de GMOTA.
- **GIF, Global ID Fusion** (Wojtulewicz, WACV 2026): solo pude leer el resumen (el PDF devuelve 403): banco global de
  identidades, reconocimiento zero-shot y dataset MuPNIT multiperspectiva; «+25,3 % de HOTA y +79,5 % de IDF1 sobre
  OC-SORT» sin saber si es relativo [P, resumen]. Interesa para identidad entre partidos; pendiente de leer.
- **Multicut y clustering por correlación en deporte**: no encontré ninguna aplicación; lo de §2.1 es [S].
- **Formación y rol como señal de asociación en TV**: no hallado.
- **Contradicción menor**: SportsSUSHI da 1.131 fotogramas de media para su hockey en la tabla 1 y 1.311 en el texto.
- **No comparables**: las cifras de SMP en val frente a las de GTA en test; las tres familias de detección de
  SoccerNet-Tracking; GS-HOTA (5 m, atributos) frente a HOTA de cajas.
- **Barrido de novedades**: la API de arXiv respondió a 5 consultas («tracklet association» + sports; «global tracklet
  association»; «player tracking» + «long-term»; tracklet + soccer; «player tracking» + «full match») y luego devolvió
  429 de forma sostenida (IP compartida). Lo completé con la búsqueda del sitio de arXiv ordenada por fecha
  (SportsMOT; «tracklet association»; «player re-identification»; «game state reconstruction»; «jersey number»
  tracking; «player tracking»; tracklet sports; «player identification») y con búsqueda web. Varias consultas
  compuestas no devolvieron nada: puede haber trabajos de 2026 que se me escapen.
- **La API de GitHub** se agotó a mitad: no tengo fecha de push de TDLP (su licencia MIT la leí del fichero LICENSE).
- **Dudas nuestras antes de implementar**: (a) ¿se guardaron los embeddings por caja en los 3 partidos de val?; (b)
  ¿qué precisión y cobertura tiene el dorsal de SoccerMaster por tracklet en FOOTPASS (cuántos tracklets tienen voto
  fiable y cuántos jugadores quedan sin ninguna semilla por mitad)?; (c) ¿cuántos pares de tracklets del mismo equipo
  tienen solape temporal, es decir, cuánta exclusión hay de verdad? Las tres salen del volcado del paso 0 sin GPU.

---

## 5. Fuentes

Leídas en fuente primaria en esta sesión:

- GTA: Global Tracklet Association for Multi-Object Tracking in Sports (Sun et al., ACCV-W 2024): https://arxiv.org/html/2411.08216 · README y LICENSE: https://github.com/sjc042/gta-link
- Selective Mask Propagation for Multi-Object Tracking / SAM-Deep-EIoU (Holmberg, 2026): https://arxiv.org/html/2606.13033
- Towards long-term player tracking with graph hierarchies and domain-specific features (Koshkina y Elder, WACV-W 2025): https://arxiv.org/html/2502.21242 · https://github.com/mkoshkina/sports-SUSHI
- Unifying Short and Long-Term Tracking with Graph Hierarchies, SUSHI (Cetintas et al., CVPR 2023): https://arxiv.org/html/2212.03038 · https://github.com/dvl-tum/SUSHI
- NOOUGAT: Towards Unified Online and Offline Multi-Object Tracking (Missaoui et al., 2025): https://arxiv.org/html/2509.02111
- CAMELTrack (Somers et al., 2025): https://arxiv.org/html/2505.01257 · https://github.com/TrackingLaboratory/CAMELTrack
- TDLP, Track-Detection Link Prediction (Adžemović, 2025): https://arxiv.org/html/2512.22105 · https://github.com/Robotmurlock/TDLP
- Training-Free Long-Term Multi-Object Tracking for Sports Video Analytics, McByte++ (Stanczyk et al., 2026): https://arxiv.org/html/2608.15688 · https://github.com/tstanczyk95/McBytePlusPlus
- ARC-SORT (Adari, 2026): https://arxiv.org/html/2610.22306
- Individual Locating of Soccer Players from a Single Moving View (Maglo, Orcesi, Denize y Pham, Sensors 2023): https://pmc.ncbi.nlm.nih.gov/articles/PMC10534887/
- Efficient tracking of team sport players with few game-specific annotations (Maglo, Orcesi y Pham, arXiv 2022; venue sin verificar): https://arxiv.org/html/2204.04049
- From Broadcast to Minimap (Golovkin et al., CVPR-W 2025): https://arxiv.org/html/2504.06357
- SoccerNet 2025 Challenges Results (resúmenes de KIST-GSR, GSR-3 y Playbox&MIXI): https://arxiv.org/html/2508.19182
- SoccerTrack v2 (Scott et al., versión de octubre de 2026; §2.3, §4.7 y §4.8): https://arxiv.org/html/2508.01802
- TrackID3x3 (2025): https://arxiv.org/html/2503.18282
- GTATrack (2026): https://arxiv.org/html/2602.00484
- Multi-Commodity Network Flow for Tracking Multiple People (Ben Shitrit, Berclaz, Fleuret y Fua, TPAMI 2014, DOI 10.1109/TPAMI.2013.210): https://www.fleuret.org/papers/benshitrit-et-al-tpami2013.pdf
- Player Tracking and Identification in Ice Hockey (Vats et al., 2021): https://arxiv.org/html/2110.03090v1
- PlayerTV (2024): https://arxiv.org/html/2407.16076
- Towards Athlete Fatigue Assessment from Association Football Videos (Bou et al., 2026): https://arxiv.org/html/2604.05636
- Persistent Identity in Person Tracking: Online Enrollment and Registered Recognition (Siv et al., 2026): https://arxiv.org/abs/2611.25283
- Beyond a Single Crop: In-Context Adaptation for Player Re-Identification (Luo et al., 2026): https://arxiv.org/abs/2610.13259
- Non-Player Track Removal Using Group-Level Spatial and Motion Features (2026, resumen): https://arxiv.org/abs/2612.32863
- Concurrent validity of computer-vision AI player tracking software using broadcast footage (2025, resumen): https://arxiv.org/abs/2508.19477
- Split and Connect: A Universal Tracklet Booster for Multi-Object Tracking (Wang et al., 2021, resumen): https://arxiv.org/abs/2105.02426
- Team-Aware Football Player Tracking with SAM (2025, resumen: 8,66 % de readquisición fuera de plano): https://arxiv.org/abs/2512.08467
- Advancing Player Identification and Tracking with Global ID Fusion, GIF (Wojtulewicz et al., WACV 2026, solo resumen): https://openaccess.thecvf.com/content/WACV2026/html/Wojtulewicz_Advancing_Player_Identification_and_Tracking_with_Global_ID_Fusion_GIF_WACV_2026_paper.html
- Licencias y fechas vía API de GitHub: TrackLab https://github.com/TrackingLaboratory/tracklab · sn-gamestate https://github.com/SoccerNet/sn-gamestate · Deep-EIoU https://github.com/hsiangwei0903/Deep-EIoU · GTATrack https://github.com/ron941/GTATrack-STC2025 · jersey-number-pipeline https://github.com/mkoshkina/jersey-number-pipeline

Solo por buscador o por la tabla de otro artículo [S]:

- Broadcast2Pitch (WACV 2026, oral): https://wacv.thecvf.com/virtual/2026/oral/1201
- Multiple People Tracking by Lifted Multicut and Person Re-identification (Tang et al., CVPR 2017): https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/research/people-detection-pose-estimation-and-tracking/multiple-people-tracking-with-lifted-multicut-and-person-re-identification
- Lifted Disjoint Paths (Hornakova et al., ICML 2020): https://arxiv.org/abs/2006.14550 · ApLift (ICCV 2021): https://arxiv.org/abs/2108.10606
- MeMoSORT 2508.09796, Deep HM-SORT 2406.12081, SportMamba 2506.03335 y DeepMoveSORT: cifras tomadas de la tabla 1 de ARC-SORT.
- Detectados en el barrido y no leídos: MOTIP2 2610.10391, PI-MOT 2611.35479, SAMIDARE 2604.22162, UniTrack 2602.05037, TAQ-MOTR 2611.05205, «Training-Free Off-Screen Player Imputation» 2607.11548 (posiciones fuera de plano: otro ángulo de este estado del arte).

Del repositorio: `docs/estado_del_arte/tracking.md`, `docs/comparativa_benchmark/7.10_tracking_botsort_gmc_reid.md` y
`docs/comparativa_benchmark/7.44_posiciones_tracking_footpass.md` (cifras [M]).
