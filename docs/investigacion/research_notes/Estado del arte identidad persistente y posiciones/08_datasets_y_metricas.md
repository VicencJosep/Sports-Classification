# 08 · Datasets y métricas para identidad de partido completo, posición y fuera de cámara

Notas de investigación (2026-12-23). Ángulo: con qué datos y con qué métricas medir la identidad persistente, la
posición en el campo y la imputación fuera de cámara, teniendo ya FOOTPASS y SoccerTrack v2; y qué más conseguir.

Marcas de evidencia: **[P]** leído en la fuente primaria en esta sesión · **[S]** visto solo en un buscador, en un resumen
o en la ficha del repositorio (`docs/datasets_catalogo/`), sin releer la fuente · **[M]** medido por nosotros (§7.41-7.44)
· **[D]** deducción propia a partir de una definición leída (no es una cifra publicada).

Barrido de novedades: la API de arXiv (`export.arxiv.org`), OpenAlex y Semantic Scholar devolvieron 429 toda la sesión
(cuota compartida agotada). Se sustituyó por el buscador HTML de arXiv ordenado por fecha (17 consultas, ver §4) y por
búsqueda web; es menos exhaustivo que la API porque exige todos los términos.

## 1. Lo más importante

1. **Hay un reto nuevo que mide exactamente nuestro objetivo 1: SoccerNet 2027 «Long Form Game State Reconstruction»**
   (SN-GSR-2027). Una mitad entera de TV, anotada de forma continua con el descuento, como **una sola secuencia**; hay
   que mantener `track_id`, rol, equipo y dorsal toda la mitad; métrica GS-HOTA; plazo 2027-04-25; un envío al día en
   Codabench 18628. Las etiquetas de la mitad están ocultas; para desarrollar se usan los clips de 30 s de SN-GSR-2025.
   Trae una línea base de mitad completa (derivada de Broadcast2Pitch, ganador de 2025) que tarda «about 32 h on an
   NVIDIA GB10» por mitad [P]. https://github.com/SoccerNet/sn-gsr-2027 · https://www.soccer-net.org/challenges/2027
2. **La métrica estándar se hunde con la longitud, y está medido**: en SoccerTrack v2 (20 mitades, la misma cadena y la
   misma configuración) GS-HOTA pasa de 31,35 en los primeros 30 s a **12,25** en la mitad entera (factor 1,8-3,9 en
   todas las mitades); sin atributos, de 55,72 a 21,66. El cuello es la asociación (AssA 3,3-18,6 frente a DetA
   15,9-51,2), con 123-422 tracklets por mitad para 22-35 identidades [P]. https://arxiv.org/html/2508.01802v2
3. **Eso es aritmética de HOTA, no un defecto de esa cadena**: con detección perfecta y un jugador partido en fragmentos
   de proporciones p_i, AssA = Σ p_i² (1/N si son iguales) y IDF1 = 1/N [D, de las definiciones de Luiten et al.]. Con
   nuestros 122-153 fragmentos por jugador y mitad [M], AssA de mitad completa quedaría en torno a 0,01-0,03 aunque la
   pureza sea del 95 %. Para decidir hacen falta además métricas «con nombre» (contra la plantilla) y por ventanas.
   https://arxiv.org/abs/2009.07736
4. **Los datos tácticos de FOOTPASS son la salida de la cadena comercial de Footovision, no anotación manual**: homografía
   por fotograma (salvo repeticiones), detector propio con criba a cajas de un solo jugador, tracking en varias pasadas
   (equipo, dorsal + lista de dorsales, color por zonas del cuerpo, rasgos profundos, IoU y distancias, priors de
   posición y rol) e **imputación de los no visibles por interpolación con límites de velocidad y aceleración y priors de
   rol**. «Overall, this production process of positional data is FIFA EPTS certified», sin ninguna cifra de error ni
   auditoría en el artículo [P]. Es verdad «plateada». https://arxiv.org/html/2511.16183
5. **Para el fuera de cámara FOOTPASS no sirve como verdad** (posiciones imputadas, y acopladas a los eventos según
   §7.42 [M]). Verdad real de los 22 con vídeo solo la da **SoccerTrack v2** (panorámica; con nuestra cámara virtual se
   obtiene un «broadcast» con verdad de los que salen de plano), con dos límites: posiciones cuantizadas a una rejilla de
   1,05 × 0,68 m y calibración coherente solo a 2-3 m [P]. https://arxiv.org/html/2508.01802v2
6. **Protocolo publicado para evaluar imputación fuera de cámara** (2026): tracking completo (Metrica, 3 partidos) +
   ventana de cámara simulada que sigue al balón; error de posición de los ocultos estratificado por tiempo desde la última
   observación (≤ 2 s: 3,3-3,7 m; 2-9,6 s: 7,2-8,9 m; > 9,6 s: 15,6-16,9 m de mediana con su mejor método sin
   entrenamiento) y error de control del campo. El 50-57 % de las muestras ocultas llevan más de 9,6 s fuera [P]. Código
   MIT. https://arxiv.org/html/2607.11548 · https://github.com/nowayfootball/offscreen-impute
7. **Referencia externa de «cuánto error es aceptable» en tracking de retransmisión**: Crang et al. (2026), 3 proveedores
   comerciales frente a TRACAB Gen 5 en un partido del Mundial 2022: RMSE de posición 1,68-16,39 m y de velocidad
   0,34-2,38 m/s según proveedor, señal y resolución; con jugador **detectado** ≈ 1,07-1,14 m y < 0,35-0,46 m/s; con
   jugador **no detectado** (extrapolado) 4,62-12,23 m y 0,78-1,13 m/s; sesgo de distancia total de −21,8 % a +24,3 %.
   Umbral de «adecuado» que usan: ~1 m y ~1 m/s [P]. https://arxiv.org/pdf/2508.19477
8. **Segundo dataset grande de TV con identidad por dorsal y marca de visibilidad: PFF FC Mundial 2022** (64 partidos).
   El espejo `OpenSportsLab/PFF` trae vídeo 720p y 224p, tracking, pose y eventos por partido [P, API de HF]; cada
   jugador-fotograma lleva `jerseyNum`, `visibility` (`VISIBLE` / `ESTIMATED`) y `confidence` (`HIGH/MEDIUM/LOW`) [P,
   muestra de kloppy]; el tracking es automático «and manually refined by PFF FC annotators», a 30 fps [P].
   https://huggingface.co/datasets/OpenSportsLab/PFF · https://arxiv.org/html/2511.12606
9. **GS-HOTA es todo o nada en los atributos**: la similitud se pone a 0 si rol, equipo o dorsal no coinciden, y el
   código compara con igualdad estricta: si la verdad lleva dorsal `null` (no visible en el clip) y predecimos un número,
   la detección cuenta como FP y FN a la vez [P, código]. En SoccerTrack v2 los atributos cuestan como mucho 7,94 puntos
   (rol −0,40, equipo −3,27, dorsal −4,27) sobre 26,04 [P].
   https://github.com/SoccerNet/sn-trackeval/blob/main/trackeval/datasets/soccernet_gs.py
10. **La mitad de 45 minutos de SoccerNet-Tracking existe (75.375 fotogramas) pero nunca tuvo etiquetas públicas**: quedó
    en el segundo conjunto de reto [P]. Lo público siguen siendo clips de 30 s. https://arxiv.org/html/2204.06918

## 2. Respuestas a las preguntas del encargo

### 2.1 FOOTPASS / SN-PCBAS-2026 a fondo

Lo que ya estaba en `docs/datasets_catalogo/4B_util_en_el_futuro.md` y en §7.44 §1 (formato del h5, splits, licencia,
resultados del reto) no se repite. Lo nuevo o precisado, todo [P] de https://arxiv.org/html/2511.16183 salvo que se diga:

| Aspecto | Qué dice la fuente | Consecuencia para medir |
|---|---|---|
| Origen de los datos tácticos | Cadena automática secuencial de Footovision: líneas y marcas del campo (segmentación entrenada con datos privados) → homografía por fotograma «excluding replays» → descomposición en intrínsecos/extrínsecos y refinado no lineal con distorsión → detección (datos privados) → tracking → imputación | No es anotación manual. Sin auditoría ni cifra de error publicada; solo «FIFA EPTS certified» |
| Qué cajas hay | «an initial triage of bounding boxes is performed to retain only single-player detections» y máscara de campo | La verdad de cajas **no es exhaustiva**: faltan los jugadores en melés. Por eso vemos 6-11 cajas por fotograma [M] aunque el artículo hable de 9-12 visibles. Precisión y DetA no son medibles; el recall se mide solo sobre casos fáciles |
| Posición de los visibles | Punto medio del borde inferior de la caja proyectado con el modelo de cámara | Mismo criterio que el nuestro: el error de 0,56-0,74 m [M] incluye el error de su homografía |
| Identidad | Tracking «in multiple passes» con equipo, dorsal reconocido **y lista de dorsales del partido**, perfiles de color por zonas del cuerpo, similitud de rasgos profundos, IoU y distancias entre fotogramas y «statistical priors on player positions and roles» | Es la receta que queremos reproducir; usan la plantilla como dato de entrada |
| No visibles | «a custom algorithm that interpolates positions between visible timesteps, subject to constraints on speed and acceleration, as well as statistical priors on relative positioning based on player roles» | Posiciones inventadas con buen criterio, no medidas. §7.42 [M] añade que están acopladas a los eventos anotados |
| Repeticiones | Sin homografía ni cajas; los eventos sí se anotan (el 46,8 % de los saques de banda cae en repetición) | El JSON de eventos de verdad trae un campo `replay` por evento [P, `utils/metric_utils.py`]: sirve para separar vivo y repetición sin detector de planos |
| Cobertura de caja del ejecutor | 81,5 % de los eventos tras interpolar huecos < 50 fotogramas; saque de banda 43,8 %, entrada 62,1 %, cabezazo 66,7 %, centro 70,7 %, bloqueo 78,4 %, conducción 85,7 % | Techo de la atribución «solo con lo que se ve» |
| Roles | 13, «trajectory analysis, clustering, and expert annotation» | Único campo con intervención experta además de los eventos |
| Eventos | Equipo profesional con software propio; el dorsal del ejecutor se anota siempre, haya caja o no | Es la única verdad «dorada» del dataset |
| Splits | 48 / 3 / 3 partidos; val = 18, 24, 47; test = 0, 36, 50 (README: «Challenge/Test», verdad oculta, Codabench 11232) | 54 partidos, 50 equipos, 5 competiciones de 2023/24: equipos y estadios se repiten entre splits |
| Métrica del reto | Emparejamiento voraz por (equipo, dorsal, clase) dentro de ±12 fotogramas, umbral de confianza 0,15; el reto puntúa Macro-F1 de las 8 clases | La atribución se evalúa por **dorsal + equipo**, nunca por caja ni por track |
| Resultados 2026 | 58,94 / 56,40 / 55,69 / 50,35 / 46,06 / 44,63; 6 equipos, 124 envíos [P, copia en `docs/estado_del_arte/papers/`] | Ya en el repositorio |
| Posterior al reto | ME-DST (arXiv 2608.01696): Micro-F1 0,778 en **val**, +10,3 puntos sobre TAAD+DST; quitar los embeddings de rol cuesta 16,7 puntos [P] | Micro-F1 en val **no es comparable** con el Macro-F1 del reto. Otro trabajo que se apoya en los datos tácticos imputados |

Repositorio `JeremieOchin/FOOTPASS`: último push 2026-06-17, fichero LICENSE Apache-2.0, README «CC BY-NC 4.0» para
anotaciones y baselines [P]. El README promete mantener el servidor de evaluación abierto tras el reto [P].

Lo que **no** dice ninguna fuente: tasa de error de dorsal o de cambios de identidad de los tracklets, porcentaje de
fotogramas con homografía, criterio exacto de la criba «single-player», ni si hubo corrección humana del tracking.

### 2.2 Otros datasets con identidad de largo plazo o campo completo

| Dataset | Partidos y minutos | Cámara | Qué anota | No visibles | Licencia y acceso | Evidencia |
|---|---|---|---|---|---|---|
| **FOOTPASS / SN-PCBAS-2026** | 54 partidos completos (108 mitades) | TV 1080p 25 fps | Eventos manuales con dorsal; cajas de un solo jugador; id, dorsal, equipo, rol (13); posición y velocidad en campo; sin balón | Sí, imputadas (22 filas por fotograma) | Anotaciones CC BY-NC 4.0; vídeo NDA; HF restringido; 236 GB (28,5 GB a 352×640) | [P] + [M] |
| **SoccerNet-Tracking** (2204.06918) | 200 clips × 30 s (100 min) + 1 mitad de 45 min, de 12 partidos de la Super Liga suiza 2019 | TV, cámara principal 1080p 25 fps | Cajas, id (se conserva al salir y volver a entrar), equipo izquierda/derecha, dorsal si se ve alguna vez (96 % de jugadores y porteros); 3,6 M cajas, 5.009 objetos | No | NDA; 57 train / 49 test / 58 reto 2022 / 37 reto 2023 (incluye la mitad entera); etiquetas de reto ocultas | [P] |
| **SN-GSR 2024/2025** (2404.11335) | Los mismos 200 clips | Igual | + líneas del campo (26 clases, 9,37 M puntos), calibración por fotograma, 2,36 M posiciones en campo, rol (player, goalkeeper, referee, other) | No («limited to players within the camera's field of view») | HF público, etiqueta GPL-3.0; `train/valid/test/challenge.zip` | [P] |
| **SN-GSR-2027** (nuevo) | 1 mitad continua con descuento | TV 1080p; 40-50 GB de JPEG | Como GSR; identidad continua toda la mitad | No | HF restringido con NDA; **etiquetas ocultas**; Codabench 18628; pesos de la línea base en el mismo repositorio | [P] |
| **SoccerTrack v2** (2508.01802v2, 2026-10) | 10 partidos universitarios, 932 min, 20 mitades | Panorámica fija 4K (BePro) | Posición en campo de los 22 (30,7 M registros), dorsal, **id persistente entre mitades y entre partidos**, rol, equipo; 522 tracks, mediana 45 min; 21.428 eventos de 12 clases, el 99,5 % con actor en el mismo espacio de identidad; 65 correspondencias de campo por partido | Todo el campo está en plano | CC BY 4.0; HF restringido; ~132 GB [S, ficha] | [P] contenido |
| SoccerTrack v1 | 20 clips × 30 s + metraje extra | Ojo de pez 8K y dron 4K | Cajas, id, GNSS 10 Hz | Campo completo | Kaggle, LGPL-3.0 | [S] ficha |
| TeamTrack (2404.13868) | Fútbol: 30 min ojo de pez + 30 min dron | Fija, campo completo | Cajas e id de partido completo | Campo completo | Kaggle «MIT»; 16,7 GB | [S] ficha |
| SportsMOT (2304.05170) | 240 clips (45/45/150), 150 K fotogramas, 3 deportes | TV 720p 25 fps | Solo cajas e id de jugadores en pista; sin dorsal ni equipo | No | CC BY-NC 4.0, sin redistribución | [P] cifras, [S] licencia |
| **PFF FC Mundial 2022** + `OpenSportsLab/PFF` | 64 partidos completos | TV editada 720p (y 224p) | Tracking 30 fps derivado de TV y refinado a mano: x, y en metros, `jerseyNum`, `visibility`, `confidence`; balón 3D; eventos con jugador; pose; el 99,9 % de 1.485.008 fotogramas trae los 11 de cada equipo | Sí, marcadas `ESTIMATED` | Formulario de PFF (términos no públicos); espejo HF restringido con etiqueta GPL-3.0; 326 GB [S] | [P] |
| SoccerNet-GAR / reto GAR 2027 | Clips de los 64 de PFF; 87.939 eventos, 45/9/10 partidos | TV 720p | Ventanas de vídeo + tracking alrededor de eventos | Sí (heredado) | HF restringido, NDA | [P] |
| SkillCorner opendata | README: 10 partidos; `matches.json`: 20 (A-League 2024/25) | Sin vídeo | Tracking 10 fps derivado de TV, `is_detected` por jugador, eventos dinámicos, pose 3D en 2 partidos | Sí, extrapoladas | MIT; último push 2026-09-14 | [P] |
| IDSSE (Bassek 2025) | 7 partidos Bundesliga | Sin vídeo | TRACAB 25 Hz + eventos oficiales | Óptico completo | CC BY 4.0 | [S] ficha |
| Metrica sample | 3 partidos | Sin vídeo | Tracking completo 25 fps + eventos | Óptico completo | Sin licencia formal | [S] ficha; uso en 2607.11548 [P] |
| WorldPose (2501.02771) | 88 clips, 49,7 min, 150 K fotogramas (cuartos y finales del Mundial 2022) | TV 1080p 50 Hz + 16-18 cámaras fijas para la verdad | 2,5 M poses 3D (SMPL) con trayectoria global y calibración de la cámara de TV | Solo jugadores en acción | «released for academic research purposes» (FIFA) | [P] |
| FIFA Skeletal Tracking Light | Secuencias de WorldPose | TV | Esqueleto 3D; kit de inicio con cámaras y cajas | No | Reto; sin identidad de largo plazo | [P] README |
| SoccerNet-v3D, Spiideo SynLoc | Imagen única o repeticiones | Varias | Localización 3D por fotograma | No | Ver ficha | [S] ficha |

Lectura:
- **Identidad de partido completo con cajas e imagen de TV**: solo FOOTPASS (plateada) y la mitad oculta de SN-GSR-2027.
  No existe un dataset público de TV con identidad de mitad completa anotada a mano y etiquetas descargables.
- **Identidad de partido completo con verdad de los 22**: solo SoccerTrack v2 (panorámica, universitario, proveedor).
- **Trayectorias de los 22 para imputación sin vídeo**: Metrica (3), IDSSE (7) con verdad óptica; SkillCorner (10-20) y
  PFF (64) con marca real de visibilidad pero verdad estimada para los ocultos.
- Novedades 2026 que no aportan identidad larga: conjunto de hockey de SportsSUSHI (2502.21242; clips de 1.311
  fotogramas de media, cámara fija), fútbol americano con cámara en mano (2511.09455), TrackID3x3 (baloncesto 3x3).

### 2.3 Métricas de identidad

Definiciones [P] de Luiten et al. (IJCV 2020, arXiv 2009.07736) y del código de TrackEval:

| Métrica | Definición | Qué mide y qué no |
|---|---|---|
| DetA_α | TP / (TP + FN + FP) con emparejamiento a similitud ≥ α | Detección. Exige verdad exhaustiva |
| AssA_α | Media sobre los TP c de A(c) = TPA(c) / (TPA + FNA + FPA): TPA = TP con el mismo id predicho y el mismo id real que c; FNA = detecciones reales del mismo id real con otro id predicho o sin él; FPA = predicciones del mismo id predicho con otro id real o sin él | Asociación sobre **todo el vídeo**, ponderada por longitud. Invariante a permutación: no sabe si el nombre es correcto |
| HOTA | √(DetA·AssA) por α, media sobre α = 0,05…0,95 | Equilibrio detección-asociación |
| LocA | Similitud media de los TP | Precisión de localización |
| IDF1, IDP, IDR | Emparejamiento global uno a uno entre trayectorias reales y predichas que maximiza IDTP; IDF1 = 2·IDTP / (2·IDTP + IDFP + IDFN) | Cada jugador solo puntúa con **su mejor fragmento** |
| GS-HOTA | HOTA con Sim = LocSim × IdSim; LocSim = exp(ln 0,05 · d² / τ²), τ = 5 m; IdSim = 1 solo si rol, equipo y dorsal coinciden | Identidad «con nombre» + posición en metros |

Detalles de GS-HOTA leídos en el código (`sn-trackeval`, `soccernet_gs.py`) [P]:
- Opciones `USE_ROLES`, `USE_TEAMS`, `USE_JERSEY_NUMBERS`, `EVAL_SPACE` (`pitch` o `image`), `EVAL_DIST_TOL` (5 m). El modo
  «atributos apagados» de SoccerTrack v2 es poner las tres primeras a falso: da el techo de geometría + asociación.
- El dorsal solo se compara para el rol `player`; el equipo, para `player` y `goalkeeper`. Árbitros y «other»: `null`.
- La coincidencia es por igualdad: verdad `null` (dorsal nunca visible en el clip) frente a predicción con número = fallo.
- Los umbrales α corresponden a distancias de 0,65 m (α = 0,95) a 5 m (α = 0,05); α = 0,5 son 2,4 m [D]. Con nuestra H del
  modelo (0,56-0,74 m de mediana [M]) cerca de la mitad de las detecciones falla el umbral más estricto; con H propagada
  (1,1-2,6 m [M]) LocSim cae a 0,45-0,85.
- En GS-HOTA, AssA sigue usando `track_id`: un jugador con el dorsal bien leído en 100 fragmentos con 100 ids distintos
  sigue penalizado. Al exportar, el `track_id` debe derivarse de la identidad resuelta (equipo, dorsal) [D].

**¿Se degrada con la longitud?** Sí, por construcción y medido:
- [D] Fragmentación pura (cajas perfectas, un jugador partido en N fragmentos con proporciones p_i): AssA = Σ p_i² y
  IDF1 = IDR = max p_i (1/N si son iguales). En 30 s casi no hay fragmentos; en 45 min con 122-153 fragmentos [M] las dos
  quedan en el orden de 0,01-0,03 (si las duraciones no son muy desiguales) aunque la pureza del tracklet sea del 95 %.
  Ojo: parte de esos fragmentos son reentradas en plano, no errores; la métrica no los distingue.
- [P] SoccerTrack v2, misma cadena, mismas 20 mitades (https://arxiv.org/html/2508.01802v2):

| Qué se puntúa | GS-HOTA oficial | Atributos apagados |
|---|---|---|
| Ejecución independiente sobre los primeros 30 s | 31,35 | 55,72 |
| Ejecución de mitad entera, puntuada en sus primeros 30 s | 23,21 | n. d. |
| Ejecución de mitad entera, puntuada entera (45-49 min) | 12,25 (DetA 8,53, AssA 18,24, LocA 82,71) | 21,66 |
| Prefijos anidados de una mitad, reejecutados | Pico de 47,59 al minuto; cae al 38 % de ese valor en la mitad entera | |

  En la mejor mitad del test (M7, primera): detección perfecta subiría el techo de 26,04 a 36,6; **asociación perfecta, a
  71,6**. 345 tracklets para 23 identidades; quitar los de menos de 100 detecciones deja 65 y cambia GS-HOTA en 0,01;
  41 de los 154 tracklets con ≥ 10 detecciones abarcan más del triple de fotogramas de los que contienen: «identity
  reuse across gaps more than fragmentation». Exactitud por atributo sobre 36.665 pares: rol 97,92 %, equipo 76,17 %,
  dorsal 45,95 %.
- [P] En clips de 30 s de TV el reparto es el contrario: GSR 2025, 1.º KIST 63,90 (GS-DetA 51,36, GS-AssA 79,55),
  2.º Constructor.Tech 63,81 (49,52 / 82,23), 3.º 62,76 (46,17 / 85,33); línea base 29,01; 14 equipos, 66 envíos
  (https://arxiv.org/html/2508.19182). **Las cifras de clip y de mitad entera no son comparables.**

**Métricas contra la plantilla («con nombre»).** No hay un estándar con nombre propio. Lo que existe:
- GS-HOTA (arriba), que mezcla identidad con detección y posición.
- La métrica de PCBAS, que solo mira la identidad en los instantes de evento.
- arXiv 2611.25283 (2026) separa explícitamente continuidad e identidad correcta: «literal-name correct coverage»
  = aciertos exactos de nombre / todas las observaciones reales (correctas, erróneas, desconocidas o perdidas), y avisa de
  que IDF1 y HOTA, invariantes a permutación, «can credit» identidades coherentes pero mal nombradas [P]. Es en 6 clips de
  SportsMOT con cajas de verdad: vale la definición, no las cifras.
- Propuesta para nuestro banco [D], todas calculables con FOOTPASS (id 100-110 / 200-211 ↔ equipo + dorsal):

| Métrica | Definición | Para qué |
|---|---|---|
| Cobertura de identificación | Observaciones reales con caja emparejada (IoU ≥ 0,5) a las que asignamos (equipo, dorsal) / todas las emparejadas | Cuánto tiempo sabemos quién es |
| Exactitud de identificación | Asignaciones correctas / asignaciones hechas | Cuánto nos equivocamos al nombrar |
| Cobertura correcta | Asignaciones correctas / todas las observaciones reales con caja | La cifra única: producto de las dos anteriores por el recall |
| Las mismas por tracklet | Ponderadas por duración; y sin ponderar | Si el fallo está en tracklets cortos |
| Completitud por jugador | Fracción del tiempo visible de cada jugador cubierta por su identidad correcta; mínimo, mediana y peor jugador | Estadísticas por jugador: basta un jugador mal para estropear el informe |
| Pureza del tracklet (ya la tenemos) | Fracción del tracklet que pertenece a su jugador mayoritario | Calidad antes de fusionar |
| Intercambios frente a fragmentos | Cambios de id clasificados en: fragmento (id nuevo), intercambio (dos jugadores permutan), reutilización tras hueco | SoccerTrack v2 muestra que la reutilización tras hueco domina |
| Tiempo hasta identificar | Segundos desde que un jugador reaparece hasta que lleva su identidad correcta | Reentradas, que es el caso de la TV |
| AssA y AssRe solo sobre emparejados | HOTA restringido a predicciones emparejadas con caja real | Asociación sin el sesgo de la verdad no exhaustiva |
| Todo lo anterior por ventanas | 30 s, 1, 2, 5, 10, 20 min y mitad, como las tablas suplementarias de SoccerTrack v2 | Ver dónde se rompe |

**Herramientas** (licencias y fechas de la API de GitHub [P]):

| Herramienta | Licencia | Último push | Notas para 45-90 min |
|---|---|---|---|
| TrackEval (`JonathonLuiten/TrackEval`) | MIT | 2024-07-03 | numpy + scipy; HOTA, CLEAR, Identity, VACE, IDEucl. HOTA acumula una matriz ids reales × ids predichos y resuelve una asignación por fotograma: lineal en fotogramas. Sin límite de longitud en el código |
| `SoccerNet/sn-trackeval` | MIT | 2025-07-29 | Fork con `SoccerNetGS`. El paquete `SoccerNet` lo llama; SN-GSR-2027 fija el commit `9c25232f`. Usa `./temp` relativo. **Aborta con coordenadas no finitas** (hasta el 0,78 % de las predicciones en una mitad en SoccerTrack v2); hay que filtrarlas antes |
| TrackLab (`TrackingLaboratory/tracklab`) | MIT | 2026-05-01 | La cadena, no el evaluador, es la que no escala: SoccerTrack v2 documenta cuatro bloqueos (fusión de resultados cuadrática, comprobación cuadrática, tensor de similitud n₁ × n₂ en GPU, memoria retenida por glibc) |
| `SoccerNet/sn-gamestate` | GPL-3.0 | 2026-05-02 | Línea base de clips |
| `SoccerNet/sn-gsr-2027` | sin fichero de licencia | 2026-11-25 | Línea base de mitad entera + adaptador de puntuación; componentes de terceros MIT / Apache-2.0, Deep-EIoU sin licencia |
| py-motmetrics | MIT | 2026-07-17 | Según el README de TrackEval, más de 10 veces más lento; sin multiproceso |
| Evaluador de FOOTPASS (`evaluation.py`) | Apache-2.0 (repo) | 2026-06-17 | Eventos con jugador |

### 2.4 Métricas de posición y físicas

**FIFA Quality Programme for EPTS, Test Manual, edición de agosto de 2025** [P]
(https://digitalhub.fifa.com/m/6ae31e7e4962aa3f/original/Handbook-of-Test-Methods-for-EPTS-devices.pdf):
- Cubre GNSS, LPS, óptico (OTS), LiDAR. Referencia: 40 cámaras Vicon en una zona de pruebas dentro del campo; diez
  participantes; circuitos (andar, trotar, esprintar) y juegos reducidos 2v2 y 5v5.
- Posición: distancia en línea recta entre las coordenadas del proveedor y las de Vicon; velocidad: diferencia frente a
  Vicon; sincronización temporal por desplazamiento que minimiza la RMSD; alineación espacial por rotación de 360°.
- **No publica umbrales en metros**: la acreditación usa una escala de cinco niveles con colores («Well-above, Above,
  Standard, Below, Well-below» respecto al estándar de la industria), por **bandas de velocidad de 0-5, 5-10, 10-15,
  15-20, 20-25 y > 25 km/h**. Los cortes salen de diagramas de caja de más de 1.000.000 de puntos de más de 30 sistemas
  de las tres últimas pruebas y se revisan cada año; están en una figura, no en el texto.
- Métricas nuevas en 2025: aceleración (umbral obligatorio > 2,0 m/s²; 1,0 y 3,0 opcionales), carga, balón y golpeo.
- Tracking de retransmisión: FIFA abrió en 2021 el estándar «FIFA Basic for Broadcast EPTS»: clips de la señal mundial y
  de una cámara táctica lateral, todos los jugadores de campo y al menos un portero en todo momento, validez concurrente
  frente a VisionKit (validado a su vez con Vicon), comprobando que distancia y velocidad estén «within a reasonable
  range of the baseline»; sin umbrales numéricos publicados [P, página de FIFA leída con WebFetch].
  https://inside.fifa.com/technical/football-technology/news/assessing-the-quality-of-player-tracking-data-generated-using-broadcast-footage
  «11 sistemas de vídeo de retransmisión certificados en 2025» [S].

**Validación publicada de tracking de retransmisión frente a óptico**: Crang et al., «Concurrent validity of
computer-vision artificial intelligence player tracking software using broadcast footage», arXiv 2508.19477, J. Sports
Analytics 2026 (DOI 10.1177/22150218261445834 [S]) [P el resto]:

| Aspecto | Cifra |
|---|---|
| Datos | 1 partido de la fase de grupos del Mundial 2022; señales táctica, programa y cámara 1; 720p y 1080p; 3 proveedores comerciales anónimos; 25 Hz |
| Referencia | TRACAB Gen 5 (12 cámaras); citan para él RMSE de 0,08 m y 0,08 m/s |
| Procesado | Butterworth de 4.º orden a 1 Hz en la velocidad; alineación temporal por desfase y espacial por rotación |
| RMSE de posición, todo | 1,68 a 16,39 m. Mejor: proveedor 2, táctica 720p, 1,68 m (sesgo 0,68 m). Proveedor 1: 3,10-6,29 m. Proveedor 3: 6,24 m en su mejor caso |
| RMSE de posición, jugador detectado | Proveedor 1 (programa) 1,07-1,14 m; proveedor 2 < 1,13 m en todas las configuraciones |
| RMSE de posición, jugador no detectado | 4,62-12,23 m (proveedores 1 y 2) |
| RMSE de velocidad | 0,34 a 2,38 m/s; detectado < 0,35 (P1) y < 0,46 (P2); no detectado 0,78-1,13 m/s |
| Distancia total (media TRACAB 7.997 ± 3.297 m por jugador) | Sesgo de −1.745 m (−21,8 %) a +1.945 m (+24,3 %); mejor −59 m (LOA −424 a 306 m) |
| Umbral de «adecuado» | ~1 m y ~1 m/s (10 % de la velocidad máxima) |

No comparable directamente con nuestras cifras: ellos dan RMSE (lo dominan las colas) y nosotros mediana y p90 [M]. Con
H del modelo estamos en el orden de los mejores proveedores cuando detectan; con H propagada (p90 de 13-15 m [M]) el
RMSE sería de varios metros. Conclusión útil del artículo: el error grande está en los **no detectados**, igual que en
nuestro caso, y hay que informar siempre de los dos por separado.

Métricas propuestas para el banco [D]: error de posición (mediana, p90, RMSE) por origen de la H y separado visible /
imputado; LocA; RMSE de velocidad por las seis bandas de FIFA tras el mismo filtro de 1 Hz; sesgo de distancia por
jugador y mitad en porcentaje (exige identidad) y por equipo (no la exige); distancia en alta velocidad (> 20 y
> 25 km/h). Con FOOTPASS la referencia de velocidad es metros por paso de 1/12,5 s [M, §7.44].

### 2.5 Protocolos de evaluación fuera de cámara y de atribución de jugador

| Protocolo | Datos y máscara | Métricas | Límites |
|---|---|---|---|
| Graph Imputer (Omidshafiei et al., Sci. Rep. 2022) | 105 partidos privados de la Premier; cono de visión simulado guiado por el balón; 12,8 ± 3,7 visibles de 22; secuencias de 9,6 s; bidireccional | Error de posición y control del campo | Datos privados; el hueco máximo queda acotado a 9,6 s [S, descrito en 2607.11548] |
| **2607.11548** (2026) | Metrica, 3 partidos (uno reservado); ventana de ancho W = 36-60 m que sigue al balón con media exponencial (α = 0,06 por fotograma a 25 fps); 14,6-15,0 visibles a W = 44 m; en línea y causal, huecos sin acotar | (1) Error de posición de los ocultos ya vistos alguna vez, **estratificado por tiempo desde la última observación**; (2) MAE del mapa de control (rejilla de 3 m), en todo el campo y en la zona oculta; (3) error de la cuota de control del equipo; intervalos por bootstrap de bloques de 1 min | Cámara simulada; los nunca vistos no puntúan en posición. Línea base «ignorar a los ocultos»: 25,1-26,9 puntos de error en zona oculta y 11,1-13,4 de cuota; su método de centroide anclado al rol: 12,2-13,8 y 4,5-4,7 [P] |
| MIDAS, TranSPORTmer, Sports-Traj (2405.17680), 2408.10878 | Tracking óptico con máscaras aleatorias o de cámara | Error medio de posición, longitud de paso, plausibilidad física | Máscaras poco realistas; corresponde a otro investigador [S] |
| FOOTPASS, PFF, SkillCorner | Vídeo o máscara real, ocultos estimados por el proveedor | Ninguna publicada | La «verdad» de los ocultos es otra imputación |
| Crang et al. | Proveedor frente a TRACAB, separando detectado y no detectado | RMSE de posición y velocidad por separado | Datos no públicos |

Protocolos sin fuga que sí podemos montar [D]:
1. **Error al reaparecer** (FOOTPASS, vídeo real): para cada jugador que vuelve a tener caja tras un hueco de g segundos,
   comparar nuestra posición imputada en ese instante con su primera posición medida. Verdad medida, sin usar las
   posiciones imputadas de FOOTPASS; curva de error frente a g (≤ 2 s, 2-10 s, 10-30 s, > 30 s).
2. **Auto-enmascarado** (FOOTPASS): ocultar a propósito a un jugador visible durante k segundos y medir contra su
   posición medida. Verdad real, máscara artificial.
3. **Cámara virtual sobre SoccerTrack v2**: nuestras vistas derivadas dan vídeo tipo TV con la verdad de los 22;
   error de los ocultos por tiempo fuera de plano, con la advertencia de la rejilla de 1,05 × 0,68 m.
4. **Solo trayectorias, en CPU**: Metrica e IDSSE con la ventana de 2607.11548; opcionalmente con las máscaras reales
   `is_detected` de SkillCorner o `visibility` de PFF trasplantadas a trayectorias ópticas.
Líneas base obligatorias en todos: última posición conocida, interpolación lineal entre apariciones (fuera de línea) y
centroide anclado al rol.

**Atribución de jugador en eventos**:
- FOOTPASS: verdadero positivo si coinciden clase, equipo y dorsal dentro de ±12 fotogramas; Macro-F1 a umbral 0,15 [P].
  Descomposición recomendada [D]: F1 solo clase → clase + equipo → clase + equipo + dorsal; la caída entre pasos es el
  coste de la atribución. Separar además eventos con y sin caja del ejecutor (81,5 % / 18,5 %) y vivo / repetición.
- SoccerTrack v2: los eventos nombran al actor con el mismo identificador que los tracks (99,5 %), así que la atribución
  se puede puntuar contra un jugador seguido [P]; mAP con tolerancias de 1 s y 5 s.
- GAR 2027 (PFF): clasificación de actividad de grupo, sin atribución de jugador [P].

### 2.6 Riesgos de evaluación

| Riesgo | Dónde | Evidencia | Mitigación |
|---|---|---|---|
| Verdad plateada | FOOTPASS (tracking, dorsal, posición, velocidad) | Cadena comercial sin auditoría publicada [P] | Informar como «acuerdo con Footovision»; validar una muestra a mano (200-300 tracklets) antes de fiarse de diferencias de 1-2 puntos |
| Verdad no exhaustiva | FOOTPASS: solo cajas de un jugador | [P] + 6-11 cajas por fotograma [M] | No usar DetA, precisión ni MOTA; métricas sobre emparejados. Los cambios de identidad ocurren en melés, justo donde no hay verdad: el daño se ve después |
| Fuga de etiquetas en posiciones imputadas | FOOTPASS no visibles | §7.42 [M]; el artículo reconoce la imputación [P] | Nunca usarlas como verdad de posición; protocolos 1-2 de §2.5 |
| Mismos equipos y estadios en train, val y test | FOOTPASS: 50 equipos en 54 partidos de 5 competiciones de una temporada | [P] | Si se ajusta ReID, equipos o dorsales con train, la validación ve las mismas equipaciones: informar por partido y, si se puede, reservar partidos de equipos no vistos |
| Val pequeña | FOOTPASS: 3 partidos; el test está oculto | [P] | Dispersión por partido y por mitad (6 mitades); no elegir hiperparámetros y evaluar en las mismas 3 |
| Fuga por partido en clips | SN-Tracking / SN-GSR: 200 clips de solo 12 partidos | [P]; el reparto de partidos entre splits no consta | No afinar ReID con train y presumir de test sin comprobarlo |
| Identidades repetidas entre partidos | SoccerTrack v2: el identificador del proveedor persiste «across matches» para plantillas que juegan varios encuentros | [P] | Un ReID entrenado en los 6 de train puede haber visto a los jugadores del test |
| Configuración ajustada con datos de test | SoccerTrack v2: su línea base se configuró con metraje que incluye prefijos de una mitad de test; «not a held-out transfer measurement» | [P] | Sus 12,25 son orientativos |
| Verdad de baja resolución | SoccerTrack v2: rejilla de 1,05 × 0,68 m; calibración coherente a 2-3 m; M9 y M10 recortados al rectángulo; M1 con costura desalineada; cajas sintéticas colocadas desde la posición | [P] | No sacar conclusiones por debajo de ~2 m; excluir M1 y M9 o informarlos aparte; para cajas usar el subconjunto MOT curado |
| Etiquetas ocultas | SN-GSR-2027, test de FOOTPASS | [P] | Solo sirven de control externo: un envío al día |
| Métrica dominada por la longitud | HOTA, IDF1 y GS-HOTA en mitad entera | §2.3 | Ventanas crecientes y métricas con nombre |
| Dorsal `null` en la verdad | SN-GSR | [P] código | En FOOTPASS y SoccerTrack v2 el dorsal está siempre: allí abstenerse (predecir `null`) siempre penaliza |
| Dominio | Todo es profesional de TV o universitario en panorámica | — | Ninguno de estos bancos predice el rendimiento en cámara amateur |

## 3. Qué nos sirve y cómo (por valor frente a coste)

| # | Candidato | Pieza que cambia | Datos (¿los da FOOTPASS?) | Coste | Licencia | Cómo se mide la mejora |
|---|---|---|---|---|---|---|
| 1 | **Banco de identidad «con nombre» + por ventanas** (tabla de §2.3) sobre los 3 de val | `tracking_vs_footpass.py`: añadir cobertura, exactitud y cobertura correcta por fotograma, tracklet y jugador; clasificación de cambios; ventanas de 30 s a mitad | Sí: id ↔ (equipo, dorsal) y cajas de visibles | 2-3 días, solo CPU sobre los volcados que ya existen | Propio | Es el banco. Cifra única: cobertura correcta; secundarias: completitud del peor jugador y cambios por minuto |
| 2 | **GS-HOTA de mitad entera sobre FOOTPASS** con `sn-trackeval` | Conversor h5 → `Labels-GameState.json` (solo filas con caja) y exportador de nuestra salida; ejecutar con atributos y sin ellos, y por ventanas | Sí. Ojo: equipo izquierda/derecha por mitad desde `left_to_right`; ejes (y hacia la cámara, §7.44); filtrar coordenadas no finitas | 1-2 días, CPU | MIT (evaluador) | Tabla GS-HOTA / DetA / AssA / LocA oficial y sin atributos: separa lo que cuesta la identidad de lo que cuesta la geometría. DetA no es fiable (verdad no exhaustiva): mirar AssA y la diferencia con y sin atributos |
| 3 | **Error al reaparecer y auto-enmascarado** (protocolos 1-2 de §2.5) | Módulo de evaluación nuevo para la imputación fuera de cámara | Sí, sin usar las posiciones imputadas | 1-2 días, CPU | Propio | Curva de error en metros frente a segundos fuera de plano, contra última posición e interpolación lineal |
| 4 | **Banco de imputación con verdad real** | (a) Metrica + IDSSE con la ventana simulada y las métricas de 2607.11548; (b) cámara virtual de SoccerTrack v2 con la verdad de los 22 | No: Metrica e IDSSE son descargas pequeñas y abiertas; SoccerTrack v2 y sus vistas ya están en disco | (a) 1-2 días CPU; (b) 2-3 días CPU si se parte de la verdad, GPU solo si se pasa nuestra cadena por la vista | MIT (código), CC BY 4.0 (IDSSE, SoccerTrack v2), Metrica sin licencia formal | Error de ocultos por estrato de tiempo; error de control del campo; línea base centroide anclado al rol |
| 5 | **Métricas físicas tipo EPTS y Crang** | `core/kinematics.py` solo en la evaluación: RMSE de velocidad por las seis bandas de FIFA con filtro de 1 Hz, sesgo de distancia por jugador-mitad, separado visible / imputado | Sí (velocidad de FOOTPASS en metros por paso) | 1 día, CPU | Propio | Comparación directa con la tabla de Crang: objetivo ~1 m y ~1 m/s en visibles |
| 6 | **SN-GSR-2027 como control externo** | Nada de la cadena; exportador a su JSON | No: pedir acceso en HF (mismo NDA de SoccerNet), 40-50 GB | 2-3 días de adaptación + una pasada de nuestra cadena por la mitad (~2-3 h de GPU a nuestro ritmo [M]); 1 envío al día | Datos NDA; línea base sin licencia global | GS-HOTA de mitad entera con etiquetas manuales ocultas: la única medida independiente de Footovision. La línea base oficial tardaba ~32 h por mitad en una NVIDIA GB10 antes de las optimizaciones de su versión publicada y sirve de referencia y de fuente de ideas (verificación de dorsal por track con Qwen3-VL, IDATR sobre GTA-Link) |
| 7 | **SN-GSR-2025 valid y test (público)** | Exportador de 6 reutilizado | No; descarga pública | 1-2 días + poca GPU (clips de 30 s) | Etiqueta GPL-3.0 | Sitúa nuestra cadena frente a 29,01 (línea base) y 63,90 (ganador) en clips; valida el conversor y la convención de dorsal `null` antes de gastar envíos del reto |
| 8 | **PFF Mundial 2022 (`OpenSportsLab/PFF`)** | Segundo dominio de TV con identidad por dorsal y posición de los 22 con marca de visibilidad | No; pedir acceso (formulario de PFF y HF), 326 GB [S] | 3-5 días + 4-5 h de GPU por partido | Términos de PFF sin publicar; etiqueta GPL-3.0 en el espejo | Identidad con nombre **en el campo** (no hay cajas: el emparejamiento es por posición, depende de nuestra H); errores separados `VISIBLE` / `ESTIMATED`; datos de entrenamiento para un imputador con máscara real. Vídeo a 720p: el dorsal se lee peor que en FOOTPASS |

No merece la pena ahora: SportsMOT, SoccerTrack v1, TeamTrack (sin dorsal ni plantilla, o ya cubiertos por SoccerTrack
v2), WorldPose y el reto de esqueleto (clips cortos, pose), SkillCorner (sin vídeo y verdad extrapolada; útil solo por
sus máscaras `is_detected`), SynLoc y v3D (fotograma único).

Orden sugerido: 1 → 2 → 3 en la primera semana (todo en CPU, antes de que se libere la gráfica), 5 a la vez que 1; 4
cuando empiece el trabajo de imputación; 6 y 7 en cuanto haya una versión que mejore el banco propio; 8 solo si los tres
partidos de val se quedan cortos.

## 4. Huecos y dudas

- **Sin verificar**: que la mitad de SN-GSR-2027 sea la mitad de 45 min de SoccerNet-Tracking (75.375 fotogramas =
  50,25 min, cuadra con «including added time», pero ninguna fuente lo dice); duración exacta de la mitad; cifra de la
  línea base oficial de 2027 (el README no da GS-HOTA).
- **No encontrado**: umbrales numéricos del FIFA Quality Programme (están en una figura del manual, y los de Broadcast
  EPTS no están publicados); informe de certificación de Footovision; cualquier cifra de error del tracking, del dorsal
  o de la homografía de FOOTPASS; cualquier validación revisada por pares de SkillCorner frente a un sistema óptico
  (su propio artículo sobre posición de cámara no da cifras [S]); identidad de los tres proveedores de Crang et al.
- **No encontrado**: una métrica de vídeo largo con nombre propio (variante temporal de HOTA). Lo único publicado es
  puntuar por ventanas crecientes (SoccerTrack v2) y las métricas de cobertura con nombre (2611.25283).
- **No encontrado**: dataset público de TV con identidad de mitad o partido completo anotada a mano y descargable.
- Reparto de los 200 clips de SN-GSR entre train, valid, test y challenge, y si los splits separan partidos: no consta en
  el artículo ni en el README (sigue pendiente desde `docs/datasets_catalogo/8_huecos.md`).
- SkillCorner: el README dice 10 partidos y `matches.json` lista 20; no se comprobó cuántos tienen tracking.
- PFF: tamaño (326 GB) y términos de uso no releídos; no se pudo abrir la ficha de HF (restringida). Cuántos fotogramas
  son `ESTIMATED` por partido solo se vio en la muestra de prueba de kloppy (4.044 `ESTIMATED` frente a 5.078 `VISIBLE`,
  no representativa).
- Graph Imputer, MIDAS y TranSPORTmer: solo a través de la descripción de 2607.11548 [S].
- Artículo original de IDF1 (Ristani et al. 2016, arXiv 1609.01775) no releído: la definición está tomada de la sección
  4.2 del artículo de HOTA.
- Barrido de arXiv: consultas hechas en el buscador HTML (orden por fecha, desde 2025-01): «game state reconstruction»;
  soccer tracking dataset identity; soccer off-screen players; soccer trajectory imputation; broadcast tracking data
  soccer positions; jersey number recognition dataset; FOOTPASS; SportsMOT; long-term tracking team sports identity;
  HOTA metric long videos association; soccer «full match» tracking; soccer «game state» tracking identity; jersey
  number soccer; soccer imputation players; football tracking dataset video; tracking evaluation metric identity long
  videos HOTA; trajectory imputation multi-agent sports; player tracking broadcast validity. Tres consultas más
  devolvieron 429. Puede haber trabajos de 2026 que este buscador no saque por exigir todos los términos.

## 5. Fuentes

1. FOOTPASS, artículo: https://arxiv.org/html/2511.16183
2. FOOTPASS, repositorio, README, `evaluation.py` y `utils/metric_utils.py`: https://github.com/JeremieOchin/FOOTPASS
3. SoccerNet 2026 Challenges Results (copia local): `docs/estado_del_arte/papers/SoccerNet-2026-results-2607.07320v1.md`
4. ME-DST, Entity-Aware Sequence Transduction for PCBAS: https://arxiv.org/html/2608.01696
5. SoccerNet 2027, página de retos: https://www.soccer-net.org/challenges/2027
6. SN-GSR-2027, kit (README, RULES, data, evaluation, baselines, THIRD_PARTY_NOTICES): https://github.com/SoccerNet/sn-gsr-2027
7. SN-GSR-2027, datos (ficha por la API): https://huggingface.co/datasets/SoccerNet/SN-GSR-2027
8. Codabench del reto Long Form GSR: https://www.codabench.org/competitions/18628/
9. SoccerNet-Tracking: https://arxiv.org/html/2204.06918 y https://github.com/SoccerNet/sn-tracking
10. SoccerNet Game State Reconstruction: https://arxiv.org/html/2404.11335
11. Evaluador GS-HOTA: https://github.com/SoccerNet/sn-trackeval/blob/main/trackeval/datasets/soccernet_gs.py
12. SoccerNet 2025 Challenges Results: https://arxiv.org/html/2508.19182
13. SN-GSR-2025 (HF): https://huggingface.co/datasets/SoccerNet/SN-GSR-2025
14. SoccerTrack v2 (v2 del artículo, 2026-10-05): https://arxiv.org/html/2508.01802v2
15. HOTA: https://arxiv.org/abs/2009.07736
16. TrackEval: https://github.com/JonathonLuiten/TrackEval
17. TrackLab: https://github.com/TrackingLaboratory/tracklab · sn-gamestate: https://github.com/SoccerNet/sn-gamestate
18. py-motmetrics: https://github.com/cheind/py-motmetrics
19. Persistent Identity in Person Tracking (cobertura con nombre): https://arxiv.org/html/2611.25283
20. Training-Free Off-Screen Player Imputation: https://arxiv.org/html/2607.11548 y https://github.com/nowayfootball/offscreen-impute
21. Crang et al., validez concurrente del tracking de retransmisión: https://arxiv.org/pdf/2508.19477
22. FIFA Quality Programme for EPTS, Test Manual (agosto de 2025): https://digitalhub.fifa.com/m/6ae31e7e4962aa3f/original/Handbook-of-Test-Methods-for-EPTS-devices.pdf
23. FIFA, proceso de pruebas EPTS: https://inside.fifa.com/technical/football-technology/standards/epts/epts-testing-process
24. FIFA, Broadcast EPTS (2021): https://inside.fifa.com/technical/football-technology/news/assessing-the-quality-of-player-tracking-data-generated-using-broadcast-footage
25. Pixels or Positions? (SoccerNet-GAR, datos de PFF): https://arxiv.org/html/2511.12606
26. OpenSportsLab/PFF (HF): https://huggingface.co/datasets/OpenSportsLab/PFF
27. Reto GAR 2027: https://github.com/SoccerNet/sn-gar-2027
28. Formato del tracking de PFF (cargador y muestra de kloppy): https://github.com/PySport/kloppy/blob/master/kloppy/infra/serializers/tracking/pff.py y https://github.com/PySport/kloppy/blob/master/kloppy/tests/files/pff_10517.jsonl
29. SkillCorner opendata: https://github.com/SkillCorner/opendata
30. SportsMOT: https://arxiv.org/html/2304.05170
31. TeamTrack: https://arxiv.org/html/2404.13868
32. WorldPose: https://arxiv.org/html/2501.02771
33. FIFA Skeletal Tracking Starter Kit: https://github.com/FIFA-Skeletal-Light-Tracking-Challenge/FIFA-Skeletal-Tracking-Starter-Kit-2025
34. SportsSUSHI (hockey, tracking de largo plazo): https://arxiv.org/html/2502.21242
35. McByte++ (Training-Free Long-Term MOT for Sports): https://arxiv.org/html/2608.15688
36. Documentos del repositorio usados: `docs/datasets_catalogo/` (4A, 4B, 6, 8, 9), `docs/comparativa_benchmark/7.41`, `7.42` y `7.44`, `docs/estado_del_arte/tracking.md`
