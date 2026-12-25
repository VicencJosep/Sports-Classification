# Plan: identidad persistente de jugadores, cámara y posiciones fuera de plano

2026-12-24. Rama prevista: `exp/identidad-persistente`, desde `exp/camara-amateur`. Anexos: [volcado.md](volcado.md)
(qué guarda la pasada de GPU), [diseno.md](diseno.md) (algoritmos y contrato de datos) y [evaluacion.md](evaluacion.md)
(conjuntos, métricas y puertas). Estado del arte: [informe](<../investigacion/reports/Estado del arte identidad persistente y posiciones.md>). Marcas: **[M]** medido en el repo, **[C]** leído en el código, **[P]** publicado (nota NN
de la investigación, o el informe), **[I]** estimación sin medir.

## 0. Respuesta corta

1. **Qué se quiere.** Que cada jugador conserve una sola identidad (equipo y dorsal) durante todo el partido, con su
   posición en metros, el error esperado de esa posición y una estimación, marcada como tal, cuando sale de cámara. De
   ahí saldrán los pases, las distancias y los mapas de calor por jugador.
2. **De dónde se parte.** Detección y equipo funcionan (recall 90-97 %, equipo 96 %). La identidad de partido no
   existe: los tracklets duran 5-7 s y cada jugador se parte en 122-153 fragmentos por mitad. La posición es buena con
   la homografía del modelo (0,5-0,6 m) y mala con la propagada (p90 de 13-15 m) [M §7.44].
3. **Qué dice el estado del arte.** Lo que sostiene una identidad es anclarla en dorsal y equipo y cerrarla con una
   plantilla y con la exclusión temporal; la apariencia sola se degrada con la duración. Fuera de cámara el error lo
   manda la duración del hueco: 3-4 m hasta 2 s, 7-9 m hasta 10 s, 16 m después [P nota 07].
4. **La idea que ordena el plan.** La GPU se usa **una vez por partido** para volcar todo lo que hoy se calcula y se
   tira (logits del dorsal, ReID, picos de calibración). La identidad, la cámara y la imputación se deciden después en
   CPU, tantas veces como haga falta. Un prototipo en CPU repite el tracker desde el volcado con salida idéntica [M
   nota 14, un plano de 2,4 s].
5. **Cuando se libere la gráfica**, lo primero es J0 (30-45 min) y J1 (≈ 2 h). Necesitan el código del volcado, que
   aún no está escrito: ≈ 1-2 h de sesión de código [I]. J1 responde además a la incógnita principal: **si el dorsal se
   lee lo bastante en televisión**, que no está medido.
6. **Cuánta GPU.** J0 y J1 (≈ 3 h), dos partidos de desarrollo a paso 1 (18-25 h, dos noches) y los tres de val
   (16-23 h a paso 2; 26-37 h a paso 1): **37-65 h** en total [I]. Una prueba de 5 min en J0 puede rebajar a la mitad
   el tiempo del detector.
7. **Qué esperar.** El objetivo (95 % de exactitud con 60 % de cobertura) no tiene precedente publicado a partido
   entero sin ayuda humana. Pedir la alineación y confirmar a mano unos pocos grupos por partido es un final probable,
   no un fallo.

## 1. De dónde se parte

| Eslabón | Medido en los 3 partidos de val [M §7.44] | Qué falta |
|---|---|---|
| Detección | Recall de cajas 90-97 % | — |
| Equipo | 95,9-96,5 % | Una etiqueta por tracklet: un cambio de jugador dentro del tracklet no se ve |
| Tracklet | Pureza 95,2-95,9 %; 8,7-12,8 cambios de jugador por minuto; 122-153 fragmentos por jugador y mitad | Identidad de partido: `tracker_id` muere a los 4,8 s sin emparejar y no se reutiliza |
| Dorsal | Solo se guarda el `argmax`, sin confianza. En el clip amateur local llevan número el 6,8 % de las detecciones firmes y, cuando gana uno, su probabilidad es 0,20-0,48 [M nota 14] | La cobertura en TV **no está medida**. SoccerMaster lee sobre el fotograma reducido a 512 × 512 [C `core/tracking.py:396`, `:465`]: un jugador de 102 px de alto queda en ≈ 48 |
| Homografía | H en el 68,6-74,7 % de los fotogramas (con repeticiones en el denominador); error 0,54-0,62 m con H del modelo y 1,12-2,59 m (p90 13,4-14,9 m) con H propagada | La cifra del modelo está contaminada por una fuga: H no fiables se cuelan como «model» [C `core/camera_motion.py:165`, `core/homography.py:389`] |
| Fuera de cámara | Interpolar por tracklet no ayudó a la segunda etapa de eventos: 62,9 sin interpolar, 62,0 con huecos ≤ 1 s, 62,6 con ≤ 3 s | Sin identidad no hay nada que interpolar |
| Coste | 4,3-5,5 h de GPU por partido en una 5060 Ti, a paso 2 | — |

## 2. Decisiones de diseño

| Decisión | Elegido | Por qué |
|---|---|---|
| Qué es una identidad | `player_id` por segmento de tracklet: con nombre, anónimo, árbitro o sin asignar. `tracker_id` no se reescribe | Es lo que consumen las estadísticas y lo que trae la verdad; permite partir tracklets impuros |
| Cómo se enlaza | Asignación a una plantilla cerrada anclada en el dorsal, con exclusión temporal y abstención. No un clustering por apariencia | El conector por apariencia cae de 31,35 a 12,25 de GS-HOTA de clip a mitad entera (panorámica fija, dorsal al 46 %; parte de la caída es de la métrica) [P nota 04]; la apariencia acierta el 62 % a 12 s [P nota 02] |
| Plantilla | Inducida del vídeo por defecto; opcionalmente la da el usuario; se miden las dos | En LTPI la alineación sube el acierto del dorsal entre lo asignado de ≈ 51 % a ≈ 82 % [P informe] |
| Qué se vuelca | Todo lo que depende de las redes, por candidata que entra al tracker | Un campo que falte cuesta repetir la pasada; volcarlo, 4-8 GB por partido |
| Paso del tracking | Desarrollo a **paso 1**; el paso 2 sale exacto del mismo volcado y la elección para val se hace en CPU con dos partidos enteros | La detección no depende de los demás fotogramas del lote [M nota 14] y la compensación de cámara a paso 2 se vuelca aparte |
| Calibración | Picos crudos en los fotogramas múltiplos de 2 o de 5 | Los umbrales mueven la H 1,0 m de mediana [M nota 13]; así se reproduce lo de hoy (paso 5) y se simula lo demás |
| Cámara | Por etapas: fuga y medida → arreglos baratos → resolver desde el volcado → pista PTZ solo si la puerta G3 lo pide | Lo que falla es la propagada y la cobertura [M §7.44]; el respaldo publicado de un centro de cámara fijo es débil [P nota 05] |
| Fuera de cámara | Bandera observado / estimado; interpolar solo huecos ≤ 2 s con la misma identidad en los dos extremos; ancla de rol para el resto, con su error declarado | Los errores publicados del §0 |
| Dónde se mide | Identidad y posición de los visibles, en FOOTPASS. Fuera de cámara, en IDSSE y Metrica con cámara simulada, y ocultando tramos cortos propios | Las posiciones sin caja de FOOTPASS son una imputación comercial que filtra la etiqueta [M §7.42]; sus cajas además están interpoladas en huecos de < 2 s [P nota 15] |
| Desarrollo y val | Se ajusta en `game_10` y `game_21` (train); val se abre con registro y cupo | Val es solo evaluación (regla del usuario) |
| Dónde se escribe | Código en `core/identity/`, `core/det_dump.py`, `core/shots.py`, `core/offscreen.py` y `scripts/identidad/`; salidas en `output/identidad/` | Las cachés de hoy se reutilizan sin avisar: mezclarlas pasaría inadvertido |
| Reto SN-GSR-2027 | No es objetivo; como mucho, control externo | Prohíbe alineaciones y ajuste por mitad, y premia dar siempre un dorsal [P nota 11] |
| Amateur | Después de TV | Solo FOOTPASS tiene verdad; en amateur hay H válida en el 6-10 % de los fotogramas [M §7.34] |

Este plan sustituye el «posponer re-identificación» de la hoja de ruta (§2.4) y responde a la disyuntiva que dejó
§7.44 (procesar los 48 partidos de train o mejorar identidad y H): primero identidad y H, con 2 partidos.

## 3. Fase 0: antes de la GPU

Tiempo de **sesión de código** (escribir, probar y corregir), sin contar copias de datos, revisión ni commits. Son
estimaciones [I].

| # | Trabajo | Sale | Sesión |
|---|---|---|---|
| 0.1 | **Datos y entorno** en la máquina elegida: los dos h5 tácticos, los 51 JSON de etiquetas, salidas y cachés de §7.44, vídeos de desarrollo y val. `game_10` y `game_21` en Full HD (`ffprobe`; si no, del zip Full HD de train). Rueda de `lap` guardada en `models/wheels` | El banco actual reproduce el `benchmark.json` de §7.44, escribiendo en `output/identidad/linea_base/` | 15 min + copias |
| 0.2 | **Estadística de la verdad** (`h5_identidad.py`), empezando por el guion de la nota 15 §8.1 | Clave de verdad, sustituciones, rachas con caja, tramos interpolados | 20 min |
| 0.3 | **Fuga de H**: tres cambios y sus tests ([diseno.md](diseno.md) §3.1) | Las cachés ya escritas quedan corregidas sin recalcular | 15 min |
| 0.4 | **Banco nuevo** (`banco.py`): identidad, reentradas, posición por origen, atribución, oráculos, intervalos | Test con datos sintéticos de respuesta conocida | 45-60 min |
| 0.5 | **Volcado** ([volcado.md](volcado.md) §3) con tests | Apagado por defecto; los tests de hoy siguen en verde | 45-60 min |
| 0.6 | **Tracker repetible en CPU** (`reproducir.py`) | Prueba de alineación y simulador de paso y buffer | 15 min |
| 0.7 | **Lanzador y cola** (`volcar_partido.py`, `cola_gpu.sh`) | Un comando por trabajo; para si falla una comprobación | 20-30 min |
| 0.8 | **Identidad v0** con tests sintéticos | Al llegar el volcado solo queda ajustar | 60-90 min |

Camino crítico hasta J0: 0.5 + 0.6 + 0.7, ≈ 1-2 h; J1 pide además 0.1, 0.2 y 0.4. La fase entera son ≈ 4-5 h de sesión.
Los pasos 0.3 y 0.5-0.8 se pueden hacer en `mint2` hoy, sin FOOTPASS ni GPU; 0.2 y las cifras del 0.4 necesitan el h5.

**Val no se abre para diagnosticar.** La pregunta «¿ancla el dorsal en TV?» la responde J1 en desarrollo.

## 4. Cola de GPU

| # | Trabajo | Entrada | Duración [I] | Cuándo (reglas de la GPU compartida) | Disco | Se da por bueno si / se para si |
|---|---|---|---|---|---|---|
| J0 | Humo del volcado y prueba del atajo del detector | Copia de `output/vandalia/smoke/clip.mp4` en `output/identidad/humo/` (2 min; en el principal, los 2 primeros minutos de `game_10`): tres pasadas | 30-45 min | Al acabar 0.7 | 0,5 GB | Puerta G1 entera ([volcado.md](volcado.md) §4). Cualquier fallo de alineación para la cola |
| J1 | Ensayo en TV | `game_10`, del saque al minuto 10, a paso 1 con volcado y a paso 2 | ≈ 2 h | Si J0 pasa G1; cualquier hora, avisando | 1 GB | G1 otra vez; recall ≥ 88 % y pureza ≥ 94 % en el tramo; ritmo real anotado. **Primera cifra de cobertura del dorsal en TV** |
| J2 | Desarrollo | `game_10` y `game_21`, cadena completa a paso 1 | 9-12,5 h por partido | > 10 h: tarde y noche, un partido por noche; o los dos en fin de semana | ≈ 16 GB | Mismo hash de código en los dos manifiestos. Si el ritmo cae por debajo de la mitad del de J1, la GPU está compartida: parar y preguntar |
| J3 | Val | `game_18`, `game_24`, `game_47`, al paso que decida P-paso | 16-23 h a paso 2; 26-37 h a paso 1 | > 20 h: fin de semana | 12-24 GB | Solo con P4 cumplida o cerrada en desarrollo y la configuración congelada. Una sola medida, apuntada en el registro de val |
| J4 | Condicional: resto de la reserva (`game_23`, `32`, `38`, `45`) | 4 vídeos | 22-50 h según el paso | Fin de semana | 16-32 GB | Solo en los casos de [evaluacion.md](evaluacion.md) §1; lo decide el usuario |
| J5 | Condicional: segundo lector de dorsal. (a) lector de recortes; (b) VLM en las semillas dudosas | Recortes extraídos en CPU | Sin medir: antes, 200 recortes | Según salga | < 1 GB (+ 16,6 GB de pesos en b) | Solo si P1 lo pide y no basta la cabeza nueva en CPU |
| J6 | Opcional: un partido amateur | `output/vandalia/vandalia_2t_25fps.mp4` | 3-6 h | Cualquier hora, avisando | 4 GB | Sin verdad: solo indicadores. No decide nada |

De dónde salen: §7.44 en una 5060 Ti (por partido a paso 2: 2,5-3,6 h de tracking y 0,7-0,9 h de equipos; 1,0 h de
homografía a paso 5). A paso 1 se duplican tracking y equipos, equipos suma un 25 % por embeber todas las candidatas, y
calibrar el 60 % de los fotogramas son 2-3 h. Si pasa el atajo del detector (las 16 capas espaciales bastan; en CPU
cuesta la mitad con la misma salida [M nota 14]), J2 bajaría a 6-9 h por partido. En la 4060 Ti son una extrapolación.

**J−1, opcional**: la cadena de hoy sobre `game_10` (4,3-5,5 h). Solo compensa si la gráfica queda libre una noche y el
volcado aún no ha pasado G1: J2 la repite y la mejora.

```bash
# Una vez, en el host: la carpeta de logs (si la crea Docker es de root) y la rueda de lap (la imagen no la trae)
mkdir -p output/identidad/logs output/identidad/humo && cp output/vandalia/smoke/clip.mp4 output/identidad/humo/
docker exec -w /app Sports-Classification pip download --no-deps lap==0.5.14 -d models/wheels
# Antes de cada trabajo: nvidia-smi, Ollama descargado, ninguna copia de datos en marcha, > 150 GB libres.
# cola_gpu.sh (paso 0.7) envuelve cada trabajo así; GPU = UUID de la tarjeta de esa máquina:
IMG=$(docker inspect Sports-Classification --format '{{.Image}}')
docker run --rm --gpus "device=$GPU" --shm-size 8g -v "$PWD":/app -w /app -e PYTHONPATH=/app \
  -e YOLO_AUTOINSTALL=false -e GIT_COMMIT="$(git rev-parse HEAD)" -e GIT_SUCIO="$(git status --porcelain)" "$IMG" \
  sh -c 'pip install -q --no-index --find-links models/wheels lap && python scripts/identidad/volcar_partido.py \
  --video output/identidad/humo/clip.mp4 --stride 1 --salida output/identidad/volcado/humo_p1' \
  > output/identidad/logs/J0.log 2>&1
# Banco (CPU)
docker exec -w /app -e PYTHONPATH=/app Sports-Classification python scripts/identidad/banco.py game_10 --split train \
  --volcado output/identidad/volcado/game_10 | tail -30
```

`volcar_partido.py`, `cola_gpu.sh` y `banco.py` no existen todavía: son los pasos 0.4 y 0.7.

Dónde se ejecuta:

- **Servidor principal** (`/media/dd3/ner-training/Sports-Classification`, dos 5060 Ti, 16 núcleos): tiene FOOTPASS,
  IDSSE, Metrica, SoccerTrack v2 y las salidas de §7.44. Hay que llevar la rama, extraer `game_10` y `game_21` en Full
  HD si no lo están y poner el UUID de su tarjeta. Con un partido por GPU, J2 cabe en una noche.
- **`mint2`** (una RTX 4060 Ti compartida, 6 núcleos): no tiene nada de FOOTPASS. Para medir bastan ≈ 4,5 GB sin
  vídeos y ≈ 3 GB de IDSSE y Metrica; para J1-J3, además, 5 vídeos (≈ 18 GB) bajo el repo, porque el contenedor solo
  monta `/app`. Se copia antes de calcular y se comprueba con `sha256sum`.

## 5. Después de la GPU: iterar en CPU

El detalle de cada paso está en [diseno.md](diseno.md) y los números en [evaluacion.md](evaluacion.md) §5. Sesión = horas
de sesión de código [I]; el cálculo va aparte (repetir el tracker de un partido a paso 1 son ≈ 6 min de CPU).

| Orden | Trabajo | Empieza cuando | Sesión | Puertas |
|---|---|---|---|---|
| 1 | Elegir el paso para val y buscar el suelo de fragmentación | Al terminar J2 | 0,5 h | P-paso, P0 |
| 2 | Máscara de directo y cortes de plano | Con el vídeo de desarrollo | 1 h | PD |
| 3 | Identidad v0: cortes, voto de dorsal con rechazo, plantilla, semillas, cosido corto, porteros, propagación | Al terminar J2 | 2-3 h | P-eq, P2, P1, P3, G6, P-ap, P4 |
| 4 | Cámara H0-H2: fuga, arreglos baratos, resolver desde el volcado | El arreglo de la fuga, ya; el resto, tras J2 | 1-2 h | G2, G3 |
| 5 | Decisión con los oráculos: dónde está el mayor salto | Tras el 3 | 0,5 h | P5 |
| 6 | Identidad v1 (apariencia del partido, asignación global) o escalera del dorsal, según P5 | Tras el 5 | 2-4 h | P4 |
| 7 | Congelar y medir en val (J3) | P4 cumplida o cerrada en desarrollo | 0,5 h | P6 |
| 8a | Cinemática por `player_id` e incertidumbre por estrato | Tras el 3 | 1 h | G4, G8 |
| 8b | Cámara H3 (pista PTZ) | Solo si G3 no se cumple con el 4; en todo caso antes de amateur | 2-4 h | G2-G4, A1 |
| 9 | Fuera de plano: banco A (sin GPU ni FOOTPASS) y, con identidad, los peldaños E1-E3 | El banco, cuando se quiera | 2-3 h | G9-G12 |
| 10 | Atribución de eventos: con eventos perfectos y después con los nuestros; `player_stats_id.json` y mapas de calor | Con identidad congelada | 2-3 h | PA |

La puerta que decide la forma del plan es **P1** (¿ancla el dorsal?). Con cobertura de semillas ≥ 25 % y precisión ≥
97 % se sigue con apariencia y exclusión. Entre el 10 y el 25 %, el segundo lector entra en paralelo. Por debajo del
10 %, el segundo lector va antes que nada; y si tampoco basta, la alineación del usuario y la confirmación humana pasan
de opción a requisito.

## 6. Calendario

Lo que manda ya no es el código, sino que la gráfica quede libre, dónde están los datos y las decisiones del §9. A las
12:10 del 24-12 la RTX 4060 Ti de `mint2` la usa un entrenamiento de otro proyecto (9 GB); el estado del servidor
principal no se ha podido mirar desde aquí.

| Cuándo | Trabajo | GPU |
|---|---|---|
| 24 y 25-12 | Decisiones, rama y fase 0; copias de datos si toca | J0 y J1 en cuanto haya un hueco de 3 h |
| Noches del 25 al 27-12 (festivos y fin de semana) | J2 | 18-25 h |
| Del 28 al 31-12 | Pasos 1-6 del §5; auditoría de la verdad (≈ 2 h de una persona) | — |
| Del 1 al 3-01 (festivo y fin de semana) | J3 si la configuración está congelada; si no, el fin de semana siguiente | 16-37 h |
| Enero | Pista PTZ si hace falta, fuera de plano, estadísticas por jugador; un fichero 7.NN por resultado | J4 y J5, condicionales |

## 7. Riesgos

| Riesgo | Señal | Qué se hace |
|---|---|---|
| El dorsal no ancla en TV | J1 y puerta P1 | Escalera de [diseno.md](diseno.md) §2.3: cabeza nueva en CPU → lector de recortes → VLM → alineación y confirmación humana |
| Un equipo ilegible por su equipación | P1 por equipo; en el clip amateur un grupo tiene 2.431 lecturas y el otro 17 [M] | Apariencia y nombre puesto por el usuario para ese equipo |
| Volcado desalineado, o distinto en GPU que en el prototipo de CPU | Puerta G1 en J0 y J1 | No se lanza J2 |
| El volcado deja de valer por tocar detector, umbrales o NMS | Hash de contenido del manifiesto | Detector congelado; el tracker sí se puede repetir en CPU |
| Los vídeos de desarrollo no están en Full HD | `ffprobe` en 0.1; el lanzador aborta | Extraerlos del zip Full HD de train. Nunca desarrollar con val |
| Desarrollo no representa a val | Los 3 de val fuera del rango de desarrollo ± 5 puntos | J4, si el usuario quiere; nunca reajustar mirando val |
| La verdad de FOOTPASS se equivoca o es una recta interpolada | Auditoría de ≥ 300 cajas; cifras con y sin tramos lineales | Todo se informa como acuerdo con FOOTPASS |
| Portero clasificado como jugador | Acierto del rol contra `ROLE_ID == 1` | Respaldo geométrico |
| Cambios de ida y vuelta en amateur | Dorsal que reaparece tras salir | Lista de intervalos por dorsal |
| GPU ocupada por otros a mitad de trabajo | Ritmo a la mitad del de J1; VRAM libre < 10 GB antes de lanzar | Parar, preguntar y reanudar (el volcado va por partes) |
| Disco mecánico saturado, o < 150 GB libres (hoy 291 GB en `mint2`) | GPU por debajo del 50 % de uso | Ninguna copia mientras se calcula; parar |
| Árbol de trabajo compartido con la sesión de highlights | `git status` con cambios ajenos | El usuario crea la rama; si las dos líneas siguen a la vez, un segundo árbol montado en un contenedor temporal, con `models/`, `Soccer_Master/`, `datasets/` y `output/` del principal encima |
| Licencias y patentes | — | Para investigar no bloquean. Para producto: `ultralytics` (AGPL), SoccerMaster (código sin licencia), PnLCalib (GPL), PRTReID, y una patente de Stats sobre enlace de pistas (US 12,288,342 B2) [P nota 12 e informe] |

## 8. Qué no hacer

- **Lanzar val antes de que desarrollo demuestre que el volcado basta**, o ajustar cualquier cosa con val.
- **Enlazar el partido entero por apariencia con umbrales laxos**: con 0,8 los cambios de identidad se multiplican por 4
  [M §7.10]. `scripts/benchmark/gta_link.py` además importa `models/gta_link/repo`, que no está en `mint2`.
- **Interpolar antes de tener identidad**, o medir fuera de cámara contra las filas sin caja de FOOTPASS.
- **Propagar la H más de 5 s con el encadenado actual**, o filtrar H por número de puntos o por error de reproyección:
  ninguno de los dos distingue una H falsa [M §7.34].
- **Integrar `SequentialCalib`** (no funciona como atajo [M nota 13]) o copiar código de BroadTrack (su licencia hace
  suyos los derivados [P nota 12]).
- **Dar por buenos a 45 min componentes validados solo en clips de 30-60 s**: cada uno entra detrás de su puerta.
- **Aprender afinidades, imputadores o ReID entre partidos en la primera versión**: el desarrollo son 2 partidos.
- **Tocar el detector o reentrenar en GPU** antes de saber, con los oráculos, que el fallo está ahí.
- **Llamar a `particion()` con etiquetas parciales, reutilizar las carpetas de §7.44 o reescribir `tracker_id`.**
- **Prometer distancia total a 90 min o estadísticas por jugador en amateur**: los proveedores comerciales sesgan la
  distancia entre −22 % y +24 % en señal de televisión [P nota 07].

## 9. Decisiones que son del usuario

| # | Decisión | Recomendación |
|---|---|---|
| 1 | **¿En qué servidor?** | El principal, si una 5060 Ti queda libre por las noches: allí están los datos y hay dos GPU. En `mint2` hay que copiar antes ≈ 25 GB y esperar a que acabe el entrenamiento de logos |
| 2 | **Rama** | `git switch -c exp/identidad-persistente` desde `exp/camara-amateur`, con los cambios de highlights ya confirmados. No se ha creado |
| 3 | **Horas de GPU** | J0 y J1 (≈ 3 h) y J2 (18-25 h, dos noches). J3 se pide después, con la cifra de desarrollo delante |
| 4 | **¿Puede el producto pedir la alineación** y el inicio de cada parte? | Sí, como entradas opcionales. Se mide con y sin ella |
| 5 | **¿Se admite confirmar a mano ≤ 30 grupos de tracklets por partido?** | Sí. No es anotar un dataset, y es el camino probable para llegar al 95 %. Antes se mide en FOOTPASS cuántas harían falta |
| 6 | **¿Qué exactitud hace enseñable una cifra por jugador?** La hoja de ruta deja el umbral sin fijar | 95 % en los segmentos con nombre; por debajo, con marca |
| 7 | **¿Auditoría manual de ≥ 300 cajas de la verdad?** (≈ 2 h de una persona) | Sí. Sin ella no se distingue un 97 % de un 95 % |
| 8 | **Si el dorsal no basta: ¿bajar pesos (≈ 17 GB) y tocar la imagen de Docker** para un segundo lector? | Decidirlo con la cifra de P1. Antes se prueba la cabeza nueva en CPU, que no cuesta nada |
| 9 | **Tras la identidad, ¿atribución de eventos o fuera de cámara?** | Atribución: es lo que piden las estadísticas, y no depende de estimar posiciones |
