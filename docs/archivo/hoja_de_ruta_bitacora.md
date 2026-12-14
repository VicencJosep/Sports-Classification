# Bitácora de la hoja de ruta

> Entradas completas de [docs/hoja_de_ruta.md](../hoja_de_ruta.md) §7, de la más antigua a la más reciente. Cada sesión
> añade aquí su entrada al final y una línea en el §7 de la hoja de ruta.

- **2026-10-19**: hoja de ruta inicial (workflow de 12 agentes). Hallazgos: los CSV de `output/annotations` eran volcados
  del pipeline; el Clásico está en SoccerNet-v2 con `Labels-v2.json`; T-DEED ciego en juveniles (no es umbral); equipo de las
  acciones ~68 %; GT principal fuera de git y sin generador; `/mnt/datasets` montado en el host.
- **2026-10-20**: segunda ronda (5 agentes) sobre las ideas del usuario: futtraffic no es cámara virtual (sí: `autocal`,
  `pancheck`, puertas de balón); duración de clips diagnosticada (5/19 en 12-30 s; causa: replays de TV + tope 45 s); plan
  de homografía fija + tracking por ventanas medido con GSR; experimento barato `SNB_pano1` en TV definido; literatura VLM:
  sin evidencia de que un VLM mayor puntúe jugadas mejor que reglas + marcador. El usuario anota el Espanyol 25:00-30:00
  (`output/annotations/espanyol_damm_Ground_Truth.csv`, formato `tiempo,etiqueta,dorsal(=tracker_id),equipo`). Decisiones del
  usuario: main debe funcionar bien; panorámica sigue en rama; clips 12-30 s con excepciones. Documento creado; resumen del
  mecanismo de selección añadido a `docs/highlights/evaluacion.md`.
- **2026-10-21** (sesión en `feat/highlights`; el usuario anota el Espanyol en paralelo): carril B, semana 1. (1) Lector del
  CSV (`scripts/annotation_csv.py`), arnés único (`scripts/evaluate_match.py`) y generador de GT reescrito
  (`scripts/build_ground_truth.py`: Labels-ball, Labels-v2 con desfase por mitad, CSV; fps real por `video.json`/ffprobe);
  `ground_truth/*.gt.json` ya van a git. Middlesbrough reproduce 87,7/89,1; equipo 68,1 %. Espanyol 25-30 (hoja a medias,
  126 filas): F1 82,9, equipo 62,1 % (los clústeres de prtreid son impuros: 51 % y 76 %), tracker 91,5 %: el fallo de
  equipo está en el agrupamiento, no en el poseedor. (2) Política de duración de clips implementada y medida sin GPU
  (`--vlm-cache-only`): 20/20 en rango, 8/8 goles, 0 falsos; dos arreglos de paso (gol al candidato cercano al rótulo;
  nada de re-anclar por celebración en TV). (3) `foul` marcado `estimated` en telemetría y API; origen del gol y estado
  degradado del VLM en `HighlightsResponse` (backend: 22 tests OK). (4) Partición de juveniles y nota del Clásico en
  `docs/particion_datasets.md`. (5) Carril C: cadena `run_pano1_tv.sh` lanzada y esperando VRAM (GPU a 23/24 GB ajena).
  Hallazgo [M]: etiqueta spotter frente a combinada, +2,7 F1 en Middlesbrough y −8,5 en Espanyol (ver §2.1). Sin medir
  aún: córner/falta/tiro en el juvenil (la hoja no tiene eventos todavía). Commits del usuario: 61be4fe (arnés y GT) y
  8a56011 (duración de clips). Más tarde la GPU se liberó y la cadena §3.6 corrió sola (52 min): `SNB_pano1` ve los 3 goles
  del Mallorca como tiro (> 0,4) pero hunde la EFL (tiros −11 pt, header desaparece, cabeza SN sin "Goal"); `SNB_tv1` queda
  condicionado a mezclar EFL en cada lote y a tener tiros anotados en juveniles (tabla en §3.6).
- **2026-11-02** (sesión desatendida): **modelo de SoccerHigh portado e integrado** (`docs/highlights/soccerhigh.md`).
  VideoMAEv2-Giant K710 + resumidor DSNet-AF en torch puro (`analytics/highlights/soccerhigh.py`, `videomaev2.py`); baseline
  reproducido con sus rasgos (45 test: F1 0,412 / F1@T 0,395 frente a 0,396 / 0,388) y con rasgos propios del 720p en 3 de
  test (0,368 / 0,365 frente a 0,353 / 0,346 con los suyos); `video.ini` sustituido por alineación de rasgos
  (`scripts/soccerhigh_align.py`, Clásico +968/+277 s, sin deriva). Clip = 16 fotogramas consecutivos a 2 fps (8 s), no a
  ritmo nativo. En el pipeline: etapa `soccerhigh` (rasgos cacheados junto al vídeo, ~8 min/partido), anclas por tramo,
  rasgo `soccerhigh` en reglas (peso 2,5), red de seguridad del VLM (≥ 0,75), `soccerhigh_score` en la API y badge en el
  frontend. Los 4 partidos regenerados: 8/8 goles, 0 falsos, 21/21 en rango; SoccerHigh ve los 5 goles del Clásico (0,64-0,88)
  y 2/3 del Mallorca, y nada en Espanyol ni Middlesbrough (sin goles). Contra la verdad de SoccerHigh en el Clásico (115 s de
  resumen): tramos del modelo F1 0,316, clips del frontend 0,256 (la política de 12-45 s los hace largos frente a planos de
  3-10 s). Arreglo de paso: el ranking del VLM se truncaba con ~30 candidatos (`rank_candidates`). Pendiente: afinar el
  resumidor con rasgos propios (train de SoccerHigh + juveniles anotados) y medir el pipeline entero en más partidos de test.
- **2026-11-06** (tracking, `main`): **ByteTrack sustituido por BoT-SORT** (ultralytics) en `core/tracking.py`: GMC
  sparseOptFlow, NMS previo 0,7, ReID OSNet x1.0 (`core/osnet.py`, pesos "sports" sin licencia en `models/reid/`) o PRTReId,
  cajas detectadas en vez de las del Kalman; `TrackingConfig` nuevo (`tracker`, `reid`, `nms_iou`, `lost_track_buffer=72`,
  `reid_lost_without_gate`, `appearance_thresh=0.95`); tests `tests/test_tracking_botsort.py`. Arnés: `track_mot.py` con
  variantes `ours_*`, `id_analysis.py` (IDSW por tercil de paneo, reentradas, fragmentación) y
  `run_snmot_train_tuning.sh` (12 seq de train; el test se usó una vez por candidata). Resultado [M], test 49 seq, mismas
  detecciones: ByteTrack 56,4 / 66,0 / 4.892 IDSW → GMC 57,5 / 67,0 / 3.565 (−32 % IDSW en el tercil con más paneo) →
  GMC+NMS+OSNet+perdidos por apariencia 0,95 **59,4 / 70,5 / 4.199** (por defecto). Hallazgos: el ReID de BoT-SORT no
  recupera reentradas (hueco mediano 4,4 s, 97 % por el borde; recupera 1-4 %, Deep-EIoU 15 %, GTA-Link offline 44 %); el
  detector a conf 0,1 duplica el 12 % de cajas (el NMS quita 16 k FP); PRTReId como ReID 58,7 a 98 ms/frame, descartado.
  Coste: tracker 0,8 → ~32 ms/frame (pipeline ~28 → ~15 fps; `reid="none"` ~20 fps). Pendiente: borrar la caché
  `*.tracks.jsonl` y reanalizar los partidos de TV para ver el efecto en equipo/ejecutor con `evaluate_match.py`; enlace
  offline tipo GTA-Link para las reentradas; licencia de los pesos OSNet antes de producto.
- **2026-11-08** (estado del arte en tracking): `docs/estado_del_arte/tracking.md`, con 60+ papers verificados en arXiv por 4 agentes
  (notas en `output/research_notes/tracking_sota_2026-11-08/`). Conclusiones: nuestros 59,4 HOTA están en la banda de
  SoccerMaster+MOTIP (59,1) y YOLOv8+PRTReID (59,8); el hueco hasta SportsSUSHI/Kalisteo (71-76) es detector + enlace a largo plazo
  con dorsal y equipo; la línea BIoU → EIoU (Deep-EIoU, ARC-SORT) es el siguiente escalón online; GTA-Link + dorsal/equipo para las
  reentradas; UCMCTrack, pseudo-profundidad y end-to-end descartados para TV. Pasos en §5 del documento.
- **2026-11-08** (benchmark de eventos, `docs/comparativa_benchmark.md` §7.11): tabla única de los spotters con pesos públicos
  (T-DEED `SoccerNetBall_test` / `challenge2` / `SNB_pano1`, sn-teamspotting, AdaSpot-b/-s, E2E-Spot de OSL) en el test
  oficial de SN-BAS (Stoke + Reading, 3.980 acciones; contaminación verificada en los splits de cada repo) y en la eval de
  SoccerTrack v2 con dos cámaras virtuales: la que sigue el balón anotado (`vcam796`) y la nuestra (`vcam796vl1`). Runner
  reanudable `scripts/benchmark/run_bas_views.sh`; `SNB_pano1` se carga ya desde `core.ball_spotting`. Resultado [M]: en TV
  nadie supera a T-DEED (61,2 mAP@1); en panorámica la cámara ideal da lo mismo que la nuestra (±2 pt en los 7 modelos;
  `SNB_pano1` 38,4 / 38,3), con +3 pt de mAP y +15 AP de tiros solo en 128057 (en 132831 la referencia está degradada): el
  hueco TV → panorámica es de dominio, la cámara solo cuenta en tiros. Coste con GPU libre: 12-14× tiempo real de punta a
  punta para todos los modelos a 796x448 (decodificación manda; el 800MF de producción solo +4 % en pared, 14 GB de VRAM).
  Búsqueda SOTA: SoccerMaster, UniSoccer y sn-gamestate no hacen spotting; ganadores de 2025-26 sin pesos; lRomul 2023
  solo PASS/DRIVE. Hallazgo colateral: T-DEED preentrenó solo con `train`+`val` de SoccerNet-v2, así que su `test` (100
  partidos, en /mnt) está limpio para la cabeza de 17 eventos (y los 6 del benchmark de tiros están en él); corregido en
  `docs/particion_datasets.md`. Decisión pendiente del usuario: piloto de 20 partidos de ese test (~3 h) o los 100 (~16 h).
- **2026-11-09** (punto de trabajo y metraje nuevo, `docs/comparativa_benchmark.md` §7.12): el usuario preguntó qué eran los
  porcentajes de las tablas (AP por clase a ±0,5 s, no precisión) y quién hace más falsos positivos. Nuevo
  `scripts/benchmark/eval_prf.py` (umbral global óptimo por modelo, P/R/F1/TP/FP/FN por clase, emparejamiento ±0,5 s 1 a 1)
  y tres tablas «AP · P/R · FP» para T-DEED 200MF, AdaSpot-b y AdaSpot-s: TV (SN-BAS test), panorámica (ST2 eval, nuestra
  cámara) y **SN-PCBAS-2026/FOOTPASS val** (3 partidos de 2023/24 de otras ligas, 6.070 eventos de 8 clases, descargado con el
  token del usuario; metraje nuevo para todos los modelos, también `challenge2`). Resultado [M]: en TV los tres emiten los
  mismos FP (552-654) y T-DEED gana por recall en clases raras (F1 80,5 vs 78,2); en panorámica AdaSpot-b casi no emite y
  AdaSpot-s es el más impreciso (1.688 FP); **en PCBAS T-DEED hace 2,3× más falsos positivos que AdaSpot-b** (2.600 vs 1.121,
  casi todos conducciones y pases) y pierde más punto de trabajo (F1 80,5 → 64,0 frente a 78,2 → 71,5; umbral óptimo 0,70 →
  0,20), aunque sigue ganando en mAP (50,0 vs 41,1) por tiro (59 vs 26), banda, centro y entrada. Lectura: T-DEED ordena mejor
  pero calibra peor fuera de la EFL → recalibrar umbral por partido o entrenar con más ligas. Cabeza de 17 eventos de SN-v2 (§7.13, piloto de 20 partidos
  limpios del test, evaluador oficial, `eval_snv2.py`): el 200MF da Average-mAP tight 21,4 / loose 25,8 frente a 62-73 de los
  sistemas dedicados; acierta el instante (desfase mediano < 0,2 s) pero dispara de más; córner (P 81 / R 76), banda, balón
  fuera y libre directo son utilizables con umbral propio; tiros flojos (el tiro debe salir de la cabeza de acciones); cambio,
  amarilla, fuera de juego y penalti inservibles en el 200MF (nunca pasan de 0,3). Modelo de producción `challenge2` (medido la misma noche): en SN-v2
  25,3 tight / 30,4 loose (+3,9; penalti 48 con 14 casos, tiro a puerta 33 frente a 20), mismas clases inservibles (tarjeta,
  cambio, fuera de juego, saque inicial: no mostrarlas como fiables en `main`); en PCBAS mAP@1 53,1 y F1 65,2 con 2.136 FP
  (umbral óptimo 0,25 frente a 0,55 en la EFL): también calibra mal fuera de la EFL, ~24 puntos menos de mAP que en
  Middlesbrough. Vídeos temporales: 32 GB de SN-v2 en `datasets/SoccerNet/<liga>/` y 10,6 GB de zip en
  `datasets/SoccerNet/pcbas-2026/raw/`, borrables cuando el usuario decida.
- **2026-11-09** (limpieza del repo, pedida por el usuario para gastar menos contexto; sin cambios de comportamiento,
  43 tests igual antes y después). Medido en 44 sesiones: el 59 % de los tokens de herramientas son salidas de Bash, el
  26 % búsquedas web y los docs solo el 1,5 %. (1) `basketball/` (3,7 GB) fuera de `main`, en
  `/media/dd3/ner-training/basketball_Sports-Classification`; la rama `basketball` conserva el código. (2) Docs partidos
  en resumen + detalle: `comparativa_benchmark.md` 119 → 26 KB (un fichero por resultado en
  `docs/comparativa_benchmark/`), `datasets.md` 119 → 24 KB (catálogo en `docs/datasets_catalogo/`; no puede llamarse
  `docs/datasets/` porque el `.gitignore` ignora cualquier carpeta `datasets/`), bitácora completa aquí;
  `estudio_deteccion_tiros.md` y `Propuestas-desarrollo-Highlights.md` a `docs/archivo/`. (3) README 74 → 6 KB; el uso por
  módulo pasa a `docs/uso/` y los problemas de dependencias a `docs/dependencias_y_problemas.md`. (4) Borrados
  `orquestrator/` (vacío) y `utils/legacy_inference_demo.py`. (5) `CLAUDE.md` nuevo con el mapa de lectura. (6) 19,8 GB de
  `tmp_pack_*` huérfanos de julio fuera de `.git` (38 → 18 GB). No se tocó: SoccerMaster (es el detector de personas por
  defecto, `--detector hybrid`; pesos en `Soccer_Master/sn-gamestate/pretrained_models`), `scripts/shot_benchmark/` y
  `scripts/ball_detector/` (`tune_tdeed_event_thresholds.py` y el afinado de T-DEED dependen de ellos, y sus lanzadores
  llevan rutas fijas) ni `automation/` (pendiente de que el usuario diga si lo usa).
- **2026-11-09** (artículos a Markdown, pedido por el usuario). Los tres PDF de `docs/estado_del_arte/papers/` tienen ahora un `.md`
  del mismo nombre: T-DEED (arXiv 2404.05392v2), AdaSpot (2602.22073v1) y SoccerNet 2026 Challenges Results
  (2607.07320v1); figuras originales en `docs/estado_del_arte/papers/img/<nombre>/` (20 MB). Se convirtieron desde la versión HTML de
  arXiv (generada del LaTeX: ecuaciones en LaTeX, tablas completas, secciones en orden) y no desde el PDF, porque la
  extracción directa del PDF rompía ecuaciones y mezclaba las dos columnas. Cotejado con el texto de los PDF: todos los
  números decimales y todos los grupos de citas coinciden. Tres diferencias del HTML corregidas con el PDF: en AdaSpot la
  numeración de las referencias 51↔52 y 59↔60 venía intercambiada (las entradas de su bibliografía quedan con el formato
  del HTML, iniciales en vez de nombres, pero con la numeración del PDF); las citas agrupadas se ordenan y comprimen como
  en el PDF; y en SoccerNet los índices de afiliación de los 105 autores y los separadores de las palabras clave se
  recuperaron del PDF. Observación del propio artículo de AdaSpot: los GFLOPs de AdaSpot-b son 56,78 en su Tabla 1 y 36,78
  en su Tabla 6.
  Más tarde, a petición del usuario, de SoccerMaster salió lo que no se usa: 16 GB a `/media/dd3/ner-training/Soccer_Master_sin_uso_Sports-Classification`
  (Qwen2.5-VL-7B de `sn-gamestate/pretrained_models/jn/`, código de sn-gamestate, tracklab salvo `trackeval`, sam2,
  images) y se borraron `infer_mp4.py`, `eval_captions.py`, `eval_classification_head.py` y las constantes
  `SOCCER_MASTER_*` de `config.py`. Criterio: traza en ejecución del detector (abre `backbone.pt`, las 5 cabezas y
  `google/siglip2-large-patch16-512`; nada más). Quedan 5 GB en `Soccer_Master/`.
- **2026-11-09** (RoI anotada frente a saliencia en AdaSpot, `docs/comparativa_benchmark.md` §7.14; rama
  `exp/adaspot-new-roi`). Encargo del usuario («Fase 1»): medir la «ceguera espacial» del selector de RoI no supervisado
  de AdaSpot y el techo con RoI perfecta, con los pesos congelados, en SN-BAS test, FOOTPASS val y SoccerTrack v2 eval.
  Tres premisas del encargo no se cumplen en los datos [M]: **SN-BAS no trae coordenadas de nada** (solo instante, clase
  y equipo; el artículo de AdaSpot lo reconoce en su §G.2), **FOOTPASS trae jugadores pero no balón**, y **la pista de
  balón de SoccerTrack v2 no sirve para centrar un recorte de 112 px** (reconstruida entre eventos y anclada en la
  posición de evento del proveedor: a 32 px de mediana de los pies del ejecutor y a más de 56 px en el 31 % de los
  eventos). La RoI GT se define igual en FOOTPASS y SoccerTrack v2: caja del jugador que ejecuta cada evento, interpolada
  entre ejecutores consecutivos (83 % y 92-99 % de los eventos cubiertos); en SN-BAS solo caben un control (recorte
  central) y un pseudo-GT con el balón de nuestro detector (41-71 % de los eventos). Código, sin tocar el repo de
  AdaSpot: `scripts/benchmark/adaspot_gt_roi.py` (pistas, `RoIOverride` en el sitio de `roi_selector`, `with_rois` sobre
  el dataset de inferencia), `adaspot_scores.py --use_gt_roi / --roi saliency gt center det` (varias variantes por
  lectura de vídeo y centros de RoI guardados en la caché), `eval_f1_pcbas.py --dataset pcbas`, `adaspot_roi_report.py`
  y `run_adaspot_gt_roi.sh`. Comprobaciones: el modo saliencia reproduce las cachés bit a bit; devolverle al modelo sus
  propios centros da diferencia 0; la ventana de la cámara virtual se reconstruye a ±1 px. De paso, `adaspot_scores.py`
  usaba 2 workers sobre un dataset iterable y puntuaba cada clip dos veces (mismo resultado, 25 % más de tiempo): ahora 1.
  La cola se lanzó a las 11:27 dentro del contenedor (`docker exec -d`) y una segunda tanda de sensibilidad (RoI en los
  pies del ejecutor; saliencia desplazada lo mínimo para contenerlo) queda en cola detrás. Primer resultado [M],
  FOOTPASS con AdaSpot-b: saliencia 41,2 mAP@1 / 44,5 Macro-F1@0,15, RoI GT 39,8 / 42,7, recorte central 36,2 / 39,9. El
  selector deja fuera al ejecutor en el 23 % de los eventos (la mitad de los tiros) y esos se detectan 22 puntos peor,
  pero apuntarle el recorte no los recupera (recall 57,1 → 56,3): con pesos congelados el selector no es el cuello de
  botella. Mismo patrón con AdaSpot-b en SoccerTrack v2 (selector ciego en el 62-66 % de los eventos, pero 5,3 → 5,1 de
  mAP con RoI GT: su apagón en panorámica no es del selector) y en SN-BAS (recorte central 50,4 frente a 54,9; pseudo-GT
  54,5). A las 12:12 la cola se quedó esperando GPU (otros procesos ocupaban 16 GB): se relanzó con lotes de 2 clips
  (4 GB en vez de 7,4), que mueven el mAP ±0,1 (medido re-puntuando la saliencia en SN-BAS: 54,92 → 55,03). AdaSpot-s y
  la segunda tanda quedan en cola; la tabla (`output/benchmark/adaspot_gt_roi/tabla.md`) está pendiente de volcar entera.
- **2026-11-11** (cierre de §7.14 y §7.15: qué frena a los spotters y fusión; rama `exp/adaspot-new-roi`, todo sin GPU).
  Las dos colas de la RoI de AdaSpot acabaron el 2026-11-09 a las 14:30 y se volcaron al documento 7.14 (§5.4 y §6):
  AdaSpot-s repite el patrón de AdaSpot-b (RoI GT 1-2 pt de mAP por debajo de la saliencia en TV, 2-2,4 en panorámica), la
  RoI en los pies no cambia nada y la saliencia corregida empata; la Fase 2 (reentrenar con RoI supervisada) queda
  descartada. El usuario pidió entonces por dónde mejorar T-DEED o AdaSpot en todas las clases y en cualquier metraje, sin
  panorámica. Dos scripts nuevos: `scripts/benchmark/spotter_errors.py` (clasifica cada fallo y cada predicción sobrante
  al umbral de trabajo; `--versus` cruza dos modelos) y `scripts/benchmark/fuse_scores.py` (media ponderada de las cachés
  de probabilidad de varios modelos, escrita como una caché más; `--tune` barre pesos en Middlesbrough). En `eval_bas.py`
  el post-proceso y el evaluador pasan a `evaluate_candidates()` (mismas cifras, comprobado). Hallazgos [M]: (1) no hay
  ceguera: T-DEED deja sin respuesta el 1-2 % de los eventos; pierde por confianza baja (13 % en SN-BAS test, 17 % en
  FOOTPASS), etiqueta equivocada (5-7 %) e instante (3-6 %), y en FOOTPASS el 21 % de sus predicciones no tiene ningún
  evento a ±0,5 s; (2) las clases que hunden la media casi no tienen ejemplos de entrenamiento (34 entradas, 100 tiros,
  128 bloqueos en 4 partidos); (3) T-DEED y AdaSpot-b se complementan (en FOOTPASS cada uno acierta un 14 % de eventos
  que el otro falla); (4) la fusión 0,5 / 0,5, que es también el óptimo del barrido en validación, da en SN-BAS test
  62,5 → 64,0 de mAP y F1 80,5 → 82,0, y en FOOTPASS val 50,1 → 54,3 de mAP, F1 64,6 → 75,4 y 2.659 → 1.377 falsos
  positivos; con el modelo de producción en FOOTPASS, 53,2 → 56,1, F1 65,9 → 77,2 y 2.170 → 1.072; (5) pesos por clase
  y AdaSpot-s como tercer modelo no aportan; (6) la fusión no sube tiro, saque de banda, bloqueo ni entrada. Quedan
  propuestas en §2.1, sin lanzar: integrar la fusión en el pipeline y afinar con el train de FOOTPASS (48 partidos).
  Cachés fusionadas: `<vídeo>.tdeed.Fusion_{T200_AdaB,T200_AdaB_pc,T200_AdaBS,C2_AdaB}.npz`; resultados en
  `output/benchmark/{bas,bas_pcbas}/Fusion_*` y `output/benchmark/errors/`.
  Segunda pasada el mismo día, a petición del usuario («seguro que hay algún ajuste de arquitectura o de combinación»),
  también sin GPU. (7) Separando detección de etiqueta en las cachés por frame: la AP de «hay una acción» sin clase es
  92,0 con la fusión en SN-BAS test y 86,2 en FOOTPASS, y si cada detección llevase la etiqueta correcta el mAP por clase
  pasaría de 66,5 a 87,0 y de 56,3 a 78,5; tiros, centros y bloqueos se detectan en el 93-100 % de los casos y se
  etiquetan bien en el 61 %, 77 % y 15 %. (8) Combinaciones descartadas: T-DEED + sn-teamspotting 62,5 (no suma nada
  frente a 62,5 de T-DEED solo), tres modelos 63,7, media geométrica 61,8; en FOOTPASS dos T-DEED suben los falsos
  positivos (2.541). (9) `scripts/benchmark/stack_scores.py`, segunda etapa aprendida (TCN de 75.000 parámetros sobre las
  curvas de los spotters congelados, CPU): en FOOTPASS dejando un partido fuera, T-DEED solo 50,1 → 53,3 de mAP y F1
  64,6 → 71,9; sobre la fusión, mAP igual (54,3), F1 75,4 → 77,7 y 1.377 → 1.026 falsos positivos; con la cabeza de SN-v2
  como entrada 55,1 / 78,1; con producción + AdaSpot-b, F1 79,4 y 969 falsos positivos. Mejora las clases con más de
  ~100 ejemplos (cabezazo +5) y empeora las que tienen menos (entrada, tiro); en SN-BAS test, entrenada con un solo
  partido, no gana a la media (62,5; 64,1 añadiendo FOOTPASS en las clases comunes). Propuestas en §2.1, sin lanzar.

- **2026-11-11 (anotación desde el visor)**: el usuario quiere seguir la verdad de un juvenil (min 10-60) corrigiendo
  en el visor lo que detecta el pipeline en vez de teclear la hoja CSV. Hecho, sin GPU, en `backend/` (rama
  `exp/adaspot-new-roi`, sin commit) y en el frontend (rama `feat/clip-editor`, sin commit):
  (1) **copia revisada**: `backend/app/services/review_service.py` + rutas `…/parts/{part}/review[/items|/export]`. La
  primera corrección copia `memory/analysis.json` a `review/analysis.json` y todo se guarda ahí (más `edits.jsonl`); el
  análisis del pipeline no se toca. Corregir = etiqueta (vocabulario de `annotation_csv.py`), instante, `tracker_id`
  del ejecutor y lado local/visitante (una vez por tracklet); borrar con deshacer; añadir lo no detectado.
  (2) **Editor de clips** del frontend: abierto sobre una acción o un evento (tarjeta del vídeo, lápiz de la lista o
  tecla `E`; `N` añade en el instante actual) tiene, además de «Save clip», «Apply correction» y «Delete». Teclas 1-0
  para el tipo, `T` instante, `H`/`A` equipo, Enter guarda y el vídeo sigue; el jugador se elige con un clic sobre él en
  el vídeo. Una barra bajo el reproductor cuenta lo corregido/añadido/borrado y exporta el tramo.
  (3) **Hoja exportada** = formato de `scripts/annotation_csv.py` (`review/ground_truth_<desde>-<hasta>.csv`); lo no
  tocado en el tramo cuenta como correcto; acción + evento de la misma jugada a < 1,5 s = una fila. Comprobado de
  punta a punta en Middlesbrough con una instancia aislada: el lector la lee sin avisos y `evaluate_match --csv` da
  las diferencias esperadas [M: una acción reetiquetada, otra añadida y un evento pasado a córner → drive 24/25, high_pass 3/4].
  Verificación: 30 tests del backend, 83 del frontend, recorrido real en Chromium (32 comprobaciones). Avisos de
  método: la verdad así obtenida hereda los candidatos y los instantes del pipeline del que parte (favorece a
  producción frente a otras variantes; sembrar con umbral bajo vía `respot_telemetry.py` lo reduce) y el equipo solo
  queda en las filas cuyo tracklet se ha marcado. Las 126 filas ya anotadas del Espanyol 25-30 no hace falta
  importarlas: `evaluate_match --csv` acepta varias hojas.

- **2026-11-12 (el editor atascaba el túnel)**: anotando el Mallorca (`433f62c92b727870`) por el reenvío de puertos de
  VS Code, «Apply correction» tardaba y al rato la web dejó de cargar. Medido: guardar son 37-85 ms en el backend y
  1 KB en el cable [M]; lo que atascaba era la tira de miniaturas del editor de clips, que sacaba los fotogramas con un
  `<video preload="auto">` aparte saltando por el fichero: **38 MB por apertura** [M] y peticiones de rango que el
  túnel no cerraba; en el servidor había 15 descargas de vídeo abiertas con 50 MB en cola de envío (`ss`, Send-Q) y
  detrás de ellas esperaban el PATCH y la propia página. Arreglo: `GET /api/videos/{id}/thumbnail?t=&h=` (ffmpeg,
  3-4 KB, 100-160 ms la primera vez y 2 ms desde `videos/<id>/thumbs/`; `backend/app/services/thumbnails.py`) y
  `Filmstrip` con `<img>` e instantes en rejilla (mismas URL al reabrir); abrir el editor baja ahora 40 KB de
  miniaturas (más 580 KB de tracking la primera vez en cada zona) [M]. Segundo coste, de CPU: cada cambio de estado
  del visor repintaba las ~1.500 filas de «Ball actions» (350-415 ms de Enter a editor cerrado en el servidor, con el
  modo desarrollo de React); con la lista y sus filas memorizadas (`BallActionList`, `useStableCallback`) son
  123-142 ms [M]. Tests: 31 del backend, 85 del frontend, recorrido en Chromium 32/32. Al reiniciar el backend con
  descargas de vídeo abiertas, uvicorn se queda esperando a que acaben: hay que matarlo con `-9`. Pendiente si el
  túnel se vuelve a atascar con el reproductor: acotar las respuestas a rangos abiertos (`bytes=N-`) a unos pocos MB.
  Segunda parte del mismo día: «Tracking unavailable» y recargas de la página mientras el usuario anotaba. El
  backend respondía bien (ni un error desde el reinicio); lo provoqué yo: dos reinicios del backend con su página
  abierta y ediciones del frontend en caliente (cada guardado se recarga en su navegador), más un cargador de tracking
  que no reintentaba. Desde entonces el frontend se prueba en una copia aparte (otro Vite, otro backend) y se aplica de
  una vez. Preparado y probado ahí: (a) respuestas `Range` del vídeo acotadas a 2 MB
  (`BACKEND_VIDEO_RANGE_CHUNK_BYTES`): Chromium reproduce y salta igual, 12 MB en toda la prueba y como mucho una
  conexión abierta de 2 MB, frente a 4 conexiones colgadas con 4 MB en cola cada una [M]; (b) tracking con coordenadas
  redondeadas (−25 % comprimido) y ventanas de 10 s en vez de 30 s: abrir el editor en una zona nueva baja 171 KB en
  total (eran 620 KB) [M]; (c) el cargador de tracking reintenta solo (1, 2, 4... 15 s) y solo dice «unavailable» tras
  tres fallos seguidos, y se recupera sin recargar. Tests: 32 del backend, 88 del frontend, recorrido 32/32.
- **2026-11-12 (valoración de PAVE, PCBAS 2026)**: el usuario pidió analizar el paper de resultados de SoccerNet 2026 y
  valorar si replicar PAVE desde cero o aplicar partes a T-DEED/AdaSpot (sin GPU). Leídos: §3 y §8.2 del paper de
  resultados, el informe técnico de PAVE (arXiv 2606.28389), el paper de FOOTPASS (arXiv 2511.16183) y el README de
  `JeremieOchin/FOOTPASS`; listado del repo HF `SoccerNet/SN-PCBAS-2026` con nuestro token (train 352x640 22,8 GB +
  tácticos 2,5 GB; Full HD 184 GB; sin posición del balón). Hallazgos: (1) PAVE es TAAD → DST del dataset con transformer
  temporal por tracklet, atención entre los 26 jugadores y ensemble de 4 con filtro de acuerdo (descarta lo que apoya un
  solo modelo, salvo tackle); su entrada es el tracking certificado de FOOTPASS, no vídeo ni tracking propio. (2) La
  palanca es el estado del juego: baselines en test Macro-F1 TAAD 23,8 → +GNN 34,5 → +DST 46,4 (calculadas de sus F1 por
  clase [P]); PAVE 58,9. (3) La validación de PAVE son nuestros 3 partidos de FOOTPASS val: en los mismos partidos PAVE
  (con jugador) hace 60,9 frente a 47,6 de T-DEED y 43,0 de AdaSpot-b (solo clase, umbral óptimo) [M]; gana en banda,
  centro, conducción y tiro, empata en cabezazo, bloqueo y entrada. (4) Replicar: código público sin pesos, pérdida y
  muestreo sin publicar, 1-2 días de GPU por pasada [NV], y en inferencia pediría equipo/dorsal/rol de calidad EPTS que
  no tenemos (equipo 62-68 % en juveniles): descartado. Escrito `docs/estado_del_arte/pave_valoracion.md` (§0 resumen, §2 tabla por
  clase, §3 réplica, §4 qué trasladar, §5 tracking, §6 orden); dos filas nuevas en la hoja de ruta §2.1 a 0 GPU
  (fusión por evento con filtro de acuerdo; estado del juego del h5 táctico de FOOTPASS val en `stack_scores.py`) y
  un test de 20-30 min de GPU (352x640 frente a Full HD) antes de decidir la descarga del train. Del tracking: PAVE no
  aporta nada; FOOTPASS val sirve como verdad plateada de equipo, dorsal y homografía en partidos enteros. Enlaces en
  §7.7 y en la tabla de `CLAUDE.md`. Nada lanzado en GPU.

- **2026-11-13 (verdad del Mallorca, T-DEED frente a AdaSpot, reorganización de docs)**: el usuario anotó desde el visor la
  2.ª parte entera del Mallorca–Barcelona juvenil (`433f62c92b727870`, 47:45-99:35, 115 ediciones: 51 añadidas, 47
  corregidas, 17 borradas; exportación `review/ground_truth_00m00-99m35.csv`, copia de la 2.ª parte en
  `output/annotations/mallorca_barcelona_j28_Ground_Truth_2a_parte.csv`) y pidió conclusiones y una tabla T-DEED frente a
  AdaSpot en esa verdad y en Middlesbrough 0-20 min, en el formato de §7.12 (nº de eventos y P / R). Hecho: (1)
  `scripts/benchmark/eval_gt_prf.py` (cachés npz → candidatos ≥ 0,01 → NMS suave de T-DEED reimplementado en O(n log n) con
  salida idéntica, la original cuadrática pasaba de 10 min por modelo → emparejamiento ±0,5 s de `eval_prf` → umbral óptimo
  global, fijos, ±1 s, «cualquier acción», cabeza SN-v2 para córner/falta/saque y reparto por origen con `edits.jsonl`).
  (2) `adaspot_scores.py --device cpu --threads N`: la GPU estaba ocupada por dos trabajos del usuario (21 de 24 GB) y
  AdaSpot-b se puntuó en CPU (partido entero en 5.912 s con 16 hilos; comprobado contra la caché de GPU en 2 min de
  Middlesbrough: correlación 0,9965). (3) Resultados en `docs/comparativa_benchmark/7.16_spotters_en_verdad_propia.md`:
  Middlesbrough producción 88 / 87, 200MF 82 / 72, AdaSpot-b 78 / 70, fusión producción + AdaSpot-b 84 / 85 (−3 F1);
  Mallorca producción 79 / 81 al umbral 0,25 (el automático dio 0,27), pero recall 87 % en las filas que el pipeline ya
  tenía y 2 % en las 47 añadidas a mano (la verdad nace de sus detecciones); tiros 60 / 30, gol 0 / 3; AdaSpot-b 40 / 3
  (prob. media de acción 0,005 frente a 0,051 en EFL, mismo colapso que en panorámica); fusión 86 / 70 = T-DEED reescalado
  (F1 79,9 → 77,3, 0 % de las añadidas); `SNB_pano1` 66 / 68 pero 30 % de las añadidas y 7/10 tiros, cabezazo 0 / 20.
  Conclusión: la fusión con AdaSpot queda para TV (FOOTPASS); en el producto la palanca es más verdad sin sesgo (equipo en
  5 min, una parte del Espanyol, un juvenil nuevo como evaluación) y afinar T-DEED con ella. Pendiente: 200MF en el Mallorca
  (5 min de GPU; `core.ball_spotting` solo CUDA). (4) Docs: `docs/estado_del_arte/` (tracking, highlights, pave_valoracion,
  `papers/`), `docs/highlights/` (evaluacion, soccerhigh), `docs/archivo/datasets_baloncesto.md`,
  `docs/archivo/hoja_de_ruta_valoracion_ideas_2026-10-20.md` (§3 íntegro; en la hoja queda una tabla de una línea por idea,
  41 → 29 KB), borrado `archivo/Propuestas-desarrollo-Highlights.md`; rutas actualizadas en CLAUDE.md, README, docs, código
  y memoria; `uso/eventos_vjepa2.md` se queda (`core/events.py` lo importan `main.py` y `analytics/highlights/vjepa.py`).
  `docs/investigacion/` es del reto MTAH 2027 y no se toca. Nada lanzado en GPU.

- **2026-11-14 (Espanyol 1.ª parte, AdaSpot reflotado, por qué se apaga)**: el usuario dudó de que AdaSpot-b cayera a 3 % «de
  repente» y pidió la causa exacta y una configuración que combine T-DEED, AdaSpot y PAVE; en paralelo anotó la 1.ª parte del
  Espanyol en el visor (97 ediciones) y pidió fusionarla con su hoja a mano de 25-30 min. Hecho: (1) hoja fusionada
  `output/annotations/espanyol_damm_Ground_Truth_1a_parte.csv` (897 filas, 18:38-67:32; la hoja a mano manda en 25:13-29:59;
  diferencias en `...diferencias_25-30.txt`; 22 detecciones del calentamiento y la 2.ª parte fuera); las dos pasadas del
  anotador discrepan 8 % en etiqueta y 10 % en presencia. (2) `adaspot_scores.py --adapt-bn [--adapt-bn-clips N]` (AdaBN:
  recalcular las 138 BatchNorm sobre el vídeo sin etiquetas) y `eval_gt_prf.py --fps`. (3) Puntuaciones: AdaSpot-b/-s con y
  sin AdaBN en el Mallorca entero (CPU y GPU, según estaba libre) y en un clip de la 1.ª parte del Espanyol cortado en keyframe
  (1115,67 s) y recolocado en la base de tiempo del vídeo; T-DEED 200MF en el Mallorca (GPU, 5 min). Dos reinicios de sesión
  cortaron cadenas en marcha; lo terminado quedó guardado (escritura atómica) y se relanzó el resto.
  (4) Resultados en `docs/comparativa_benchmark/7.17_adaspot_reflote_y_espanyol.md`: AdaSpot-b no se apaga por ser amateur
  sino por el punto de vista (Espanyol, cámara elevada: 60 / 48, 53 % de lo añadido; Mallorca, cámara baja tras cristal y sol,
  17 % de píxeles verdes en la zona de juego: prob. media 0,005); AdaBN reflota -b (Mallorca 3 → 36 %, Espanyol 48 → 55 %);
  AdaSpot-s no se apaga (40 / 53 y 54 / 56); 200MF en el Mallorca 59 / 63 pero 32 % de lo añadido y 6/10 tiros; todas las
  variantes nuevas recogen lo que producción no ve (19-68 % frente a 2-11 %) y disparan poco en lo borrado, pero la media simple
  con producción hunde la precisión (Espanyol 60 / 79). Conclusión: la combinación tiene que ser aprendida (reabierta la fila
  de §2.1); SNB_pano1 sigue siendo lo que más recoge de lo que falta (74 % / 30 % de lo añadido, 5/8 y 7/10 tiros) y rompe el
  cabezazo. Plan de tres etapas (visión T-DEED + rama de recorte de AdaSpot; combinación aprendida; estado del juego al estilo
  PAVE) escrito en la respuesta y en §7.16 §6 / §7.17 §7. El usuario confirmó que ningún tramo se anotó a ciegas. GPU usada
  solo cuando estaba libre o con lote 2 compartiendo.

- **2026-11-14** (sesión de 13-14 de noviembre): reto More than a Hack 2027 (Metrica, FC Barcelona, MWC): fase 1 pide H/A/D/X por
  fotograma del partido BAR-ATH desde tracking automático con el balón ausente el 41 %, métrica spellF1 (posesiones por IoU
  temporal), línea base 0,24, entrega 17-11. Investigación profunda (6 investigadores, 112 enlaces) en
  `docs/investigacion/reports/Estado del arte posesión de balón.md`: la semántica es la de Link & Hoernig / Vidal-Codina
  (último control válido), los modelos sin balón (BallRadar → PathCRF) llegan al 92 % de equipo por fotograma, IDSSE es el
  único dataset público con la misma verdad, y el decodificador pesa más que imputar el balón. Desarrollo reutilizable:
  `core/team_possession/` (frames, io_metrica EPTS, io_sportec IDSSE, io_pipeline, features con `feature_matrix` de 89
  rasgos con contexto ±0,5/1/2 s, control por reglas, decode con Viterbi y duración mínima, simulate, spell_metrics =
  scorer MIT del reto), `scripts/benchmark/{cache_possession_data,eval_possession,train_possession_model,
  sweep_possession_decoder}.py`, `scripts/mtah/build_submission.py`, `tests/test_team_possession.py` (9 pruebas),
  `docs/uso/team_possession.md`. Datos en `datasets/posesion/` (carpeta de root: crear desde el contenedor). Resultados
  (§7.18, IDSSE con `drop_ball(0.41)` y verdad fusionada < 2 s): línea base del reto 0,255 (calibrada con los 0,243
  reales), reglas + Viterbi 0,45, HistGradientBoosting + Viterbi 0,56 → 0,59 (rasgos de entorno) → **0,66** con contexto
  temporal (macro 0,91, vivo/muerto 0,99); en Metrica sample 0,58 frente a 0,43. Oráculos: retraso 1 s −0,21, sin D
  −0,35. Descartado: Metrica sample como banco (balón ausente = muerto), puente de evidencia en los huecos (sin efecto),
  reglas sin filtro (fragmentan). Pendiente: datos del reto (inscripción del usuario), Smart Tagging como evidencia,
  partido nuestro con `teams.json`. Nada en GPU. Rama `exp/mtah-posesion`, sin commitear.

- **2026-11-17**: estado del arte del procesado de cámara previo al análisis. Investigación profunda (6 investigadores:
  cámara virtual, calibración, mejora de imagen, brecha TV-amateur, sistemas comerciales, balón y región de interés) en
  `docs/investigacion/reports/Estado del arte procesado de cámara.md`, con las notas en la carpeta del mismo nombre de
  `docs/investigacion/research_notes/`. Conclusión: ningún trabajo publicado varía el procesado de cámara (cámara
  virtual, proyección, restauración, estabilización) y mide su efecto en spotting o tracking amateur; lo medido favorece
  adaptar el modelo con datos del dominio y garantizar la escala en píxeles (ventanas o recortes a resolución nativa), no
  restaurar la imagen delante de un modelo congelado (superresolución, deblurring, baja luz y estabilización dan
  ganancias pequeñas o negativas). Cabado et al. 2024 leído entero: la caída a un tercio (E2E-Spot 61,82 → 19,56) sale
  de un partido (~165 eventos) por dominio de cámara automática, y la cámara única con operador profesional no pierde
  (70,02). Con respaldo medido: afinar con pocos partidos, pseudoetiquetas (+8,1 mAP con 3 partidos), aumento de escala
  (82,2 → 92,0 AP en gran angular), redes de balón de varios fotogramas (F1 85-88 frente a 36-45 en ISSIA) y posiciones
  en el campo como segunda etapa (FOOTPASS F1 35,9 → 67,5, con tracking certificado). Calibración: nada medido en campos
  amateur y falla de golpe (exige abstención). Comerciales: entregan la vista producida a 1080p; la panorámica está
  declarada como salida en Pixellot, BePro, AutomaticTV y Spiideo, y en Veo queda sin confirmar. Lagunas que el proyecto
  puede medir: entrada transformada frente a modelo afinado sobre los mismos partidos; spotter de vídeo sobre recortes
  de panorámica (recorte plano frente a reproyección); sensibilidad al error de calibración. Avisos: las cifras salen de
  lecturas resumidas de las páginas (cotejar con el PDF antes de citarlas fuera), Carrillo et al. 2022 no se pudo abrir
  y el orden de trabajo del informe es inferencia, no resultado publicado. Sin código ni GPU.
- **2026-11-26 (La Roca: primera verdad a ciegas, y resumen de todos los spotters)**: sesión del 19 al 26 de noviembre.
  El usuario anotó a ciegas (partido sin analizar en el visor) la 1.ª parte de La Roca–Montmeló, 3.ª Catalana: 457 filas
  de 3:14 a 53:13, sin centro, fuera, bloqueo ni entrada. La inferencia de los siete spotters (T-DEED producción, 200MF y
  `SNB_pano1`; AdaSpot-b y -s con y sin AdaBN) se hizo en otro servidor (RTX 4060 Ti) sobre los primeros 56 min, con un
  paquete preparado aquí; las cachés volvieron a `output/la_roca_inferencia/`. Evaluado aquí sin GPU (§7.19): a umbral
  fijo 0,25, producción 48 / 40 (F1 44), AdaSpot-s + AdaBN 48 / 46 (47), `SNB_pano1` 35 / 55 (43); la diferencia entre los
  dos primeros es +3,6 de F1 con intervalo −1,4 a +8,6. En los juveniles anotados desde el visor producción daba 76-80:
  esa ventaja era en buena parte sesgo de origen. Diagnóstico de producción: el instante coincide (desfase mediano de
  −0,13 a −0,03 s), la etiqueta es correcta en el 83 % de las emparejadas y el 95 % de las acciones tiene probabilidad
  ≥ 0,10, pero solo el 65 % llega a 0,20: falla por confianza. El umbral automático cae a su suelo (0,20) porque cuenta
  como juego los 50 min y 24 son parones. Reservas: tres tramos de juego sin anotar (37:02-37:34, 41:22-42:01 y
  45:05-46:00) y casi la mitad de los falsos positivos de producción los dispara también otro modelo, así que la
  precisión es una cota inferior. No se adopta la recomendación del informe del otro servidor de bajar el umbral de tiro
  a 0,2 (11 tiros, y es vía descartada en §4). Documentado además el resumen de todos los modelos en todos los conjuntos
  (§7.20), que es una recopilación. Script nuevo: `scripts/benchmark/diag_gt_spotters.py` (intervalos, confianza, falsos
  positivos, parones). Hablado y sin decidir: usar el silbato del árbitro como señal de estado del juego (prototipo por
  procesado de señal, sin entrenar), probar producción a 25 fps (a 30 fps el paso 2 da 15 fotogramas/s frente a los 12,5
  del entrenamiento) y qué papel tienen La Roca (propuesta: evaluación) y Vandalia (propuesta: ajuste) en
  `docs/particion_datasets.md`, que aún no las recoge. Sin GPU en este servidor.
- **2026-11-28**: el usuario fija prioridades tras la migración: pulir el modelo de eventos (pro + amateur, todas las
  opciones abiertas) y los highlights amateur (sesión paralela); panorámica y MTAH «súper aparcados». Comparado con la
  hoja de ruta y reescrito §0 con el plan por etapas (medir → sin entrenar → `SNB_tv1` con dominios mezclados → segunda
  etapa → modelo nuevo condicional); rama `exp/eventos-amateur` desde `exp/mtah-posesion`. Aclarado qué es Vandalia
  (Vandalia CF–Colomera 5-1, 1.ª Andaluza, `3905c2d4ba0500a8`, bajado el 18-11 junto a La Roca) y fijado su papel: ajuste;
  La Roca: evaluación (§6 de la partición). Sin marcador en pantalla ni lista de goles en YouTube, los 6 goles se
  localizaron con la envolvente RMS del audio y fotogramas posteriores buscando el saque de centro (1 en la 1.ª parte,
  ~30:05; 5 en la 2.ª: ~63:45, 75:20, 79:40, 83:03, 88:25; descanso ~46:40, saque de la 2.ª ~49:40): el usuario anota la
  2.ª parte a ciegas y pide que el pipeline haga al menos eso («el audio es clave») → `scripts/audio_goal_candidates.py`.
  Descargas desatendidas desde HF (`output/descargas/`): SN-BAS-2025 (15 GB, extraído y enlazado en
  `datasets/SoccerNet/england_efl/`), SN-PCBAS-2026 val Full HD + tácticos + train a 352x640 y, al final, train Full HD
  (184 GB). Las dos GPU las ocupa otro entrenamiento (8 GB cada una): nada de inferencia hoy. Medido sin GPU (§7.21):
  `--cv-minutes` reproduce el oráculo en Mallorca y Espanyol (79 / 81 y 76 / 77); consenso de producción + `SNB_pano1` +
  AdaSpot-s+AdaBN: «≥ 2 de 3» 74 / 70 y 45 / 57, «3 de 3» 81 / 20 y 85 / 32, producción + `SNB_pano1` solos 64 % y 26 % de
  precisión; `active_minutes` 50 / 49 min frente a 30,5 / 37,2 reales (20 s con ≥ 3 picos ≥ 0,20: 34,7 / 38,0). Código:
  `eval_gt_prf.py` (`--cv-minutes`, `--threshold-from`), `scripts/benchmark/consensus_labels.py`, AdaBN en
  `core/ball_spotting.py` (`--adapt-bn`, sin ejecutar). Hallazgo de la migración: `output/la_roca_inferencia/` y
  `output/resumen_spotters/` no están en este servidor (la evaluación de §7.19 se hizo en otra máquina): pedirlos.
  52 tests en verde. Pendiente del usuario: hoja de Vandalia, cachés de La Roca, ventana de GPU.
- **2026-11-29**: el usuario entrega la hoja a ciegas de Vandalia–Colomera, 2.ª parte
  (`backend/storage/outputs/3905c2d4ba0500a8/full/review/ground_truth_00m00-91m23.csv`: 555 filas de 46:02 a 1:30:56;
  pase 297, conducción 140, pase alto 49, cabezazo 25, banda 14, falta 10, tiro 9, gol 4, saque de centro 3, córner 2,
  libre 1). Corrige la estimación por audio del 28-11: los goles de la 2.ª parte son 76:29, 83:09, 88:31 y 90:56 (63:50 y
  79:45 eran una falta y juego; 90:53 era gol y no el final; el pico más fuerte, 75:25, es un tiro 64 s antes del gol) y
  la 2.ª parte empieza ≈ 46:00, no en 49:40. Medido el audio como generador de candidatos (§7.22): los 4 goles tienen pico
  ≥ +12 dB a ≤ 10 s con rangos 1-8 entre 33 picos ≥ +6 dB; ningún tiro sin gol lo tiene; 3 de los 12 picos más fuertes son
  faltas. Conclusión: audio para candidatos, confirmación geométrica por saque de centro, nunca a ojo con miniaturas.
  GPU y CPU ocupadas por otro entrenamiento (carga 14-15 en 16 núcleos): no se puntuó nada; queda
  `output/eventos_amateur/run_vandalia_scoring.sh` (espera GPU libre, 8 modelos, ~2 h, evalúa con `--span 2762 5484 --fps 30`).
  FOOTPASS terminó de bajarse (206 GB con el train Full HD) y se extraen val, tácticos y train 352x640
  (`output/descargas/extraer_pcbas.log`). Papel de Vandalia actualizado en la partición §6 y en §0.
- **2026-11-30 → 2026-12-01** (sesión de noche y día; rama `exp/eventos-amateur`): el usuario fija el objetivo (§0 de la hoja
  de ruta reescrito): el sistema de eventos más potente posible, primero en TV (base del TFG, SN-BAS test y FOOTPASS val) y
  después amateur, sin restricción comercial ni de GPU, en dos fases (detector de «hay acción» afinado con todos los datos +
  agente que decide la clase con varias señales y comprensión de vídeo en los casos dudosos); orden aprobado: medir
  primero cuánto ayuda el decisor. Reglas nuevas: GPU libre toda la noche con informe por la mañana; SoccerNet-v2 **no**
  se copia del NAS sino que se descarga (`tartotarto/soccernet-500-videos`, espejo de HF sin restricción: el oficial
  `SoccerNet_raw_HQ` exige pedir acceso; 1000/1000 ficheros 720p el 02-12 a la 01:41). Entrada y bloqueo fuera del
  vocabulario del decisor. **Cola de GPU** `output/noche_1130/` (`worker.sh` con candados y reintento, `trabajos*.txt`):
  noche 50 trabajos (análisis completos de Vandalia y La Roca, cachés de FOOTPASS val y 21 de train, detección de balón
  del 117092) y día 160 (EFL con producción / AdaSpot-b / T-DEED 200MF, FOOTPASS train 48, 20 vistas de SoccerTrack);
  vistas `vcam796vl1` de los 10 partidos de SoccerTrack rehechas en CPU. Lecciones: los trabajadores que esperaban a los
  análisis no detectaron sus procesos zombis (media GPU parada toda la noche; corregido), el límite horario iba en UTC, y el
  disco de datos es mecánico (descargar y calcular a la vez dejan la GPU al 0-14 %: pausar la descarga); T-DEED y AdaSpot no
  caben juntos en 16 GB a lote 2 → `TDEED_BATCH_SIZE=1` en `core/ball_spotting.py`. **§7.24** (`scripts/fase2/{ficha,decisor,
  estado}.py`, sin GPU): decisor de árboles sobre la ficha de evidencias de cada candidato, FOOTPASS val F1 51 → 72;
  descompuesto con líneas base sin entrenar: umbral por clase +4, media producción + AdaSpot-b +11, decisor +6 micro / +9
  macro; el contexto de los detectores vale +1,8 y el estado del juego con las posiciones anotadas de FOOTPASS (sin balón,
  53 rasgos) +0,3 / +1,2 → no producir posiciones con el tracking para la fase 2; techo del agente con ~260 consultas por
  partido: +4 micro, +8 macro, tiro +14. Pendiente: repetir con los 48 partidos (lanzado el 02-12), medir en SN-BAS test y
  SoccerTrack, entrenador de la fase 1, comprensión de vídeo en la zona de duda; el usuario debe pedir el acceso oficial a
  `SoccerNet/SoccerNet_raw_HQ`.
- **2026-12-02 → 03** (rama `exp/eventos-amateur`): evaluación sobre vídeo entero de la fase 1 (§7.25,
  `output/spotter_tv/eval/`). `SNB_tv1` (lr 1e-4, mejor época 1; sobreajusta desde la 2): FOOTPASS val mAP 38,5 → 42,4,
  F1 65,9 → 78,7 (FP 2172 → 898); Middlesbrough mAP 82,3 → 83,6 pero F1 87,5 → 82,2 y macro 78,9 → 65,2 (tiro, centro, pase
  alto, entrada): incumple la no-regresión. Noche con la cola `scripts/spotter_tv/cola_noche.sh` (DDP + dos trabajadores
  con candados, límite 07:45): `SNB_tv1c` (lr 3e-5, SN-BAS 0,35, 3 épocas; val 1,804) y `SNB_tv1b` (backbone congelado)
  quedan en Middlesbrough F1 83,2 y 81,9: ni el lr ni el backbone explican la regresión. **Media de probabilidades
  `SNB_tv1` + `challenge2` (`ENS_tv1_c2`, CPU)**: FOOTPASS 42,1 / 80,8 / 55,3, Middlesbrough 86,9 / 87,6 / 76,8, EFL test
  86,0 / 90,2 / 75,5, SoccerTrack 43,3 / 69,0 / 37,4: gana o empata en todo. Incidencia: el checkpoint de `SNB_tv1b`
  guardaba tensores en `cuda:1` → `map_location="cpu"` en `core/ball_spotting.py`; `SNB_tv1b` y `SNB_tv1c` registrados en
  `_CONFIG_OF`. Cachés de `SNB_tv1` en FOOTPASS train: 14 de 48. La CPU (16 núcleos) es el cuello de botella al puntuar y
  al evaluar (carga 90 con el entrenamiento y procesos ffmpeg de otra sesión).
- **2026-12-03 → 04** (rama `exp/eventos-amateur`; noche de GPU): ablación de fuentes (`SNB_tv1_nofp`, `_nosn`): ninguna
  explica la regresión en EFL; SN-v2 no aporta en FOOTPASS. Fase 2 con 48 partidos (A/B/C/D48): 73,2 / 71 / 73 / 75,0, y
  en el **mismo protocolo** (`eval_prf` ±0,5 s) la media `SNB_tv1` + producción da 80,8 → la etapa de candidatos del decisor
  estrangula a los detectores; matriz de confusión: 90 % del error es acción/fondo. El usuario corrige dos cosas: no entrenar
  la cabeza SN ni usar clips de SN-v2 (ya vistos por `challenge2`); registrar sus decisiones en el momento; el coste de cómputo
  no importa (afinar T-DEED y AdaSpot, backbone mayor o 3D, promediar). Reescalado PyAV/cv2 corregido pero irrelevante
  (`SNB_tv2` ≡ `SNB_tv1_nosn`). **Control `SNB_tv2_bas` (solo SN-BAS) también perdía Middlesbrough (83,5) → culpable el
  entrenador → signo del desplazamiento invertido respecto a T-DEED** (`displ = fotograma − evento`); corregido 03:40 y
  relanzado (`cola_tv3.sh`): `SNB_tv3_bas` 87,7 (control cumplido), `SNB_tv3` FOOTPASS 44,4 / 82,3 / 56,8 y Middlesbrough
  86,5 / 86,3 / 75,8. Partición verificada: `challenge2` entrenó con 6 EFL y validó en Middlesbrough; nuestros afinados
  entrenan con los 4 de train. Incidencias: `pkill -f` con el patrón en la propia línea de órdenes se mata a sí mismo
  (usar `[c]ola`); `output/fase2/` es de root (redirigir dentro del contenedor). §7.25 ampliado; §0 con tabla única.
- **2026-12-04 (día)**: el control corregido valida el entrenador (`SNB_tv3_bas` Middlesbrough 87,7); `SNB_tv3` FOOTPASS val
  82,3 / Middlesbrough 86,3 (§7.25); la media con producción ya no suma en micro (81,3) pero sí en macro. Partición verificada
  en los JSON de T-DEED: `challenge2` entrenó con 6 EFL y validó en Middlesbrough; nuestros afinados, con los 4 de train.
  **Amateur (§7.26, petición del usuario)**: `SNB_tv3` es el mejor spotter suelto en Vandalia (F1 cruzado 56 vs 55) y La Roca
  (52 vs 44-46); con umbral trasladado desde Vandalia, la media gana en los 4 partidos (La Roca 46, Mallorca 74, Espanyol 66;
  juveniles = verdad sesgada); el umbral sigue sin trasladarse (0,60 → recall 36) y los tiros de Vandalia a 0 / 12. Trampa:
  Vandalia se evalúa con `--fps 29.97` (con 30, F1 19). **Cifra honesta** (`eval_prf --cv-games`, umbral elegido en los otros
  partidos): `SNB_tv3` 82,3 / macro 6 clases 73,5, media 75,3, producción 63,9 / 62,0; PAVE ≈ 73,3. **Entrenador de AdaSpot**
  (`train_adaspot.py`; datos compartidos en `fase1_data.py`; `adaspot_scores.py` acepta afinados) escrito y probado en CPU;
  humo y afinado `SoccerNetBall_big_tv1` en `cola_adaspot.sh` (espera GPU libres). En GPU: `SNB_tv3L` (6 épocas, DDP) →
  evaluación, ganador frente a `SNB_tv3` y 48 cachés de FOOTPASS train (`cola_tv3L.sh`). Decisiones del usuario registradas:
  sin SN-v2 ni cabeza SN; coste de cómputo irrelevante; afinar T-DEED y AdaSpot y promediar; registrar decisiones al momento.
- **2026-12-04 (tarde) → 06**: `SNB_tv3L` (6 épocas, DDP, 4 h) acaba a las 15:39: val estancada desde la época 2; FOOTPASS 82,2 /
  Middlesbrough 86,2 = `SNB_tv3` (82,3 / 86,3) → ganador `SNB_tv3` por la regla; 48 cachés de FOOTPASS train de 16:40 a 00:39
  (≈ 19 min por partido y GPU). El usuario decide **no afinar con Vandalia ni con nada amateur por ahora** y medir `SNB_tv3L` en
  los 4 GT amateur en igualdad de condiciones; se encadena en el host `output/eventos_amateur/run_amateur_tv3L.sh` (espera a
  `cola_tv3L.sh`, puntúa, evalúa en CPU y lanza `cola_adaspot.sh` con `FIN` absoluto, porque la cola calculaba las 07:45 como
  «mañana» al arrancar). Resultado (§7.26, añadido): `SNB_tv3L` empata con `SNB_tv3` también en amateur (Vandalia F1 cruzado 57 vs
  56; La Roca cifra válida 48 vs 44 por calibración, dentro del partido 48 vs 52; juveniles −1); 0 / 11 tiros en La Roca.
  **AdaSpot-b afinado** (`SoccerNetBall_big_tv1`, §7.27; humo 11,8 GB; 01:30 → 03:42, la mitad que T-DEED): FOOTPASS val 72,9 → 76,4
  (+3,5; T-DEED +16,4), Middlesbrough 71,4 (sin regresión), 6 puntos bajo `SNB_tv3`. **Fusión `SNB_tv3` + `AdaSpot_big_tv1`**
  (06-12, CPU): FOOTPASS 82,2 (= `SNB_tv3`; macro +2 solo al umbral global), Middlesbrough 84,2 (−2,1); el barrido de pesos en
  Middlesbrough da 0 a AdaSpot → la media no suma ni con producción ni con el AdaSpot afinado: vía «promediar» cerrada. Pregunta
  del usuario sobre la mezcla: hoy footpass 0,5 / snbas 0,33 / soccertrack 0,17 (natural 83 / 6 / 11), 60 % de clips sobre evento,
  1/√f por clase; opciones ordenadas (SN-BAS más pesado, sin SoccerTrack, dos etapas, `--p-event`, aplanado) sin lanzar nada.
  Trampa: `output/spotter_tv/eval/` es de root (escribir desde el contenedor). Documentado en §7.25, §7.26, §7.27 y `docs/uso/spotter_tv.md`.
- **2026-12-06**: fusión `SNB_tv3` + `AdaSpot_big_tv1` medida en CPU (§7.27, no suma; pesos ajustados → AdaSpot 0). Pregunta del
  usuario: vía a seguir y viabilidad de un agente que repase el decisor para los tiros amateur. Flujo de 9 agentes (5 lectores,
  1 medidor en CPU, síntesis, 2 verificadores; 20 min): la medición nueva (`output/eventos_amateur/tiros_candidatos.{py,md}`,
  §7.28) confirma y amplía §7.23: Vandalia = ceguera de los modelos de TV (`SNB_tv3` 9/12 con SHOT < 0,05, producción y
  `SNB_tv3L` 12/12; solo `SNB_pano1` ve 5+4/12 a 42-119 candidatos/h), La Roca = confianza y competencia de clase (`SNB_tv3`
  8/11 ≥ 0,05, gana 3/11, 2.ª en 4; producción a 0,10 recupera 8/11 con 15 candidatos); `SNB_tv3L` ciego en ambos (clase
  inestable); AdaSpot-b sin candidatos. Agente revisor: viable en La Roca (15-60 candidatos/partido; listón producción + AdaBN
  70 / 64), inútil en Vandalia sin cambiar la fase 1; VLM como juez sigue cerrado. Los verificadores corrigieron 9-10 citas
  y cifras de la síntesis (rango de SHOT 2.ª en 4/11 y no 7/11; AUC de los VLM por banco; no-regresión = 85,5; entrada y
  bloqueo ya fuera del vocabulario; la salvedad «no a ciegas» del informe era falsa y se corrigió). Vía recomendada en §7.28.
- **2026-12-06 (tarde)**: el usuario no entiende las seis opciones de §7.28 y propone usar las herramientas del pipeline (tracking,
  homografía, balón fuera) para reinterpretar la última acción antes de una salida de fondo como tiro. Inventario en Vandalia y
  La Roca: balón 43 / 64 % de fotogramas, poseedor 55 / 60 %, homografía válida 6-24 % (PnLCalib es de TV), 0/12 y 4/11 tiros
  con posición. Dos agentes en CPU (§7.29): la regla «fuera/gol → acción previa = tiro» da ≤ 10 % de precisión (la verdad no
  anota «fuera»; el OUT de T-DEED dispara 140-490/h y mezcla laterales; como filtro de SHOT ≥ 0,05 sube la precisión de 32 a 50 %
  en La Roca); la cercanía del portero en la imagen sí separa (tiros 100 px, otras 300-400) y como puerta con «coge el balón o
  el balón desaparece» da 10/12 tiros con 41 falsos/h en Vandalia y 7/11 con 92/h en La Roca. Siguiente sin GPU: anotar «fuera
  de fondo» y «saque de puerta», detector de salida con el tracking, capa de reglas, calibración para cámaras amateur.
  Memoria nueva: explicar en llano y razonar sobre el partido con el pipeline antes que entrenar.
- **2026-12-06 (noche)**: el usuario pide seguir la vía del pipeline sin dejar el modelo, y pregunta si superamos los benchmarks de
  los artículos y si vale para el TFG. Respuesta: no estamos medidos en el test oficial de SN-BAS (nuestros afinados parten de
  `challenge2`, que vio Stoke y Reading) y en PCBAS no somos comparables (PAVE identifica al jugador); lo sólido es +16 sobre el
  modelo público en FOOTPASS val. Preparada `scripts/spotter_tv/cola_receta.sh` (~16 h, pendiente de visto bueno): tres recetas ×
  2 semillas, `SNB_tv3_s1` (ruido entre semillas) y `SNB_tv4_clean` (receta desde `SoccerNetBall_test`, 200MF, limpio → mAP@1 en
  Stoke + Reading frente a 58,9 del artículo); para ello `train_fase1.py --config` y `core/ball_spotting.py` lee `config` de
  `args.json`. Backbone mayor (1,6 GF, timm) = siguiente palanca tras la receta (cambio pequeño en el T-DEED vendorizado).
  Vía del pipeline (§7.29, añadidos): `scripts/fase2/paradas.py` (paradas junto a portería con tracking + posesión; 11/12 y
  10/11 tiros con parada; 58 y 108 candidatos con miniaturas y mosaicos para que el usuario anote «fuera de fondo» / «saque de
  puerta») y `scripts/fase2/tiros_reglas.py` (regla parada + portero < 0,15 + última acción ≥ 0,1: Vandalia 6-7/12 al 33-42 %
  frente a 0-1 de la línea base; La Roca 3/11 al 13 %, allí bajar el umbral da 6/11 al 67-75 %). Conclusión: red de seguridad
  para el spotter ciego, con interruptor por partido (máx. de SHOT en la parte < 0,2) o como características del decisor.
- **2026-12-06 (noche) → 07, sesión «arquitectura»** (paralela a la de la receta de datos; permiso del usuario para la GPU toda la
  noche): (1) **Radiografía** de todos los spotters sobre las cachés (`scripts/benchmark/radiografia.py`, CPU; §7.30): por qué se pierde
  cada evento y qué son los sobrantes, detectar frente a clasificar, confusión cruda, sesgo temporal, calibración, densidad y eventos
  que no ve nadie, en 8 conjuntos y 9-11 modelos. Hallazgos: en TV en dominio no hay ceguera (96 % visto; 60-64 % de los fallos bajo el
  umbral; detección F1 88, clase 96 %); en FOOTPASS producción pierde separabilidad (det. 74, 425 FP/h, umbral 0,15-0,45 por partido) y
  `SNB_tv3` la recupera (det. 85, 147 FP/h, 0,50-0,55), quedando el tiempo (|Δt| 120 ms; pases +125 ms: ancla de FOOTPASS) y las clases
  raras; en amateur el fallo es **detectar** (det. F1 58-61, 290-500 FP/h, 35-55 % fantasmas) y no clasificar (88-92 %); tiros de Vandalia
  ciegos con todo modelo de TV; AdaSpot-b se apaga por BatchNorm y no por la RoI (`adaspot_roi_dinamica.py`: la RoI se mueve igual en
  TV y amateur); `SNB_pano1` va 0,24 s adelantado (ancla de SoccerTrack; +2,9 F1 al desplazarlo). **Anclas mal medidas en `build_labels.py`**: el pase de FOOTPASS va +30…+100 ms antes que el de SN-BAS (no +170) y la verdad de SoccerTrack ~240 ms antes (no 150); `SNB_tv3` dispara +123 ms tarde en FOOTPASS y mover sus picos −0,16 s da +1,5 de F1 (en SoccerTrack −0,24 s da +3,5…+5,5 a cualquier modelo); afecta a la receta de datos de la otra sesión. (2) **Arquitectura** (§7.31,
  `scripts/arquitectura/`, `docs/uso/arquitectura.md`): backbones intercambiables (RegNetY 2D + GSF, X3D-M/L 3D de pytorchvideo) con la
  parte temporal y las cabezas de `challenge2`; sonda: X3D-M 1,4 s/clip y 7,6 GB, modelo completo 2,5 s/clip y 12 GB; `cola_arq.sh`
  entrena `ARQ_x3dm` (DDP, 5 épocas) y el control `ARQ_rny008i` (RegNetY de ImageNet, mismo entrenador), puntúa Middlesbrough,
  FOOTPASS val, Vandalia y La Roca y evalúa en CPU → `output/arquitectura/eval/`. Criterios escritos antes de lanzar. Trampas:
  `pytorchvideo` instalado a mano en el contenedor; la parte temporal de T-DEED pesa 40,6 M parámetros frente a 3-5 M del backbone.
- **2026-12-07 (madrugada)**: el usuario no anotará paradas ni fueras y descarta reglas de umbral fijo. Flujo de 4 agentes (CPU):
  `scripts/fase2/senales_tiro.py` (98 señales por candidato en los 4 partidos; cobertura 100 % de los tiros) y
  `scripts/fase2/decisor_tiro.py` (HGB y regresión logística, un partido fuera, umbral aprendido). §7.30: el decisor no gana al
  spotter (La Roca 7/10 al 15 % frente a 6/10 al 60 % de SHOT de producción con umbral aprendido); en Vandalia 2/10; solo
  spotters es la mejor ablación; audio y p_SHOT mandan. Los verificadores corrigieron el doble conteo gol+remate (cifras en
  eventos únicos), una fuga parcial en el modo dev y la ablación «sin pano1». Arreglado `ficha.rms_db` (ffmpeg sin `file=-`
  cacheaba un array vacío). Borrado un core dump de 7 GB en la raíz. Vía «señales del pipeline para tiros» cerrada con estos
  datos; palanca = spotter (cola_receta.sh pendiente de visto bueno).
- **2026-12-09**: el usuario pide ejecutar lo pendiente si las dos GPU están libres y funcionales. Estado encontrado: la cola de
  arquitectura del 06-12 murió a las 23:40 por la caída de la GPU 0 («Unknown Error»; CUDA no inicializaba en ningún contenedor hasta
  reiniciar el host; `ARQ_x3dm` sin checkpoint) y `cola_receta.sh` nunca se lanzó. Comprobado: CUDA multiplica en las dos GPU, ninguna cola
  viva. Cambios antes de lanzar: (1) `build_labels.py --anchors 7.30 --out <carpeta>` aplica las anclas por fuente medidas en la
  radiografía (FOOTPASS por clase: pase +0,09 en vez de +0,17, tiro −0,08, conducción +0,05, centro +0,07, cabezazo +0,04, banda +0,03,
  entrada/bloqueo +0,04; SoccerTrack +0,24 en vez de +0,15) → `datasets/spotter_tv/labels_anc/` con las 4 fuentes; `fase1_data.py` toma la
  carpeta de `SPOTTER_TV_LABELS` y `train_fase1.py` la deja en `args.json`. (2) `cola_receta.sh` reordenada (2.ª semilla y afinado limpio
  primero, luego las tres recetas) y con un noveno afinado `SNB_tv3_anc` (receta de `SNB_tv3`, anclas 7.30) que entrena mientras la GPU 1
  ya puntúa los modelos hechos; comparado con `SNB_tv3` y `SNB_tv3_s1` separa «ancla» de «ruido entre semillas» sin tocar la comparación
  de recetas (todas con las anclas 7.03). (3) `cola_0912.sh` encadena receta → `cola_arq.sh` → `cola_arq2.sh` y comprueba CUDA en las dos
  GPU antes de cada cola. Pruebas de humo superadas: receta limpia (`SoccerNetBall_test` + `challenge1`, checkpoint de 49 MB, 11,5 GB de
  VRAM) y `labels_anc` (desfases comprobados por clase). Lanzada a las 11:05; estimación ~17 h (receta) + 13 h (arquitectura) + 9 h
  (25 fps), hasta el 11-12 por la mañana. Resultados en `output/spotter_tv/eval/` y `output/arquitectura/eval/`; STATUS común en
  `output/spotter_tv/STATUS`. Pendiente al terminar: fichas 7.32 (receta y anclas: ganador con Middlesbrough ≥ 85,5, ¿entran las anclas?,
  mAP@1 del limpio en Stoke + Reading frente a 58,9) y 7.31 (X3D − control), y medir los tiros del ganador en Vandalia y La Roca.
- **2026-12-09**: balance en llano del estado amateur tras la semana (el afinado `SNB_tv3` gana al original en La Roca salvo en
  tiros, donde producción con umbral aprendido sigue siendo lo mejor; los juveniles no comparan limpio por su verdad sesgada;
  Vandalia es la cámara más difícil y el usuario acepta que sus tiros no condicionen el desarrollo). GPU: las dos responden
  tras la caída del 06-12 pero la cola de arquitectura (`cola_arq_1gpu.sh`) no está corriendo; nada lanzado. **Informe Word**
  pedido por el usuario con P / R / F1 y umbral de 6 spotters (T-DEED grande y pequeño, AdaSpot-b y -s, `SNB_tv3`, `SNB_pano1`)
  en 8 conjuntos (4 TV + 4 verdades amateur), sin inferencia nueva: `scripts/benchmark/informe_metricas_docx.py` lee las
  tablas de `output/radiografia/` y los `*_tv3.eval.json` de `output/eventos_amateur/` → `output/informes/informe_metricas_spotters_2026-12-09.docx`
  (python-docx instalado en el contenedor; sin LibreOffice ni node en host ni contenedor, así que no se renderizó a imagen).
- **2026-12-10 (noche) → 11** (rama `exp/eventos-amateur`; visto bueno del usuario para «toda la noche» de GPU): (1) `ARQ_x3dm25`
  (X3D-M con tallo a 25 fps, `cola_arq2.sh`, DDP 2 GPU, 22:48 → 03:06, 48 min/época, 13,7 GB; OOM del `ColorJitter` arreglado en
  `modelo.py`): mejor val en la época 1 y sobreajuste después; **en TV peor que a 12,5 fps** (63,5 / 70,7 frente a 67,2 / 74,2; control
  65,6 / 73,7) y mejor en amateur (49 / 53 frente a 46 / 45); la eval TV de la cola salió vacía (función antigua en la instancia en
  marcha) y se recalculó en CPU por la mañana. (2) Estudio de PAVE (informe arXiv 2606.28389, 2 páginas, sin código): TAAD → DST con
  transformer por tracklet, atención por jugador, fondo 0,05 y ensemble de 4 con fusión por eventos y filtro de acuerdo (+4,2 en val).
  Banco CPU en 5 tandas (`pave_ensemble*.sh`, `ensemble_eventos.py` con NMS suave vectorizado idéntico al de T-DEED): 24 ensembles y
  ablaciones en TV, **ninguno sale del ruido** (mejor 86,9 / 82,5; las 9 variantes coinciden en 44 706 de 88 542 grupos); heterogéneos
  con AdaSpot-b, producción, 200MF limpio y X3D-M tampoco (los miembros distintos son peores y bajan el F1). (3) Cola GPU de la mañana
  (`cola_pave.sh`, 04:37 → 09:03): `SNB_tv5_bg05` (fondo 0,05) pierde 1,1 en TV (85,2 / 81,2) pero da el mejor umbral trasladado
  Vandalia → La Roca (53 / 50 → 51 frente a 55 / 36 → 44 de `SNB_tv3`); ensembles hetC/hetD en amateur: F1 por partido igual (56-58 /
  52-54), umbral trasladado 49, tiro por máximo 8 / 11 al 31-50 % en La Roca y 4 / 12 en Vandalia. Fichas 7.31 y 7.33 cerradas (7.32 ya
  escrita), filas en §7, `pave_valoracion.md` §0 actualizado. Incidencias: `dx bash -c "cat > …"` sin `-i` deja ficheros vacíos (→
  `dxi`); OOM del jitter de color a 25 fps. GPU libres desde las 09:03. Lectura para el usuario, en llano: tres vías medidas (receta,
  arquitectura, PAVE) y ninguna supera a `SNB_tv3`; lo que ha servido (+16 FOOTPASS, +8 La Roca) no estaba en producción. **Decisión
  del usuario (11-12)**: cerrar la semana por escrito (fichas + informe Word), llevar `SNB_tv3` al pipeline con tiro al máximo de los
  dos modelos, y estudiar la homografía amateur y las velocidades de balón y jugadores en el frontend. Siguientes pasos en eventos
  propuestos: unión de tiros con `SNB_pano1` (CPU), cámara virtual sobre La Roca (1-2 h GPU), datos amateur desde el editor de
  eventos del backend; en TV solo quedaría preentrenar X3D-M en todo SN-BAS si el TFG lo pide.
- **2026-12-11 (tarde)**: el usuario pide «meterle caña» y el orden propuesto: (1) unión de tiros con `SNB_pano1` (CPU): no entra, a igual
  precisión no añade tiros en La Roca y en Vandalia cuesta 20 falsos (anexo en §7.33); (2) cámara virtual sobre La Roca: cerrada sin GPU al
  ver los fotogramas (las dos cámaras amateur ya siguen el balón con zoom y cambian de posición; §7.34 §1); (3) carril homografía +
  velocidades: medido que PnLCalib da el 6-10 % de fotogramas y que el 54 % de sus H «válidas» en La Roca son falsas sin que keypoints ni
  reproyección lo delaten; nuevos `core/camera_motion.py` (anclas fiables por coherencia con el tracking + propagación con el movimiento de
  cámara, validada: 1,3 m a 0-2 s, 2,3 m a 2-5 s; cobertura de La Roca 10 % → 34 % con 5 s) y `core/kinematics.py` (velocidad y distancia
  suavizadas; v máx por tracklet mediana 6-7 m/s; el balón no sale), integrados en `main.py` (`HomographyConfig.propagate`/`kinematics`),
  backend (`speed_mps`, estadísticas en `/tracklets`; 32 tests) y frontend (capas Speed y Minimap, panel con velocidad actual, distancia y
  medias/máximas sobre el tramo cargado; sin `tsc`/`vitest` por falta de node). Tests Python 66 en verde. Ficha 7.34. Las fichas 7.28-7.29
  describían mal las cámaras (La Roca no es fija ni alta; Vandalia no es una panorámica). Pendiente de decisión: partido de cámara fija
  para medir la calibración manual; clases centro y libre directo en el pipeline.
- **2026-12-12**: el informe de métricas del 09-12 no tenía `SNB_tv3` en Stoke + Reading ni en SoccerTrack v2 (la radiografía del 06-12
  usó allí `SNB_tv1`). Cachés de `SNB_tv3` en los 2 partidos de EFL test y las 4 partes de SoccerTrack (vista `vcam796vl1`), mismo comando
  que las de `SNB_tv1` (`scripts/spotter_tv/cola_tv3_test_st2.sh`, 2 GPU, 28 min); radiografía de `efl_test` y `st2` rehecha con la misma
  lista de modelos más `SNB_tv3` (las cifras de los demás no cambian; copia anterior en `output/radiografia/*_previo_1206`). F1 micro al
  umbral óptimo: EFL test 90,0 (producción 90,7; ninguno de los dos limpio) y SoccerTrack 70,0 (producción 68,4; tiro 49 frente a 23).
  Informe regenerado: `output/informes/informe_metricas_spotters_2026-12-12.docx`; nota en §7.30 §4b.
- **2026-12-12 → 14** (rama `exp/eventos-amateur`; visto bueno del usuario para la noche del sábado): estudio de entrenar
  AdaSpot (§7.35). Medido en CPU: `AdaSpot_big_tv1` ya no está ciego en amateur (La Roca válida 18 → 45). Cola
  `scripts/spotter_tv/cola_adaspot2.sh` (22:44 → 08:25): afinados -s, -b con `--radi 2` y -b + SoccerNet-v2 (mezcla footpass
  0,4 / snbas 0,25 / snv2 0,2 / soccertrack 0,15; opción nueva `--val-sources` en `train_adaspot.py` para validar sin SN-v2).
  Ninguno cumple el criterio: La Roca máx. 48 (con AdaBN) frente a 44 de `SNB_tv3`, Vandalia 53 frente a 56, TV a 5-14 puntos;
  `--radi 2` +1 F1 en TV, SN-v2 nada. Vía cerrada. Trampa de la primera versión de la cola: redirigir desde el host a
  `output/spotter_tv/` (de root) impide lanzar el comando; corregido escribiendo el registro dentro del contenedor.
