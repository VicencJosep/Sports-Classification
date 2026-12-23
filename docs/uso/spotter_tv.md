# Fase 1: etiquetas unificadas y afinado de T-DEED (`scripts/spotter_tv/`)

Detector de «aquí hay una acción» de la hoja de ruta §0, afinado con los cuatro datasets de TV y panorámica que hay en
disco. Cifras y decisiones en `docs/comparativa_benchmark.md` (§7.24 y siguientes).

## Etiquetas unificadas: `build_labels.py`

```bash
docker exec -w /app Sports-Classification python -m scripts.spotter_tv.build_labels [--sources snbas snv2 footpass soccertrack]
```

Escribe `datasets/spotter_tv/labels/<fuente>/<partido>.json` y `output/spotter_tv/etiquetas_resumen.md`. Vocabulario: las
12 acciones de SN-BAS. Cada evento lleva un conjunto de objetivos (`targets`, p. ej. el «pass» de FOOTPASS es
`{PASS, HIGH PASS}`), un peso, y cada fuente declara sus clases `complete` (las que anota todas): **cada dataset solo
enseña lo que anota**. Los eventos de SoccerNet-v2 conservan `sn_label` para la cabeza de 17 eventos y traen zonas
`ignore` (acciones fuera de plano). Mapeos y desfases en la docstring del script. Particiones: `docs/particion_datasets.md`.
`--anchors 7.30 --out datasets/spotter_tv/labels_anc` (09-12) escribe otra copia con las anclas por fuente **medidas** en §7.30
(pase de FOOTPASS +0,09 y no +0,17, tiro −0,08, SoccerTrack +0,24; `ANCHORS` en el script); el entrenador la usa con
`SPOTTER_TV_LABELS=/app/datasets/spotter_tv/labels_anc` y lo deja en `args.json` (`SNB_tv3_anc`).

## Entrenador: `train_fase1.py`

```bash
# dos GPU (DDP); ~0,6 s por clip, 4000 clips/época ≈ 40 min; 12 GB de VRAM por GPU
docker exec -d -w /app Sports-Classification bash -c 'PYTHONPATH=/app torchrun --nproc_per_node=2 -m scripts.spotter_tv.train_fase1 SNB_tv1 \
    --epochs 12 --clips-per-epoch 4000 --batch 4 --workers 6 > output/spotter_tv/SNB_tv1.log 2>&1'
# una GPU y prueba de humo (40 clips, 1 época)
docker exec -w /app Sports-Classification python -m scripts.spotter_tv.train_fase1 humo --smoke --gpus 0
```

- Parte de `SoccerNetBall_challenge2` (doble cabeza BAS 12 + SoccerNet 17) y lee los clips **del vídeo al vuelo con
  PyAV** (sin frames en disco). Clip = 100 frames a paso 2, 796x448, como el modelo base.
- `--init` y `--config` (06-12): checkpoint y arquitectura de partida; por defecto `SoccerNetBall_challenge2` (RegNetY-800MF). Para un
  afinado limpio en Stoke y Reading, `--init models/tdeed/SoccerNetBall_test/checkpoint_best.pt --config SoccerNetBall_challenge1`
  (RegNetY-200MF, mismas cabezas). La inferencia (`core/ball_spotting.py`) lee `config` del `args.json` del modelo.
- `--mix footpass=0.5,snbas=0.33,soccertrack=0.17` fija la proporción de clips por fuente (**sin `snv2`**: `challenge2` ya
  vio esos clips en su preentrenamiento y la ablación de §7.25 no mide ganancia; la cabeza de 17 eventos de SoccerNet-v2 no
  se entrena y el pipeline debe tomarla siempre de `challenge2`); `--p-event 0.6` la
  fracción centrada en un evento (elegido con peso ∝ peso / √frecuencia de su clase).
- Pérdida de conjunto en la cabeza BAS (`−log Σ_{c∈targets} p_c`; sin evento, `−log(p_fondo + Σ clases no completas)`),
  CE en la cabeza SoccerNet solo con clips de SN-v2, MSE del desplazamiento. Checkpointing de gradiente en el backbone
  (sin él, 18,7 GB por clip: no cabe en 16 GB). `--freeze-backbone` para entrenar solo la rama temporal y las cabezas.
- Validación por época sobre clips fijos de las particiones «valid» (pérdida = criterio del mejor; recall@0,5 a ±4 frames
  por clase, orientativo). La mAP sobre vídeo entero se mide después con `core.ball_spotting --model SNB_tv1` y los
  evaluadores de `scripts/benchmark/`.
- Salida: `models/tdeed/<NOMBRE>/{checkpoint_best.pt,last.pt,hist.json,args.json}`. `--resume` continúa desde `last.pt`.
  El nombre tiene que estar en `_CONFIG_OF` de `core/ball_spotting.py` para usarlo en el pipeline (`SNB_tv1` ya lo está).

### Opciones del 15-12 (§7.38: tipo y confianza de las clases raras)

Todas apagadas por defecto; sin ellas el cálculo es idéntico al de antes (comprobado en CPU: mismos clips, objetivos y
pérdidas que la versión anterior). Se combinan entre sí.

| Opción | Qué hace |
|---|---|
| `--class-weights sqrt\|inv` | Peso por clase en los fotogramas con evento de la cabeza BAS ∝ (1/f)^½ o ^1, con f = frecuencia de los positivos tal como los sortea la mezcla (`ClipSampler.positive_freq`, 4000 clips sin leer vídeo, 3 s); media 1 sobre los positivos, tope 10. Con `labels_r23`, `sqrt` da pase 0,66, conducción 0,62, centro 2,0, tiro 2,35, bloqueo 3,3, entrada 4,1, libre 5,5, gol 10. La validación sigue sin pesos (pérdida comparable). |
| `--zoom-aug P,MIN,MAX` | Con probabilidad P, encuadre de escala uniforme en [MIN, MAX] igual para todo el clip: < 1 recorta del fotograma original (plano más cerrado), > 1 reduce y rellena con el color medio (borde artificial: mejor MAX ≤ 1). Solo entrenamiento. |
| `--cam-aug P` | (21-12, §7.45) Con probabilidad P, el clip se degrada como una cámara amateur medida (1080p a 2,4-9 Mb/s): pérdida de detalle (reducir a 0,4-0,8 del tamaño y volver a ampliar), JPEG de calidad 25-60 en la mitad de los casos, gamma 0,7-1,4 y saturación 0,6-1,2; mismos parámetros en todo el clip, sin tocar la geometría ni las etiquetas (`fase1_data.cam_degrade`). 0,4 s de CPU por clip. Combinable con `--zoom-aug`. Solo entrenamiento. |
| `--hier-aux W` | Cabeza lineal auxiliar por familias (pase/pase alto/centro; tiro/bloqueo; conducción/entrada; cabezazo; banda/libre/fuera; gol) sobre los rasgos de la rama temporal, pérdida de conjunto ×W. No va en `checkpoint_best.pt`/`last.pt` (la inferencia no cambia), sino en `hier_aux_{best,last}.pt`. |
| `--ema D` | Media móvil de los pesos (decaimiento min(D, (1+t)/(10+t))). Se valida cada época (+1,3 min) y se guarda como otro modelo: `models/tdeed/<NOMBRE>_ema/` (`--model <NOMBRE>_ema` en `core.ball_spotting`). |
| `--size WxH` | Resolución de entrada; RegNetY + GSF acaban en pooling global, así que los pesos valen a cualquier tamaño. Queda en `args.json` y `core/ball_spotting.py` infiere a ese tamaño (sin `size`, 796x448). |
| `--config SoccerNetBall_challenge2_c50` (o `_c40`) | Clip de 50 (40) frames = 4 s (3,2 s): única forma de que quepa una resolución mayor. Al partir de challenge2 se interpola la codificación posicional temporal (100 → 50); la inferencia lee `clip_len` de la config. |

VRAM y tiempo: el pico de 12,1 GB de SNB_tv3s (796x448, 100 frames, checkpointing) es una cota alta, porque SNB_tv1b,
con el backbone congelado y sin guardar activaciones, marcaba lo mismo (12,4): lo infla la búsqueda de `cudnn.benchmark`.
Por eso `--smoke` ahora reinicia el pico tras los dos primeros clips. Con la cota (memoria y cómputo ∝ píxeles × frames):

| Entrada | Píxeles | VRAM 100 frames | Clip que cabe en 16 GB | s/clip con 2 GPU (hoy 0,58) |
|---|---|---|---|---|
| 796x448 | ×1 | 12,1 GB | 100 | 0,58 |
| 960x540 | ×1,45 | 17,6 | 64 | 0,54 |
| 1120x630 | ×1,98 | 24 | 50 (12 GB) | 0,57 |
| 1280x720 | ×2,58 | 31 | 40 (12,5 GB) | 0,60 |

El humo dice cuál es de verdad: si 1120x630 con 100 frames baja de ~15 GB estables, se queda el clip de 8 s. Con clip de
50 frames, cada clip ve la mitad: para ver los mismos fotogramas, `--clips-per-epoch 2000` (≈ 20 min por época). Medir
siempre el control con la misma longitud de clip a 796x448 (`--config SoccerNetBall_challenge2_c50` sin `--size`); si no,
se mezclan resolución y contexto. Puntuar a 1120x630 cuesta ~2 veces lo de ahora.

```bash
# humo en una GPU (con la GPU libre), etiquetas r23; mirar «VRAM» y «s/clip» de la última línea
docker exec -w /app Sports-Classification bash -c 'SPOTTER_TV_LABELS=/app/datasets/spotter_tv/labels_r23 PYTHONPATH=/app \
    python -m scripts.spotter_tv.train_fase1 humo_cw --smoke --gpus 0 --class-weights sqrt > output/spotter_tv/humo_cw.log 2>&1'
# afinado: receta de SNB_tv3s + la opción
docker exec -d -w /app Sports-Classification bash -c 'SPOTTER_TV_LABELS=/app/datasets/spotter_tv/labels_r23 PYTHONPATH=/app \
    torchrun --nproc_per_node=2 -m scripts.spotter_tv.train_fase1 SNB_r23_cw --sources snbas footpass soccertrack \
    --mix footpass=0.5,snbas=0.33,soccertrack=0.17 --epochs 8 --clips-per-epoch 1000 --warmup 1 --batch 4 --workers 6 \
    --eval-first --seed 0 --class-weights sqrt > output/spotter_tv/SNB_r23_cw.log 2>&1'
```

## Entrenador de AdaSpot: `train_adaspot.py`

```bash
# humo (VRAM y s/clip) en una GPU; afinado con las dos GPU
docker exec -w /app Sports-Classification env PYTHONPATH=/app python -m scripts.spotter_tv.train_adaspot humo --smoke --gpus 0 --per-step 1
docker exec -d -w /app Sports-Classification bash -c 'PYTHONPATH=/app torchrun --nproc_per_node=2 -m scripts.spotter_tv.train_adaspot SoccerNetBall_big_tv1 \
    --epochs 6 --clips-per-epoch 4000 --batch 4 --per-step 2 --workers 6 --eval-first > output/spotter_tv/SoccerNetBall_big_tv1.log 2>&1'
```

- Misma receta de datos que `train_fase1.py` (módulo compartido `fase1_data.py`: clips al vuelo, corpus, muestreo por fuente,
  pérdida de conjunto), sobre `SoccerNetBall_big` (o `--base SoccerNetBall_small`). Entrena las tres cabezas de AdaSpot
  (final, alta y baja resolución; media de las tres pérdidas, como su `epoch()`), con **un solo fotograma positivo por
  evento** (`--radi 0`, como en su entrenamiento) y sus 10 clases (SN-BAS sin libre directo ni gol, que no dan gradiente).
  El selector de RoI no tiene gradiente. bfloat16 sin GradScaler.
- Salida: `models/adaspot/weights/<NOMBRE>-1/{checkpoint_best.pt,last.pt,hist.json,args.json}` y copia de la config base en
  `models/adaspot/repo/config/SoccerNetBall/<NOMBRE>.json`; con eso `adaspot_scores.py --model <NOMBRE>` lo puntúa y escribe
  la caché `AdaSpot_<sufijo>` (p. ej. `SoccerNetBall_big_tv1` → `AdaSpot_big_tv1`).
- Cola del 09-12 (`scripts/spotter_tv/cola_0912.sh`): encadena `cola_receta.sh` (tres recetas × 2 semillas, `SNB_tv3_s1`, `SNB_tv4_clean` y `SNB_tv3_anc`; puntúa Middlesbrough y FOOTPASS val, el limpio también Stoke y Reading, y evalúa en CPU) → `scripts/arquitectura/cola_arq.sh` → `cola_arq2.sh`, comprobando CUDA en las dos GPU antes de cada cola. Reanudable; cómo pararla, en su cabecera.
- Cola de la noche del 04-12 (humo → afinado → Middlesbrough y FOOTPASS val): `scripts/spotter_tv/cola_adaspot.sh`. Su
  límite «no empezar puntuaciones después de las 07:45» se calcula al arrancar (`tomorrow 07:45`); si se encadena desde
  otra cola, pásale el instante absoluto en el entorno: `FIN=$(date -d '2026-12-05 07:45' +%s) bash ...`. Ejemplo de
  encadenado (esperar a `cola_tv3L.sh`, inferencia amateur de un modelo, evaluación en CPU y después AdaSpot):
  `output/eventos_amateur/run_amateur_tv3L.sh`.

## Comparar iteraciones: `evaluar_iteracion.py` (CPU)

```bash
docker exec -w /app Sports-Classification bash -c 'PYTHONPATH=/app CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 \
  python -m scripts.spotter_tv.evaluar_iteracion SNB_tv3 --grupo r23=SNB_r23_s0,SNB_r23_s1 --grupo base=SNB_tv3s,SNB_tv3s_s1 --titulo "Ronda 1"'
```

Vara de medir única sobre las cachés ya puntuadas (protocolo de `radiografia.py`, sin tocarlo): Middlesbrough (F1 y macro
al umbral global, mAP@1 y tight de 10 clases), FOOTPASS val (F1 con todo, sin G2 y solo con cajas; macro 8 y 6 clases y
clases raras con el umbral por clase elegido en los otros partidos; cinco cajas relativas de los G1), Vandalia y La Roca
con la verdad limpia y el protocolo (v) (F1 y tiros con el umbral propio y con el del otro partido). Una fila por modelo
y, por grupo de semillas, la media y la diferencia máx − mín. Añade la tabla con fecha a `output/spotter_tv/iteraciones.md`
y el detalle a `output/spotter_tv/iteraciones/<fecha>.json` (incluye la variante neutra (v_n), la justa para modelos que no
entraron en la auditoría amateur). Salta con aviso los bloques sin caché; guarda cada modelo en `iteraciones/_cache/` y
lo reutiliza (`--rehacer` recalcula). Coste: ~1,5 min por modelo nuevo (1 min las cinco cajas de FOOTPASS; el mAP usa el
NMS suave rápido de `eval_gt_prf`, con la misma salida que el de T-DEED, que tardaba 4-10 min). La cola solo puntúa: las
cachés de Vandalia y La Roca tienen que existir para el bloque amateur.

## Curvas: `tensorboard_hist.py`

```bash
docker exec -d -w /app Sports-Classification bash -c 'PYTHONPATH=/app python -m scripts.spotter_tv.tensorboard_hist --runs SNB_tv1 --watch'
docker exec -d -w /app Sports-Classification tensorboard --logdir output/spotter_tv/tb --port 6006 --bind_all
```

Convierte `hist.json` y el log del entrenamiento en escalares de TensorBoard (`output/spotter_tv/tb/<run>/`) cada 5 min:
pérdida de entrenamiento cada 100 clips, pérdidas de validación, recall@0,5 por clase y lr por época. El contenedor va con
red de host: http://localhost:6006 en el servidor (desde fuera, túnel `ssh -L 6006:localhost:6006` o el reenvío de puertos
de VS Code).

Trampas: los repos de T-DEED y AdaSpot tienen paquetes `model`/`util` homónimos y no pueden convivir en `sys.path`
(por eso los datos están en `fase1_data.py`, sin importar ninguno). DataParallel da un acceso ilegal a memoria en el módulo GSF del backbone (usar DDP); decord tarda 28 s en abrir
cada mkv (usar PyAV); el disco de datos es mecánico, no descargar mientras se entrena. El desplazamiento sigue la convención de T-DEED (`fotograma − evento`; el post-proceso mueve `t → t − displ`):
con el signo contrario (hasta el 04-12) el afinado hundía el F1 a ±0,5 s. Antes de afinar, mirar la pérdida del checkpoint sin tocar
(`--eval-first`): si un término es alto en datos que el modelo domina, la etiqueta está mal.

## En el pipeline

`SNB_tv3` es el modelo de acciones de producción desde el 2026-12-11 (`config.BallSpottingConfig.model_name`); la cabeza
SoccerNet-v2 y el máximo del tiro siguen saliendo de `challenge2` (`event_model_name`, `max_merge_labels`). Para poner
otro afinado en producción: (1) su nombre en `_CONFIG_OF` de `core/ball_spotting.py` (o un `args.json` con `config`),
(2) `model_name` en `config.py`, (3) medirlo antes con el protocolo de §7.26 (Vandalia ajusta, La Roca evalúa). La caché
fundida `<vídeo>.tdeed.<model_name>+<event_model_name>.npz` se rehace sola al cambiar los nombres; las de cada modelo se
reutilizan. Detalle en `docs/uso/ball_spotting_tdeed.md`.
