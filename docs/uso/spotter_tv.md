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
