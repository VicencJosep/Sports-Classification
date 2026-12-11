# Experimentos de arquitectura del spotter (`scripts/arquitectura/`)

Sesión «arquitectura» (desde el 2026-12-06): cambiar el **backbone** de T-DEED manteniendo su parte temporal (codificación +
encoder-decoder SGP-Mixer + cabezas BAS 12 / SoccerNet 17 / desplazamiento) y la receta de datos de la fase 1
(`scripts/spotter_tv/fase1_data.py`). Cifras y criterios en `docs/comparativa_benchmark.md` (§7.30 radiografía, §7.31 X3D).
Corre en paralelo con la sesión de la receta de datos (`scripts/spotter_tv/cola_receta.sh`): las colas esperan a que las GPU
estén libres y escriben en `output/spotter_tv/STATUS` con la etiqueta `[arq]`.

## Ficheros

| Fichero | Qué hace |
|---|---|
| `backbones.py` | Backbones con salida (B, T, d) y la misma T: `rny008_gsf` (producción), `rny016_gsf`, `rny032_gsf` (timm + GSF de T-DEED) y `x3d_m` / `x3d_l` (pytorchvideo, Kinetics-400; pesos en `models/x3d/`). Variantes `x3d_m_25` / `x3d_l_25`: el clip trae 200 fotogramas a paso 1 y la conv temporal del tallo lleva paso 2, así que el tallo ve 25 fps y el resto (y los 100 tokens) sigue a 12,5 fps; `entrenar.py` y `puntuar.py` leen los fotogramas densos solos (`FRAMES_PER_TOKEN`). `--probe` mide VRAM y s/clip |
| `modelo.py` | `SpotterArq`: backbone → proyección lineal a 768 → T-DEED temporal y cabezas; `init_from_tdeed` carga la parte temporal de `challenge2` |
| `entrenar.py` | Mismo entrenador que `train_fase1.py` (clips al vuelo, pérdida de conjunto, DDP) con `--arch`; dos lr (backbone + proyección / parte de T-DEED, por defecto lr y lr/2); salida `models/arquitectura/<NOMBRE>/` |
| `puntuar.py` | Caché `<vídeo>.tdeed.<NOMBRE>.npz` con el formato de `core/ball_spotting.py` (ventanas con solape 75 %, recolocación por desplazamiento) para `eval_bas`, `eval_prf`, `eval_gt_prf` y `radiografia` |
| `cola_arq.sh` | Cola de la noche: entrena, puntúa Middlesbrough + FOOTPASS val + Vandalia + La Roca y evalúa en CPU → `output/arquitectura/eval/` |

```bash
# sonda (una GPU libre)
docker exec -w /app Sports-Classification env PYTHONPATH=/app python -m scripts.arquitectura.backbones --probe x3d_m rny032_gsf
# humo (40 clips) y entrenamiento con las dos GPU
docker exec -w /app Sports-Classification env PYTHONPATH=/app python -m scripts.arquitectura.entrenar humo --arch x3d_m --smoke --gpus 0
docker exec -d -w /app Sports-Classification bash -c 'PYTHONPATH=/app torchrun --nproc_per_node=2 -m scripts.arquitectura.entrenar ARQ_x3dm --arch x3d_m \
    --epochs 5 --clips-per-epoch 4000 --batch 4 --per-step 1 --workers 6 --lr 2e-4 --eval-first > output/arquitectura/ARQ_x3dm.log 2>&1'
# puntuar y evaluar como cualquier otro modelo
docker exec -w /app Sports-Classification env PYTHONPATH=/app CUDA_VISIBLE_DEVICES=0 python -m scripts.arquitectura.puntuar --model ARQ_x3dm --source "<vídeo>.mp4"
docker exec -w /app Sports-Classification python -m scripts.benchmark.eval_prf --model ARQ_x3dm --dataset pcbas --tag val_merged
```

## Medidas de la sonda (06-12, clip de 100 × 448 × 796, fwd + bwd con checkpointing, una 5060 Ti)

| Backbone | Parámetros | d | s/clip | VRAM |
|---|---|---|---|---|
| `x3d_m` (Kinetics) | 3,0 M | 2048 (proyección de la cabeza) | 1,41 | 7,6 GB |
| `rny008_gsf` (producción) | 5,5 M | 768 | 1,09 | 7,0 GB |
| `rny032_gsf` | 18,0 M | 1512 | 3,09 | 8,2 GB |

Modelo completo X3D-M (humo, 1 GPU, 4 workers): 2,5 s/clip, 12,0 GB. La parte temporal de T-DEED pesa 40,6 M parámetros frente a
3-5 M del backbone. Inferencia X3D-M: 0,26 s/clip (lote 2, 8,6 GB) ≈ 13 min por partido.

## Trampas

- `output/` lo crea el contenedor como root: escribir los ficheros nuevos desde dentro (`docker exec -i ... tee`).
- `pytorchvideo` se instaló en el contenedor a mano (`pip install pytorchvideo fvcore iopath`); no está en `requirements.txt`
  hasta que el experimento se quede. Su módulo `transforms` no importa con torchvision ≥ 0.17; `models` sí.
- X3D espera normalización 0,45 / 0,225 (Kinetics), no la de ImageNet: `backbones.py` lleva la media y desviación de cada backbone.
- `core/ball_spotting.py` no construye estas arquitecturas: los modelos viven en `models/arquitectura/` y se puntúan con `puntuar.py`.
