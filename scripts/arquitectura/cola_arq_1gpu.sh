#!/usr/bin/env bash
# Cola de arquitectura en UNA GPU (tras el fallo de la GPU 0 el 06-12 a las 23:40: «unspecified launch failure» en el clip 3400 de
# la época 0 de ARQ_x3dm; nvidia-smi deja de ver la GPU 0 y CUDA no inicializa en el contenedor hasta un reset del driver o un
# reinicio). Espera a que CUDA funcione, elige la GPU (variable GPU, por defecto la primera que responda) y encadena:
#   ARQ_x3dm (X3D-M, 5 épocas, reanudable, 2 reintentos) → puntuar Middlesbrough, FOOTPASS val, Vandalia, La Roca → evaluar (CPU)
#   ARQ_rny008i (control RegNetY-800MF ImageNet) → ídem;  ARQ_x3dm25 (tallo a 25 fps; antes humo de VRAM) → ídem.
# En una GPU: ~1,35 s/clip → 5 épocas ≈ 7,5 h por modelo. Reanudable: salta lo hecho. Misma receta y criterios que §7.31.
# Uso (host):  setsid nohup bash scripts/arquitectura/cola_arq_1gpu.sh > /dev/null 2>&1 < /dev/null &
set -u -o pipefail
cd "$(dirname "$0")/../.."
D=output/arquitectura; STATUS=output/spotter_tv/STATUS; EV=output/arquitectura/eval
dx() { docker exec -w /app Sports-Classification "$@"; }
dxi() { docker exec -i -w /app Sports-Classification "$@"; }
st() { echo "$(date '+%F %T') [arq1] $*" | dxi tee -a "$STATUS" >/dev/null; echo "$(date '+%F %T') $*" >> "$D/cola.log"; }
has() { dx test -s "${2%.*}.tdeed.$1.npz"; }
ready() { dx test -s "models/arquitectura/$1/checkpoint_best.pt"; }
cuda_ok() { dx env CUDA_VISIBLE_DEVICES="$1" python -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda()" >/dev/null 2>&1; }
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+$' || echo 99999; }
pick_gpu() {  # espera a que alguna GPU responda y esté libre; devuelve su índice
  local g; while :; do for g in ${GPU:-0 1}; do if [ "$(gpu_used "$g")" -lt 600 ] && cuda_ok "$g"; then echo "$g"; return 0; fi; done; sleep 120; done; }
wait_free() { while [ "$(gpu_used "$1")" -ge 600 ]; do sleep 120; done; }

MID="datasets/SoccerNet/england_efl/2019-2020/2019-10-01 - Middlesbrough - Preston North End/720p.mp4"
FOOTPASS=(datasets/SoccerNet/pcbas-2026/videos/game_18.mp4 datasets/SoccerNet/pcbas-2026/videos/game_24.mp4
          datasets/SoccerNet/pcbas-2026/videos/game_47.mp4)
VAND=backend/storage/videos/44ce7cc16ec49134/source.mp4; ROCA=backend/storage/videos/95cc859503cca46f/source.mp4
VAND_GT=backend/storage/outputs/3905c2d4ba0500a8/full/review/ground_truth_00m00-91m23.csv; VAND_SPAN="2762 5484"
ROCA_GT=backend/storage/outputs/1282a31e4856133b/full/review/ground_truth_00m00-107m26.csv; ROCA_SPAN="194 3193"

train() {  # train <nombre> <arch> [extra...]: una GPU, reanudable, hasta 3 intentos
  local n=$1 arch=$2 g try rc; shift 2
  ready "$n" && { st "$n ya entrenado"; return 0; }
  for try in 1 2 3; do
    g=$(pick_gpu)
    st "INICIO $n intento $try (GPU $g; $arch; footpass 0,5 / snbas 0,33 / soccertrack 0,17; 5 épocas × 4000; lr 2e-4 / 1e-4; $*)"
    dx bash -c "PYTHONPATH=/app CUDA_VISIBLE_DEVICES=$g python -m scripts.arquitectura.entrenar $n --arch $arch --gpus 0 \
      --epochs 5 --clips-per-epoch 4000 --batch 4 --per-step 1 --workers 6 --lr 2e-4 --eval-first --resume $* >> $D/$n.log 2>&1"; rc=$?
    st "FIN $n intento $try rc=$rc"
    ready "$n" && grep -q "^FIN: mejor" "$D/$n.log" && return 0
    sleep 300
  done
  return 1
}
score() {  # score <modelo> <vídeo...>  (una GPU, la que responda)
  local m=$1; shift; local v todo=() g
  for v in "$@"; do has "$m" "$v" || todo+=("$v"); done
  [ ${#todo[@]} = 0 ] && return 0
  g=$(pick_gpu); st "GPU $g: puntuando $m: ${todo[*]##*/}"
  dx env PYTHONPATH=/app CUDA_VISIBLE_DEVICES="$g" python -m scripts.arquitectura.puntuar --model "$m" --batch 2 --source "${todo[@]}" \
    >> "$D/puntuar_$m.log" 2>&1 || st "GPU $g: FALLÓ puntuar $m"
}
eval_tv() { local m=$1
  { echo "===== $m  $(date '+%F %T')"; echo "--- EFL val (Middlesbrough)"
    dx python -m scripts.benchmark.eval_bas --model "$m" --split val --metrics at1 tight
    dx python -m scripts.benchmark.eval_prf --model "$m" --dataset efl --split val
    echo "--- FOOTPASS val, pase alto fundido (mAP@1, tight)"
    dx python -m scripts.benchmark.eval_bas --model "$m" --dataset pcbas --metrics at1 tight --merge-high-pass
    dx python -m scripts.benchmark.eval_prf --model "$m" --dataset pcbas --tag val_merged
    dx python -m scripts.benchmark.eval_prf --model "$m" --dataset pcbas --tag val_merged --cv-games
    echo "--- radiografía"
    dx env PYTHONPATH=/app python -m scripts.benchmark.radiografia --dataset efl_val --models "$m" SNB_tv3 --out "/app/output/radiografia/arq_${m}_efl_val"
    dx env PYTHONPATH=/app python -m scripts.benchmark.radiografia --dataset pcbas --models "$m" SNB_tv3 --out "/app/output/radiografia/arq_${m}_pcbas"
  } > "$EV/$m.txt" 2>&1; st "evaluado $m (TV) -> $EV/$m.txt"; }
eval_amateur() { local m=$1 M="$1 SNB_tv3 SoccerNetBall_challenge2"
  dx python -m scripts.benchmark.eval_gt_prf --gt $VAND_GT --video $VAND --models $M --span $VAND_SPAN --fps 29.97002997 --cv-minutes \
    --md-out "$EV/vandalia_$m.eval.md" --json-out "$EV/vandalia_$m.eval.json" > "$D/eval_vand_$m.log" 2>&1
  dx python -m scripts.benchmark.eval_gt_prf --gt $ROCA_GT --video $ROCA --models $M --span $ROCA_SPAN --fps 30 --cv-minutes \
    --threshold-from "$EV/vandalia_$m.eval.json" --md-out "$EV/la_roca_$m.eval.md" --json-out "$EV/la_roca_$m.eval.json" > "$D/eval_roca_$m.log" 2>&1
  st "evaluado $m (amateur) -> $EV/{vandalia,la_roca}_$m.eval.md"; }
pipeline() { local m=$1; ready "$m" || { st "$m sin checkpoint: no se puntúa"; return 1; }
  score "$m" "$MID" "${FOOTPASS[@]}"; eval_tv "$m" &
  score "$m" "$VAND" "$ROCA"; eval_amateur "$m"; wait; }

st "cola de UNA GPU lanzada: espera a que CUDA responda (GPU 0 caída a las 23:40) y encadena ARQ_x3dm → ARQ_rny008i → ARQ_x3dm25"
g=$(pick_gpu); st "CUDA responde en la GPU $g"
train ARQ_x3dm x3d_m && pipeline ARQ_x3dm
train ARQ_rny008i rny008_gsf && pipeline ARQ_rny008i
if ! ready ARQ_x3dm25; then
  g=$(pick_gpu); st "humo ARQ_x3dm25 (GPU $g, 40 clips): VRAM"
  dx bash -c "PYTHONPATH=/app CUDA_VISIBLE_DEVICES=$g python -m scripts.arquitectura.entrenar humo_x3dm25 --arch x3d_m_25 --smoke --gpus 0 --workers 4 > $D/humo_x3dm25.log 2>&1"
  VR=$(grep -o "VRAM pico [0-9.]*" "$D/humo_x3dm25.log" | tail -1 | grep -o "[0-9.]*$"); st "humo ARQ_x3dm25: VRAM pico ${VR:-?} GB"
  if [ -z "$VR" ] || awk -v v="$VR" 'BEGIN{exit !(v > 15)}'; then st "ARQ_x3dm25 no cabe o falló el humo: no se entrena"; exit 0; fi
fi
train ARQ_x3dm25 x3d_m_25 && pipeline ARQ_x3dm25
st "FIN de la cola de una GPU"
