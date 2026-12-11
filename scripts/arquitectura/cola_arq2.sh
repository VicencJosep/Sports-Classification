#!/usr/bin/env bash
# Segunda cola de arquitectura (07-12): espera a que acabe `cola_arq.sh` y entrena la variante X3D-M con tallo a 25 fps
# (`x3d_m_25`: 200 fotogramas a paso 1 por clip, conv temporal del tallo con paso 2 → 100 tokens a 12,5 fps). Pregunta: ¿ver el
# movimiento entre fotogramas consecutivos (y no solo cada 2) mejora la evidencia por fotograma? Misma receta y criterios que §7.31.
# Antes mide VRAM con una prueba de humo; si pasa de 15 GB por GPU, no entrena y lo anota.
# Uso (host):  setsid nohup bash scripts/arquitectura/cola_arq2.sh > /dev/null 2>&1 < /dev/null &
set -u -o pipefail
cd "$(dirname "$0")/../.."
D=output/arquitectura; STATUS=output/spotter_tv/STATUS; EV=output/arquitectura/eval
dx() { docker exec -w /app Sports-Classification "$@"; }
dxi() { docker exec -i -w /app Sports-Classification "$@"; }
st() { echo "$(date '+%F %T') [arq2] $*" | dxi tee -a "$STATUS" >/dev/null; echo "$(date '+%F %T') $*" >> "$D/cola.log"; }
has() { dx test -s "${2%.*}.tdeed.$1.npz"; }
ready() { dx test -s "models/arquitectura/$1/checkpoint_best.pt"; }
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" | tr -d ' '; }
wait_free() { local g; while :; do local ok=1; for g in "$@"; do [ "$(gpu_used "$g")" -lt 600 ] || ok=0; done; [ $ok = 1 ] && return 0; sleep 120; done; }

MID="datasets/SoccerNet/england_efl/2019-2020/2019-10-01 - Middlesbrough - Preston North End/720p.mp4"
FOOTPASS=(datasets/SoccerNet/pcbas-2026/videos/game_18.mp4 datasets/SoccerNet/pcbas-2026/videos/game_24.mp4
          datasets/SoccerNet/pcbas-2026/videos/game_47.mp4)
VAND=backend/storage/videos/44ce7cc16ec49134/source.mp4; ROCA=backend/storage/videos/95cc859503cca46f/source.mp4
VAND_GT=backend/storage/outputs/3905c2d4ba0500a8/full/review/ground_truth_00m00-91m23.csv; VAND_SPAN="2762 5484"
ROCA_GT=backend/storage/outputs/1282a31e4856133b/full/review/ground_truth_00m00-107m26.csv; ROCA_SPAN="194 3193"

score() { local g=$1 m=$2; shift 2; local v todo=(); for v in "$@"; do has "$m" "$v" || todo+=("$v"); done; [ ${#todo[@]} = 0 ] && return 0
  wait_free "$g"; st "GPU $g: puntuando $m: ${todo[*]##*/}"
  dx env PYTHONPATH=/app CUDA_VISIBLE_DEVICES="$g" python -m scripts.arquitectura.puntuar --model "$m" --batch 1 --source "${todo[@]}" >> "$D/puntuar_$m.log" 2>&1 || st "GPU $g: FALLÓ puntuar $m"; }
eval_tv() { local m=$1
  { echo "===== $m  $(date '+%F %T')"; echo "--- EFL val (Middlesbrough)"
    dx python -m scripts.benchmark.eval_bas --model "$m" --split val --metrics at1 tight
    dx python -m scripts.benchmark.eval_prf --model "$m" --dataset efl --split val
    echo "--- FOOTPASS val, pase alto fundido (mAP@1, tight)"
    dx python -m scripts.benchmark.eval_bas --model "$m" --dataset pcbas --metrics at1 tight --merge-high-pass
    dx python -m scripts.benchmark.eval_prf --model "$m" --dataset pcbas --tag val_merged
    dx python -m scripts.benchmark.eval_prf --model "$m" --dataset pcbas --tag val_merged --cv-games
  } 2>&1 | dxi bash -c "cat > /app/$EV/$m.txt"; st "evaluado $m (TV) -> $EV/$m.txt"; }  # eval/ es de root: escribe desde el contenedor
eval_amateur() { local m=$1 M="$1 SNB_tv3 SoccerNetBall_challenge2"
  dx python -m scripts.benchmark.eval_gt_prf --gt $VAND_GT --video $VAND --models $M --span $VAND_SPAN --fps 29.97002997 --cv-minutes \
    --md-out "$EV/vandalia_$m.eval.md" --json-out "$EV/vandalia_$m.eval.json" > "$D/eval_vand_$m.log" 2>&1
  dx python -m scripts.benchmark.eval_gt_prf --gt $ROCA_GT --video $ROCA --models $M --span $ROCA_SPAN --fps 30 --cv-minutes \
    --threshold-from "$EV/vandalia_$m.eval.json" --md-out "$EV/la_roca_$m.eval.md" --json-out "$EV/la_roca_$m.eval.json" > "$D/eval_roca_$m.log" 2>&1
  st "evaluado $m (amateur) -> $EV/{vandalia,la_roca}_$m.eval.md"; }
pipeline() { local m=$1; ready "$m" || { st "$m sin checkpoint: no se puntúa"; return 1; }
  score 0 "$m" "$MID" "${FOOTPASS[0]}" & score 1 "$m" "${FOOTPASS[1]}" "${FOOTPASS[2]}" & wait
  eval_tv "$m" &
  score 0 "$m" "$VAND" & score 1 "$m" "$ROCA" & wait
  eval_amateur "$m"; wait; }

st "cola 2 lanzada: espera el FIN de cola_arq.sh y entrena ARQ_x3dm25 (tallo a 25 fps)"
until grep -q "FIN de la cola de arquitectura" "$D/cola.log"; do sleep 300; done
wait_free 0 1
N=ARQ_x3dm25
if ! ready "$N"; then
  st "humo $N (GPU 0, 40 clips): VRAM y s/clip"
  dx bash -c "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=/app python -m scripts.arquitectura.entrenar humo_x3dm25 --arch x3d_m_25 --smoke --gpus 0 --workers 4 > $D/humo_x3dm25.log 2>&1"
  VR=$(grep -o "VRAM pico [0-9.]*" "$D/humo_x3dm25.log" | tail -1 | grep -o "[0-9.]*$")
  st "humo $N: VRAM pico ${VR:-?} GB"
  if [ -z "$VR" ] || awk -v v="$VR" 'BEGIN{exit !(v > 15)}'; then st "$N no cabe o falló el humo: no se entrena"; exit 0; fi
  wait_free 0 1
  st "INICIO $N (DDP 2 GPU; x3d_m_25; misma receta que ARQ_x3dm; lr 2e-4 / 1e-4)"
  dx bash -c "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=/app torchrun --nproc_per_node=2 -m scripts.arquitectura.entrenar $N --arch x3d_m_25 \
    --epochs 5 --clips-per-epoch 4000 --batch 4 --per-step 1 --workers 6 --lr 2e-4 --eval-first --resume > $D/$N.log 2>&1"
  st "FIN $N rc=$?"
fi
pipeline "$N"
st "FIN de la cola 2 de arquitectura"
