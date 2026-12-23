#!/usr/bin/env bash
# Cola del 2026-12-14 (GPU aprobada por el usuario): SNB_tv3s = receta de SNB_tv3 con el lr arreglado (calentamiento y
# luego coseno, SequentialLR) y más épocas cortas con el mismo presupuesto: 8 épocas × 1000 clips = 8000 clips, como
# SNB_tv3 (2 × 4000); calentamiento 1 época (12,5 %), validación en cada época, TensorBoard en output/spotter_tv/tb/SNB_tv3s.
# Después puntúa Middlesbrough y FOOTPASS val y evalúa en CPU, como SNB_tv3L. Reanudable: salta lo hecho.
# Uso (host):  setsid nohup bash scripts/spotter_tv/cola_tv3s.sh > /dev/null 2>&1 < /dev/null &
set -u -o pipefail
cd "$(dirname "$0")/../.."
D=output/spotter_tv/cola_1214s; STATUS=output/spotter_tv/STATUS; EV=output/spotter_tv/eval
dx() { docker exec -w /app Sports-Classification "$@"; }
dxi() { docker exec -i -w /app Sports-Classification "$@"; }
st() { echo "$(date '+%F %T') [tv3s] $*" | dxi tee -a "$STATUS" >/dev/null; }
has() { dx test -s "${2%.*}.tdeed.$1.npz"; }
ready() { dx test -s "models/tdeed/$1/checkpoint_best.pt"; }
f1() { grep -E "$2\] mejor umbral" "$EV/$1.txt" 2>/dev/null | grep -oE "F1 [0-9.]+" | head -1 | cut -d' ' -f2; }
dx mkdir -p "$D/locks" "$EV"

MID="datasets/SoccerNet/england_efl/2019-2020/2019-10-01 - Middlesbrough - Preston North End/720p.mp4"
FOOTPASS=(datasets/SoccerNet/pcbas-2026/videos/game_18.mp4 datasets/SoccerNet/pcbas-2026/videos/game_24.mp4
          datasets/SoccerNet/pcbas-2026/videos/game_47.mp4)
M=SNB_tv3s

score() {  # score <gpu> <modelo> <vídeo>, con candado compartido entre GPU
  local key; has "$2" "$3" && return 0
  key=$(echo "$2|$3" | md5sum | cut -c1-12); dx mkdir "$D/locks/$key" 2>/dev/null || return 0
  st "GPU $1: puntuando $2: $3"
  dx env PYTHONPATH=/app TDEED_BATCH_SIZE=1 CUDA_VISIBLE_DEVICES="$1" python -m core.ball_spotting --source "$3" \
    --model "$2" 2>&1 | dxi tee -a "$D/gpu$1.log" >/dev/null && has "$2" "$3" || st "GPU $1: FALLÓ puntuar $2 $3"
}
eval_efl() {
  { echo "===== $1  $(date '+%F %T')"; echo "--- EFL val (Middlesbrough)"
    dx python -m scripts.benchmark.eval_bas --model "$1" --split val --metrics at1 tight
    dx python -m scripts.benchmark.eval_prf --model "$1" --dataset efl --split val
  } 2>&1 | dxi tee -a "$EV/$1.txt" >/dev/null; st "evaluado $1 (EFL val)"
}
eval_fp() {
  { echo "--- FOOTPASS val, pase alto fundido (mAP@1, tight)"
    dx python -m scripts.benchmark.eval_bas --model "$1" --dataset pcbas --metrics at1 tight --merge-high-pass
    dx python -m scripts.benchmark.eval_prf --model "$1" --dataset pcbas --tag val_merged
  } 2>&1 | dxi tee -a "$EV/$1.txt" >/dev/null; st "evaluado $1 (FOOTPASS val)"
}

# 1) entrenamiento, DDP
if ! ready $M; then
  st "INICIO $M (DDP 2 GPU; receta SNB_tv3; lr 1e-4 con SequentialLR; 8 épocas × 1000 clips; calentamiento 1; --eval-first)"
  dx bash -c "PYTHONPATH=/app torchrun --nproc_per_node=2 -m scripts.spotter_tv.train_fase1 $M \
    --sources snbas footpass soccertrack --mix footpass=0.5,snbas=0.33,soccertrack=0.17 --epochs 8 --clips-per-epoch 1000 \
    --warmup 1 --batch 4 --workers 6 --eval-first > output/spotter_tv/$M.log 2>&1"
  st "FIN $M rc=$?"
  ready $M || { st "sin checkpoint de $M: paro"; exit 1; }
fi

# 2) puntuar y evaluar
( score 0 $M "$MID"; grep -q "===== $M" "$EV/$M.txt" 2>/dev/null || eval_efl $M ) &
( for v in "${FOOTPASS[@]}"; do score 1 $M "$v"; done ) &
wait
for v in "${FOOTPASS[@]}"; do score 0 $M "$v"; done   # lo que quede (candados)
wait
grep -q "FOOTPASS val" "$EV/$M.txt" 2>/dev/null || eval_fp $M

st "FIN cola tv3s: $M FOOTPASS $(f1 $M pcbas/val_merged) / Middlesbrough $(f1 $M efl/val); SNB_tv3 $(f1 SNB_tv3 pcbas/val_merged) / $(f1 SNB_tv3 efl/val)"
