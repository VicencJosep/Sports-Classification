#!/usr/bin/env bash
# Cola del 2026-12-04 (día; GPU aprobada por el usuario): 1) SNB_tv3L = receta de SNB_tv3 con 6 épocas, DDP en las dos GPU
# (~4 h); 2) puntuar SNB_tv3L en Middlesbrough y FOOTPASS val (repartido) y evaluar en CPU; 3) elegir el ganador entre
# SNB_tv3 y SNB_tv3L (mayor F1 en FOOTPASS val con Middlesbrough ≥ 85,5 = producción − 2) y 4) puntuarlo en los 48 partidos
# de FOOTPASS train con las dos GPU (umbrales por clase de train y decisor encima). Reanudable: salta lo hecho.
# Uso (host):  setsid nohup bash scripts/spotter_tv/cola_tv3L.sh > /dev/null 2>&1 < /dev/null &
set -u -o pipefail
cd "$(dirname "$0")/../.."
D=output/spotter_tv/cola_1204L; STATUS=output/spotter_tv/STATUS; EV=output/spotter_tv/eval
dx() { docker exec -w /app Sports-Classification "$@"; }
dxi() { docker exec -i -w /app Sports-Classification "$@"; }
st() { echo "$(date '+%F %T') [tv3L] $*" | dxi tee -a "$STATUS" >/dev/null; }
has() { dx test -s "${2%.*}.tdeed.$1.npz"; }
ready() { dx test -s "models/tdeed/$1/checkpoint_best.pt"; }
f1() { grep -E "$2\] mejor umbral" "$EV/$1.txt" 2>/dev/null | grep -oE "F1 [0-9.]+" | head -1 | cut -d' ' -f2; }
dx mkdir -p "$D/locks" "$EV"

MID="datasets/SoccerNet/england_efl/2019-2020/2019-10-01 - Middlesbrough - Preston North End/720p.mp4"
FOOTPASS=(datasets/SoccerNet/pcbas-2026/videos/game_18.mp4 datasets/SoccerNet/pcbas-2026/videos/game_24.mp4
          datasets/SoccerNet/pcbas-2026/videos/game_47.mp4)
M=SNB_tv3L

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

# 1) entrenamiento largo, DDP
if ! ready $M; then
  st "INICIO $M (DDP 2 GPU; footpass 0,5 / snbas 0,33 / soccertrack 0,17; lr 1e-4; 6 épocas; --eval-first)"
  dx bash -c "PYTHONPATH=/app torchrun --nproc_per_node=2 -m scripts.spotter_tv.train_fase1 $M \
    --sources snbas footpass soccertrack --mix footpass=0.5,snbas=0.33,soccertrack=0.17 --epochs 6 --clips-per-epoch 4000 \
    --batch 4 --workers 6 --eval-first > output/spotter_tv/$M.log 2>&1"
  st "FIN $M rc=$?"
  ready $M || { st "sin checkpoint de $M: paro"; exit 1; }
fi

# 2) puntuar y evaluar el largo
( score 0 $M "$MID"; grep -q "===== $M" "$EV/$M.txt" 2>/dev/null || eval_efl $M ) &
( for v in "${FOOTPASS[@]}"; do score 1 $M "$v"; done ) &
wait
for v in "${FOOTPASS[@]}"; do score 0 $M "$v"; done   # lo que quede (candados)
wait
grep -q "FOOTPASS val" "$EV/$M.txt" 2>/dev/null || eval_fp $M

# 3) ganador
FP_L=$(f1 $M "pcbas/val_merged"); MID_L=$(f1 $M "efl/val"); FP_3=$(f1 SNB_tv3 "pcbas/val_merged"); MID_3=$(f1 SNB_tv3 "efl/val")
WIN=SNB_tv3
if [ -n "$FP_L" ] && [ -n "$MID_L" ] && awk "BEGIN{exit !($FP_L > $FP_3 && $MID_L >= 85.5)}"; then WIN=$M; fi
st "ganador: $WIN ($M FOOTPASS $FP_L / Middlesbrough $MID_L; SNB_tv3 $FP_3 / $MID_3)"
echo "$WIN" | dxi tee "$D/ganador.txt" >/dev/null

# 4) cachés del ganador en FOOTPASS train (48), dos GPU
TRAIN=$(dx bash -c 'ls datasets/SoccerNet/pcbas-2026/videos_train/*.mp4' | sort -V)
( for v in $TRAIN; do score 0 $WIN "$v"; done ) &
( for v in $TRAIN; do score 1 $WIN "$v"; done ) &
wait
n=$(dx bash -c "ls datasets/SoccerNet/pcbas-2026/videos_train/*.tdeed.$WIN.npz 2>/dev/null | wc -l")
st "FIN cola tv3L: cachés de $WIN en FOOTPASS train $n/48"
