#!/usr/bin/env bash
# Cola del 2026-12-04 (03:30): repetir el control y la receta con el signo del desplazamiento corregido. GPU 0 entrena
# SNB_tv3_bas (solo SN-BAS) y GPU 1 SNB_tv3 (footpass 0,5 / snbas 0,33 / soccertrack 0,17); cada una puntúa su modelo en
# Middlesbrough y después las dos reparten con candados FOOTPASS val (3): primero SNB_tv3, luego SNB_tv3_bas. Las
# evaluaciones (EFL val, FOOTPASS val) van en CPU en cuanto hay cachés. No empieza puntuaciones nuevas después de las 07:45.
# Reanudable: salta lo hecho.
# Uso (host):  setsid nohup bash scripts/spotter_tv/cola_tv3.sh > /dev/null 2>&1 < /dev/null &
set -u -o pipefail
cd "$(dirname "$0")/../.."
D=output/spotter_tv/cola_1204b; STATUS=output/spotter_tv/STATUS
FIN=$(date -d "07:45" +%s); [ "$(date +%s)" -ge "$FIN" ] && FIN=$(date -d "tomorrow 07:45" +%s)
dx() { docker exec -w /app Sports-Classification "$@"; }
dxi() { docker exec -i -w /app Sports-Classification "$@"; }
st() { echo "$(date '+%F %T') [tv3] $*" | dxi tee -a "$STATUS" >/dev/null; }
tarde() { [ "$(date +%s)" -ge "$FIN" ]; }
has() { dx test -s "${2%.*}.tdeed.$1.npz"; }
ready() { dx test -s "models/tdeed/$1/checkpoint_best.pt"; }
dx mkdir -p "$D/locks"

MID="datasets/SoccerNet/england_efl/2019-2020/2019-10-01 - Middlesbrough - Preston North End/720p.mp4"
FOOTPASS=(datasets/SoccerNet/pcbas-2026/videos/game_18.mp4 datasets/SoccerNet/pcbas-2026/videos/game_24.mp4
          datasets/SoccerNet/pcbas-2026/videos/game_47.mp4)
MODELS=(SNB_tv3 SNB_tv3_bas)

score() {  # score <gpu> <modelo> <vídeo>
  has "$2" "$3" && return 0
  if tarde; then st "GPU $1: límite 07:45, no puntúo $2 $(basename "$3")"; return 1; fi
  st "GPU $1: puntuando $2: $3"
  dx env PYTHONPATH=/app TDEED_BATCH_SIZE=1 CUDA_VISIBLE_DEVICES="$1" python -m core.ball_spotting --source "$3" \
    --model "$2" 2>&1 | dxi tee -a "$D/gpu$1.log" >/dev/null && has "$2" "$3" || { st "GPU $1: FALLÓ puntuar $2 $3"; return 1; }
}

eval_efl() {  # EFL val (CPU)
  { echo "===== $1  $(date '+%F %T')"; echo "--- EFL val (Middlesbrough)"
    dx python -m scripts.benchmark.eval_bas --model "$1" --split val --metrics at1 tight
    dx python -m scripts.benchmark.eval_prf --model "$1" --dataset efl --split val
  } 2>&1 | dxi tee -a "output/spotter_tv/eval/$1.txt" >/dev/null; st "evaluado $1 (EFL val) -> output/spotter_tv/eval/$1.txt"
}
eval_fp() {  # FOOTPASS val (CPU)
  { echo "--- FOOTPASS val, pase alto fundido (mAP@1, tight)"
    dx python -m scripts.benchmark.eval_bas --model "$1" --dataset pcbas --metrics at1 tight --merge-high-pass
    dx python -m scripts.benchmark.eval_prf --model "$1" --dataset pcbas --tag val_merged
  } 2>&1 | dxi tee -a "output/spotter_tv/eval/$1.txt" >/dev/null; st "evaluado $1 (FOOTPASS val) -> output/spotter_tv/eval/$1.txt"
}

train() {  # train <gpu> <modelo> <fuentes> <mezcla>
  ready "$2" && return
  st "INICIO $2 (GPU $1; fuentes $3; mezcla $4; lr 1e-4; 2 épocas; desplazamiento corregido)"
  dx bash -c "PYTHONPATH=/app python -m scripts.spotter_tv.train_fase1 $2 --gpus $1 --sources $3 --mix $4 \
    --epochs 2 --clips-per-epoch 4000 --batch 4 --workers 6 > output/spotter_tv/$2.log 2>&1"
  st "FIN $2 rc=$?"
}

worker() {  # worker <gpu> <modelo propio>: Middlesbrough del propio modelo y luego FOOTPASS val repartido entre GPU
  local g=$1 own=$2 m v key
  score "$g" "$own" "$MID" && { grep -q "===== $own" "output/spotter_tv/eval/$own.txt" 2>/dev/null || eval_efl "$own" & }
  for m in "${MODELS[@]}"; do
    until ready "$m"; do sleep 60; done
    for v in "${FOOTPASS[@]}"; do
      has "$m" "$v" && continue
      key=$(echo "$m|$v" | md5sum | cut -c1-12)
      dx mkdir "$D/locks/$key" 2>/dev/null || continue
      score "$g" "$m" "$v" || true
    done
  done
  wait
}

eval_fp_when_ready() {  # eval_fp_when_ready <modelo> <pid0> <pid1>
  local m=$1 v falta
  while :; do
    falta=0; for v in "${FOOTPASS[@]}"; do has "$m" "$v" || falta=1; done
    [ $falta = 0 ] && { grep -q "FOOTPASS val" "output/spotter_tv/eval/$m.txt" 2>/dev/null || eval_fp "$m"; return; }
    { [ -e "/proc/$2" ] || [ -e "/proc/$3" ]; } || { st "FOOTPASS val de $m sin evaluar: faltan cachés"; return; }
    sleep 300
  done
}

( train 0 SNB_tv3_bas "snbas" snbas=1.0; worker 0 SNB_tv3_bas ) & W0=$!
( train 1 SNB_tv3 "snbas footpass soccertrack" footpass=0.5,snbas=0.33,soccertrack=0.17; worker 1 SNB_tv3 ) & W1=$!
for m in "${MODELS[@]}"; do eval_fp_when_ready "$m" "$W0" "$W1" & done
wait
st "FIN cola tv3"
