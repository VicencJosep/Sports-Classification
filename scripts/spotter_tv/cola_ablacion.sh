#!/usr/bin/env bash
# Cola del 2026-12-03: ablación de la receta de SNB_tv1 (¿qué fuente cuesta la regresión en EFL?) y, después, las cachés
# de SNB_tv1 que faltan en FOOTPASS train para la fase 2. Una GPU por modelo de ablación: entrena con la receta de
# SNB_tv1 (lr 1e-4, 2 épocas = su mejor época) quitando una fuente, puntúa Middlesbrough y FOOTPASS val y evalúa en CPU
# (EFL val y FOOTPASS val, en eval/<modelo>.txt). Al acabar, esa GPU pasa a las cachés de FOOTPASS train. No empieza nada
# nuevo después de las 07:45 del día siguiente. Reanudable: salta lo hecho.
# Uso (host):  setsid nohup bash scripts/spotter_tv/cola_ablacion.sh > /dev/null 2>&1 < /dev/null &
set -u -o pipefail
cd "$(dirname "$0")/../.."
D=output/spotter_tv/cola_1203; STATUS=output/spotter_tv/STATUS; FIN=$(date -d "tomorrow 07:45" +%s)
dx() { docker exec -w /app Sports-Classification "$@"; }
dxi() { docker exec -i -w /app Sports-Classification "$@"; }
st() { echo "$(date '+%F %T') [ablación] $*" | dxi tee -a "$STATUS" >/dev/null; }
tarde() { [ "$(date +%s)" -ge "$FIN" ]; }
dx mkdir -p "$D/locks"

MID="datasets/SoccerNet/england_efl/2019-2020/2019-10-01 - Middlesbrough - Preston North End/720p.mp4"
FOOTPASS=(datasets/SoccerNet/pcbas-2026/videos/game_18.mp4 datasets/SoccerNet/pcbas-2026/videos/game_24.mp4
          datasets/SoccerNet/pcbas-2026/videos/game_47.mp4)

score() {  # score <gpu> <modelo> <vídeo>
  dx test -s "${3%.*}.tdeed.$2.npz" && return 0
  st "GPU $1: puntuando $2: $3"
  dx env PYTHONPATH=/app TDEED_BATCH_SIZE=1 CUDA_VISIBLE_DEVICES="$1" python -m core.ball_spotting --source "$3" \
    --model "$2" 2>&1 | dxi tee -a "$D/gpu$1.log" >/dev/null && dx test -s "${3%.*}.tdeed.$2.npz" \
    || { st "GPU $1: FALLÓ puntuar $2 $3"; return 1; }
}

ablation() {  # ablation <gpu> <modelo> <fuentes> <mezcla>
  local g=$1 m=$2
  if ! dx test -s "models/tdeed/$m/checkpoint_best.pt"; then
    st "INICIO $m (GPU $g; fuentes $3; mezcla $4; lr 1e-4; 2 épocas)"
    dx bash -c "PYTHONPATH=/app python -m scripts.spotter_tv.train_fase1 $m --gpus $g --sources $3 --mix $4 \
      --epochs 2 --clips-per-epoch 4000 --batch 4 --workers 6 > output/spotter_tv/$m.log 2>&1"
    st "FIN $m rc=$?"
  fi
  score "$g" "$m" "$MID" || return
  for v in "${FOOTPASS[@]}"; do score "$g" "$m" "$v" || return; done
  [ -s "output/spotter_tv/eval/$m.txt" ] && return
  (  # evaluación en CPU, en segundo plano: la GPU sigue con las cachés
    st "evaluando $m"
    {
      echo "===== $m  $(date '+%F %T')"
      echo "--- FOOTPASS val, pase alto fundido (mAP@1, tight)"
      dx python -m scripts.benchmark.eval_bas --model "$m" --dataset pcbas --metrics at1 tight --merge-high-pass
      dx python -m scripts.benchmark.eval_prf --model "$m" --dataset pcbas --tag val_merged
      echo "--- EFL val (Middlesbrough)"
      dx python -m scripts.benchmark.eval_bas --model "$m" --split val --metrics at1 tight
      dx python -m scripts.benchmark.eval_prf --model "$m" --dataset efl --split val
    } 2>&1 | dxi tee -a "output/spotter_tv/eval/$m.txt" >/dev/null
    st "evaluado $m -> output/spotter_tv/eval/$m.txt"
  ) &
}

caches() {  # caches <gpu>: SNB_tv1 en FOOTPASS train, compartido entre GPU con candados
  local g=$1 v key
  for v in $(dx bash -c 'ls datasets/SoccerNet/pcbas-2026/videos_train/*.mp4' | sort -V); do
    dx test -s "${v%.*}.tdeed.SNB_tv1.npz" && continue
    if tarde; then st "GPU $g: límite alcanzado, paro"; return; fi
    key=$(echo "$v" | md5sum | cut -c1-12)
    dx mkdir "$D/locks/$key" 2>/dev/null || continue
    score "$g" SNB_tv1 "$v"
  done
  st "GPU $g: cachés de FOOTPASS train terminadas"
}

( ablation 0 SNB_tv1_nofp "snbas snv2 soccertrack" snv2=0.57,snbas=0.29,soccertrack=0.14; caches 0; wait ) &
( ablation 1 SNB_tv1_nosn "snbas footpass soccertrack" footpass=0.5,snbas=0.33,soccertrack=0.17; caches 1; wait ) &
wait
st "FIN cola del 03-12"
