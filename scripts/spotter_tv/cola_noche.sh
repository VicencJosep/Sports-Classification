#!/usr/bin/env bash
# Cola de GPU de una noche para la fase 1 (2026-12-02 → 03): entrena SNB_tv1c en las dos GPU, puntúa SNB_tv1c y
# SNB_tv1b en los 10 vídeos de evaluación de evaluar_fase1.sh con un trabajador por GPU y, con la GPU que sobre, las
# cachés de SNB_tv1 en FOOTPASS train (48 partidos, para rehacer la fase 2 con él). Cada modelo se evalúa (CPU) en cuanto
# tiene sus 10 cachés. No empieza nada nuevo a partir de LIMITE (hora local del host). Reanudable: salta lo hecho.
# Uso (host):  nohup bash scripts/spotter_tv/cola_noche.sh > /dev/null 2>&1 &      (SKIP_TRAIN=1 salta el entrenamiento)
set -u -o pipefail
cd "$(dirname "$0")/../.."
D=output/spotter_tv/noche_1202; STATUS=output/spotter_tv/STATUS; LIMITE=${LIMITE:-0745}
dx() { docker exec -w /app Sports-Classification "$@"; }
dxi() { docker exec -i -w /app Sports-Classification "$@"; }
st() { echo "$(date '+%F %T') [noche] $*" | dxi tee -a "$STATUS" >/dev/null; }
tarde() { local h; h=$(date +%H%M); [ "$h" -ge "$LIMITE" ] && [ "$h" -lt 2000 ]; }
dx mkdir -p "$D/locks"

EFL=datasets/SoccerNet/england_efl/2019-2020
MID="$EFL/2019-10-01 - Middlesbrough - Preston North End/720p.mp4"
EVAL=("$MID"
      datasets/soccertrack-v2/views/117093/1st_vcam796vl1.mp4 datasets/soccertrack-v2/views/117093/2nd_vcam796vl1.mp4
      datasets/soccertrack-v2/views/132877/1st_vcam796vl1.mp4 datasets/soccertrack-v2/views/132877/2nd_vcam796vl1.mp4
      "$EFL/2019-10-01 - Stoke City - Huddersfield Town/720p.mp4" "$EFL/2019-10-01 - Reading - Fulham/720p.mp4"
      datasets/SoccerNet/pcbas-2026/videos/game_18.mp4 datasets/SoccerNet/pcbas-2026/videos/game_24.mp4
      datasets/SoccerNet/pcbas-2026/videos/game_47.mp4)

# Trabajos «modelo|vídeo» por prioridad: primero la no-regresión (Middlesbrough) y lo corto, al final FOOTPASS train.
JOBS=()
for v in "${EVAL[@]}"; do JOBS+=("SNB_tv1c|$v" "SNB_tv1b|$v"); done
for v in $(dx bash -c 'ls datasets/SoccerNet/pcbas-2026/videos_train/*.mp4' | sort -V); do JOBS+=("SNB_tv1|$v"); done

worker() {  # worker <gpu>
  local gpu=$1 job m v key
  for job in "${JOBS[@]}"; do
    m=${job%%|*}; v=${job#*|}
    dx test -s "${v%.*}.tdeed.$m.npz" && continue
    [ "$m" = SNB_tv1c ] && ! dx test -s models/tdeed/SNB_tv1c/checkpoint_best.pt && continue
    if tarde; then st "GPU $gpu: límite $LIMITE alcanzado, paro"; return; fi
    key=$(echo "$job" | md5sum | cut -c1-12)
    dx mkdir "$D/locks/$key" 2>/dev/null || continue
    st "GPU $gpu: puntuando $m: $v"
    dx env PYTHONPATH=/app TDEED_BATCH_SIZE=1 CUDA_VISIBLE_DEVICES="$gpu" python -m core.ball_spotting --source "$v" \
      --model "$m" 2>&1 | dxi tee -a "$D/gpu$gpu.log" >/dev/null && dx test -s "${v%.*}.tdeed.$m.npz" \
      || st "GPU $gpu: FALLÓ puntuar $m $v"
  done
  st "GPU $gpu: cola vacía"
}

eval_when_ready() {  # eval_when_ready <modelo>: espera sus 10 cachés (o el fin de los trabajadores) y evalúa en CPU
  local m=$1 v falta
  while :; do
    falta=0; for v in "${EVAL[@]}"; do dx test -s "${v%.*}.tdeed.$m.npz" || falta=1; done
    [ $falta = 0 ] && break
    [ -e "/proc/$2" ] || [ -e "/proc/$3" ] || { st "evaluación de $m sin hacer: faltan cachés"; return; }
    sleep 300
  done
  [ -s "output/spotter_tv/eval/$m.txt" ] || bash scripts/spotter_tv/evaluar_fase1.sh "$m"
}

if [ "${SKIP_TRAIN:-0}" != 1 ] && ! dx test -s models/tdeed/SNB_tv1c/checkpoint_best.pt; then
  st "INICIO SNB_tv1c (lr 3e-5; mezcla snv2 0,3 / footpass 0,25 / snbas 0,35 / soccertrack 0,1; 3 épocas; 2 GPU)"
  dx bash -c 'PYTHONPATH=/app torchrun --nproc_per_node=2 -m scripts.spotter_tv.train_fase1 SNB_tv1c --epochs 3 \
    --lr 3e-5 --mix snv2=0.3,footpass=0.25,snbas=0.35,soccertrack=0.1 --clips-per-epoch 4000 --batch 4 --workers 6 \
    > output/spotter_tv/SNB_tv1c.log 2>&1'
  st "FIN SNB_tv1c rc=$?"
fi
worker 0 & W0=$!
worker 1 & W1=$!
eval_when_ready SNB_tv1c "$W0" "$W1" &
eval_when_ready SNB_tv1b "$W0" "$W1" &
wait
st "FIN cola de la noche"
