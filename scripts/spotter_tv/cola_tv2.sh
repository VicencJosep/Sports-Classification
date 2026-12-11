#!/usr/bin/env bash
# Cola del 2026-12-04: afinado con el preprocesado corregido (cv2.resize como la inferencia, no el de PyAV). GPU 0:
# SNB_tv2 = receta de SNB_tv1_nosn (snbas + footpass + soccertrack); GPU 1: SNB_tv2_bas (solo SN-BAS, control). Después
# las dos GPU puntúan SNB_tv2 en los 10 vídeos de evaluar_fase1.sh (candados compartidos) y SNB_tv2_bas en Middlesbrough;
# las evaluaciones van en CPU. No empieza nada nuevo después de las 07:45. Reanudable: salta lo hecho.
# Uso (host):  setsid nohup bash scripts/spotter_tv/cola_tv2.sh > /dev/null 2>&1 < /dev/null &
set -u -o pipefail
cd "$(dirname "$0")/../.."
D=output/spotter_tv/cola_1204; STATUS=output/spotter_tv/STATUS
FIN=$(date -d "07:45" +%s); [ "$(date +%s)" -ge "$FIN" ] && FIN=$(date -d "tomorrow 07:45" +%s)
dx() { docker exec -w /app Sports-Classification "$@"; }
dxi() { docker exec -i -w /app Sports-Classification "$@"; }
st() { echo "$(date '+%F %T') [tv2] $*" | dxi tee -a "$STATUS" >/dev/null; }
tarde() { [ "$(date +%s)" -ge "$FIN" ]; }
ready() { dx test -s "models/tdeed/$1/checkpoint_best.pt"; }
dx mkdir -p "$D/locks"

EFL=datasets/SoccerNet/england_efl/2019-2020
MID="$EFL/2019-10-01 - Middlesbrough - Preston North End/720p.mp4"
EVAL=("$MID" datasets/SoccerNet/pcbas-2026/videos/game_18.mp4 datasets/SoccerNet/pcbas-2026/videos/game_24.mp4
      datasets/SoccerNet/pcbas-2026/videos/game_47.mp4
      "$EFL/2019-10-01 - Stoke City - Huddersfield Town/720p.mp4" "$EFL/2019-10-01 - Reading - Fulham/720p.mp4"
      datasets/soccertrack-v2/views/117093/1st_vcam796vl1.mp4 datasets/soccertrack-v2/views/117093/2nd_vcam796vl1.mp4
      datasets/soccertrack-v2/views/132877/1st_vcam796vl1.mp4 datasets/soccertrack-v2/views/132877/2nd_vcam796vl1.mp4)
JOBS=("SNB_tv2_bas|$MID"); for v in "${EVAL[@]}"; do JOBS+=("SNB_tv2|$v"); done
has() { dx test -s "${2%.*}.tdeed.$1.npz"; }

train() {  # train <gpu> <modelo> <fuentes> <mezcla>
  ready "$2" && return
  st "INICIO $2 (GPU $1; fuentes $3; mezcla $4; lr 1e-4; 2 épocas; preprocesado cv2)"
  dx bash -c "PYTHONPATH=/app python -m scripts.spotter_tv.train_fase1 $2 --gpus $1 --sources $3 --mix $4 \
    --epochs 2 --clips-per-epoch 4000 --batch 4 --workers 6 > output/spotter_tv/$2.log 2>&1"
  st "FIN $2 rc=$?"
}

worker() {  # worker <gpu>: pasa por la lista hasta que no quede nada (espera a los modelos que aún entrenan)
  local g=$1 job m v key pend
  while :; do
    pend=0
    for job in "${JOBS[@]}"; do
      m=${job%%|*}; v=${job#*|}
      has "$m" "$v" && continue
      key=$(echo "$job" | md5sum | cut -c1-12)
      dx test -e "$D/locks/$key" && continue
      ready "$m" || { pend=1; continue; }
      if tarde; then st "GPU $g: límite alcanzado, paro"; return; fi
      dx mkdir "$D/locks/$key" 2>/dev/null || continue
      st "GPU $g: puntuando $m: $v"
      dx env PYTHONPATH=/app TDEED_BATCH_SIZE=1 CUDA_VISIBLE_DEVICES="$g" python -m core.ball_spotting --source "$v" \
        --model "$m" 2>&1 | dxi tee -a "$D/gpu$g.log" >/dev/null && has "$m" "$v" || st "GPU $g: FALLÓ puntuar $m $v"
    done
    [ $pend = 0 ] && break
    tarde && return
    sleep 120
  done
  st "GPU $g: cola vacía"
}

evaluate() {  # evaluaciones en CPU según van estando las cachés
  local done_bas=0 v falta
  while :; do
    if [ $done_bas = 0 ] && has SNB_tv2_bas "$MID"; then
      { echo "===== SNB_tv2_bas  $(date '+%F %T')"; echo "--- EFL val (Middlesbrough)"
        dx python -m scripts.benchmark.eval_bas --model SNB_tv2_bas --split val --metrics at1 tight
        dx python -m scripts.benchmark.eval_prf --model SNB_tv2_bas --dataset efl --split val
      } 2>&1 | dxi tee -a output/spotter_tv/eval/SNB_tv2_bas.txt >/dev/null
      st "evaluado SNB_tv2_bas -> output/spotter_tv/eval/SNB_tv2_bas.txt"; done_bas=1
    fi
    falta=0; for v in "${EVAL[@]}"; do has SNB_tv2 "$v" || falta=1; done
    if [ $falta = 0 ]; then bash scripts/spotter_tv/evaluar_fase1.sh SNB_tv2; break; fi
    { [ -e "/proc/$W0" ] || [ -e "/proc/$W1" ]; } || { st "evaluación de SNB_tv2 sin hacer: faltan cachés"; break; }
    sleep 300
  done
}

( train 0 SNB_tv2 "snbas footpass soccertrack" footpass=0.5,snbas=0.33,soccertrack=0.17; worker 0 ) & W0=$!
( train 1 SNB_tv2_bas "snbas" snbas=1.0; worker 1 ) & W1=$!
evaluate &
wait
st "FIN cola del 04-12"
