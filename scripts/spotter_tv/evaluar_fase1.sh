#!/usr/bin/env bash
# Evaluación sobre vídeo entero de un modelo de la fase 1 (y de las líneas base) en las particiones de validación y test
# de TV / panorámica: FOOTPASS val (3 partidos), EFL val (Middlesbrough) y test (Stoke, Reading), SoccerTrack v2 valid
# (117093, 132877, vista vcam796vl1). Puntúa las cachés que falten con core.ball_spotting (GPU) y evalúa con eval_bas
# (mAP@1 oficial, tight; en FOOTPASS con pase alto fundido) y eval_prf (P / R / F1 al mejor umbral global). Reanudable.
# Uso (host):  bash scripts/spotter_tv/evaluar_fase1.sh [MODELO ...]      (por defecto SNB_tv1)
#   WAIT_FOR="FIN SNB_tv1" espera a que esa línea aparezca en output/spotter_tv/STATUS antes de puntuar (fin del entreno).
#   BASELINES=1 evalúa además SoccerNetBall_test, SoccerNetBall_challenge2 y AdaSpot_big con sus cachés ya existentes.
set -u -o pipefail
cd "$(dirname "$0")/../.."
MODELS=("$@"); [ ${#MODELS[@]} -eq 0 ] && MODELS=(SNB_tv1)
OUT=output/spotter_tv/eval; LOG=$OUT/eval.log; STATUS=output/spotter_tv/STATUS
dx() { docker exec -w /app Sports-Classification "$@"; }
dxi() { docker exec -i -w /app Sports-Classification "$@"; }
dx mkdir -p "$OUT"
st() { echo "$(date '+%F %T') [eval] $*" | dxi tee -a "$STATUS" >/dev/null; }
EFL=datasets/SoccerNet/england_efl/2019-2020
FOOTPASS=(datasets/SoccerNet/pcbas-2026/videos/game_18.mp4 datasets/SoccerNet/pcbas-2026/videos/game_24.mp4 datasets/SoccerNet/pcbas-2026/videos/game_47.mp4)
EFLV=("$EFL/2019-10-01 - Middlesbrough - Preston North End/720p.mp4" "$EFL/2019-10-01 - Stoke City - Huddersfield Town/720p.mp4" "$EFL/2019-10-01 - Reading - Fulham/720p.mp4")
ST2=(datasets/soccertrack-v2/views/117093/1st_vcam796vl1.mp4 datasets/soccertrack-v2/views/117093/2nd_vcam796vl1.mp4
     datasets/soccertrack-v2/views/132877/1st_vcam796vl1.mp4 datasets/soccertrack-v2/views/132877/2nd_vcam796vl1.mp4)

score() {  # score <modelo> <vídeo>: caché <vídeo>.tdeed.<modelo>.npz si falta (T-DEED; AdaSpot ya tiene las suyas)
  dx test -s "${2%.*}.tdeed.$1.npz" && return 0
  st "puntuando $1: $2"
  dx env PYTHONPATH=/app TDEED_BATCH_SIZE=1 python -m core.ball_spotting --source "$2" --model "$1" 2>&1 | dxi tee -a "$LOG" >/dev/null || st "FALLÓ puntuar $1 $2"
}
evaluate() {  # evaluate <modelo>
  local m=$1
  st "evaluando $m"
  {
    echo "===== $m  $(date '+%F %T')"
    echo "--- FOOTPASS val, pase alto fundido (mAP@1, tight)"
    dx python -m scripts.benchmark.eval_bas --model "$m" --dataset pcbas --metrics at1 tight --merge-high-pass
    dx python -m scripts.benchmark.eval_prf --model "$m" --dataset pcbas --tag val_merged
    echo "--- EFL val (Middlesbrough)"
    dx python -m scripts.benchmark.eval_bas --model "$m" --split val --metrics at1 tight
    dx python -m scripts.benchmark.eval_prf --model "$m" --dataset efl --split val
    echo "--- EFL test (Stoke, Reading)"
    dx python -m scripts.benchmark.eval_bas --model "$m" --split test --metrics at1 tight
    dx python -m scripts.benchmark.eval_prf --model "$m" --dataset efl --split test
    echo "--- SoccerTrack v2 valid (117093, 132877; vcam796vl1)"
    dx python -m scripts.benchmark.eval_bas --model "$m" --dataset st2 --matches 117093 132877 --metrics at1 tight
    dx python -m scripts.benchmark.eval_prf --model "$m" --dataset st2 --view vcam796vl1
  } 2>&1 | dxi tee -a "$OUT/$m.txt" >/dev/null || st "FALLÓ evaluar $m"
  st "evaluado $m -> $OUT/$m.txt"
}

if [ "${BASELINES:-0}" = 1 ]; then
  for m in SoccerNetBall_test SoccerNetBall_challenge2 AdaSpot_big; do evaluate "$m"; done
fi
if [ -n "${WAIT_FOR:-}" ]; then
  st "esperando el fin del entrenamiento (la línea no se repite aquí: el grep de abajo se la saltaría)"
  until dx grep -v '\[eval\]' "$STATUS" | grep -q "$WAIT_FOR"; do sleep 120; done
fi
for m in "${MODELS[@]}"; do
  for v in "${FOOTPASS[@]}" "${EFLV[@]}" "${ST2[@]}"; do score "$m" "$v"; done
  evaluate "$m"
done
st "FIN evaluación: ${MODELS[*]}"
