#!/usr/bin/env bash
# 2026-12-12: cachés de SNB_tv3 en Stoke + Reading (GPU 0) y en las 4 partes de SoccerTrack v2 eval, vista vcam796vl1
# (GPU 1), con el mismo comando que las de SNB_tv1 (cola_noche.sh), para la radiografía de efl_test y st2. Reanudable.
# Uso (host): setsid nohup bash scripts/spotter_tv/cola_tv3_test_st2.sh > /dev/null 2>&1 < /dev/null &
set -u -o pipefail
cd "$(dirname "$0")/../.."
D=output/radiografia/cola_tv3
dx() { docker exec -w /app Sports-Classification "$@"; }
dxi() { docker exec -i -w /app Sports-Classification "$@"; }
st() { echo "$(date '+%F %T') $*" | dxi tee -a "$D/STATUS" >/dev/null; }
dx mkdir -p "$D"
EFL=datasets/SoccerNet/england_efl/2019-2020
score() {  # score <gpu> <vídeo>
  dx test -s "${2%.*}.tdeed.SNB_tv3.npz" && return 0
  st "GPU $1: $2"
  dx env PYTHONPATH=/app TDEED_BATCH_SIZE=1 CUDA_VISIBLE_DEVICES="$1" python -m core.ball_spotting --source "$2" \
    --model SNB_tv3 2>&1 | dxi tee -a "$D/gpu$1.log" >/dev/null && dx test -s "${2%.*}.tdeed.SNB_tv3.npz" \
    || st "GPU $1: FALLÓ $2"
}
( for v in "$EFL/2019-10-01 - Stoke City - Huddersfield Town/720p.mp4" "$EFL/2019-10-01 - Reading - Fulham/720p.mp4"; do
    score 0 "$v"; done ) &
( for m in 117093 132877; do for p in 1st 2nd; do
    score 1 "datasets/soccertrack-v2/views/$m/${p}_vcam796vl1.mp4"; done; done ) &
wait; st FIN
