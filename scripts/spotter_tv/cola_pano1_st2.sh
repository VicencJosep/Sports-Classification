#!/usr/bin/env bash
# 2026-12-12: SNB_pano1 en SoccerTrack v2 eval (117093 y 132877, vista vcam796vl1) para el informe de métricas. Espera a que
# termine cola_adaspot2.sh (fin de semana, 2 GPU) y a que las dos GPU estén libres; puntúa 2 partes por GPU con el mismo
# comando que SNB_tv3 (cola_tv3_test_st2.sh), rehace la radiografía de st2 con SNB_pano1 añadido y regenera el Word.
# Uso (host): setsid nohup bash scripts/spotter_tv/cola_pano1_st2.sh > /dev/null 2>&1 < /dev/null &
set -u -o pipefail
cd "$(dirname "$0")/../.."
D=output/radiografia/cola_pano1
dx() { docker exec -w /app Sports-Classification "$@"; }
dxi() { docker exec -i -w /app Sports-Classification "$@"; }
st() { echo "$(date '+%F %T') $*" | dxi tee -a "$D/STATUS" >/dev/null; }
libres() { [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>1000' | wc -l)" = 0 ]; }
dx mkdir -p "$D"
st "esperando a que acabe cola_adaspot2.sh y queden libres las dos GPU"
while pgrep -f cola_adaspot2.sh >/dev/null || ! libres; do sleep 300; done
sleep 120; libres || { st "GPU ocupadas otra vez; paro sin lanzar nada"; exit 1; }
score() {  # score <gpu> <vídeo>
  dx test -s "${2%.*}.tdeed.SNB_pano1.npz" && return 0
  st "GPU $1: $2"
  dx env PYTHONPATH=/app TDEED_BATCH_SIZE=1 CUDA_VISIBLE_DEVICES="$1" python -m core.ball_spotting --source "$2" \
    --model SNB_pano1 2>&1 | dxi tee -a "$D/gpu$1.log" >/dev/null && dx test -s "${2%.*}.tdeed.SNB_pano1.npz" \
    || st "GPU $1: FALLÓ $2"
}
V=datasets/soccertrack-v2/views
( score 0 "$V/117093/1st_vcam796vl1.mp4"; score 0 "$V/117093/2nd_vcam796vl1.mp4" ) &
( score 1 "$V/132877/1st_vcam796vl1.mp4"; score 1 "$V/132877/2nd_vcam796vl1.mp4" ) &
wait
for v in 117093/1st 117093/2nd 132877/1st 132877/2nd; do
  dx test -s "$V/${v}_vcam796vl1.tdeed.SNB_pano1.npz" || { st "falta la caché de $v; no rehago la radiografía"; exit 1; }
done
st "radiografía de st2"
dx bash -c 'PYTHONPATH=/app python -m scripts.benchmark.radiografia --dataset st2 --models SoccerNetBall_challenge2 SNB_tv3 \
  SNB_pano1 SNB_tv1 AdaSpot_big ENS_tv1_c2 > output/radiografia/run_1213_pano1.log 2>&1' || { st "FALLÓ la radiografía"; exit 1; }
dx python scripts/benchmark/informe_metricas_docx.py 2>&1 | dxi tee -a "$D/STATUS" >/dev/null
st FIN
