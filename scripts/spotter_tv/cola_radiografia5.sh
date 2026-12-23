#!/usr/bin/env bash
# Cola del 2026-12-15 (GPU aprobada por el usuario; estudio de fallos por clase y modelo en TV): solo inferencia.
# Puntúa en Middlesbrough (EFL val) y FOOTPASS val (3 partidos) lo que falta para comparar los cinco modelos:
#   SNB_pano1                    T-DEED afinado en panorámica                      -> <vídeo>.tdeed.SNB_pano1.npz
#   AdaSpot_small (+ _ctrroi)    AdaSpot-s original: saliencia y recorte central en la misma pasada
#   AdaSpot_big_ctrroi           AdaSpot-b original con el recorte de detalle fijo en el centro (rama de detalle «a ciegas»);
#                                la referencia con saliencia es la caché AdaSpot_big que ya existe (ruido de re-puntuar: §7.14)
# Dos GPU; cada GPU coge el siguiente trabajo libre (candados). Reanudable: salta las cachés que ya existen.
# Uso (host):  setsid nohup bash scripts/spotter_tv/cola_radiografia5.sh > /dev/null 2>&1 < /dev/null &
# Parar:       pkill -f cola_radiografia5.sh; docker exec Sports-Classification pkill -f "adaspot_scores|core.ball_spotting"
set -u -o pipefail
cd "$(dirname "$0")/../.."
D=output/spotter_tv/cola_radio5; STATUS=output/spotter_tv/STATUS
dx() { docker exec -w /app Sports-Classification "$@"; }
dxi() { docker exec -i -w /app Sports-Classification "$@"; }
st() { echo "$(date '+%F %T') [radio5] $*" | dxi tee -a "$STATUS" >/dev/null; }
has() { dx test -s "${2%.*}.tdeed.$1.npz"; }  # has <caché> <vídeo>
free_mb() { nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits; }
dx rm -rf "$D/locks"; dx mkdir -p "$D/locks"

MID="datasets/SoccerNet/england_efl/2019-2020/2019-10-01 - Middlesbrough - Preston North End/720p.mp4"
FP=datasets/SoccerNet/pcbas-2026/videos
VIDEOS=("$FP/game_47.mp4" "$FP/game_18.mp4" "$FP/game_24.mp4" "$MID")  # el más largo primero
JOBS=()  # tipo|vídeo
for v in "${VIDEOS[@]}"; do JOBS+=("ada_s|$v" "ada_b_ctr|$v" "pano1|$v"); done

hecho() {  # hecho <tipo> <vídeo>
  case $1 in
    ada_s) has AdaSpot_small "$2" && has AdaSpot_small_ctrroi "$2" ;;
    ada_b_ctr) has AdaSpot_big_ctrroi "$2" ;;
    pano1) has SNB_pano1 "$2" ;;
  esac
}

run() {  # run <gpu> <tipo> <vídeo>
  local g=$1 k=$2 v=$3 log="$D/gpu$1.log"
  case $k in
    ada_s) dx bash -c "PYTHONPATH=/app CUDA_VISIBLE_DEVICES=$g python -m scripts.benchmark.adaspot_scores \
             --model SoccerNetBall_small --videos '$v' --roi saliency center >> $log 2>&1" ;;
    ada_b_ctr) dx bash -c "PYTHONPATH=/app CUDA_VISIBLE_DEVICES=$g python -m scripts.benchmark.adaspot_scores \
             --model SoccerNetBall_big --videos '$v' --roi center >> $log 2>&1" ;;
    pano1) dx bash -c "PYTHONPATH=/app TDEED_BATCH_SIZE=1 CUDA_VISIBLE_DEVICES=$g python -m core.ball_spotting \
             --source '$v' --model SNB_pano1 >> $log 2>&1" ;;
  esac
}

worker() {  # worker <gpu>
  local g=$1 j k v key
  for j in "${JOBS[@]}"; do
    k=${j%%|*}; v=${j#*|}
    hecho "$k" "$v" && continue
    key=$(echo "$j" | md5sum | cut -c1-12)
    dx mkdir "$D/locks/$key" 2>/dev/null || continue
    until [ "$(free_mb "$g")" -ge 9000 ]; do sleep 60; done
    st "GPU $g: $k $v"
    if run "$g" "$k" "$v" && hecho "$k" "$v"; then st "GPU $g: hecho $k $v"; else st "GPU $g: FALLÓ $k $v (ver $D/gpu$g.log)"; fi
  done
}

st "INICIO cola radio5 (${#JOBS[@]} trabajos en 2 GPU)"
worker 0 & worker 1 & wait
st "FIN cola radio5"
