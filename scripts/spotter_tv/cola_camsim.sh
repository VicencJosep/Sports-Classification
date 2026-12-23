#!/usr/bin/env bash
# Noche 2 del plan «cámara amateur» (2026-12-21): ¿la cámara simulada en el entrenamiento añade algo sobre el zoom? y
# ¿pesa el desajuste de ritmo (amateur a 30 fps → el pipeline ve 15 Hz; el modelo se entrenó a 12,5)?
#   SNB_cam_s0/_s1      = receta de SNB_r23_zoom (labels_r23, zoom 0,7-1,0) + --cam-aug 0.5 (fase1_data.cam_degrade:
#                         pérdida de detalle, JPEG, gamma, saturación), semillas 0 y 1. Desde el 22-12 el entrenador
#                         tiene las épocas arregladas (§7.45 §5): su referencia es el grupo zoomep, no zoom
#                         (la noche del 22-12 la hizo cola_epoca.sh; esta cola queda para otra noche)
#   <m>_25fps           = Vandalia y La Roca pasados a 25 fps con ffmpeg (source25.mp4) y puntuados con SNB_tv3 y
#                         SNB_r23_zoom; la caché vuelve a la rejilla del vídeo original (remuestrear_cache.py) y se
#                         registra como modelo «<m>_25fps» (TV enlazada: no cambia) para que
#                         evaluar_iteracion.py la mida con la misma vara. Sin entrenar nada.
# Espera a que termine cola_zoom.sh ([zoom] FIN en STATUS), a las HORA_MIN (20:00) y a GPU libres. Las transcodificaciones
# (CPU, ~18 min cada una) se hacen antes de esperar la GPU. Reanudable. DRY=1 solo imprime.
# Uso (host): setsid nohup bash scripts/spotter_tv/cola_camsim.sh > /dev/null 2>&1 < /dev/null & disown
set -u -o pipefail
cd "$(dirname "$0")/../.."
D=output/spotter_tv/cola_camsim; STATUS=output/spotter_tv/STATUS; EV=output/spotter_tv/eval
HORA_MIN=${HORA_MIN:-20}; GPU_LIBRE_MB=${GPU_LIBRE_MB:-1500}; DRY=${DRY:-0}
dx() { docker exec -w /app Sports-Classification "$@"; }
dxi() { docker exec -i -w /app Sports-Classification "$@"; }
st() { [ "$DRY" = 1 ] && { echo "DRY st: $*"; return 0; }; echo "$(date '+%F %T') [camsim] $*" | dxi tee -a "$STATUS" >/dev/null; }
has() { dx test -s "${2%.*}.tdeed.$1.npz"; }
ready() { dx test -s "models/tdeed/$1/checkpoint_best.pt"; }
run() { if [ "$DRY" = 1 ]; then echo "DRY: $*"; else dx bash -c "$*"; fi; }
dx mkdir -p "$D/locks" "$EV"

gpus_libres() { local ok=1 m; for m in $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); do [ "$m" -lt "$GPU_LIBRE_MB" ] || ok=0; done; [ "$ok" = 1 ]; }
esperar_gpu() {
  [ "$DRY" = 1 ] && return 0
  local n=0 avisado=0
  while [ $n -lt 3 ]; do
    if gpus_libres; then n=$((n + 1)); else n=0; [ $avisado = 0 ] && { st "GPU ocupadas por otros: espero"; avisado=1; }; fi
    sleep 60
  done
}

MID="datasets/SoccerNet/england_efl/2019-2020/2019-10-01 - Middlesbrough - Preston North End/720p.mp4"
FP=datasets/SoccerNet/pcbas-2026/videos
TVV=("$FP/game_47.mp4" "$FP/game_18.mp4" "$FP/game_24.mp4" "$MID")
AMA=(backend/storage/videos/44ce7cc16ec49134/source.mp4 backend/storage/videos/95cc859503cca46f/source.mp4)
VIDEOS=("${TVV[@]}" "${AMA[@]}")
TV="--sources snbas footpass soccertrack --mix footpass=0.5,snbas=0.33,soccertrack=0.17"
RUNS=("SNB_cam_s0|labels_r23|$TV|--zoom-aug 0.5,0.7,1.0 --cam-aug 0.5 --seed 0"
      "SNB_cam_s1|labels_r23|$TV|--zoom-aug 0.5,0.7,1.0 --cam-aug 0.5 --seed 1")
M25=(SNB_tv3 SNB_r23_zoom)

if [ "$DRY" != 1 ]; then
  st "cola camsim lanzada; espera al FIN de cola zoom, a las $HORA_MIN:00 y a GPU libres"
  until grep -q "\[zoom\] FIN cola zoom" "$STATUS"; do sleep 300; done
fi
# 0) transcodificaciones a 25 fps (CPU)
for v in "${AMA[@]}"; do
  v25="${v%.*}25.mp4"
  dx test -s "$v25" && continue
  st "ffmpeg 25 fps: $v"
  run "ffmpeg -hide_banner -loglevel error -y -threads 4 -i '$v' -r 25 -vsync cfr -c:v libx264 -crf 18 -preset veryfast -an '$v25.tmp.mp4' && mv '$v25.tmp.mp4' '$v25'" || st "FALLÓ ffmpeg $v"
done
if [ "$DRY" != 1 ]; then while [ "$(date +%H)" -lt "$HORA_MIN" ]; do sleep 300; done; fi
esperar_gpu
st "INICIO noche 2 (25 fps, cam s0/s1)"

score_worker() {  # score_worker <gpu> <modelo> <vídeos...>
  local g=$1 m=$2 v key; shift 2
  for v in "$@"; do
    has "$m" "$v" && continue
    key=$(echo "$m|$v" | md5sum | cut -c1-12); dx mkdir "$D/locks/$key" 2>/dev/null || continue
    run "PYTHONPATH=/app TDEED_BATCH_SIZE=1 CUDA_VISIBLE_DEVICES=$g python -m core.ball_spotting --source '$v' \
      --model $m >> $D/score_gpu$g.log 2>&1" && { [ "$DRY" = 1 ] || has "$m" "$v"; } || st "GPU $g: FALLÓ puntuar $m $v"
  done
}
puntuar() { local m=$1; shift; dx rm -rf "$D/locks"; dx mkdir -p "$D/locks"; score_worker 0 "$m" "$@" & score_worker 1 "$m" "$@" & wait; }
evaluar() {
  local m=$1
  dx test -s "$EV/$m.txt" && return 0
  run "PYTHONPATH=/app CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python -m scripts.spotter_tv.evaluar_iteracion $m \
    --titulo 'noche camsim 22-12: $m' > $EV/$m.txt 2>&1"
  st "evaluado $m (output/spotter_tv/iteraciones.md)"
}

# 1) prueba de ritmo: puntuar los 25 fps y registrarlos como modelo <m>_25fps
for m in "${M25[@]}"; do
  A25=(); for v in "${AMA[@]}"; do A25+=("${v%.*}25.mp4"); done
  puntuar "$m" "${A25[@]}"; st "puntuado $m a 25 fps"
  # la caché del vídeo a 25 fps vuelve a la rejilla del original (el evaluador fuerza los fps reales del partido)
  for v in "${AMA[@]}"; do
    run "PYTHONPATH=/app python -m scripts.spotter_tv.remuestrear_cache '${v%.*}25.tdeed.$m.npz' '${v%.*}.tdeed.${m}_25fps.npz' \
      --como '${v%.*}.tdeed.$m.npz' >> $D/remuestreo.log 2>&1" || st "FALLÓ remuestrear $m $v"
  done
  for v in "${TVV[@]}"; do run "ln -sfn '$(basename "${v%.*}").tdeed.$m.npz' '${v%.*}.tdeed.${m}_25fps.npz'"; done
  run "ln -sfn $m models/tdeed/${m}_25fps"
  evaluar "${m}_25fps"
done

# 2) cámara simulada, dos semillas
for r in "${RUNS[@]}"; do
  IFS='|' read -r M RLAB SRC OPT <<< "$r"
  if ! ready "$M"; then
    esperar_gpu
    st "INICIO $M (etiquetas $RLAB; $OPT)"
    run "SPOTTER_TV_LABELS=/app/datasets/spotter_tv/$RLAB PYTHONPATH=/app torchrun --nproc_per_node=2 \
      -m scripts.spotter_tv.train_fase1 $M $SRC --epochs 8 --clips-per-epoch 1000 --warmup 1 --batch 4 --workers 6 \
      --eval-first $OPT > output/spotter_tv/$M.log 2>&1"
    st "FIN $M rc=$? ($(grep -oE 'mejor pérdida val [0-9.]+' output/spotter_tv/$M.log 2>/dev/null | tail -1))"
    [ "$DRY" = 1 ] || ready "$M" || { st "sin checkpoint de $M: sigo"; continue; }
  fi
  puntuar "$M" "${VIDEOS[@]}"; st "puntuado $M"; evaluar "$M"
done

# 3) tabla conjunta
run "PYTHONPATH=/app CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python -m scripts.spotter_tv.evaluar_iteracion SNB_tv3 \
  SNB_tv3_25fps SNB_r23_zoom_25fps --grupo r23=SNB_r23_s0,SNB_r23_s1 --grupo zoom=SNB_r23_zoom,SNB_r23_zoom_s1 \
  --grupo zoomep=SNB_r23_zoomep_s0,SNB_r23_zoomep_s1 --grupo cam=SNB_cam_s0,SNB_cam_s1 --grupo pl1z=SNB_pl1z_s0,SNB_pl1z_s1 \
  --titulo 'noche camsim 22-12: tabla conjunta (semillas agrupadas)' > $EV/camsim_noche2.txt 2>&1"
st "FIN cola camsim (tabla: $EV/camsim_noche2.txt)"
