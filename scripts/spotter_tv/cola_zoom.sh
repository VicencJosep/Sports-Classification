#!/usr/bin/env bash
# Noche 1 del plan «cámara amateur» (2026-12-21): ¿es real la mejora del zoom en amateur (§7.40, una sola semilla) y suma
# con las pseudoetiquetas amateur? Tres afinados con la receta exacta de la ronda 2 (cola_iter2.sh: SNB_tv3s, 8 × 1000
# clips, SequentialLR, dos GPU), para que las semillas sean comparables con SNB_r23_zoom y SNB_pl1_s0/_s1:
#   SNB_r23_zoom_s1  = SNB_r23_zoom con semilla 1 (labels_r23, --zoom-aug 0.5,0.7,1.0)
#   SNB_pl1z_s0/_s1  = pseudoetiquetas amateur (labels_pl, 15 % de la mezcla) + zoom, semillas 0 y 1
# Cada uno se puntúa en los 6 vídeos de la vara (3 FOOTPASS val, Middlesbrough, Vandalia, La Roca) y se evalúa con
# evaluar_iteracion.py; al final, tabla conjunta con las referencias (SNB_tv3, r23 s0/s1, zoom s0, pl1 s0/s1) en
# output/spotter_tv/eval/zoom_noche1.txt. Espera a las HORA_MIN (20:00) y a que las dos GPU estén libres (hay otros
# usuarios). Reanudable (salta lo que ya tiene checkpoint, caché o evaluación). DRY=1 solo imprime lo que haría.
# Uso (host): setsid nohup bash scripts/spotter_tv/cola_zoom.sh > /dev/null 2>&1 < /dev/null & disown
set -u -o pipefail
cd "$(dirname "$0")/../.."
D=output/spotter_tv/cola_zoom; STATUS=output/spotter_tv/STATUS; EV=output/spotter_tv/eval
HORA_MIN=${HORA_MIN:-20}; GPU_LIBRE_MB=${GPU_LIBRE_MB:-1500}; DRY=${DRY:-0}
dx() { docker exec -w /app Sports-Classification "$@"; }
dxi() { docker exec -i -w /app Sports-Classification "$@"; }
st() { [ "$DRY" = 1 ] && { echo "DRY st: $*"; return 0; }; echo "$(date '+%F %T') [zoom] $*" | dxi tee -a "$STATUS" >/dev/null; }
has() { dx test -s "${2%.*}.tdeed.$1.npz"; }
ready() { dx test -s "models/tdeed/$1/checkpoint_best.pt"; }
run() { if [ "$DRY" = 1 ]; then echo "DRY: $*"; else dx bash -c "$*"; fi; }
dx mkdir -p "$D/locks" "$EV"

gpus_libres() {  # las dos GPU con menos de GPU_LIBRE_MB usados
  local ok=1 m
  for m in $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); do [ "$m" -lt "$GPU_LIBRE_MB" ] || ok=0; done
  [ "$ok" = 1 ]
}
esperar_gpu() {  # tres comprobaciones seguidas libres, separadas 60 s
  [ "$DRY" = 1 ] && return 0
  local n=0 avisado=0
  while [ $n -lt 3 ]; do
    if gpus_libres; then n=$((n + 1)); else n=0; [ $avisado = 0 ] && { st "GPU ocupadas por otros: espero"; avisado=1; }; fi
    sleep 60
  done
}

if [ "$DRY" != 1 ]; then
  st "cola zoom lanzada; espera a las $HORA_MIN:00 y a GPU libres"
  while [ "$(date +%H)" -lt "$HORA_MIN" ]; do sleep 300; done
fi
esperar_gpu
st "INICIO noche 1 (zoom s1, pl1z s0/s1)"

MID="datasets/SoccerNet/england_efl/2019-2020/2019-10-01 - Middlesbrough - Preston North End/720p.mp4"
FP=datasets/SoccerNet/pcbas-2026/videos
VIDEOS=("$FP/game_47.mp4" "$FP/game_18.mp4" "$FP/game_24.mp4" "$MID"
        backend/storage/videos/44ce7cc16ec49134/source.mp4 backend/storage/videos/95cc859503cca46f/source.mp4)
TV="--sources snbas footpass soccertrack --mix footpass=0.5,snbas=0.33,soccertrack=0.17"
PL="--sources snbas footpass soccertrack amateur --mix footpass=0.425,snbas=0.28,soccertrack=0.145,amateur=0.15"
ZOOM="--zoom-aug 0.5,0.7,1.0"
RUNS=("SNB_r23_zoom_s1|labels_r23|$TV|$ZOOM --seed 1"
      "SNB_pl1z_s0|labels_pl|$PL|$ZOOM --seed 0"
      "SNB_pl1z_s1|labels_pl|$PL|$ZOOM --seed 1")
REFS=(SNB_tv3 SNB_r23_s0 SNB_r23_s1 SNB_r23_zoom SNB_pl1_s0 SNB_pl1_s1)

score_worker() {  # score_worker <gpu> <modelo>: cachés de los 6 vídeos que falten
  local g=$1 m=$2 v key
  for v in "${VIDEOS[@]}"; do
    has "$m" "$v" && continue
    key=$(echo "$m|$v" | md5sum | cut -c1-12); dx mkdir "$D/locks/$key" 2>/dev/null || continue
    run "PYTHONPATH=/app TDEED_BATCH_SIZE=1 CUDA_VISIBLE_DEVICES=$g python -m core.ball_spotting --source '$v' \
      --model $m >> $D/score_gpu$g.log 2>&1" && { [ "$DRY" = 1 ] || has "$m" "$v"; } || st "GPU $g: FALLÓ puntuar $m $v"
  done
}
puntuar() { dx rm -rf "$D/locks"; dx mkdir -p "$D/locks"; score_worker 0 "$1" & score_worker 1 "$1" & wait; }
evaluar() {  # evaluar <modelo>: vara común (CPU) -> output/spotter_tv/iteraciones.md
  local m=$1
  dx test -s "$EV/$m.txt" && return 0
  run "PYTHONPATH=/app CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python -m scripts.spotter_tv.evaluar_iteracion $m \
    --titulo 'noche zoom 21-12: $m' > $EV/$m.txt 2>&1"
  st "evaluado $m (output/spotter_tv/iteraciones.md)"
}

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
  puntuar "$M"; st "puntuado $M"; evaluar "$M"
done

# referencias: cachés que falten (normalmente ninguna) y tabla conjunta con semillas agrupadas
for m in "${REFS[@]}"; do ready "$m" && puntuar "$m"; done
run "PYTHONPATH=/app CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python -m scripts.spotter_tv.evaluar_iteracion SNB_tv3 \
  --grupo r23=SNB_r23_s0,SNB_r23_s1 --grupo zoom=SNB_r23_zoom,SNB_r23_zoom_s1 --grupo pl1=SNB_pl1_s0,SNB_pl1_s1 \
  --grupo pl1z=SNB_pl1z_s0,SNB_pl1z_s1 --titulo 'noche zoom 21-12: tabla conjunta (semillas agrupadas)' \
  > $EV/zoom_noche1.txt 2>&1"
st "FIN cola zoom (tabla: $EV/zoom_noche1.txt)"
