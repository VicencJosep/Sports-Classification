#!/usr/bin/env bash
# Pseudoetiquetas amateur (2026-12-15; scripts/spotter_tv/pseudo_etiquetas.py, output/pseudo_etiquetas/consenso.md).
# Espera a que termine cola_iter1.sh (la GPU es suya) y:
#   1. GPU: puntúa AdaSpot-s + AdaBN (caché AdaSpot_small_adabn) en las 6 partes amateur sin anotar (Marianao, Santboià y
#      Getafe juvenil, dos partes cada uno; nunca Vandalia, La Roca, Mallorca ni Espanyol). Con CON_AB=1, también
#      AdaSpot_big_tv1. La familia T-DEED (challenge2, SNB_tv3, SNB_pano1) ya está puntuada en las seis.
#      ~9-11 min por parte y modelo en una GPU (AdaSpot-b tardó 17-20 min en los 91-107 min de Vandalia y La Roca):
#      AdaSpot_small_adabn ≈ 1 h de GPU ≈ 35 min de reloj en las dos GPU; con CON_AB=1, ≈ 1 h 10 min de reloj.
#   2. CPU: vuelve a medir el consenso en Vandalia (elige) y La Roca (comprueba) y regenera las pseudoetiquetas con el
#      conjunto t3_as (o t3_as_ab con CON_AB=1).
#   3. Solo con ENTRENAR=1 (requiere "amateur" en fase1_data.SOURCES): afina SNB_pl1_s0 y _s1 con la receta de LAB
#      (carpeta de etiquetas de TV de la ronda iter1 que gane) + amateur 0,15 desde challenge2, los puntúa en
#      Middlesbrough, FOOTPASS val ×3, Vandalia y La Roca y evalúa la TV en CPU (≈ 2 × (1,5 h + 1-1,5 h) ≈ 5-6 h).
# Reanudable: salta lo hecho. Uso (host): setsid nohup bash scripts/spotter_tv/cola_pl_puntuar.sh > /dev/null 2>&1 < /dev/null &
#   CON_AB=1 ENTRENAR=1 LAB=labels_r23 setsid nohup bash scripts/spotter_tv/cola_pl_puntuar.sh > /dev/null 2>&1 < /dev/null &
set -u -o pipefail
cd "$(dirname "$0")/../.."
CON_AB=${CON_AB:-0}; ENTRENAR=${ENTRENAR:-0}; LAB=${LAB:-labels}
D=output/spotter_tv/cola_pl; STATUS=output/spotter_tv/STATUS; EV=output/spotter_tv/eval
dx() { docker exec -w /app Sports-Classification "$@"; }
dxi() { docker exec -i -w /app Sports-Classification "$@"; }
st() { echo "$(date '+%F %T') [pl] $*" | dxi tee -a "$STATUS" >/dev/null; }
has() { dx test -s "${2%.*}.tdeed.$1.npz"; }  # has <caché> <vídeo>
ready() { dx test -s "models/tdeed/$1/checkpoint_best.pt"; }
dx mkdir -p "$D/locks" "$EV"

while pgrep -f "cola_iter1.sh" > /dev/null; do sleep 300; done   # no compartir la GPU con la ronda iter1
st "INICIO cola pl (CON_AB=$CON_AB, ENTRENAR=$ENTRENAR, LAB=$LAB)"

# ------------------------------------------------------------------ 1. puntuar AdaSpot en las partes amateur sin anotar
B=backend/storage/videos
PARTES=("$B/d80b919247c2a305/source.mp4" "$B/b8ce677ada73f0bf/source.mp4" "$B/7468cf0bc6ea15a5/source.mp4"
        "$B/1c72cdcd3a4853ba/source.mp4" "$B/0eb2d506c8d406d4/source.mp4" "$B/b28844580f477fb0/source.mp4")  # largas primero
JOBS=(); for v in "${PARTES[@]}"; do JOBS+=("SoccerNetBall_small|AdaSpot_small_adabn|$v"); done
[ "$CON_AB" = 1 ] && for v in "${PARTES[@]}"; do JOBS+=("SoccerNetBall_big_tv1|AdaSpot_big_tv1|$v"); done

score_worker() {  # score_worker <gpu>: coge trabajos libres (candados) hasta acabar
  local g=$1 j m tag v extra key
  for j in "${JOBS[@]}"; do
    IFS='|' read -r m tag v <<< "$j"
    has "$tag" "$v" && continue
    key=$(echo "$j" | md5sum | cut -c1-12); dx mkdir "$D/locks/$key" 2>/dev/null || continue
    extra=""; [[ $tag == *_adabn ]] && extra="--adapt-bn --adapt-bn-clips 150"
    st "GPU $g: puntuando $tag: $v"
    dx bash -c "PYTHONPATH=/app CUDA_VISIBLE_DEVICES=$g python -m scripts.benchmark.adaspot_scores --model $m --videos '$v' \
      $extra >> $D/score_gpu$g.log 2>&1" && has "$tag" "$v" || st "GPU $g: FALLÓ puntuar $tag $v"
  done
}
dx rm -rf "$D/locks"; dx mkdir -p "$D/locks"
score_worker 0 & score_worker 1 & wait
st "puntuadas las partes amateur"

# ------------------------------------------------------------------ 2. consenso y pseudoetiquetas (CPU)
SET=t3_as; [ "$CON_AB" = 1 ] && SET=t3_as_ab
CPU="PYTHONPATH=/app CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4"
dx bash -c "$CPU python -m scripts.spotter_tv.pseudo_etiquetas medir --conjuntos t3 $SET --p-min 0.9 > $D/medir.log 2>&1" \
  || st "FALLÓ medir"
dx bash -c "$CPU python -m scripts.spotter_tv.pseudo_etiquetas generar --regla output/pseudo_etiquetas/regla_$SET.json \
  > $D/generar.log 2>&1" && st "pseudoetiquetas $SET: $(dx tail -n +5 output/pseudo_etiquetas/resumen.md | awk -F'|' '{s+=$6} END {print s}') eventos" \
  || st "FALLÓ generar"
[ "$ENTRENAR" = 1 ] || { st "FIN cola pl (sin entrenar)"; exit 0; }

# ------------------------------------------------------------------ 3. (opcional) afinar con amateur y puntuar
dx grep -q '"amateur"' scripts/spotter_tv/fase1_data.py || { st "fase1_data.SOURCES sin «amateur»: no entreno"; exit 1; }
L=datasets/spotter_tv/labels_pl   # TV de $LAB (enlaces) + amateur/ (pseudoetiquetas)
for s in snbas footpass soccertrack; do dx ln -sfn "../$LAB/$s" "$L/$s"; done
MID="datasets/SoccerNet/england_efl/2019-2020/2019-10-01 - Middlesbrough - Preston North End/720p.mp4"
FP=datasets/SoccerNet/pcbas-2026/videos
VIDEOS=("$FP/game_47.mp4" "$FP/game_18.mp4" "$FP/game_24.mp4" "$MID" "$B/44ce7cc16ec49134/source.mp4" "$B/95cc859503cca46f/source.mp4")
score_tdeed() {  # score_tdeed <gpu> <modelo>
  local g=$1 m=$2 v key
  for v in "${VIDEOS[@]}"; do
    has "$m" "$v" && continue
    key=$(echo "$m|$v" | md5sum | cut -c1-12); dx mkdir "$D/locks/$key" 2>/dev/null || continue
    dx bash -c "PYTHONPATH=/app TDEED_BATCH_SIZE=1 CUDA_VISIBLE_DEVICES=$g python -m core.ball_spotting --source '$v' \
      --model $m >> $D/score_gpu$g.log 2>&1" && has "$m" "$v" || st "GPU $g: FALLÓ puntuar $m $v"
  done
}
for SEED in 0 1; do
  M=SNB_pl1_s$SEED
  if ! ready "$M"; then
    st "INICIO $M (TV de $LAB + amateur 0,15, semilla $SEED; receta SNB_tv3s desde challenge2)"
    dx bash -c "SPOTTER_TV_LABELS=/app/$L PYTHONPATH=/app torchrun --nproc_per_node=2 -m scripts.spotter_tv.train_fase1 $M \
      --sources snbas footpass soccertrack amateur --mix footpass=0.425,snbas=0.28,soccertrack=0.145,amateur=0.15 \
      --epochs 8 --clips-per-epoch 1000 --warmup 1 --batch 4 --workers 6 --eval-first --seed $SEED > output/spotter_tv/$M.log 2>&1"
    st "FIN $M rc=$? ($(grep -oE 'mejor pérdida val [0-9.]+' output/spotter_tv/$M.log | tail -1))"
    ready "$M" || { st "sin checkpoint de $M"; continue; }
  fi
  dx rm -rf "$D/locks"; dx mkdir -p "$D/locks"
  score_tdeed 0 "$M" & score_tdeed 1 "$M" & wait
  st "puntuado $M"
  if ! dx test -s "$EV/$M.txt"; then
    { echo "===== $M  $(date '+%F %T')"; echo "--- EFL val (Middlesbrough)"
      dx python -m scripts.benchmark.eval_prf --model "$M" --dataset efl --split val
      echo "--- FOOTPASS val, pase alto fundido"
      dx python -m scripts.benchmark.eval_prf --model "$M" --dataset pcbas --tag val_merged
    } 2>&1 | dxi tee "$EV/$M.txt" >/dev/null
    st "evaluado $M: $(grep -oE 'F1 [0-9.]+' "$EV/$M.txt" 2>/dev/null | head -2 | tr '\n' ' ')"
  fi
done
st "FIN cola pl"
