#!/usr/bin/env bash
# Ronda 1 de iteraciones (2026-12-15, GPU libre por decisión del usuario; §7.38 §8 R2-R3): la receta de SNB_tv3s
# (challenge2 + FOOTPASS 0,5 / SN-BAS 0,33 / SoccerTrack 0,17, 8 × 1000 clips, SequentialLR) con las etiquetas arregladas:
#   SNB_r23_s0/_s1  bloqueo y entrada fuera de las clases completas de FOOTPASS + eventos G2 (sin jugadores en plano) a «ignorar»
#   SNB_tv3s_s1     control: la receta de siempre con otra semilla (SNB_tv3s es la semilla 0)
#   SNB_r2_s0       solo bloqueo y entrada        SNB_r3_s0   solo G2 a «ignorar»
# Cada modelo se puntúa justo después de entrenar (Middlesbrough, FOOTPASS val ×3, Vandalia, La Roca; dos GPU) y se evalúa
# en CPU con eval_prf (como cola_tv3s.sh). La evaluación completa (radiografia_clases, verdad limpia) va aparte.
# Reanudable: salta lo hecho. Uso (host): setsid nohup bash scripts/spotter_tv/cola_iter1.sh > /dev/null 2>&1 < /dev/null &
set -u -o pipefail
cd "$(dirname "$0")/../.."
D=output/spotter_tv/cola_iter1; STATUS=output/spotter_tv/STATUS; EV=output/spotter_tv/eval
dx() { docker exec -w /app Sports-Classification "$@"; }
dxi() { docker exec -i -w /app Sports-Classification "$@"; }
st() { echo "$(date '+%F %T') [iter1] $*" | dxi tee -a "$STATUS" >/dev/null; }
has() { dx test -s "${2%.*}.tdeed.$1.npz"; }
ready() { dx test -s "models/tdeed/$1/checkpoint_best.pt"; }
dx mkdir -p "$D/locks" "$EV"

MID="datasets/SoccerNet/england_efl/2019-2020/2019-10-01 - Middlesbrough - Preston North End/720p.mp4"
FP=datasets/SoccerNet/pcbas-2026/videos
VIDEOS=("$FP/game_47.mp4" "$FP/game_18.mp4" "$FP/game_24.mp4" "$MID"
        backend/storage/videos/44ce7cc16ec49134/source.mp4 backend/storage/videos/95cc859503cca46f/source.mp4)
RUNS=("SNB_r23_s0|labels_r23|0" "SNB_tv3s_s1|labels|1" "SNB_r23_s1|labels_r23|1" "SNB_r2_s0|labels_r2|0" "SNB_r3_s0|labels_r3|0")

score_worker() {  # score_worker <gpu> <modelo>: coge vídeos libres (candados) y los puntúa
  local g=$1 m=$2 v key
  for v in "${VIDEOS[@]}"; do
    has "$m" "$v" && continue
    key=$(echo "$m|$v" | md5sum | cut -c1-12); dx mkdir "$D/locks/$key" 2>/dev/null || continue
    dx bash -c "PYTHONPATH=/app TDEED_BATCH_SIZE=1 CUDA_VISIBLE_DEVICES=$g python -m core.ball_spotting --source '$v' \
      --model $m >> $D/score_gpu$g.log 2>&1" && has "$m" "$v" || st "GPU $g: FALLÓ puntuar $m $v"
  done
}

for r in "${RUNS[@]}"; do
  IFS='|' read -r M LAB SEED <<< "$r"
  if ! ready "$M"; then
    st "INICIO $M (etiquetas $LAB, semilla $SEED; receta SNB_tv3s)"
    dx bash -c "SPOTTER_TV_LABELS=/app/datasets/spotter_tv/$LAB PYTHONPATH=/app torchrun --nproc_per_node=2 \
      -m scripts.spotter_tv.train_fase1 $M --sources snbas footpass soccertrack --mix footpass=0.5,snbas=0.33,soccertrack=0.17 \
      --epochs 8 --clips-per-epoch 1000 --warmup 1 --batch 4 --workers 6 --eval-first --seed $SEED > output/spotter_tv/$M.log 2>&1"
    st "FIN $M rc=$? ($(grep -oE 'mejor pérdida val [0-9.]+' output/spotter_tv/$M.log | tail -1))"
    ready "$M" || { st "sin checkpoint de $M: sigo con el siguiente"; continue; }
  fi
  dx rm -rf "$D/locks"; dx mkdir -p "$D/locks"
  score_worker 0 "$M" & score_worker 1 "$M" & wait
  st "puntuado $M"
  if ! dx test -s "$EV/$M.txt"; then
    { echo "===== $M  $(date '+%F %T')"; echo "--- EFL val (Middlesbrough)"
      dx python -m scripts.benchmark.eval_prf --model "$M" --dataset efl --split val
      echo "--- FOOTPASS val, pase alto fundido"
      dx python -m scripts.benchmark.eval_prf --model "$M" --dataset pcbas --tag val_merged
      dx python -m scripts.benchmark.eval_prf --model "$M" --dataset pcbas --tag val_merged --cv-games
    } 2>&1 | dxi tee "$EV/$M.txt" >/dev/null
    st "evaluado $M: $(grep -oE 'F1 [0-9.]+' "$EV/$M.txt" 2>/dev/null | head -2 | tr '\n' ' ')"
  fi
done
st "FIN cola iter1"
