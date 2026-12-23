#!/usr/bin/env bash
# Ronda 2 de iteraciones (2026-12-15; opciones nuevas de train_fase1, docs/uso/spotter_tv.md «Opciones del 15-12»).
# Espera a que acabe la ronda 1 (cola_iter1.sh), hace las pruebas de humo en una GPU y entrena, sobre la receta SNB_tv3s
# con las etiquetas de output/spotter_tv/cola_iter2/etiquetas (por defecto labels_r23; se cambia a mano si la ronda 1 dice
# otra cosa), una variante por mecanismo de los artículos:
#   SNB_r23_cw    pérdida ponderada por clase (√ de la inversa de la frecuencia)   [T-DEED pesa igual todas las clases]
#   SNB_r23_hier  cabeza auxiliar por familias de acción                           [PC-SSAS, PCBAS 2026]
#   SNB_r23_zoom  aumento de encuadre (zoom 0,7-1,0)                               [robustez a la realización]
#   SNB_r23_ema   media móvil de los pesos (se puntúa SNB_r23_ema_ema)             [BAA-2, SoccerNet 2026]
#   SNB_r23_c50   control de clip corto (50 frames) para separar contexto de resolución
#   SNB_pl1_s0/_s1 + pseudoetiquetas amateur (15 % de la mezcla, sin negativos)        [autoentrenamiento]
#   SNB_r23_s1120 entrada 1120x630 (clip de 100 frames si el humo cabe en ≤ 15 GB; si no, 50)   [BAA-3, FAANTRA-WS]
# cola_iter2_reintento.sh (2026-12-16): copia de cola_iter2.sh que espera a que acabe y repite lo que falló
# (SNB_r23_hier y SNB_r23_s1120: OOM al arrancar con memoria aún ocupada por la puntuación anterior); antes de
# cada entrenamiento espera a que las dos GPU estén libres. Lo hecho se salta.
# Reanudable. Uso (host): setsid nohup bash scripts/spotter_tv/cola_iter2_reintento.sh > /dev/null 2>&1 < /dev/null &
set -u -o pipefail
cd "$(dirname "$0")/../.."
D=output/spotter_tv/cola_iter2; STATUS=output/spotter_tv/STATUS; EV=output/spotter_tv/eval
dx() { docker exec -w /app Sports-Classification "$@"; }
dxi() { docker exec -i -w /app Sports-Classification "$@"; }
st() { echo "$(date '+%F %T') [iter2b] $*" | dxi tee -a "$STATUS" >/dev/null; }
has() { dx test -s "${2%.*}.tdeed.$1.npz"; }
ready() { dx test -s "models/tdeed/$1/checkpoint_best.pt"; }
dx mkdir -p "$D/locks" "$EV"

st "esperando a que acabe cola_iter2"
until grep -q "\[iter2\] FIN cola iter2" "$STATUS"; do sleep 120; done
LAB=$(dx cat "$D/etiquetas" 2>/dev/null || echo labels_r23); LAB=${LAB//[[:space:]]/}
P="SPOTTER_TV_LABELS=/app/datasets/spotter_tv/$LAB PYTHONPATH=/app"
st "INICIO reintento de la ronda 2 con etiquetas $LAB"

# 1) humo: una GPU, unos minutos cada uno
humo() {  # humo <nombre> <opciones...>
  local n=$1; shift
  dx bash -c "grep -q 'VRAM pico' output/spotter_tv/$n.log" 2>/dev/null && return 0
  dx bash -c "$P CUDA_VISIBLE_DEVICES=0 python -m scripts.spotter_tv.train_fase1 $n --smoke --gpus 0 $* > output/spotter_tv/$n.log 2>&1"
  st "humo $n rc=$?: $(grep -oE 'VRAM pico [0-9.]+ GB|[0-9.]+ s/clip' output/spotter_tv/$n.log | tail -2 | tr '\n' ' ')"
}
humo humo_cw --class-weights sqrt
humo humo_hier --hier-aux 0.5
humo humo_zoom --zoom-aug 0.5,0.7,1.0
humo humo_ema --ema 0.999
humo humo_s1120_c100 --size 1120x630
humo humo_s1120_c50 --size 1120x630 --config SoccerNetBall_challenge2_c50
pico=$(grep -oE "VRAM pico [0-9.]+" output/spotter_tv/humo_s1120_c100.log | tail -1 | grep -oE "[0-9.]+")
if [ -n "$pico" ] && awk "BEGIN{exit !($pico <= 15.0)}"; then S1120="--size 1120x630"; else S1120="--size 1120x630 --config SoccerNetBall_challenge2_c50 --clips-per-epoch 2000"; fi
st "resolución: pico ${pico:-?} GB con 100 frames -> $S1120"

MID="datasets/SoccerNet/england_efl/2019-2020/2019-10-01 - Middlesbrough - Preston North End/720p.mp4"
FP=datasets/SoccerNet/pcbas-2026/videos
VIDEOS=("$FP/game_47.mp4" "$FP/game_18.mp4" "$FP/game_24.mp4" "$MID"
        backend/storage/videos/44ce7cc16ec49134/source.mp4 backend/storage/videos/95cc859503cca46f/source.mp4)
# nombre|carpeta de etiquetas|fuentes y mezcla|opciones. Las pseudoetiquetas amateur (scripts/spotter_tv/pseudo_etiquetas.py,
# regla t3, 740 eventos en 3 partidos sin anotar) van en labels_pl, con las fuentes de TV enlazadas a labels_r23.
TV="--sources snbas footpass soccertrack --mix footpass=0.5,snbas=0.33,soccertrack=0.17"
PL="--sources snbas footpass soccertrack amateur --mix footpass=0.425,snbas=0.28,soccertrack=0.145,amateur=0.15"
RUNS=("SNB_r23_cw|$LAB|$TV|--class-weights sqrt --seed 0" "SNB_pl1_s0|labels_pl|$PL|--seed 0"
      "SNB_r23_hier|$LAB|$TV|--hier-aux 0.5 --seed 0" "SNB_r23_zoom|$LAB|$TV|--zoom-aug 0.5,0.7,1.0 --seed 0"
      "SNB_r23_s1120|$LAB|$TV|$S1120 --seed 0" "SNB_r23_c50|$LAB|$TV|--config SoccerNetBall_challenge2_c50 --clips-per-epoch 2000 --seed 0"
      "SNB_pl1_s1|labels_pl|$PL|--seed 1" "SNB_r23_ema|$LAB|$TV|--ema 0.999 --seed 0")

gpu_libre() {  # espera (máx. 30 min) a que ninguna GPU tenga más de 1,5 GB ocupados
  local u i
  for i in $(seq 60); do
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ "$u" -lt 1500 ] && return 0; sleep 30
  done
  st "GPU aún con $u MiB ocupados tras 30 min: arranco igual"
}
score_worker() {  # score_worker <gpu> <modelo>
  local g=$1 m=$2 v key
  for v in "${VIDEOS[@]}"; do
    has "$m" "$v" && continue
    key=$(echo "$m|$v" | md5sum | cut -c1-12); dx mkdir "$D/locks/$key" 2>/dev/null || continue
    dx bash -c "PYTHONPATH=/app TDEED_BATCH_SIZE=1 CUDA_VISIBLE_DEVICES=$g python -m core.ball_spotting --source '$v' \
      --model $m >> $D/score_gpu$g.log 2>&1" && has "$m" "$v" || st "GPU $g: FALLÓ puntuar $m $v"
  done
}
evaluar() {  # evaluar <modelo>: la vara de medir común (scripts/spotter_tv/evaluar_iteracion.py, CPU) -> output/spotter_tv/iteraciones.md
  local m=$1
  dx test -s "$EV/$m.txt" && return 0
  dx bash -c "PYTHONPATH=/app CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python -m scripts.spotter_tv.evaluar_iteracion $m \
    --titulo 'ronda 2: $m' > $EV/$m.txt 2>&1"
  st "evaluado $m (output/spotter_tv/iteraciones.md)"
}

# referencias de la ronda 1 sin cachés amateur (las necesita la vara de medir)
for m in SNB_tv3s SNB_tv3s_s1; do
  ready "$m" || continue
  dx rm -rf "$D/locks"; dx mkdir -p "$D/locks"
  score_worker 0 "$m" & score_worker 1 "$m" & wait
done

for r in "${RUNS[@]}"; do
  IFS='|' read -r M RLAB SRC OPT <<< "$r"
  if ! ready "$M"; then
    gpu_libre
    st "INICIO $M (etiquetas $RLAB; $OPT)"
    dx bash -c "SPOTTER_TV_LABELS=/app/datasets/spotter_tv/$RLAB PYTHONPATH=/app torchrun --nproc_per_node=2 \
      -m scripts.spotter_tv.train_fase1 $M $SRC --epochs 8 --clips-per-epoch 1000 --warmup 1 --batch 4 --workers 6 \
      --eval-first $OPT > output/spotter_tv/$M.log 2>&1"
    st "FIN $M rc=$? ($(grep -oE 'mejor pérdida val [0-9.]+' output/spotter_tv/$M.log | tail -1))"
    ready "$M" || { st "sin checkpoint de $M: sigo"; continue; }
  fi
  for m in "$M" $(ready "${M}_ema" && echo "${M}_ema"); do
    dx rm -rf "$D/locks"; dx mkdir -p "$D/locks"
    score_worker 0 "$m" & score_worker 1 "$m" & wait
    st "puntuado $m"; evaluar "$m"
  done
done
st "FIN cola iter2"
