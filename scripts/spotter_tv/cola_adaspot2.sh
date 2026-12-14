#!/usr/bin/env bash
# Cola del fin de semana del 2026-12-12 (GPU aprobada por el usuario; estudio §7.35): tres afinados de AdaSpot con la receta
# de la fase 1, uno tras otro en DDP (2 GPU), cada uno puntuado en Middlesbrough, FOOTPASS val (3), Vandalia y La Roca
# (amateur también con AdaBN) y evaluado en CPU:
#   SoccerNetBall_small_tv1  AdaSpot-s, misma receta que AdaSpot_big_tv1 (footpass 0,5 / snbas 0,33 / soccertrack 0,17)
#   SoccerNetBall_big_tv2r2  AdaSpot-b, misma receta con 2 fotogramas positivos a cada lado del evento (--radi 2)
#   SoccerNetBall_big_tv2sn  AdaSpot-b con SoccerNet-v2 en la mezcla (AdaSpot no lo ha visto); validación sin SN-v2
# Pruebas de humo antes (-s y -b con SN-v2: VRAM y lectura del vídeo de SN-v2). Reanudable: salta lo hecho.
# Uso (host):  setsid nohup bash scripts/spotter_tv/cola_adaspot2.sh > /dev/null 2>&1 < /dev/null &
set -u -o pipefail
cd "$(dirname "$0")/../.."
STATUS=output/spotter_tv/STATUS; EV=output/spotter_tv/eval; AM=output/adaspot_estudio
dx() { docker exec -w /app Sports-Classification "$@"; }
dxi() { docker exec -i -w /app Sports-Classification "$@"; }
st() { echo "$(date '+%F %T') [adaspot2] $*" | dxi tee -a "$STATUS" >/dev/null; }
free_mb() { nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F', ' '{print $2-$1}' | sort -n | head -1; }
has() { dx test -s "${2%.*}.tdeed.$1.npz"; }  # has <tag> <vídeo>
MID="datasets/SoccerNet/england_efl/2019-2020/2019-10-01 - Middlesbrough - Preston North End/720p.mp4"
FOOTPASS=(datasets/SoccerNet/pcbas-2026/videos/game_18.mp4 datasets/SoccerNet/pcbas-2026/videos/game_24.mp4
          datasets/SoccerNet/pcbas-2026/videos/game_47.mp4)
VAND=backend/storage/videos/44ce7cc16ec49134/source.mp4; ROCA=backend/storage/videos/95cc859503cca46f/source.mp4
VAND_GT=backend/storage/outputs/3905c2d4ba0500a8/full/review/ground_truth_00m00-91m23.csv
ROCA_GT=backend/storage/outputs/1282a31e4856133b/full/review/ground_truth_00m00-107m26.csv
REC="--mix footpass=0.5,snbas=0.33,soccertrack=0.17"
COMUN="--epochs 6 --clips-per-epoch 4000 --batch 4 --per-step 2 --workers 6 --eval-first --resume"

st "esperando las dos GPU libres"
until [ "$(free_mb)" -ge 15000 ] && ! dx pgrep -f "[t]rain_adaspot" >/dev/null; do sleep 120; done
dx mkdir -p "$AM"

humo() {  # humo <nombre> <args...>: VRAM pico y s/clip en la GPU 0; para si no cabe
  local n=$1; shift
  dx test -s "output/spotter_tv/$n.log" && grep -q "VRAM pico" "output/spotter_tv/$n.log" && return 0
  st "humo $n"
  dx bash -c "PYTHONPATH=/app python -m scripts.spotter_tv.train_adaspot $n --smoke --gpus 0 --per-step 1 --batch 4 $* \
    > output/spotter_tv/$n.log 2>&1"; local rc=$?
  local pico; pico=$(grep -oE "VRAM pico [0-9.]+" "output/spotter_tv/$n.log" | tail -1 | grep -oE "[0-9.]+")
  st "humo $n rc=$rc, VRAM pico ${pico:-?} GB, $(grep -oE "[0-9.]+ s/clip" "output/spotter_tv/$n.log" | tail -1)"
  [ "$rc" = 0 ] && [ -n "$pico" ] && awk "BEGIN{exit !($pico <= 15.0)}"
}

entrenar() {  # entrenar <nombre> <args...>
  local m=$1; shift
  if dx python -c "import json,sys; sys.exit(0 if max(h['epoch'] for h in json.load(open('models/adaspot/weights/$m-1/hist.json')))>=5 else 1)" 2>/dev/null; then
    return 0; fi
  st "INICIO $m ($*)"
  dx bash -c "PYTHONPATH=/app torchrun --nproc_per_node=2 -m scripts.spotter_tv.train_adaspot $m $* $COMUN \
    >> output/spotter_tv/$m.log 2>&1"
  st "FIN $m rc=$?"
  dx test -s "models/adaspot/weights/$m-1/checkpoint_best.pt"
}

score() {  # score <gpu> <modelo> <vídeo> [--adapt-bn]: caché AdaSpot_<resto>[_adabn]
  local tag="AdaSpot_${2#SoccerNetBall_}${4:+_adabn}" extra=""
  [ -n "${4:-}" ] && extra="--adapt-bn --adapt-bn-clips 150"
  has "$tag" "$3" && return 0
  st "GPU $1: puntuando $tag: $3"
  # el registro se escribe desde el contenedor: output/spotter_tv es de root (el 13-12 la redirección desde el host falló)
  dx bash -c "PYTHONPATH=/app CUDA_VISIBLE_DEVICES=$1 python -m scripts.benchmark.adaspot_scores --model $2 --videos '$3' $extra \
    >> output/spotter_tv/score_$tag.log 2>&1" && has "$tag" "$3" || st "GPU $1: FALLÓ puntuar $tag $3"
}

evaluar() {  # evaluar <tag>: TV y amateur en CPU
  local t=$1
  has "$t" "$MID" && has "$t" "${FOOTPASS[2]}" || { st "faltan cachés de TV de $t: no evalúo TV"; }
  has "$t" "$MID" && has "$t" "${FOOTPASS[2]}" && { [ -s "$EV/$t.txt" ] || { echo "===== $t  $(date '+%F %T')"; echo "--- EFL val (Middlesbrough)"
    dx python -m scripts.benchmark.eval_bas --model "$t" --split val --metrics at1 tight
    dx python -m scripts.benchmark.eval_prf --model "$t" --dataset efl --split val
    echo "--- FOOTPASS val, pase alto fundido (mAP@1, tight)"
    dx python -m scripts.benchmark.eval_bas --model "$t" --dataset pcbas --metrics at1 tight --merge-high-pass
    dx python -m scripts.benchmark.eval_prf --model "$t" --dataset pcbas --tag val_merged
    dx python -m scripts.benchmark.eval_prf --model "$t" --dataset pcbas --tag val_merged --cv-games
  } 2>&1 | dxi tee "$EV/$t.txt" >/dev/null; }
  for x in "$t" "${t}_adabn"; do
    dx test -s "$AM/roca_$x.json" && continue
    has "$x" "$VAND" && has "$x" "$ROCA" || { st "faltan cachés amateur de $x"; continue; }
    dx python -m scripts.benchmark.eval_gt_prf --gt $VAND_GT --video $VAND --models "$x" --span 2762 5484 --fps 29.97002997 \
      --cv-minutes --md-out "$AM/vand_$x.md" --json-out "$AM/vand_$x.json" > /dev/null 2>&1
    dx python -m scripts.benchmark.eval_gt_prf --gt $ROCA_GT --video $ROCA --models "$x" --span 194 3193 --fps 30 --cv-minutes \
      --threshold-from "$AM/vand_$x.json" --md-out "$AM/roca_$x.md" --json-out "$AM/roca_$x.json" > /dev/null 2>&1
  done
  st "evaluado $t -> $EV/$t.txt y $AM/{vand,roca}_$t*.md"
}

uno() {  # uno <nombre> <args de entrenamiento...>
  local m=$1; shift
  entrenar "$m" "$@" || { st "sin checkpoint de $m: sigo con el siguiente"; return 1; }
  score 0 "$m" "$MID" & score 1 "$m" "${FOOTPASS[0]}" & wait
  score 0 "$m" "${FOOTPASS[1]}" & score 1 "$m" "${FOOTPASS[2]}" & wait
  score 0 "$m" "$VAND" & score 1 "$m" "$ROCA" & wait
  score 0 "$m" "$VAND" adabn & score 1 "$m" "$ROCA" adabn & wait
  evaluar "AdaSpot_${m#SoccerNetBall_}"
}

humo humo_ada_small --base SoccerNetBall_small && uno SoccerNetBall_small_tv1 --base SoccerNetBall_small $REC \
  || st "SoccerNetBall_small_tv1 no terminó (humo o entrenamiento)"
uno SoccerNetBall_big_tv2r2 $REC --radi 2
humo humo_ada_sn --sources snbas snv2 footpass soccertrack --mix footpass=0.4,snbas=0.25,snv2=0.2,soccertrack=0.15 \
  --val-sources snbas footpass soccertrack \
  && uno SoccerNetBall_big_tv2sn --sources snbas snv2 footpass soccertrack \
       --mix footpass=0.4,snbas=0.25,snv2=0.2,soccertrack=0.15 --val-sources snbas footpass soccertrack \
  || st "SoccerNetBall_big_tv2sn no terminó (humo o entrenamiento)"
st "FIN cola adaspot2"
