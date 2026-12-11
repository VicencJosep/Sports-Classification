#!/usr/bin/env bash
# Cola de la noche del 2026-12-04 (GPU aprobada): espera a que las dos GPU queden libres (fin de cola_tv3L), hace la prueba
# de humo de train_adaspot.py en la GPU 0 (VRAM y s/clip) y, si el pico cabe en 16 GB, afina AdaSpot-b con la receta de la
# fase 1 (SoccerNetBall_big_tv1: footpass 0,5 / snbas 0,33 / soccertrack 0,17; 6 épocas; DDP 2 GPU). Después lo puntúa en
# Middlesbrough y FOOTPASS val (adaspot_scores, caché AdaSpot_big_tv1) y lo evalúa en CPU. No empieza puntuaciones nuevas
# después de las 07:45. Reanudable: salta lo hecho.
# Uso (host):  setsid nohup bash scripts/spotter_tv/cola_adaspot.sh > /dev/null 2>&1 < /dev/null &
set -u -o pipefail
cd "$(dirname "$0")/../.."
STATUS=output/spotter_tv/STATUS; EV=output/spotter_tv/eval; M=SoccerNetBall_big_tv1; TAG=AdaSpot_big_tv1
FIN=${FIN:-$(date -d "tomorrow 07:45" +%s)}  # FIN en el entorno = límite absoluto (lo fija run_amateur_tv3L.sh)
dx() { docker exec -w /app Sports-Classification "$@"; }
dxi() { docker exec -i -w /app Sports-Classification "$@"; }
st() { echo "$(date '+%F %T') [adaspot] $*" | dxi tee -a "$STATUS" >/dev/null; }
tarde() { [ "$(date +%s)" -ge "$FIN" ]; }
free_mb() { nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F', ' '{print $2-$1}' | sort -n | head -1; }
has() { dx test -s "${1%.*}.tdeed.$TAG.npz"; }
MID="datasets/SoccerNet/england_efl/2019-2020/2019-10-01 - Middlesbrough - Preston North End/720p.mp4"
FOOTPASS=(datasets/SoccerNet/pcbas-2026/videos/game_18.mp4 datasets/SoccerNet/pcbas-2026/videos/game_24.mp4
          datasets/SoccerNet/pcbas-2026/videos/game_47.mp4)

# 0) GPU libres (las dos con ≥ 15 GB)
st "esperando las dos GPU libres para el humo de AdaSpot"
until [ "$(free_mb)" -ge 15000 ] && ! pgrep -f '[c]ola_tv3L.sh' >/dev/null; do sleep 120; done

# 1) humo
if ! dx test -s "models/adaspot/weights/$M-1/checkpoint_best.pt"; then
  st "humo de train_adaspot (GPU 0; 40 clips; 1 clip/pasada)"
  dx bash -c "PYTHONPATH=/app python -m scripts.spotter_tv.train_adaspot humo_ada --smoke --gpus 0 --per-step 1 --batch 4 \
    > output/spotter_tv/humo_adaspot.log 2>&1"; rc=$?
  pico=$(grep -oE "VRAM pico [0-9.]+" output/spotter_tv/humo_adaspot.log | tail -1 | grep -oE "[0-9.]+")
  sclip=$(grep -oE "[0-9.]+ s/clip" output/spotter_tv/humo_adaspot.log | tail -1)
  st "humo rc=$rc, VRAM pico ${pico:-?} GB, ${sclip:-? s/clip}"
  if [ "$rc" != 0 ] || [ -z "$pico" ] || awk "BEGIN{exit !($pico > 15.0)}"; then st "AdaSpot no cabe o falló el humo: paro"; exit 1; fi
  # 2) afinado, DDP
  st "INICIO $M (DDP 2 GPU; footpass 0,5 / snbas 0,33 / soccertrack 0,17; lr 1e-4; 6 épocas; radi 0; --eval-first)"
  dx bash -c "PYTHONPATH=/app torchrun --nproc_per_node=2 -m scripts.spotter_tv.train_adaspot $M \
    --sources snbas footpass soccertrack --mix footpass=0.5,snbas=0.33,soccertrack=0.17 --epochs 6 --clips-per-epoch 4000 \
    --batch 4 --per-step 2 --workers 6 --eval-first > output/spotter_tv/$M.log 2>&1"
  st "FIN $M rc=$?"
  dx test -s "models/adaspot/weights/$M-1/checkpoint_best.pt" || { st "sin checkpoint de $M: paro"; exit 1; }
fi

# 3) puntuar (una GPU por vídeo, a pares) y evaluar
score() {  # score <gpu> <vídeo>
  has "$2" && return 0
  tarde && { st "GPU $1: límite 07:45, no puntúo $(basename "$(dirname "$2")")"; return 1; }
  st "GPU $1: puntuando $M: $2"
  dx env PYTHONPATH=/app CUDA_VISIBLE_DEVICES="$1" python -m scripts.benchmark.adaspot_scores --model $M --videos "$2" \
    > /dev/null 2>&1 && has "$2" || st "GPU $1: FALLÓ puntuar $M $2"
}
score 0 "$MID" & score 1 "${FOOTPASS[0]}" & wait
score 0 "${FOOTPASS[1]}" & score 1 "${FOOTPASS[2]}" & wait
{ echo "===== $TAG  $(date '+%F %T')"; echo "--- EFL val (Middlesbrough)"
  dx python -m scripts.benchmark.eval_bas --model $TAG --split val --metrics at1 tight
  dx python -m scripts.benchmark.eval_prf --model $TAG --dataset efl --split val
  echo "--- FOOTPASS val, pase alto fundido (mAP@1, tight)"
  dx python -m scripts.benchmark.eval_bas --model $TAG --dataset pcbas --metrics at1 tight --merge-high-pass
  dx python -m scripts.benchmark.eval_prf --model $TAG --dataset pcbas --tag val_merged
} 2>&1 | dxi tee -a "$EV/$TAG.txt" >/dev/null
st "evaluado $TAG -> $EV/$TAG.txt; FIN cola adaspot"
