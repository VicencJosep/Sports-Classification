#!/usr/bin/env bash
# Cola de arquitectura (noche del 2026-12-06 → 07; sesión «arquitectura», permiso del usuario para toda la noche).
# Pregunta: ¿un backbone 3D (X3D-M, Kinetics-400, el que usan TAAD/PAVE por jugador) en lugar del RegNetY-800MF + GSF de
# T-DEED mejora la evidencia por fotograma con la MISMA receta de datos de SNB_tv3? Control: el mismo entrenador con el
# RegNetY-800MF de ImageNet (ARQ_rny008i), para separar «3D» de «backbone sin preentrenar en fútbol».
# 1) ARQ_x3dm  (DDP 2 GPU, 5 épocas × 4000 clips, footpass 0,5 / snbas 0,33 / soccertrack 0,17, lr 2e-4 backbone, 1e-4 temporal)
# 2) Puntuar Middlesbrough + FOOTPASS val (3) → eval mAP / F1 (CPU) → output/arquitectura/eval/<modelo>.txt
# 3) Puntuar Vandalia + La Roca → eval_gt_prf con el protocolo de §7.26 (umbral de Vandalia aplicado a La Roca)
# 4) Si las GPU siguen libres: control ARQ_rny008i (misma cola). Criterios escritos antes (docs/comparativa_benchmark/7.31):
#    no-regresión Middlesbrough F1 ≥ 85,5; FOOTPASS val F1 frente a SNB_tv3 (82,3); tiro en FOOTPASS val (68) y en amateur.
# Espera a que las GPU estén libres antes de cada trabajo (GPU compartida con la otra sesión). Reanudable.
# Uso (host):  setsid nohup bash scripts/arquitectura/cola_arq.sh > /dev/null 2>&1 < /dev/null &
set -u -o pipefail
cd "$(dirname "$0")/../.."
D=output/arquitectura; STATUS=output/spotter_tv/STATUS; EV=output/arquitectura/eval
dx() { docker exec -w /app Sports-Classification "$@"; }
dxi() { docker exec -i -w /app Sports-Classification "$@"; }
st() { echo "$(date '+%F %T') [arq] $*" | dxi tee -a "$STATUS" >/dev/null; echo "$(date '+%F %T') $*" >> "$D/cola.log"; }
has() { dx test -s "${2%.*}.tdeed.$1.npz"; }
ready() { dx test -s "models/arquitectura/$1/checkpoint_best.pt"; }
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" | tr -d ' '; }
wait_free() {  # wait_free <gpu...>: espera a que todas tengan < 600 MB usados
  local g; while :; do local ok=1; for g in "$@"; do [ "$(gpu_used "$g")" -lt 600 ] || ok=0; done; [ $ok = 1 ] && return 0; sleep 120; done; }
dx mkdir -p "$D" "$EV"

MID="datasets/SoccerNet/england_efl/2019-2020/2019-10-01 - Middlesbrough - Preston North End/720p.mp4"
FOOTPASS=(datasets/SoccerNet/pcbas-2026/videos/game_18.mp4 datasets/SoccerNet/pcbas-2026/videos/game_24.mp4
          datasets/SoccerNet/pcbas-2026/videos/game_47.mp4)
VAND=backend/storage/videos/44ce7cc16ec49134/source.mp4; ROCA=backend/storage/videos/95cc859503cca46f/source.mp4
VAND_GT=backend/storage/outputs/3905c2d4ba0500a8/full/review/ground_truth_00m00-91m23.csv; VAND_SPAN="2762 5484"
ROCA_GT=backend/storage/outputs/1282a31e4856133b/full/review/ground_truth_00m00-107m26.csv; ROCA_SPAN="194 3193"

train() {  # train <nombre> <arch> [extra...]  (DDP en las dos GPU)
  local n=$1 arch=$2; shift 2
  ready "$n" && { st "$n ya entrenado"; return 0; }
  wait_free 0 1
  st "INICIO $n (DDP 2 GPU; $arch; footpass 0,5 / snbas 0,33 / soccertrack 0,17; 5 épocas × 4000; lr 2e-4 / 1e-4; $*)"
  dx bash -c "PYTHONPATH=/app torchrun --nproc_per_node=2 -m scripts.arquitectura.entrenar $n --arch $arch \
    --epochs 5 --clips-per-epoch 4000 --batch 4 --per-step 1 --workers 6 --lr 2e-4 --eval-first --resume $* \
    > $D/$n.log 2>&1"
  st "FIN $n rc=$?"
}
score() {  # score <gpu> <modelo> <vídeo...>
  local g=$1 m=$2; shift 2; local v todo=()
  for v in "$@"; do has "$m" "$v" || todo+=("$v"); done
  [ ${#todo[@]} = 0 ] && return 0
  wait_free "$g"
  st "GPU $g: puntuando $m: ${todo[*]##*/}"
  dx env PYTHONPATH=/app CUDA_VISIBLE_DEVICES="$g" python -m scripts.arquitectura.puntuar --model "$m" --batch 2 \
    --source "${todo[@]}" >> "$D/puntuar_$m.log" 2>&1 || st "GPU $g: FALLÓ puntuar $m"
}
eval_tv() {  # CPU: Middlesbrough (EFL val) y FOOTPASS val
  local m=$1
  { echo "===== $m  $(date '+%F %T')"; echo "--- EFL val (Middlesbrough)"
    dx python -m scripts.benchmark.eval_bas --model "$m" --split val --metrics at1 tight
    dx python -m scripts.benchmark.eval_prf --model "$m" --dataset efl --split val
    echo "--- FOOTPASS val, pase alto fundido (mAP@1, tight)"
    dx python -m scripts.benchmark.eval_bas --model "$m" --dataset pcbas --metrics at1 tight --merge-high-pass
    dx python -m scripts.benchmark.eval_prf --model "$m" --dataset pcbas --tag val_merged
    dx python -m scripts.benchmark.eval_prf --model "$m" --dataset pcbas --tag val_merged --cv-games
  } 2>&1 | dxi bash -c "cat > /app/$EV/$m.txt"; st "evaluado $m (TV) -> $EV/$m.txt"  # la carpeta eval/ es de root: escribe desde el contenedor
}
eval_amateur() {  # CPU: Vandalia (ajuste) y La Roca (umbral de Vandalia), con SNB_tv3 y producción de referencia
  local m=$1 M="$1 SNB_tv3 SoccerNetBall_challenge2"
  dx python -m scripts.benchmark.eval_gt_prf --gt $VAND_GT --video $VAND --models $M --span $VAND_SPAN --fps 29.97002997 \
    --cv-minutes --md-out "$EV/vandalia_$m.eval.md" --json-out "$EV/vandalia_$m.eval.json" > "$D/eval_vand_$m.log" 2>&1
  dx python -m scripts.benchmark.eval_gt_prf --gt $ROCA_GT --video $ROCA --models $M --span $ROCA_SPAN --fps 30 --cv-minutes \
    --threshold-from "$EV/vandalia_$m.eval.json" --md-out "$EV/la_roca_$m.eval.md" --json-out "$EV/la_roca_$m.eval.json" > "$D/eval_roca_$m.log" 2>&1
  st "evaluado $m (amateur) -> $EV/{vandalia,la_roca}_$m.eval.md"
}
pipeline() {  # pipeline <modelo>: puntuar (dos GPU) y evaluar
  local m=$1
  ready "$m" || { st "$m sin checkpoint: no se puntúa"; return 1; }
  score 0 "$m" "$MID" "${FOOTPASS[0]}" & score 1 "$m" "${FOOTPASS[1]}" "${FOOTPASS[2]}" & wait
  eval_tv "$m" &
  score 0 "$m" "$VAND" & score 1 "$m" "$ROCA" & wait
  eval_amateur "$m"
  wait
}

st "cola de arquitectura lanzada (X3D-M y control RegNetY-800MF ImageNet; ocupa las dos GPU)"
train ARQ_x3dm x3d_m
pipeline ARQ_x3dm
train ARQ_rny008i rny008_gsf
pipeline ARQ_rny008i
st "FIN de la cola de arquitectura"
