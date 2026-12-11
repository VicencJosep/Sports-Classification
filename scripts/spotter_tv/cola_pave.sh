#!/usr/bin/env bash
# Cola PAVE de la mañana del 11-12 (visto bueno del usuario la noche del 10-12: «usa las GPU que haga falta»). Espera al FIN
# de la cola 2 de arquitectura (X3D 25 fps) y encadena lo que de PAVE (arXiv 2606.28389) necesita GPU, a la luz del banco CPU
# de la noche (§7.33: el ensemble homogéneo de la receta no aporta; el heterogéneo mejora el umbral que viaja y, con el tiro
# puntuado por máximo, une los tiros que ve cada spotter):
#   GPU 0: SNB_tv5_bg05 = receta de SNB_tv3 (fuentes, mezcla, semilla 0, 2 épocas) con el fondo a 0,05 en la pérdida
#          (SPOTTER_TV_FG_WEIGHT=20; por defecto 5). Pregunta: ¿el peso del fondo de PAVE mueve algo con T-DEED?
#          Después lo puntúa en Middlesbrough, FOOTPASS val, Vandalia y La Roca y lo evalúa.
#   GPU 1: puntúa en Vandalia y La Roca los dos miembros DIVERSOS que faltan (AdaSpot_big_tv1 y SNB_tv4_clean) y mide el
#          ensemble heterogéneo hetC (SNB_tv3 + SNB_tv4_clean + producción + AdaSpot_big_tv1) en amateur, con y sin tiro
#          por máximo, y hetD (hetC + AdaSpot AdaBN + ARQ_x3dm).
# Resultados: output/pave/eval/ (TV: <modelo>.txt; amateur: {vandalia,la_roca}_<nombre>.eval.md). STATUS con etiqueta [pave-gpu].
# Uso (host):  setsid nohup bash scripts/spotter_tv/cola_pave.sh > /dev/null 2>&1 < /dev/null &
set -u -o pipefail
cd "$(dirname "$0")/../.."
D=output/pave; EV=$D/eval; mkdir -p "$EV" "$D/locks"
dx() { docker exec -w /app Sports-Classification "$@"; }
dxi() { docker exec -i -w /app Sports-Classification "$@"; }
st() { echo "$(date '+%F %T') [pave-gpu] $*" | tee -a "$D/cola.log" | dxi tee -a /app/output/spotter_tv/STATUS >/dev/null; }
has() { dx test -s "${2%.*}.tdeed.$1.npz"; }
ready() { dx test -s "models/tdeed/$1/checkpoint_best.pt"; }
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" | tr -d ' '; }
wait_free() { local g; while :; do local ok=1; for g in "$@"; do [ "$(gpu_used "$g")" -lt 600 ] || ok=0; done; [ $ok = 1 ] && return 0; sleep 120; done; }

MID="datasets/SoccerNet/england_efl/2019-2020/2019-10-01 - Middlesbrough - Preston North End/720p.mp4"
FOOTPASS=(datasets/SoccerNet/pcbas-2026/videos/game_18.mp4 datasets/SoccerNet/pcbas-2026/videos/game_24.mp4
          datasets/SoccerNet/pcbas-2026/videos/game_47.mp4)
VAND=backend/storage/videos/44ce7cc16ec49134/source.mp4; ROCA=backend/storage/videos/95cc859503cca46f/source.mp4
VAND_GT=backend/storage/outputs/3905c2d4ba0500a8/full/review/ground_truth_00m00-91m23.csv; VAND_SPAN="2762 5484"
ROCA_GT=backend/storage/outputs/1282a31e4856133b/full/review/ground_truth_00m00-107m26.csv; ROCA_SPAN="194 3193"
S3="snbas footpass soccertrack"; T3="footpass=0.5,snbas=0.33,soccertrack=0.17"
HETC="SNB_tv3 SNB_tv4_clean SoccerNetBall_challenge2 AdaSpot_big_tv1"; HETD="$HETC AdaSpot_big_adabn ARQ_x3dm"

train() {  # train <gpu> <nombre> <fg_weight>
  local g=$1 n=$2 fgw=$3
  ready "$n" && { st "$n ya entrenado"; return 0; }
  st "INICIO $n (GPU $g; fuentes $S3; mezcla $T3; semilla 0; lr 1e-4; 2 épocas; fondo 1/$fgw)"
  dx bash -c "SPOTTER_TV_FG_WEIGHT=$fgw PYTHONPATH=/app python -m scripts.spotter_tv.train_fase1 $n --gpus $g --sources $S3 --mix $T3 --seed 0 \
    --epochs 2 --clips-per-epoch 4000 --batch 4 --workers 6 --lr 1e-4 > output/spotter_tv/$n.log 2>&1"
  st "FIN $n rc=$?"
}
score() {  # score <gpu> <modelo> <vídeo>
  has "$2" "$3" && return 0
  local key; key=$(echo "$2|$3" | md5sum | cut -c1-12); mkdir "$D/locks/$key" 2>/dev/null || return 0
  st "GPU $1: puntuando $2: ${3##*/} (${3%/*})"
  dx env PYTHONPATH=/app TDEED_BATCH_SIZE=1 CUDA_VISIBLE_DEVICES="$1" python -m core.ball_spotting --source "$3" \
    --model "$2" >> "$D/gpu$1.log" 2>&1 && has "$2" "$3" || st "GPU $1: FALLÓ puntuar $2 $3"
}
score_ada() {  # score_ada <gpu> <vídeo>: caché AdaSpot_big_tv1 (pesos SoccerNetBall_big_tv1) con adaspot_scores
  has AdaSpot_big_tv1 "$2" && return 0
  st "GPU $1: puntuando AdaSpot_big_tv1: ${2##*/} (${2%/*})"
  dx env PYTHONPATH=/app CUDA_VISIBLE_DEVICES="$1" python -m scripts.benchmark.adaspot_scores --model SoccerNetBall_big_tv1 --videos "$2" \
    >> "$D/gpu$1.log" 2>&1 && has AdaSpot_big_tv1 "$2" || st "GPU $1: FALLÓ puntuar AdaSpot_big_tv1 $2"
}
evaluar() {  # evaluar <modelo>: TV en CPU
  [ -s "$EV/$1.txt" ] && return 0
  { echo "===== $1  $(date '+%F %T')"; echo "--- EFL val (Middlesbrough)"
    dx python -m scripts.benchmark.eval_bas --model "$1" --split val --metrics tight
    dx python -m scripts.benchmark.eval_prf --model "$1" --dataset efl --split val
    echo "--- FOOTPASS val, pase alto fundido (tight)"
    dx python -m scripts.benchmark.eval_bas --model "$1" --dataset pcbas --metrics tight --merge-high-pass
    dx python -m scripts.benchmark.eval_prf --model "$1" --dataset pcbas --tag val_merged
    dx python -m scripts.benchmark.eval_prf --model "$1" --dataset pcbas --tag val_merged --cv-games
  } > "$EV/$1.txt.tmp" 2>&1; mv "$EV/$1.txt.tmp" "$EV/$1.txt"; st "evaluado $1 (TV) -> $EV/$1.txt"
}
eval_amateur() {  # eval_amateur <nombre> <modelos...>: Vandalia (ajuste) y La Roca con el umbral de Vandalia
  local n=$1; shift
  dx python -m scripts.benchmark.eval_gt_prf --gt $VAND_GT --video $VAND --models "$@" --span $VAND_SPAN --fps 29.97002997 \
    --cv-minutes --md-out "$EV/vandalia_$n.eval.md" --json-out "$EV/vandalia_$n.eval.json" > "$D/eval_vand_$n.log" 2>&1
  dx python -m scripts.benchmark.eval_gt_prf --gt $ROCA_GT --video $ROCA --models "$@" --span $ROCA_SPAN --fps 30 --cv-minutes \
    --threshold-from "$EV/vandalia_$n.eval.json" --md-out "$EV/la_roca_$n.eval.md" --json-out "$EV/la_roca_$n.eval.json" > "$D/eval_roca_$n.log" 2>&1
  st "evaluado $n (amateur) -> $EV/{vandalia,la_roca}_$n.eval.md"
}
ensemble_amateur() {  # ensemble_amateur <sufijo> <modelos>: ENSM_<suf> (media), ENSE_<suf> (fusión PAVE) y ENSE_<suf>_shotmax en Vandalia y La Roca
  local suf=$1 m=$2
  dx python -m scripts.benchmark.fuse_scores --models $m --name "ENSM_$suf" --datasets --videos $VAND $ROCA >> "$D/build.log" 2>&1 || st "FALLÓ ENSM_$suf amateur"
  dx python -m scripts.benchmark.ensemble_eventos --models $m --name "ENSE_$suf" --datasets --videos $VAND $ROCA >> "$D/build.log" 2>&1 || st "FALLÓ ENSE_$suf amateur"
  dx python -m scripts.benchmark.ensemble_eventos --models $m --name "ENSE_${suf}_shotmax" --datasets --videos $VAND $ROCA \
    --exempt "PLAYER SUCCESSFUL TACKLE" SHOT --exempt-score max >> "$D/build.log" 2>&1 || st "FALLÓ ENSE_${suf}_shotmax amateur"
}

st "cola PAVE de GPU lanzada: espera el FIN de la cola 2 de arquitectura"
until grep -q "FIN de la cola 2 de arquitectura" output/arquitectura/cola.log; do sleep 300; done
wait_free 0 1
st "INICIO: GPU 0 entrena SNB_tv5_bg05 y lo puntúa; GPU 1 puntúa AdaSpot_big_tv1 y SNB_tv4_clean en Vandalia y La Roca"
( train 0 SNB_tv5_bg05 20
  for v in "$MID" "${FOOTPASS[@]}" "$VAND" "$ROCA"; do score 0 SNB_tv5_bg05 "$v"; done
  evaluar SNB_tv5_bg05 & eval_amateur SNB_tv5_bg05 SNB_tv5_bg05 SNB_tv3 SoccerNetBall_challenge2 & wait ) &
( for v in "$VAND" "$ROCA"; do score_ada 1 "$v"; score 1 SNB_tv4_clean "$v"; done
  ensemble_amateur hetC "$HETC"; eval_amateur hetC ENSE_hetC_shotmax ENSE_hetC ENSM_hetC SNB_tv3 SoccerNetBall_challenge2
  ensemble_amateur hetD "$HETD"; eval_amateur hetD ENSE_hetD_shotmax ENSE_hetD ENSM_hetD SNB_tv3 SoccerNetBall_challenge2 ) &
wait
st "FIN cola PAVE de GPU: output/pave/eval/ (SNB_tv5_bg05.txt, {vandalia,la_roca}_{SNB_tv5_bg05,hetC,hetD}.eval.md); falta cerrar la ficha 7.33"
