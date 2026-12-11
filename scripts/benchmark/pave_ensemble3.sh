#!/usr/bin/env bash
# Tercera tanda del banco PAVE (CPU): ensembles HETEROGÉNEOS. Las 9 variantes de la receta casi no discrepan (§7.33: 44 706 de
# 88 542 grupos los apoyan los 9 modelos), así que el filtro de acuerdo no tiene qué quitar; PAVE ensamblaba variantes con
# capacidades distintas. Aquí se mezclan modelos de distinta familia / inicialización / arquitectura:
#   TV:      het3 = SNB_tv3 + AdaSpot_big_tv1 + SoccerNetBall_challenge2;  het4 = het3 + SNB_tv3L  (tras la 2.ª tanda)
#   Amateur: hetA = SNB_tv3 + SNB_tv3L + SoccerNetBall_challenge2 + AdaSpot_big_adabn (cachés ya en disco; ahora mismo)
# Uso (host):  setsid nohup bash scripts/benchmark/pave_ensemble3.sh > /dev/null 2>&1 < /dev/null &
set -u -o pipefail
cd "$(dirname "$0")/../.."
D=output/pave; EV=$D/eval
dx() { docker exec -w /app Sports-Classification nice -n 10 "$@"; }
dxi() { docker exec -i -w /app Sports-Classification "$@"; }
st() { echo "$(date '+%F %T') [pave] $*" | tee -a "$D/banco.log" | dxi tee -a /app/output/spotter_tv/STATUS >/dev/null; }
VAND=backend/storage/videos/44ce7cc16ec49134/source.mp4; ROCA=backend/storage/videos/95cc859503cca46f/source.mp4
VAND_GT=backend/storage/outputs/3905c2d4ba0500a8/full/review/ground_truth_00m00-91m23.csv; VAND_SPAN="2762 5484"
ROCA_GT=backend/storage/outputs/1282a31e4856133b/full/review/ground_truth_00m00-107m26.csv; ROCA_SPAN="194 3193"
HET3="SNB_tv3 AdaSpot_big_tv1 SoccerNetBall_challenge2"; HET4="$HET3 SNB_tv3L"
HETA="SNB_tv3 SNB_tv3L SoccerNetBall_challenge2 AdaSpot_big_adabn"
media() { local n=$1 m=$2; shift 2; st "construyendo $n (media de: $m; $*)"
  dx python -m scripts.benchmark.fuse_scores --models $m --name "$n" "$@" >> "$D/build.log" 2>&1 || st "FALLÓ construir $n"; }
pave() { local n=$1 m=$2; shift 2; st "construyendo $n (fusión por eventos de: $m; $*)"
  dx python -m scripts.benchmark.ensemble_eventos --models $m --name "$n" "$@" >> "$D/build.log" 2>&1 || st "FALLÓ construir $n"; }
evaluar() { local m=$1; [ -s "$EV/$m.txt" ] && return 0; st "evaluando $m"
  { echo "===== $m  $(date '+%F %T')"; echo "--- EFL val (Middlesbrough)"
    dx python -m scripts.benchmark.eval_bas --model "$m" --split val --metrics tight
    dx python -m scripts.benchmark.eval_prf --model "$m" --dataset efl --split val
    echo "--- FOOTPASS val, pase alto fundido (tight)"
    dx python -m scripts.benchmark.eval_bas --model "$m" --dataset pcbas --metrics tight --merge-high-pass
    dx python -m scripts.benchmark.eval_prf --model "$m" --dataset pcbas --tag val_merged
    dx python -m scripts.benchmark.eval_prf --model "$m" --dataset pcbas --tag val_merged --cv-games
  } > "$EV/$m.txt.tmp" 2>&1; mv "$EV/$m.txt.tmp" "$EV/$m.txt"; st "evaluado $m -> $EV/$m.txt"; }
eval_amateur() { local n=$1; shift; st "evaluando $n en amateur ($*)"
  dx python -m scripts.benchmark.eval_gt_prf --gt $VAND_GT --video $VAND --models "$@" --span $VAND_SPAN --fps 29.97002997 \
    --cv-minutes --md-out "$EV/vandalia_$n.eval.md" --json-out "$EV/vandalia_$n.eval.json" > "$D/eval_vand_$n.log" 2>&1
  dx python -m scripts.benchmark.eval_gt_prf --gt $ROCA_GT --video $ROCA --models "$@" --span $ROCA_SPAN --fps 30 --cv-minutes \
    --threshold-from "$EV/vandalia_$n.eval.json" --md-out "$EV/la_roca_$n.eval.md" --json-out "$EV/la_roca_$n.eval.json" > "$D/eval_roca_$n.log" 2>&1
  st "evaluado $n (amateur) -> $EV/{vandalia,la_roca}_$n.eval.md"; }

st "banco PAVE, 3.ª tanda: ensembles heterogéneos (amateur ahora; TV tras la 2.ª tanda)"
media ENSM_hetA "$HETA" --datasets --videos $VAND $ROCA
pave  ENSE_hetA "$HETA" --datasets --videos $VAND $ROCA
eval_amateur hetA ENSE_hetA ENSM_hetA SNB_tv3 SoccerNetBall_challenge2
until grep -q "FIN banco PAVE 2.ª tanda" "$D/banco.log"; do sleep 300; done
media ENSM_het3 "$HET3" --datasets val pcbas;  evaluar ENSM_het3
pave  ENSE_het3 "$HET3" --datasets val pcbas;  evaluar ENSE_het3
pave  ENSE_het4 "$HET4" --datasets val pcbas;  evaluar ENSE_het4
pave  ENSE_het3_shot "$HET3" --datasets val pcbas --exempt "PLAYER SUCCESSFUL TACKLE" SHOT;  evaluar ENSE_het3_shot
st "FIN banco PAVE 3.ª tanda"
