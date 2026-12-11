#!/usr/bin/env bash
# Cuarta tanda del banco PAVE (CPU, tras la 3.ª): en TV lo que en amateur funcionó: ensemble heterogéneo con el tiro exento del
# filtro y puntuado con el máximo de sus modelos (`--exempt-score max`), con y sin ARQ_x3dm (otra arquitectura).
# Uso (host):  setsid nohup bash scripts/benchmark/pave_ensemble4.sh > /dev/null 2>&1 < /dev/null &
set -u -o pipefail
cd "$(dirname "$0")/../.."
D=output/pave; EV=$D/eval
dx() { docker exec -w /app Sports-Classification nice -n 10 "$@"; }
dxi() { docker exec -i -w /app Sports-Classification "$@"; }
st() { echo "$(date '+%F %T') [pave] $*" | tee -a "$D/banco.log" | dxi tee -a /app/output/spotter_tv/STATUS >/dev/null; }
HET3="SNB_tv3 AdaSpot_big_tv1 SoccerNetBall_challenge2"; HETB="SNB_tv3 SNB_tv3L SoccerNetBall_challenge2 AdaSpot_big_tv1 ARQ_x3dm"
pave() { local n=$1 m=$2; shift 2; st "construyendo $n (fusión por eventos de: $m; $*)"
  dx python -m scripts.benchmark.ensemble_eventos --models $m --name "$n" --datasets val pcbas "$@" >> "$D/build.log" 2>&1 || st "FALLÓ construir $n"; }
evaluar() { local m=$1; [ -s "$EV/$m.txt" ] && return 0; st "evaluando $m"
  { echo "===== $m  $(date '+%F %T')"; echo "--- EFL val (Middlesbrough)"
    dx python -m scripts.benchmark.eval_bas --model "$m" --split val --metrics tight
    dx python -m scripts.benchmark.eval_prf --model "$m" --dataset efl --split val
    echo "--- FOOTPASS val, pase alto fundido (tight)"
    dx python -m scripts.benchmark.eval_bas --model "$m" --dataset pcbas --metrics tight --merge-high-pass
    dx python -m scripts.benchmark.eval_prf --model "$m" --dataset pcbas --tag val_merged
    dx python -m scripts.benchmark.eval_prf --model "$m" --dataset pcbas --tag val_merged --cv-games
  } > "$EV/$m.txt.tmp" 2>&1; mv "$EV/$m.txt.tmp" "$EV/$m.txt"; st "evaluado $m -> $EV/$m.txt"; }
until grep -q "FIN banco PAVE 3.ª tanda" "$D/banco.log"; do sleep 300; done
st "banco PAVE, 4.ª tanda: heterogéneos en TV con tiro exento y máximo"
pave ENSE_het3_shotmax "$HET3" --exempt "PLAYER SUCCESSFUL TACKLE" SHOT --exempt-score max; evaluar ENSE_het3_shotmax
pave ENSE_hetB_shotmax "$HETB" --exempt "PLAYER SUCCESSFUL TACKLE" SHOT --exempt-score max; evaluar ENSE_hetB_shotmax
st "FIN banco PAVE 4.ª tanda"
