#!/usr/bin/env bash
# Quinta tanda del banco PAVE (CPU, tras la 4.ª): más diversidad en TV con un miembro de otra inicialización y otro tamaño,
# SNB_tv4_clean (RegNetY-200MF desde SoccerNetBall_test; §7.32), con el tiro exento y puntuado por máximo.
# Uso (host):  setsid nohup bash scripts/benchmark/pave_ensemble5.sh > /dev/null 2>&1 < /dev/null &
set -u -o pipefail
cd "$(dirname "$0")/../.."
D=output/pave; EV=$D/eval
dx() { docker exec -w /app Sports-Classification nice -n 10 "$@"; }
dxi() { docker exec -i -w /app Sports-Classification "$@"; }
st() { echo "$(date '+%F %T') [pave] $*" | tee -a "$D/banco.log" | dxi tee -a /app/output/spotter_tv/STATUS >/dev/null; }
HETC="SNB_tv3 SNB_tv4_clean SoccerNetBall_challenge2 AdaSpot_big_tv1"
pave() { local n=$1 m=$2; shift 2; st "construyendo $n (fusión por eventos de: $m; $*)"
  dx python -m scripts.benchmark.ensemble_eventos --models $m --name "$n" --datasets val pcbas "$@" >> "$D/build.log" 2>&1 || st "FALLÓ construir $n"; }
media() { local n=$1 m=$2; shift 2; st "construyendo $n (media de: $m; $*)"
  dx python -m scripts.benchmark.fuse_scores --models $m --name "$n" --datasets val pcbas "$@" >> "$D/build.log" 2>&1 || st "FALLÓ construir $n"; }
evaluar() { local m=$1; [ -s "$EV/$m.txt" ] && return 0; st "evaluando $m"
  { echo "===== $m  $(date '+%F %T')"; echo "--- EFL val (Middlesbrough)"
    dx python -m scripts.benchmark.eval_bas --model "$m" --split val --metrics tight
    dx python -m scripts.benchmark.eval_prf --model "$m" --dataset efl --split val
    echo "--- FOOTPASS val, pase alto fundido (tight)"
    dx python -m scripts.benchmark.eval_bas --model "$m" --dataset pcbas --metrics tight --merge-high-pass
    dx python -m scripts.benchmark.eval_prf --model "$m" --dataset pcbas --tag val_merged
    dx python -m scripts.benchmark.eval_prf --model "$m" --dataset pcbas --tag val_merged --cv-games
  } > "$EV/$m.txt.tmp" 2>&1; mv "$EV/$m.txt.tmp" "$EV/$m.txt"; st "evaluado $m -> $EV/$m.txt"; }
until grep -q "FIN banco PAVE 4.ª tanda" "$D/banco.log"; do sleep 300; done
st "banco PAVE, 5.ª tanda: hetC (con SNB_tv4_clean) en TV"
pave  ENSE_hetC_shotmax "$HETC" --exempt "PLAYER SUCCESSFUL TACKLE" SHOT --exempt-score max; evaluar ENSE_hetC_shotmax
media ENSM_hetC "$HETC"; evaluar ENSM_hetC
st "FIN banco PAVE 5.ª tanda"
