#!/usr/bin/env bash
# Segunda tanda del banco PAVE (CPU): espera el FIN de pave_ensemble.sh y añade (1) ENSM5 / ENSE5 en TV, los mismos cinco
# miembros que la cola de GPU puntúa en amateur (comparabilidad TV ↔ amateur); (2) suavizado gaussiano de las curvas antes
# de decodificar (PCBAS-6 de SoccerNet 2026), solo (SNB_tv3_g1, sigma 1 fila = 80 ms) y sobre la media (ENSM9_g1);
# (3) ENSE9_b0: fusión por eventos sin el factor (n/N)^0,5, para aislar el filtro de acuerdo del «agreement boost».
# Uso (host):  setsid nohup bash scripts/benchmark/pave_ensemble2.sh > /dev/null 2>&1 < /dev/null &
set -u -o pipefail
cd "$(dirname "$0")/../.."
D=output/pave; EV=$D/eval
dx() { docker exec -w /app Sports-Classification nice -n 10 "$@"; }
dxi() { docker exec -i -w /app Sports-Classification "$@"; }
st() { echo "$(date '+%F %T') [pave] $*" | tee -a "$D/banco.log" | dxi tee -a /app/output/spotter_tv/STATUS >/dev/null; }
M5="SNB_tv3 SNB_tv3_s1 SNB_tv3_anc SNB_tv4a_s0 SNB_tv4b_s1"
M9="$M5 SNB_tv4a_s1 SNB_tv4b_s0 SNB_tv4c_s0 SNB_tv4c_s1"
media() { local n=$1 m=$2; shift 2; st "construyendo $n (media de: $m; $*)"
  dx python -m scripts.benchmark.fuse_scores --models $m --name "$n" --datasets val pcbas "$@" >> "$D/build.log" 2>&1 || st "FALLÓ construir $n"; }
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

until grep -q "FIN banco PAVE" "$D/banco.log"; do sleep 300; done
st "banco PAVE, 2.ª tanda: ENSM5 / ENSE5, suavizado gaussiano y fusión sin boost"
media ENSM5 "$M5";                       evaluar ENSM5
pave  ENSE5 "$M5";                       evaluar ENSE5
media SNB_tv3_g1 "SNB_tv3" --smooth-sigma 1; evaluar SNB_tv3_g1
media ENSM9_g1 "$M9" --smooth-sigma 1;   evaluar ENSM9_g1
pave  ENSE9_b0 "$M9" --boost 0;          evaluar ENSE9_b0
st "FIN banco PAVE 2.ª tanda"
