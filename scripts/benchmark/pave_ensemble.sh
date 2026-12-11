#!/usr/bin/env bash
# Banco PAVE (noche del 10 → 11-12): ensembles de nuestros spotters al estilo PAVE sobre las cachés ya puntuadas (solo CPU,
# con `nice` para no frenar el entrenamiento del X3D a 25 fps que ocupa las dos GPU). Pregunta: ¿la fusión por eventos con
# filtro de acuerdo de PAVE (arXiv 2606.28389) saca algo a la media fotograma a fotograma y a SNB_tv3 solo? Conjuntos:
#   M9 = las 9 variantes de la receta de SNB_tv3 (semillas, mezclas y anclas; §7.32)  M3 = SNB_tv3 + semilla 1 + anclas
#   MX = SNB_tv3 + ARQ_x3dm (otra arquitectura)
# Variantes: ENSM* media (fuse_scores.py); ENSE* fusión por eventos (ensemble_eventos.py; _m1 = sin filtro de acuerdo,
# _shot = tiro exento del filtro). Resultados: output/pave/eval/<nombre>.txt (mismas cinco medidas que output/spotter_tv/eval).
# Uso (host):  setsid nohup bash scripts/benchmark/pave_ensemble.sh > /dev/null 2>&1 < /dev/null &
set -u -o pipefail
cd "$(dirname "$0")/../.."
D=output/pave; EV=$D/eval; mkdir -p "$EV"
dx() { docker exec -w /app Sports-Classification nice -n 10 "$@"; }
dxi() { docker exec -i -w /app Sports-Classification "$@"; }
st() { echo "$(date '+%F %T') [pave] $*" | tee -a "$D/banco.log" | dxi tee -a /app/output/spotter_tv/STATUS >/dev/null; }
M9="SNB_tv3 SNB_tv3_s1 SNB_tv3_anc SNB_tv4a_s0 SNB_tv4a_s1 SNB_tv4b_s0 SNB_tv4b_s1 SNB_tv4c_s0 SNB_tv4c_s1"
M3="SNB_tv3 SNB_tv3_s1 SNB_tv3_anc"
MX="SNB_tv3 ARQ_x3dm"
media() { local n=$1 m=$2; st "construyendo $n (media de: $m)"
  dx python -m scripts.benchmark.fuse_scores --models $m --name "$n" --datasets val pcbas >> "$D/build.log" 2>&1 || st "FALLÓ construir $n"; }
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

st "banco PAVE lanzado (CPU): media y fusión por eventos de M9, M3 y MX"
media ENSM9 "$M9";                                    evaluar ENSM9
pave  ENSE9 "$M9";                                    evaluar ENSE9
pave  ENSE9_m1 "$M9" --min-models 1;                  evaluar ENSE9_m1
pave  ENSE9x "$M9 ARQ_x3dm";                          evaluar ENSE9x
media ENSMx "$MX";                                    evaluar ENSMx
pave  ENSEx "$MX";                                    evaluar ENSEx
pave  ENSE3 "$M3";                                    evaluar ENSE3
pave  ENSE9_shot "$M9" --exempt "PLAYER SUCCESSFUL TACKLE" SHOT; evaluar ENSE9_shot
st "FIN banco PAVE: comparar output/pave/eval/*.txt con output/spotter_tv/eval/SNB_tv3.txt (86,3 / 82,3)"
