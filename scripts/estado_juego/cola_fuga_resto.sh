#!/usr/bin/env bash
# Remate de cola_fuga.sh: las dos carreras `reimputar` murieron en la época 13 al cortarse la sesión que las lanzó (el
# cliente `docker exec -i` desapareció y el print se quedó sin tubería). Espera a las dos que corren, repite `reimputar`
# (dos semillas) y hace oficial y vara de las cuatro. Uso (host, desacoplado de la sesión):
#   setsid nohup bash scripts/estado_juego/cola_fuga_resto.sh > output/estado_juego/cola_fuga_resto.nohup 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/../.."
OUT=output/estado_juego
LOG=$OUT/cola_fuga.log
DX="docker exec -i -w /app Sports-Classification"
DXP="docker exec -i -e PYTHONPATH=/app -w /app Sports-Classification"

run() {  # run <gpu> <nombre> <receta> [semilla]
  echo "$(date +%H:%M) inicio $2 (gpu $1): $3 semilla ${4:-0}" >> $LOG
  $DX python scripts/estado_juego/entrenar.py --nombre "$2" --gpu "$1" --degradar "$3" --semilla "${4:-0}" --exportar > $OUT/$2.out 2>&1
  echo "$(date +%H:%M) fin $2: $(grep 'mejor época' $OUT/$2.out)" >> $LOG
}

echo "$(date +%H:%M) remate 2: esperando a f_reimputar_sinrep y f_sin_repeticiones" >> $LOG
while docker exec Sports-Classification pgrep -f "entrenar.py --nombre f_" > /dev/null; do sleep 60; done
for n in f_reimputar_sinrep f_sin_repeticiones; do echo "$(date +%H:%M) fin $n: $(grep 'mejor época' $OUT/$n.out)" >> $LOG; done

run 0 f_reimputar    "reimputar" & P0=$!
run 1 f_reimputar_s1 "reimputar" 1 & P1=$!
wait $P0 $P1

MODELOS="EJ_f_reimputar EJ_f_reimputar_s1 EJ_f_reimputar_sinrep EJ_f_sin_repeticiones"
for m in $MODELOS; do
  $DXP python scripts/benchmark/eval_bas.py --model $m --dataset pcbas --merge-high-pass > $OUT/eval_bas_$m.log 2>&1
done
$DXP python scripts/estado_juego/oficial.py EJ_ambas EJ_ambas_s1 EJ_solo_spot EJ_solo_spot_s1 EJ_d_en_plano $MODELOS > $OUT/oficial_fuga.md 2>&1
$DXP python scripts/spotter_tv/evaluar_iteracion.py $MODELOS --sin-md > $OUT/vara_fuga.log 2>&1
echo "$(date +%H:%M) cola fuga terminada" >> $LOG
