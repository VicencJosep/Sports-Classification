#!/usr/bin/env bash
# Estado del juego, fuga de la etiqueta (§7.42): cuatro afinados sin las anclas de la imputación de Footovision
# (`reimputar`: los sin caja se interpolan con nuestra interpolación lineal; `sin_repeticiones`: los pasos sin cajas se
# vacían), dos por GPU, y al final las predicciones oficiales y la tabla. Uso (host): bash scripts/estado_juego/cola_fuga.sh
# Registro: output/estado_juego/cola_fuga.log y output/estado_juego/<nombre>.out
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

cola0() {
  run 0 f_reimputar        "reimputar"
  run 0 f_reimputar_sinrep "reimputar,sin_repeticiones"
}
cola1() {
  run 1 f_reimputar_s1     "reimputar" 1
  run 1 f_sin_repeticiones "sin_repeticiones"
}

echo "$(date +%H:%M) cola fuga arranca" >> $LOG
cola0 & P0=$!
cola1 & P1=$!
wait $P0 $P1

MODELOS="EJ_f_reimputar EJ_f_reimputar_s1 EJ_f_reimputar_sinrep EJ_f_sin_repeticiones"
for m in $MODELOS; do
  $DXP python scripts/benchmark/eval_bas.py --model $m --dataset pcbas --merge-high-pass > $OUT/eval_bas_$m.log 2>&1
done
$DXP python scripts/estado_juego/oficial.py EJ_ambas EJ_ambas_s1 EJ_solo_spot EJ_solo_spot_s1 EJ_d_en_plano $MODELOS > $OUT/oficial_fuga.md 2>&1
$DXP python scripts/spotter_tv/evaluar_iteracion.py $MODELOS --sin-md > $OUT/vara_fuga.log 2>&1
echo "$(date +%H:%M) cola fuga terminada" >> $LOG
