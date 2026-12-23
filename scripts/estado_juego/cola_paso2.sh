#!/usr/bin/env bash
# Paso 2 del experimento «estado del juego»: diez afinados con las posiciones degradadas (degradar.py), cinco por GPU,
# y al final las predicciones oficiales y la tabla. Uso (host):  bash scripts/estado_juego/cola_paso2.sh
# Registro: output/estado_juego/cola_paso2.log y output/estado_juego/<nombre>.out
set -u
cd "$(dirname "$0")/../.."
OUT=output/estado_juego
LOG=$OUT/cola_paso2.log
DX="docker exec -i -w /app Sports-Classification"
DXP="docker exec -i -e PYTHONPATH=/app -w /app Sports-Classification"

run() {  # run <gpu> <nombre> <receta>
  echo "$(date +%H:%M) inicio $2 (gpu $1): $3" >> $LOG
  $DX python scripts/estado_juego/entrenar.py --nombre "$2" --gpu "$1" --degradar "$3" --exportar > $OUT/$2.out 2>&1
  echo "$(date +%H:%M) fin $2: $(grep 'mejor época' $OUT/$2.out)" >> $LOG
}

cola0() {
  run 0 d_en_plano   "en_plano"
  run 0 d_equipo15   "equipo=0.15"
  run 0 d_ruido1     "ruido=1"
  run 0 d_huecos15   "huecos=0.15"
  run 0 d_todo       "todo"
}
cola1() {
  run 1 d_sin_campo  "sin_campo"
  run 1 d_sin_rol    "sin_rol"
  run 1 d_equipo30   "equipo=0.30"
  run 1 d_ruido3     "ruido=3"
  run 1 d_pixeles    "sin_campo,sin_rol,equipo=0.15,huecos=0.10"
}

echo "$(date +%H:%M) cola paso 2 arranca" >> $LOG
cola0 & P0=$!
cola1 & P1=$!
wait $P0 $P1

MODELOS="EJ_d_en_plano EJ_d_sin_campo EJ_d_sin_rol EJ_d_equipo15 EJ_d_equipo30 EJ_d_ruido1 EJ_d_ruido3 EJ_d_huecos15 EJ_d_todo EJ_d_pixeles"
for m in $MODELOS; do
  $DXP python scripts/benchmark/eval_bas.py --model $m --dataset pcbas --merge-high-pass > $OUT/eval_bas_$m.log 2>&1
done
$DXP python scripts/estado_juego/oficial.py EJ_ambas EJ_ambas_s1 EJ_solo_spot EJ_solo_spot_s1 $MODELOS > $OUT/oficial_paso2.md 2>&1
$DXP python scripts/spotter_tv/evaluar_iteracion.py $MODELOS --sin-md > $OUT/vara_paso2.log 2>&1
echo "$(date +%H:%M) cola paso 2 terminada" >> $LOG
