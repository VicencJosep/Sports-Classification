#!/usr/bin/env bash
# El balón en la pizarra: espera a que balon.py haya terminado los 51 partidos y a que acabe cola_paso2.sh, y entrena
# cuatro variantes con el token del balón (dos por GPU), más las predicciones oficiales y la tabla.
# Uso (host):  nohup bash scripts/estado_juego/cola_balon.sh > output/estado_juego/cola_balon.nohup 2>&1 &
set -u
cd "$(dirname "$0")/../.."
OUT=output/estado_juego
LOG=$OUT/cola_balon.log
DX="docker exec -i -w /app Sports-Classification"
DXP="docker exec -i -e PYTHONPATH=/app -w /app Sports-Classification"
N_GAMES=$(ls datasets/spotter_tv/labels/footpass/*.json | wc -l)

echo "$(date +%H:%M) cola balón: esperando $N_GAMES ficheros de balón y el fin del paso 2" >> $LOG
until [ "$(ls datasets/SoccerNet/pcbas-2026/estado_juego/*.balon.npz 2>/dev/null | wc -l)" -ge "$N_GAMES" ] \
      && grep -q "cola paso 2 terminada" $OUT/cola_paso2.log 2>/dev/null; do sleep 300; done
echo "$(date +%H:%M) cola balón arranca" >> $LOG

run() {  # run <gpu> <nombre> <receta>
  echo "$(date +%H:%M) inicio $2 (gpu $1): $3 + balón" >> $LOG
  $DX python scripts/estado_juego/entrenar.py --nombre "$2" --gpu "$1" --degradar "$3" --balon --exportar > $OUT/$2.out 2>&1
  echo "$(date +%H:%M) fin $2: $(grep 'mejor época' $OUT/$2.out)" >> $LOG
}
cola0() { run 0 b_ambas "" ; run 0 b_spot_balon "sin_jugadores" ; }
cola1() { run 1 b_en_plano "en_plano" ; run 1 b_pixeles "sin_campo,sin_rol,equipo=0.15,huecos=0.10" ; }
cola0 & P0=$!
cola1 & P1=$!
wait $P0 $P1

MODELOS="EJ_b_ambas EJ_b_spot_balon EJ_b_en_plano EJ_b_pixeles"
for m in $MODELOS; do
  $DXP python scripts/benchmark/eval_bas.py --model $m --dataset pcbas --merge-high-pass > $OUT/eval_bas_$m.log 2>&1
done
$DXP python scripts/estado_juego/oficial.py EJ_ambas EJ_solo_spot EJ_d_en_plano EJ_d_pixeles $MODELOS > $OUT/oficial_balon.md 2>&1
$DXP python scripts/spotter_tv/evaluar_iteracion.py $MODELOS --sin-md > $OUT/vara_balon.log 2>&1
echo "$(date +%H:%M) cola balón terminada" >> $LOG
