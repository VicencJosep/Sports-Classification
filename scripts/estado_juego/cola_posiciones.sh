#!/usr/bin/env bash
# Cola del estudio de posiciones de nuestro tracking (§7.44). Espera a que terminen las tres cadenas de tracking_val.py
# (tracks_2d.jsonl de game_18, 24 y 47) y los dos entrenamientos de referencia (t_plano_sinrol, t_plano_sinrol_der) y
# entonces: banco de medida por partido, npz de nuestras posiciones (tres variantes de huecos) y evaluación en los
# modelos guardados, con exportación y cifra oficial para la variante base.
#
# Lanzar desacoplada desde el host:
#   docker exec -d -w /app Sports-Classification bash -c "PYTHONPATH=/app CUDA_VISIBLE_DEVICES=1 bash scripts/estado_juego/cola_posiciones.sh > output/estado_juego/tracking/cola.log 2>&1"
set -u
cd /app
export PYTHONPATH=/app
OUT=output/estado_juego/tracking
GAMES="game_18 game_24 game_47"
MODELOS=solo_spot,t_plano_sinrol,t_plano_sinrol_der,d_todo

log() { echo "$(date '+%F %T') $*"; }

log "esperando tracks_2d.jsonl de $GAMES y el fin de entrenar.py"
while :; do
  listos=1
  for g in $GAMES; do [ -f "$OUT/$g/tracks_2d.jsonl" ] && [ -f "$OUT/$g/player_stats.json" ] || listos=0; done
  pgrep -f "estado_juego/entrenar.py" > /dev/null && listos=0
  pgrep -f "estado_juego/tracking_val.py" > /dev/null && listos=0
  [ "$listos" = 1 ] && break
  sleep 300
done
log "todo listo; empieza la medida"

for g in $GAMES; do
  log "benchmark $g"
  python scripts/estado_juego/tracking_vs_footpass.py "$g" > "$OUT/$g/benchmark.log" 2>&1 || log "FALLO benchmark $g"
done

for g in $GAMES; do
  python scripts/estado_juego/preparar_tracking.py "$g" --variante base --hueco-max 1 || log "FALLO preparar base $g"
  python scripts/estado_juego/preparar_tracking.py "$g" --variante sin_huecos --hueco-max 0 || log "FALLO preparar sin_huecos $g"
  python scripts/estado_juego/preparar_tracking.py "$g" --variante huecos3 --hueco-max 3 || log "FALLO preparar huecos3 $g"
  python scripts/estado_juego/preparar_tracking.py "$g" --variante oraculo --oraculo || log "FALLO preparar oraculo $g"
done

log "evaluación oráculo"
python scripts/estado_juego/evaluar_tracking.py --variante oraculo --modelos "$MODELOS" --gpu 0 > "$OUT/eval_oraculo.log" 2>&1 || log "FALLO eval oraculo"
log "evaluación base (+ oficial)"
python scripts/estado_juego/evaluar_tracking.py --variante base --modelos "$MODELOS" --gpu 0 --exportar --oficial > "$OUT/eval_base.log" 2>&1 || log "FALLO eval base"
for v in sin_huecos huecos3; do
  log "evaluación $v"
  python scripts/estado_juego/evaluar_tracking.py --variante "$v" --modelos t_plano_sinrol,t_plano_sinrol_der --gpu 0 > "$OUT/eval_$v.log" 2>&1 || log "FALLO eval $v"
done
log "cola terminada"
