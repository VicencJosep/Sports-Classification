#!/usr/bin/env bash
# Cola de GPU de la identidad persistente (docs/identidad/plan.md §4). Se lanza EN EL HOST y desacoplada, para que
# sobreviva a la sesión (un Bash de la sesión muere con ella y se lleva el docker exec):
#
#   setsid nohup bash scripts/identidad/cola_gpu.sh J0 1 > output/identidad/logs/cola_J0.log 2>&1 < /dev/null &
#
# Argumentos: trabajo (J0 | J1 | J2 | J3), índice de la GPU (0 o 1; el contenedor las ve en el mismo orden que el
# host) y, en J2 y J3, el partido. Antes de cada trabajo comprueba: GPU sin procesos y con < 1 GB ocupado, Ollama sin
# modelos cargados, > 150 GB libres y ninguna copia de datos en marcha. Cualquier fallo para la cola (set -e).
# Corre en el contenedor fijo (lap instalado, /dev/shm de 32 GB); commit y estado de git se leen aquí, en el host.
set -euo pipefail

TRABAJO=${1:?uso: cola_gpu.sh J0|J1|J2|J3 GPU [partido]}
GPU=${2:?falta la GPU (0 o 1)}
PARTIDO=${3:-}
cd "$(dirname "$0")/../.."
C=Sports-Classification
L=output/identidad/logs
V=output/identidad/volcado
mkdir -p "$L"
export GIT_COMMIT GIT_SUCIO IMAGEN_ID
GIT_COMMIT=$(git rev-parse HEAD)
GIT_SUCIO=$(git status --porcelain | head -100)
IMAGEN_ID=$(docker inspect "$C" --format '{{.Image}}')

log() { echo "[$(date '+%F %T')] $*"; }

comprobar() {
  local uuid usado procs libre
  uuid=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g="$GPU" '$1==g {print $2}')
  [ -n "$uuid" ] || { log "PARA: no hay GPU $GPU"; exit 1; }
  usado=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  procs=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$uuid" || true)
  if [ "$usado" -gt 1024 ] || [ "$procs" -gt 0 ]; then log "PARA: GPU $GPU ocupada ($usado MiB, $procs procesos); no se tocan procesos ajenos"; exit 1; fi
  if curl -s -m 3 localhost:11434/api/ps | grep -q '"name"'; then log "PARA: Ollama tiene un modelo cargado"; exit 1; fi
  libre=$(df --output=avail -BG output | tail -1 | tr -dc '0-9')
  if [ "$libre" -lt 150 ]; then log "PARA: solo $libre GB libres"; exit 1; fi
  if pgrep -x 'rsync|scp|rclone|cp|mv' > /dev/null; then log "PARA: hay una copia de datos en marcha: $(pgrep -a -x 'rsync|scp|rclone|cp|mv' | head -3)"; exit 1; fi
  log "comprobaciones OK: GPU $GPU ($uuid, $usado MiB), $libre GB libres, commit $GIT_COMMIT"
}

py() {  # python en el contenedor, en la GPU elegida
  docker exec -w /app -e PYTHONPATH=/app -e CUDA_VISIBLE_DEVICES="$GPU" -e YOLO_AUTOINSTALL=false \
    -e GIT_COMMIT -e GIT_SUCIO -e IMAGEN_ID "$C" python "$@"
}

paso() {  # paso NOMBRE comando...: registro propio y para la cola si falla
  local nombre=$1; shift
  log "inicio $nombre"
  "$@" > "$L/${TRABAJO}_${nombre}.log" 2>&1 || { log "FALLO en $nombre: tail $L/${TRABAJO}_${nombre}.log"; exit 1; }
  log "fin $nombre"
}

final() { docker exec "$C" chown -R "$(id -u):$(id -g)" /app/output/identidad || true; log "cola $TRABAJO terminada"; }
trap final EXIT

VP=volcar_partido.py
S=scripts/identidad
case "$TRABAJO" in
  J0)  # humo: 2 primeros minutos de game_10, tres pasadas + atajo + G1 (30-45 min)
    comprobar
    A=(game_10 --end-frame 3000)
    paso p1 py $S/$VP "${A[@]}" --stride 1 --etapas tracking,equipos,equipos_ref,calib --salida $V/humo_p1
    paso p2 py $S/$VP "${A[@]}" --stride 2 --etapas tracking --salida $V/humo_p2
    paso ref py $S/$VP "${A[@]}" --stride 1 --etapas tracking --sin-volcado --salida $V/humo_ref
    paso atajo py $S/atajo_detector.py --video datasets/SoccerNet/pcbas-2026/videos_train/game_10.mp4 --frames 300 \
      --salida $V/humo_atajo.json
    paso g1 py $S/puerta_g1.py --p1 $V/humo_p1 --p2 $V/humo_p2 --ref $V/humo_ref --atajo $V/humo_atajo.json \
      --salida output/identidad/g1/humo
    tail -20 "$L/J0_g1.log"
    ;;
  J1)  # ensayo en TV: game_10 del saque al minuto 10, paso 1 con volcado y paso 2 (≈ 2 h)
    comprobar
    A=(game_10 --end-frame 15000)
    paso p1 py $S/$VP "${A[@]}" --stride 1 --etapas tracking,equipos,equipos_ref,calib --salida $V/j1_p1
    paso p2 py $S/$VP "${A[@]}" --stride 2 --etapas tracking --salida $V/j1_p2
    paso g1 py $S/puerta_g1.py --p1 $V/j1_p1 --p2 $V/j1_p2 --salida output/identidad/g1/j1
    tail -20 "$L/J1_g1.log"
    ;;
  J2)  # desarrollo: partido entero a paso 1 (9-12,5 h): uno por GPU y por noche
    case "$PARTIDO" in game_10|game_21) ;; *) log "PARA: J2 es solo game_10 o game_21"; exit 1 ;; esac
    comprobar
    paso "$PARTIDO" py $S/$VP "$PARTIDO" --stride 1 --etapas tracking,equipos,calib --salida $V/"$PARTIDO"
    ;;
  J3)  # val: solo con la configuración congelada y la apertura registrada (evaluacion.md §1)
    case "$PARTIDO" in game_18|game_24|game_47) ;; *) log "PARA: J3 es game_18, game_24 o game_47"; exit 1 ;; esac
    [ "${CONFIGURACION_CONGELADA:-}" = 1 ] || { log "PARA: J3 pide CONFIGURACION_CONGELADA=1"; exit 1; }
    comprobar
    paso "$PARTIDO" py $S/$VP "$PARTIDO" --stride "${PASO_VAL:-2}" --etapas tracking,equipos,calib --salida $V/"$PARTIDO"
    ;;
  *) log "trabajo desconocido: $TRABAJO"; exit 1 ;;
esac
