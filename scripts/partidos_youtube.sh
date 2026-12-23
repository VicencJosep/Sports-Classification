#!/usr/bin/env bash
# Descarga partidos y los analiza sin tracking ni backend: acciones de balón, goles y tiros (spotter + marcador + audio,
# docs/uso/audio_eventos.md). Primero baja todos y luego calcula (a la vez saturan el disco). Reanudable: se salta lo hecho.
#
# Uso (host, desde cualquier carpeta; la primera vez crea la lista vacía output/partidos/partidos.txt):
#   scripts/partidos_youtube.sh [todo|descargar|analizar]
#   GPU=1 setsid nohup scripts/partidos_youtube.sh > output/partidos/ejecucion.log 2>&1 < /dev/null &
#
# Lista, un partido por línea:   nombre | URL o fichero local | inicio | fin
#   inicio y fin (h:mm:ss) son opcionales: quitan previa y entrevistas. Para cambiarlos después, borrar video.mp4.
# Resultado: output/partidos/<nombre>/analisis/{eventos.csv,telemetry.json,audio_events.json}
#
# Variables: GPU (0), VRAM_MB libres que espera (9000), COOKIES (cookies.txt si YouTube pide «confirm you're not a bot»),
#            LISTA, CONTENEDOR (Sports-Classification)
set -u -o pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
MODO=${1:-todo}; GPU=${GPU:-0}; VRAM_MB=${VRAM_MB:-9000}; C=${CONTENEDOR:-Sports-Classification}
D=output/partidos; LISTA=${LISTA:-$D/partidos.txt}
log() { echo "$(date '+%F %T') $*"; }
morir() { log "ERROR: $*" >&2; exit 1; }
case "$MODO" in todo|descargar|analizar) ;; *) morir "modo desconocido: $MODO (todo, descargar o analizar)";; esac

mkdir -p "$D" || exit 1
if [ ! -f "$LISTA" ]; then
  printf '# nombre | URL o fichero local | inicio | fin   (inicio y fin opcionales, h:mm:ss)\n' > "$LISTA" || exit 1
  log "lista creada en $LISTA: añade los partidos y vuelve a lanzar"; exit 0
fi
exec 9> "$D/.lock"; flock -n 9 || morir "ya hay otra ejecución en marcha"

# --- lista ---
NOMBRES=(); ORIGENES=(); INICIOS=(); FINES=()
limpia() { local x=$1; x="${x#"${x%%[![:space:]]*}"}"; printf '%s' "${x%"${x##*[![:space:]]}"}"; }
while IFS='|' read -r n o i f || [ -n "${n:-}" ]; do
  n=$(limpia "${n%$'\r'}"); [ -z "$n" ] || [ "${n:0:1}" = "#" ] && continue
  o=$(limpia "${o:-}"); i=$(limpia "${i:-}"); f=$(limpia "${f:-}"); f=${f%$'\r'}
  [[ "$n" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || morir "nombre no válido «$n»: solo letras sin acentos, números, _ y -"
  [ -n "$o" ] || morir "«$n» no tiene URL ni fichero"
  [[ " ${NOMBRES[*]-} " != *" $n "* ]] || morir "nombre repetido: $n"
  NOMBRES+=("$n"); ORIGENES+=("${o%$'\r'}"); INICIOS+=("$i"); FINES+=("$f")
done < "$LISTA"
[ ${#NOMBRES[@]} -gt 0 ] || morir "la lista $LISTA está vacía"
FALLOS=()

# --- descarga ---
preparar_ytdlp() {  # binarios oficiales: con el pip de Python 3.10 entra un yt-dlp antiguo que no resuelve el reto de YouTube
  local bin=$D/bin gh=https://github.com
  YT=$bin/yt-dlp; mkdir -p "$bin" || return 1
  if [ ! -x "$bin/deno" ]; then
    log "descargando deno en $bin"
    curl -fsSL -o "$bin/deno.zip" "$gh/denoland/deno/releases/latest/download/deno-$(uname -m)-unknown-linux-gnu.zip" \
      && python3 -m zipfile -e "$bin/deno.zip" "$bin" && chmod +x "$bin/deno" && rm "$bin/deno.zip" || return 1
  fi
  if [ ! -x "$YT" ]; then
    log "descargando yt-dlp en $bin"
    curl -fsSL -o "$YT.tmp" "$gh/yt-dlp/yt-dlp/releases/latest/download/yt-dlp_linux" && chmod +x "$YT.tmp" && mv "$YT.tmp" "$YT" || return 1
  fi
}
descargar() {  # descargar <nombre> <origen> <inicio> <fin>
  local n=$1 o=$2 i=$3 f=$4 dir=$D/$1 src fps corte=()
  [ -s "$dir/video.mp4" ] && { log "$n: vídeo ya preparado"; return 0; }
  mkdir -p "$dir" || return 1
  if [[ "$o" =~ ^https?:// ]]; then
    src=$dir/original.mp4
    if [ ! -s "$src" ]; then
      preparar_ytdlp || { log "$n: no se pudo instalar yt-dlp"; return 1; }
      log "$n: descargando $o"
      # H.264 hasta 1080p y audio en mp4; el fichero solo toma su nombre definitivo cuando está completo
      PATH="$PWD/$D/bin:$PATH" "$YT" --no-playlist --no-progress --retries 10 ${COOKIES:+--cookies "$COOKIES"} \
        -f 'bv*[height<=1080][vcodec^=avc1]+ba[ext=m4a]/bv*[height<=1080]+ba/b[height<=1080]' --merge-output-format mp4 \
        --remux-video mp4 -o "$dir/original.%(ext)s" "$o" && [ -s "$src" ] || {
          log "$n: FALLÓ la descarga. Si YouTube pide confirmar que no eres un bot: COOKIES=cookies.txt, o baja el vídeo en otro equipo y pon su ruta en la lista"
          return 1; }
    fi
  else
    src=$o; [ -s "$src" ] || { log "$n: no existe $src"; return 1; }
  fi
  ffprobe -v error -select_streams a -show_entries stream=index -of csv=p=0 "$src" | grep -q . || { log "$n: el vídeo no tiene audio"; return 1; }
  # El spotter ve 1 de cada 2 fotogramas y se entrenó a 25 fps: un vídeo a 50-60 fps se pasa a la mitad (CPU, lento)
  fps=$(ffprobe -v error -select_streams v:0 -show_entries stream=avg_frame_rate -of csv=p=0 "$src" | head -1 | awk -F'[/,]' '{print ($2 ? $1/$2 : $1)}')
  [ -n "$i" ] && corte+=(-ss "$i"); [ -n "$f" ] && corte+=(-to "$f")
  local codec=(-c copy)
  if awk "BEGIN{exit !($fps > 31)}"; then
    codec=(-r "$(awk "BEGIN{print $fps/2}")" -c:v libx264 -crf 18 -preset veryfast -threads 4 -c:a copy); log "$n: $fps fps, se pasa a la mitad"
  fi
  log "$n: preparando video.mp4"
  ffmpeg -nostdin -hide_banner -loglevel error -y "${corte[@]}" -i "$src" -map 0:v:0 -map 0:a:0 "${codec[@]}" "$dir/video.tmp.mp4" \
    && mv "$dir/video.tmp.mp4" "$dir/video.mp4" || { log "$n: FALLÓ ffmpeg"; return 1; }
}

# --- análisis ---
preparar_contenedor() {
  [ "$(docker inspect -f '{{.State.Running}}' "$C" 2>/dev/null)" = true ] || morir "el contenedor $C no está en marcha"
  local m img
  docker exec -w /app "$C" test -f scripts/partidos_youtube.sh || morir "/app de $C no es este repo"
  for m in $(docker exec -w /app "$C" python -c 'import config; c=config.PipelineConfig(); print(c.ball_spotting.model_name, c.ball_spotting.event_model_name or "", c.audio_events.companion_model)'); do
    docker exec -w /app "$C" test -s "models/tdeed/$m/checkpoint_best.pt" || morir "faltan los pesos models/tdeed/$m/checkpoint_best.pt"
  done
  # T-DEED necesita más /dev/shm que los 64 MB por defecto: si no los hay, contenedor temporal con la misma imagen y volúmenes
  if [ "$(docker exec "$C" sh -c "df -m /dev/shm | awk 'NR==2{print \$2}'")" -ge 1000 ]; then
    EJECUTA=(docker exec -w /app); FINAL=("$C")
  else
    img=$(docker inspect -f '{{.Config.Image}}' "$C")
    EJECUTA=(docker run --rm --volumes-from "$C" --shm-size 8g --gpus all --network host -w /app); FINAL=("$img")
  fi
}
esperar_gpu() {
  local libre n=0 avisado=0
  while [ $n -lt 3 ]; do
    libre=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits) || morir "no existe la GPU $GPU"
    [ "$(nvidia-smi -i "$GPU" --query-gpu=memory.total --format=csv,noheader,nounits)" -ge "$VRAM_MB" ] \
      || morir "la GPU $GPU tiene menos de $VRAM_MB MB: baja VRAM_MB (T-DEED usa unos 7000) o elige otra"
    if [ "$libre" -ge "$VRAM_MB" ]; then n=$((n + 1)); else
      n=0; [ $avisado = 0 ] && { log "GPU $GPU con $libre MB libres: espero a tener $VRAM_MB"; avisado=1; }
    fi
    [ $n -lt 3 ] && sleep 20
  done
}
analizar() {  # analizar <nombre>
  local n=$1 dir=$D/$1
  [ -s "$dir/analisis/eventos.csv" ] && { log "$n: ya analizado"; return 0; }
  [ -s "$dir/video.mp4" ] || { log "$n: sin vídeo, no se analiza"; return 1; }
  esperar_gpu
  log "$n: analizando en la GPU $GPU (detalle en $dir/analisis.log)"
  "${EJECUTA[@]}" -e PYTHONPATH=/app -e HF_HOME=/app/models -e TDEED_BATCH_SIZE=1 -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
    -e CUDA_VISIBLE_DEVICES="$GPU" "${FINAL[@]}" python -m scripts.acciones_audio --video "$dir/video.mp4" \
    --output-dir "$dir/analisis" > "$dir/analisis.log" 2>&1 < /dev/null || { log "$n: FALLÓ el análisis"; tail -n 5 "$dir/analisis.log"; return 1; }
  log "$n: hecho, $(($(wc -l < "$dir/analisis/eventos.csv") - 1)) eventos en $dir/analisis/eventos.csv"
}

[ "$MODO" = descargar ] || preparar_contenedor   # antes de bajar nada, para fallar pronto
if [ "$MODO" != analizar ]; then
  for k in "${!NOMBRES[@]}"; do
    descargar "${NOMBRES[k]}" "${ORIGENES[k]}" "${INICIOS[k]}" "${FINES[k]}" || FALLOS+=("${NOMBRES[k]} (descarga)")
  done
fi
if [ "$MODO" != descargar ]; then
  for n in "${NOMBRES[@]}"; do
    [ "$MODO" = todo ] && [ ! -s "$D/$n/video.mp4" ] && continue   # ya contado como fallo de descarga
    analizar "$n" || FALLOS+=("$n (análisis)")
  done
fi
[ ${#FALLOS[@]} -eq 0 ] || { log "FIN con fallos: $(printf '%s; ' "${FALLOS[@]}")"; exit 1; }
log "FIN: todo correcto"
