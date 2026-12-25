#!/usr/bin/env bash
# Descarga partidos y los analiza sin tracking ni backend: acciones de balón, goles y tiros (spotter + marcador + audio,
# docs/uso/audio_eventos.md). Primero baja todos y luego calcula (a la vez saturan el disco). Reanudable: se salta lo hecho.
#
# Uso (host, desde cualquier carpeta; la primera vez crea la lista vacía output/partidos/partidos.txt):
#   scripts/partidos_youtube.sh [todo|descargar|analizar]
#   GPU=1 setsid nohup scripts/partidos_youtube.sh > output/partidos/ejecucion.log 2>&1 < /dev/null &
#
# Lista, un partido por línea:   nombre | URL o fichero local | inicio | fin
#   inicio y fin (h:mm:ss o segundos) son opcionales: quitan previa y entrevistas. Los tiempos del resultado son los del
#   vídeo recortado. Para cambiarlos después: editar la lista, borrar video.mp4 y relanzar (el análisis anterior se
#   aparta en analisis.anterior.<fecha> y las cachés se recalculan).
# Resultado: output/partidos/<nombre>/analisis/{eventos.csv,telemetry.json,audio_events.json}; detalle en analisis.log.
#   Si el marcador no se pudo leer (Ollama parado) el partido queda hecho con aviso: para repetirlo, borrar eventos.csv.
# Parar: kill <PID> (sale al principio del log); para también el análisis que corre dentro del contenedor.
# El host necesita ffmpeg, ffprobe, curl, python3, docker y nvidia-smi. original.mp4 se conserva (se puede borrar al acabar).
# Límites: ficheros locales .ts/.mts o de fps variable hay que pasarlos antes a mp4 de fps constante.
#
# Variables: GPU (0), VRAM_MB libres que espera (9000), MARCADOR=0 no lee el rótulo con el VLM (vídeos sin marcador),
#            COOKIES (cookies.txt si YouTube pide «confirm you're not a bot»), LISTA, CONTENEDOR (Sports-Classification)
set -u -o pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
MODO=${1:-todo}; GPU=${GPU:-0}; VRAM_MB=${VRAM_MB:-9000}; C=${CONTENEDOR:-Sports-Classification}; MARCADOR=${MARCADOR:-1}
D=output/partidos; LISTA=${LISTA:-$D/partidos.txt}
log() { echo "$(date '+%F %T') $*"; }
morir() { log "ERROR: $*" >&2; exit 1; }
case "$MODO" in todo|descargar|analizar) ;; *) morir "modo desconocido: $MODO (todo, descargar o analizar)";; esac
NECESITA=(flock awk); [ "$MODO" = analizar ] || NECESITA+=(ffmpeg ffprobe curl python3)
[ "$MODO" = descargar ] || NECESITA+=(docker nvidia-smi)
for b in "${NECESITA[@]}"; do command -v "$b" > /dev/null || morir "falta «$b» en este equipo (el script corre en el host, no en el contenedor)"; done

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
  for t in "$i" "$f"; do
    [[ -z "$t" || "$t" =~ ^(([0-9]+:)?[0-5]?[0-9]:[0-5][0-9]|[0-9]+)(\.[0-9]+)?$ ]] || morir "«$n»: tiempo no válido «$t» (h:mm:ss o segundos)"
  done
  [[ " ${NOMBRES[*]-} " != *" $n "* ]] || morir "nombre repetido: $n"
  NOMBRES+=("$n"); ORIGENES+=("${o%$'\r'}"); INICIOS+=("$i"); FINES+=("$f")
done < "$LISTA"
[ ${#NOMBRES[@]} -gt 0 ] || morir "la lista $LISTA está vacía"
FALLOS=(); AVISOS=()
log "PID $$, $MODO, ${#NOMBRES[@]} partidos de $LISTA (para parar: kill $$)"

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
segundos() { ffprobe -v error -show_entries format=duration -of csv=p=0 "$1"; }
descargar() {  # descargar <nombre> <origen> <inicio> <fin>
  local n=$1 o=$2 i=$3 f=$4 dir=$D/$1 src fps dur corte=() codec=(-c copy)
  [ -s "$dir/video.mp4" ] && { log "$n: vídeo ya preparado"; return 0; }
  mkdir -p "$dir" || return 1
  if [[ "$o" =~ ^https?:// ]]; then
    src=$dir/original.mp4
    if [ ! -s "$src" ]; then
      preparar_ytdlp || { log "$n: no se pudo instalar yt-dlp"; return 1; }
      log "$n: descargando $o"
      # H.264 hasta 1080p y audio en mp4 (nunca AV1: el OpenCV de la imagen no lo lee); el fichero solo toma su nombre
      # definitivo cuando está completo
      PATH="$PWD/$D/bin:$PATH" "$YT" --no-playlist --no-progress --retries 10 ${COOKIES:+--cookies "$COOKIES"} \
        -f 'bv*[height<=?1080][vcodec^=avc1]+ba[ext=m4a]/bv*[height<=?1080][vcodec!^=av01]+ba/b[height<=?1080]' \
        --merge-output-format mp4 --remux-video mp4 -o "$dir/original.%(ext)s" "$o" && [ -s "$src" ] || {
          log "$n: FALLÓ la descarga. Si YouTube pide confirmar que no eres un bot: COOKIES=cookies.txt, o baja el vídeo en otro equipo y pon su ruta en la lista"
          return 1; }
    fi
  else
    src=$o; [ -s "$src" ] || { log "$n: no existe $src"; return 1; }
  fi
  [ -n "$(ffprobe -v error -select_streams a -show_entries stream=index -of csv=p=0 "$src")" ] || { log "$n: el vídeo no tiene audio"; return 1; }
  if [ -n "$i" ]; then   # con un inicio más allá del final ffmpeg deja un recorte vacío y lo da por bueno
    dur=$(segundos "$src")
    LC_ALL=C awk -F: -v d="$dur" '{s = 0; for (k = 1; k <= NF; k++) s = s * 60 + $k; exit (d + 0 > 0 && s >= d + 0)}' <<< "$i" \
      || { log "$n: el inicio $i cae fuera del vídeo, que dura ${dur%.*} s"; return 1; }
    corte+=(-ss "$i")
  fi
  [ -n "$f" ] && corte+=(-to "$f")
  # El spotter ve 1 de cada 2 fotogramas y se entrenó a 25 fps: un vídeo a 50-60 fps se pasa a la mitad (CPU, lento).
  # LC_ALL=C: con coma decimal (es_ES) mawk no entiende 59.94
  fps=$(ffprobe -v error -select_streams v:0 -show_entries stream=avg_frame_rate -of csv=p=0 "$src" | head -1 | LC_ALL=C awk -F'[/,]' '{print ($2 ? $1/$2 : $1)}')
  if LC_ALL=C awk "BEGIN{exit !(${fps:-0} > 31)}"; then
    codec=(-r "$(LC_ALL=C awk "BEGIN{print $fps/2}")" -c:v libx264 -crf 18 -preset veryfast -threads 4 -c:a copy); log "$n: $fps fps, se pasa a la mitad"
  fi
  # Vídeo nuevo: las cachés (junto al vídeo) y el análisis del anterior ya no valen. El análisis se aparta, no se borra
  rm -f "$dir"/video.*.npz "$dir/analisis.log" || { log "$n: no puedo borrar las cachés del vídeo anterior"; return 1; }
  [ ! -d "$dir/analisis" ] || mv "$dir/analisis" "$dir/analisis.anterior.$(date +%Y%m%d-%H%M%S)" || return 1
  log "$n: preparando video.mp4"
  ffmpeg -nostdin -hide_banner -loglevel error -y ${corte[@]+"${corte[@]}"} -i "$src" -map 0:v:0 -map 0:a:0 "${codec[@]}" "$dir/video.tmp.mp4" \
    || { log "$n: FALLÓ ffmpeg"; return 1; }
  dur=$(segundos "$dir/video.tmp.mp4")
  LC_ALL=C awk "BEGIN{exit !(${dur:-0} >= 1)}" || { log "$n: el vídeo preparado sale vacío (¿inicio y fin?)"; return 1; }
  mv "$dir/video.tmp.mp4" "$dir/video.mp4" || return 1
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
    EJECUTA=(docker run --rm --init --volumes-from "$C" --shm-size 8g --gpus all --network host -w /app); FINAL=("$img")
  fi
  m=$(nvidia-smi -i "$GPU" --query-gpu=memory.total --format=csv,noheader,nounits 2>&1) || morir "nvidia-smi no ve la GPU $GPU: $m"
  [[ "$m" =~ ^[0-9]+$ ]] || morir "GPU debe ser un solo índice (GPU=$GPU da «$m»)"
  [ "$m" -ge "$VRAM_MB" ] || morir "la GPU $GPU tiene menos de $VRAM_MB MB: baja VRAM_MB (T-DEED usa unos 7000) o elige otra"
}
esperar_gpu() {  # tres lecturas seguidas con memoria; una consulta fallida (pasajera) cuenta como sin memoria
  local libre n=0 vueltas=0
  while [ $n -lt 3 ]; do
    libre=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits 2> /dev/null)
    [[ "$libre" =~ ^[0-9]+$ ]] || libre=0
    if [ "$libre" -ge "$VRAM_MB" ]; then n=$((n + 1)); else
      n=0; [ $((vueltas % 90)) -ne 0 ] || log "GPU $GPU con $libre MB libres: espero a tener $VRAM_MB (llevo $((vueltas / 3)) min)"
      vueltas=$((vueltas + 1))
    fi
    [ $n -ge 3 ] || sleep 20
  done
}
avisar_marcador() {  # avisar_marcador <nombre>: el análisis termina bien aunque el VLM del marcador no conteste
  grep -aq 'marcador: NO le\|goles sin marcador\|confirm_goals fall' "$D/$1/analisis.log" 2> /dev/null || return 0
  log "$1: AVISO: no se leyó el marcador (¿Ollama en marcha y con su modelo?): goles solo por audio. Para repetirlo, borrar $D/$1/analisis/eventos.csv"
  AVISOS+=("$1 (sin marcador)")
}
parar() {  # docker exec no propaga las señales: el análisis hay que pararlo dentro del contenedor
  trap '' INT TERM HUP
  log "interrumpido: paro el análisis en curso"
  docker exec "$C" pkill -f -- "$1" 2> /dev/null; docker kill "$2" > /dev/null 2>&1
  exit 130
}
analizar() {  # analizar <nombre>
  local n=$1 dir=$D/$1 rc cont="partidos-$$-$1" nom=() extra=()
  # un eventos.csv anterior a video.mp4 es de otro vídeo: se repite
  if [ -s "$dir/analisis/eventos.csv" ] && [ "$dir/analisis/eventos.csv" -nt "$dir/video.mp4" ]; then
    log "$n: ya analizado"; avisar_marcador "$n"; return 0
  fi
  [ -s "$dir/video.mp4" ] || { log "$n: sin vídeo, no se analiza"; return 1; }
  mkdir -p "$dir/analisis" || return 1   # del usuario: lo que deja dentro el contenedor (root) se puede borrar sin sudo
  esperar_gpu
  log "$n: analizando en la GPU $GPU (detalle en $dir/analisis.log)"
  [ "$MARCADOR" = 0 ] && extra=(--sin-marcador)
  [ "${EJECUTA[1]}" = run ] && nom=(--name "$cont")
  trap "parar 'scripts.acciones_audio --video $dir/video.mp4' '$cont'" INT TERM HUP
  # En segundo plano y con wait, para que el trap salte al momento. El flock de dentro del contenedor impide un segundo
  # análisis del mismo vídeo si quedó uno huérfano de una ejecución anterior (kill -9); 9>&- no le pasa el .lock a docker
  "${EJECUTA[@]}" ${nom[@]+"${nom[@]}"} -e PYTHONPATH=/app -e HF_HOME=/app/models -e TDEED_BATCH_SIZE=1 -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
    -e CUDA_VISIBLE_DEVICES="$GPU" "${FINAL[@]}" flock -n -E 75 "$dir/.analizando" python -m scripts.acciones_audio \
    --video "$dir/video.mp4" --output-dir "$dir/analisis" ${extra[@]+"${extra[@]}"} > "$dir/analisis.log" 2>&1 < /dev/null 9>&- &
  wait $!; rc=$?; trap - INT TERM HUP
  [ $rc = 75 ] && { log "$n: ya hay un análisis de este vídeo en marcha (de una ejecución anterior)"; return 1; }
  [ $rc = 0 ] && [ -s "$dir/analisis/eventos.csv" ] || { log "$n: FALLÓ el análisis (rc=$rc)"; tail -n 5 "$dir/analisis.log"; return 1; }
  log "$n: hecho, $(($(wc -l < "$dir/analisis/eventos.csv") - 1)) eventos en $dir/analisis/eventos.csv"
  grep -a 'marcador: ' "$dir/analisis.log" | tail -n 1 | sed 's/^.* INFO /  /'
  avisar_marcador "$n"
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
[ ${#AVISOS[@]} -eq 0 ] || { log "FIN con avisos: $(printf '%s; ' "${AVISOS[@]}")"; exit 0; }
log "FIN: todo correcto"
