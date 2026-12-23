#!/usr/bin/env bash
# Comparativa de highlights con y sin audio (§7.17): analytics.highlights.evaluate --rerun por variante, de uno en uno.
# Copiado de output/highlights_eval/run_variants.sh (no versionado) para que viaje con la rama. Requiere el contenedor
# Sports-Classification en marcha, Ollama en localhost:11434 y output/highlights_eval/{logs,metrics,work} creados.
# Uso: scripts/benchmark/highlights_audio_variants.sh <novlm|vlm> [variantes...]   (sin variantes: todas)  ; MATCHES="la_roca vandalia" para acotar.
set -u
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # raíz del repo (el script vive en scripts/benchmark/)
D="$R/output/highlights_eval"
ARM="$1"; shift
MATCH_ARGS=""
for m in ${MATCHES:-la_roca vandalia mallorca}; do MATCH_ARGS="$MATCH_ARGS --match $m"; done
declare -A SETS=(
  [sin_audio]="--set audio_enabled=false"
  [audio_fijo]=""
  [audio_relativo]="--set audio_anchor_mode=relative"
  [audio_fijo_grada]="--set audio_crowd_enabled=true"
  [audio_relativo_grada]="--set audio_anchor_mode=relative --set audio_crowd_enabled=true"
  [audio_corto]="--set audio_window_s=3 --set audio_min_sustained_db=8"
  [audio_corto_relativo]="--set audio_window_s=3 --set audio_anchor_mode=relative"
  [audio_corto_relativo_libre]="--set audio_window_s=3 --set audio_anchor_mode=relative --set audio_min_actions=0"
  [audio_fijo_grada_veto]="--set audio_crowd_enabled=true --set audio_crowd_veto=true"
  [audio_corto_grada_veto]="--set audio_window_s=3 --set audio_min_sustained_db=8 --set audio_crowd_enabled=true --set audio_crowd_veto=true"
  [audio_fijo_grada_veto5]="--set audio_crowd_enabled=true --set audio_crowd_veto=true --set goal_crowd_min=5"
  [audio_corto_relativo_grada_veto5]="--set audio_window_s=3 --set audio_anchor_mode=relative --set audio_crowd_enabled=true --set audio_crowd_veto=true --set goal_crowd_min=5"
)
VLM_ARGS=""; [ "$ARM" = "novlm" ] && VLM_ARGS="--no-vlm"
for v in ${*:-sin_audio audio_fijo audio_relativo audio_fijo_grada audio_relativo_grada audio_corto audio_corto_relativo audio_corto_relativo_libre audio_fijo_grada_veto audio_corto_grada_veto}; do
  t0=$SECONDS
  # Descarga el VLM de Ollama (10 GB) para que V-JEPA2 y AST tengan VRAM al empezar la variante.
  curl -s localhost:11434/api/generate -d '{"model":"qwen3.5:9b-q8_0","keep_alive":0}' > /dev/null 2>&1
  docker exec -w /app -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e CUDA_VISIBLE_DEVICES=1 Sports-Classification \
    python -m analytics.highlights.evaluate --rerun --restrict-range $VLM_ARGS $MATCH_ARGS ${SETS[$v]} \
      --work-dir output/highlights_eval/work --tag "$v.$ARM" --json "output/highlights_eval/metrics/$v.$ARM.json" \
      > "$D/logs/eval_$v.$ARM.log" 2>&1
  echo "$v.$ARM rc=$? $((SECONDS - t0)) s" >> "$D/logs/variantes.txt"
done
echo "FIN $ARM" >> "$D/logs/variantes.txt"
