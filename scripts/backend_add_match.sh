#!/bin/bash
# Sube los vídeos de un partido al backend (http://localhost:8100), crea el partido y encola su análisis.
# Uso (host, con el backend arrancado):
#   scripts/backend_add_match.sh "<nombre>" "<local>" "<visitante>" <vídeo.mp4>                 # una parte (full)
#   scripts/backend_add_match.sh "<nombre>" "<local>" "<visitante>" <1.ª parte.mp4> <2.ª parte.mp4>
# Imprime «<partido> <vídeo1> [<vídeo2>]»; el estado se consulta en GET /api/matches/<id>/analysis/status.
set -euo pipefail
API=${BACKEND_URL:-http://localhost:8100/api}
NAME=$1; HOME_TEAM=$2; AWAY_TEAM=$3; shift 3
[ $# -ge 1 ] && [ $# -le 2 ] || { echo "uno o dos vídeos" >&2; exit 1; }
curl -sf "$API/health" > /dev/null || { echo "el backend no responde en $API" >&2; exit 1; }
VIDS=()
for V in "$@"; do
  [ -f "$V" ] || { echo "no existe $V" >&2; exit 1; }
  echo "subiendo $V ..." >&2
  VIDS+=("$(curl -sf -X POST "$API/videos/upload" -F "file=@$V" | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')")
done
BODY=$(python3 - "$NAME" "$HOME_TEAM" "$AWAY_TEAM" "${VIDS[@]}" <<'PY'
import json, sys
name, home, away, *vids = sys.argv[1:]
kinds = ["full"] if len(vids) == 1 else ["first-half", "second-half"]
print(json.dumps({"name": name, "home_team": home or None, "away_team": away or None,
                  "parts": [{"kind": k, "video_id": v} for k, v in zip(kinds, vids)]}))
PY
)
MID=$(curl -sf -X POST "$API/matches" -H 'Content-Type: application/json' -d "$BODY" | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')
curl -sf -X POST "$API/matches/$MID/analysis" -H 'Content-Type: application/json' -d '{"mode": "full-match"}' > /dev/null
echo "partido $MID encolado (vídeos ${VIDS[*]})" >&2
echo "$MID ${VIDS[*]}"
