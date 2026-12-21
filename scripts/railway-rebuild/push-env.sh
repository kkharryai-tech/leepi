#!/usr/bin/env bash
# Push a generated env manifest to a Railway service.
#
# Usage:
#   railway login
#   railway link                     # select the leepi project + production env
#   ./scripts/railway-rebuild/push-env.sh llm
#
# Refuses to run while any __FILL_*__ placeholder remains, so a half-filled
# manifest can never overwrite a service with literal placeholder strings.

set -euo pipefail

SERVICE="${1:-}"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FILE="$DIR/env/$SERVICE.env"

if [[ -z "$SERVICE" ]]; then
  echo "Usage: $0 <llm|celery-worker|reranker-worker|agent-service>" >&2
  exit 1
fi

if [[ ! -f "$FILE" ]]; then
  echo "No manifest at $FILE" >&2
  exit 1
fi

if grep -q "__FILL_" "$FILE"; then
  echo "Refusing to push — unfilled placeholders in $FILE:" >&2
  grep -oE "__FILL_[A-Z0-9_]+__" "$FILE" | sort -u >&2
  exit 1
fi

ARGS=()
while IFS= read -r line; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  ARGS+=(--set "$line")
done < "$FILE"

echo "Pushing ${#ARGS[@]} variables to service '$SERVICE'..."
railway variables --service "$SERVICE" "${ARGS[@]}"
echo "Done. Railway will redeploy '$SERVICE' automatically."
