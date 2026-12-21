#!/usr/bin/env bash
# Deploy a service to Railway.
#
# Phase 1 (current): Triggers a redeploy from the linked repo (Railway builds from Dockerfile).
# Phase 2 (future): Deploy pre-built GHCR image directly via Railway API.
#
# Usage:
#   ./scripts/ci/deploy-railway.sh --service <service-id> --project <project-id>
#
# Environment:
#   RAILWAY_TOKEN (required) - Railway API token

set -euo pipefail

SERVICE_ID=""
PROJECT_ID=""

while [[ $# -gt 0 ]]; do
  case $1 in
    --service) SERVICE_ID="$2"; shift 2 ;;
    --project) PROJECT_ID="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

if [[ -z "$SERVICE_ID" || -z "$PROJECT_ID" ]]; then
  echo "Error: --service and --project are required"
  exit 1
fi

if [[ -z "${RAILWAY_TOKEN:-}" ]]; then
  echo "Error: RAILWAY_TOKEN env var is required"
  exit 1
fi

echo "Triggering deploy for service $SERVICE_ID (latest commit)..."

# Use serviceInstanceDeploy with latestCommit=true to fetch the current HEAD from the
# linked GitHub repo. serviceInstanceRedeploy re-uses the last cached snapshot which
# may be stale when new files are added. serviceInstanceDeploy always does a fresh fetch.
RESPONSE=$(curl -sf -X POST https://backboard.railway.app/graphql/v2 \
  -H "Authorization: Bearer $RAILWAY_TOKEN" \
  -H "Content-Type: application/json" \
  -d "{
    \"query\": \"mutation { serviceInstanceDeploy(serviceId: \\\"$SERVICE_ID\\\", environmentId: \\\"production\\\", latestCommit: true) }\"
  }" 2>/dev/null) || RESPONSE=""

# Fall back to serviceInstanceRedeploy if serviceInstanceDeploy fails (empty response or API errors)
if [ -z "$RESPONSE" ] || ! echo "$RESPONSE" | python3 -c "import sys,json; d=json.load(sys.stdin); exit(0 if 'errors' not in d else 1)" 2>/dev/null; then
  echo "serviceInstanceDeploy failed, falling back to serviceInstanceRedeploy..."
  RESPONSE=$(curl -sf -X POST https://backboard.railway.app/graphql/v2 \
    -H "Authorization: Bearer $RAILWAY_TOKEN" \
    -H "Content-Type: application/json" \
    -d "{
      \"query\": \"mutation { serviceInstanceRedeploy(serviceId: \\\"$SERVICE_ID\\\", environmentId: \\\"production\\\") }\"
    }")
fi

if echo "$RESPONSE" | python3 -c "import sys,json; d=json.load(sys.stdin); assert 'errors' not in d" 2>/dev/null; then
  echo "Redeploy triggered successfully"
else
  echo "Error triggering redeploy:"
  echo "$RESPONSE" | python3 -m json.tool 2>/dev/null || echo "$RESPONSE"
  exit 1
fi
