#!/usr/bin/env bash
# Post-deploy healthcheck for Railway production.
#
# Usage:
#   ./scripts/ci/verify-deployment.sh [--url <base-url>] [--timeout <seconds>]
#
# Defaults:
#   --url    $PRODUCTION_URL or https://api.example.com
#   --timeout 300

set -euo pipefail

BASE_URL="${PRODUCTION_URL:-https://api.example.com}"
TIMEOUT=300

while [[ $# -gt 0 ]]; do
  case $1 in
    --url) BASE_URL="$2"; shift 2 ;;
    --timeout) TIMEOUT="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

echo "Verifying deployment at $BASE_URL (timeout: ${TIMEOUT}s)"

# 1. Healthcheck
ELAPSED=0
INTERVAL=5
while [ "$ELAPSED" -lt "$TIMEOUT" ]; do
  STATUS=$(curl -s -o /dev/null -w "%{http_code}" "$BASE_URL/health" || echo "000")
  if [ "$STATUS" = "200" ]; then
    echo "[OK] Health endpoint returned 200 (${ELAPSED}s)"
    break
  fi
  echo "  Waiting... status=$STATUS (${ELAPSED}s)"
  sleep "$INTERVAL"
  ELAPSED=$((ELAPSED + INTERVAL))
done

if [ "$ELAPSED" -ge "$TIMEOUT" ]; then
  echo "[FAIL] Healthcheck timed out after ${TIMEOUT}s"
  exit 1
fi

# 2. API version / basic endpoint check
echo ""
echo "Checking API endpoints..."

HEALTH_BODY=$(curl -sf "$BASE_URL/health" 2>/dev/null || echo "{}")
echo "[OK] /health response: $HEALTH_BODY"

# 3. Auth endpoint reachable
AUTH_STATUS=$(curl -s -o /dev/null -w "%{http_code}" "$BASE_URL/api/v1/auth/me" || echo "000")
if [ "$AUTH_STATUS" = "401" ] || [ "$AUTH_STATUS" = "403" ]; then
  echo "[OK] /api/v1/auth/me returns $AUTH_STATUS (auth working)"
else
  echo "[WARN] /api/v1/auth/me returned $AUTH_STATUS (expected 401/403)"
fi

echo ""
echo "Deployment verification complete."
