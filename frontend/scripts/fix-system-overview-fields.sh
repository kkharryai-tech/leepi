#!/bin/bash

# Script to update field names in system-overview.tsx to match backend API

FILE="/Users/harrykk/llm-1/frontend/src/components/admin/system-overview.tsx"

# Create backup
cp "$FILE" "$FILE.bak"

# Token fields
sed -i '' 's/metrics\.tokens\.total_used/metrics.tokens.total/g' "$FILE"
sed -i '' 's/metrics\.tokens\.this_month/metrics.tokens.thisMonth/g' "$FILE"
sed -i '' 's/metrics\.tokens\.by_feature/metrics.tokens.byFeature/g' "$FILE"

# API fields
sed -i '' 's/metrics\.api_calls\.total/metrics.apis.totalCalls/g' "$FILE"
sed -i '' 's/metrics\.api_calls\.success_rate/metrics.apis.successRate/g' "$FILE"
sed -i '' 's/metrics\.api_calls\.by_endpoint/metrics.apis.byEndpoint/g' "$FILE"
sed -i '' 's/metrics\.api_calls/metrics.apis/g' "$FILE"

# Performance fields
sed -i '' 's/metrics\.performance\.avg_latency_ms/metrics.performance.avgLatency/g' "$FILE"
sed -i '' 's/metrics\.performance\.p50_latency_ms/metrics.performance.p50/g' "$FILE"
sed -i '' 's/metrics\.performance\.p90_latency_ms/metrics.performance.p90/g' "$FILE"
sed -i '' 's/metrics\.performance\.p99_latency_ms/metrics.performance.p99/g' "$FILE"
sed -i '' 's/metrics\.performance\.slowest_endpoints/metrics.performance.slowestEndpoints/g' "$FILE"

# Reliability fields
sed -i '' 's/metrics\.reliability\.uptime_percent/metrics.reliability.uptime/g' "$FILE"
sed -i '' 's/metrics\.reliability\.error_rate/metrics.reliability.errorRate/g' "$FILE"
sed -i '' 's/metrics\.reliability\.errors_today/metrics.reliability.errorsToday/g' "$FILE"
sed -i '' 's/metrics\.reliability\.errors_this_month/metrics.reliability.errorsThisMonth/g' "$FILE"
sed -i '' 's/metrics\.reliability\.recent_errors/metrics.reliability.recentErrors/g' "$FILE"

# Resource fields
sed -i '' 's/metrics\.resources\.active_users/metrics.resources.activeUsers/g' "$FILE"
sed -i '' 's/metrics\.resources\.total_documents/metrics.resources.totalDocuments/g' "$FILE"
sed -i '' 's/metrics\.resources\.total_organizations/metrics.resources.totalOrganizations/g' "$FILE"
sed -i '' 's/metrics\.resources\.storage_used_gb/metrics.resources.storageUsed/g' "$FILE"
sed -i '' 's/metrics\.resources\.storage_limit_gb/metrics.resources.storageLimit/g' "$FILE"
sed -i '' 's/metrics\.resources\.database_size_gb/metrics.resources.databaseSize/g' "$FILE"

# Cost fields (add if missing)
sed -i '' 's/metrics\.costs\.by_model/metrics.costs.byModel/g' "$FILE"
sed -i '' 's/metrics\.costs\.by_feature/metrics.costs.byFeature/g' "$FILE"

echo "✅ Updated system-overview.tsx field names"
echo "Backup saved to $FILE.bak"
