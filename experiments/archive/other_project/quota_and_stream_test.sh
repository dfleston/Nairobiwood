#!/usr/bin/env bash

PROJECT_ID="gen-lang-client-0911525967"
TOKEN=$(gcloud auth application-default print-access-token)
HOST="aiplatform"".""googleapis"".""com"

echo "=========================================================="
echo "1. Checking Active Vertex AI Quotas via gcloud"
echo "=========================================================="
gcloud alpha services quota list \
  --service="aiplatform"".""googleapis"".""com" \
  --consumer="projects/${PROJECT_ID}" \
  --filter="metric:generate_content" \
  --format="table(metric.displayName, consumerQuotaLimits.quotaBuckets.effectiveLimit, consumerQuotaLimits.quotaBuckets.dimensions.region, consumerQuotaLimits.quotaBuckets.dimensions.base_model)" 2>/dev/null || echo "Note: Install alpha component with 'gcloud components install alpha' to view table."

echo ""
echo "=========================================================="
echo "2. Testing Streaming Endpoint (streamGenerateContent)"
echo "=========================================================="
STREAM_PATH="v1/projects/${PROJECT_ID}/locations/global/publishers/google/models/gemini-3.5-flash:streamGenerateContent?alt=sse"
STREAM_CODE=$(curl -s -o /dev/null -w "%{http_code}" -X POST "https://${HOST}/${STREAM_PATH}" \
  -H "Authorization: Bearer ${TOKEN}" \
  -H "x-goog-user-project: ${PROJECT_ID}" \
  -H "Content-Type: application/json" \
  -d '{"contents":[{"role":"user","parts":[{"text":"Reply OK"}]}]}')

echo "  Streaming (global / gemini-3.5-flash) -> HTTP ${STREAM_CODE}"

echo ""
echo "=========================================================="
echo "3. Testing Large Context Payload (~35,000 tokens for TPM)"
echo "=========================================================="
LARGE_TEXT=$(python3 -c "print('context_token_test ' * 15000)")
LARGE_PATH="v1/projects/${PROJECT_ID}/locations/global/publishers/google/models/gemini-3.5-flash:generateContent"

LARGE_RES=$(curl -s -w "\n%{http_code}" -X POST "https://${HOST}/${LARGE_PATH}" \
  -H "Authorization: Bearer ${TOKEN}" \
  -H "x-goog-user-project: ${PROJECT_ID}" \
  -H "Content-Type: application/json" \
  -d "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"${LARGE_TEXT} Reply with only the word OK\"}]}]}")

LARGE_CODE=$(echo "$LARGE_RES" | tail -n1)
LARGE_BODY=$(echo "$LARGE_RES" | sed '$d')

if [ "$LARGE_CODE" -eq 200 ]; then
  echo "  [PASS - 200] Large payload succeeded (TPM limit is healthy)"
else
  echo "  [FAIL - ${LARGE_CODE}] Large payload blocked:"
  echo "$LARGE_BODY"
fi

echo ""
echo "=========================================================="
echo "4. Checking Antigravity Local Settings for Region/Endpoint"
echo "=========================================================="
grep -rnE "region|location|endpoint|project|vertex|tier" \
  ~/Library/Application\ Support/Antigravity/User/settings.json \
  ~/.gemini/settings.json \
  ~/.gemini/antigravity/user_settings.pb 2>/dev/null || echo "No explicit region/endpoint override found in local JSON settings."

echo "=========================================================="
