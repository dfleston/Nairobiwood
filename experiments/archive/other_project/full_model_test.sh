#!/usr/bin/env bash

PROJECT_ID="gen-lang-client-0911525967"
TOKEN=$(gcloud auth application-default print-access-token)
BASE_HOST="aiplatform"".""googleapis"".""com"

MODELS=(
  "gemini-3.5-flash"
  "gemini-3.5-flash-lite"
  "gemini-3.1-pro-preview"
  "gemini-3-flash-preview"
  "gemini-2.5-flash"
  "gemini-2.5-pro"
)

LOCATIONS=("global" "us-central1")

echo "=== Full Vertex AI Model & Endpoint Diagnostic ==="
echo "Project: ${PROJECT_ID}"
echo "-------------------------------------------------"

for LOC in "${LOCATIONS[@]}"; do
  echo ""
  echo ">>> Testing Location: ${LOC}"
  if [ "$LOC" == "global" ]; then
    HOST="${BASE_HOST}"
  else
    HOST="${LOC}-${BASE_HOST}"
  fi

  for MODEL in "${MODELS[@]}"; do
    PATH_PART="v1/projects/${PROJECT_ID}/locations/${LOC}/publishers/google/models/${MODEL}:generateContent"
    RESPONSE=$(curl -s -w "\n%{http_code}" -X POST "https://${HOST}/${PATH_PART}" \
      -H "Authorization: Bearer ${TOKEN}" \
      -H "x-goog-user-project: ${PROJECT_ID}" \
      -H "Content-Type: application/json" \
      -d '{"contents":[{"role":"user","parts":[{"text":"Reply OK"}]}]}')

    HTTP_CODE=$(echo "$RESPONSE" | tail -n1)
    BODY=$(echo "$RESPONSE" | sed '$d')

    if [ "$HTTP_CODE" -eq 200 ]; then
      echo "  [PASS - 200] ${MODEL}"
    elif [ "$HTTP_CODE" -eq 429 ]; then
      MSG=$(echo "$BODY" | python3 -c "import sys, json; print(json.load(sys.stdin).get('error',{}).get('message','Rate limited'))" 2>/dev/null)
      echo "  [FAIL - 429] ${MODEL} -> ${MSG}"
    elif [ "$HTTP_CODE" -eq 404 ]; then
      echo "  [FAIL - 404] ${MODEL} (Not found or not enabled in ${LOC})"
    else
      echo "  [FAIL - ${HTTP_CODE}] ${MODEL}"
    fi
  done
done
echo ""
echo "=== Diagnostic Complete ==="
