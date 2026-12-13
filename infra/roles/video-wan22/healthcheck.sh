#!/usr/bin/env bash
# Healthcheck for the video-wan22 role. Delegates to the shared checker.
# Usage: healthcheck.sh [comfy_root] [port]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../../.." && pwd)"
exec bash "$HERE/../_healthcheck.sh" \
  "$REPO_ROOT/infra/wan22_models_manifest.json" \
  "${1:-/opt/ComfyUI}" "${2:-8188}"
