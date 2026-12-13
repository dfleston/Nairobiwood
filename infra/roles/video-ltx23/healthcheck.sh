#!/usr/bin/env bash
# Healthcheck for the video-ltx23 role. Delegates to the shared checker using the
# role's pinned manifest (which lives with its Dockerfile under experiments/).
# Usage: healthcheck.sh [comfy_root] [port]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../../.." && pwd)"
exec bash "$HERE/../_healthcheck.sh" \
  "$REPO_ROOT/experiments/ltx23-phase0/ltx23_models_manifest.json" \
  "${1:-/opt/ComfyUI}" "${2:-8188}"
