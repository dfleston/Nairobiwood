#!/usr/bin/env bash
# Healthcheck for the video-ltx25 role. Delegates to the shared checker.
# Usage: healthcheck.sh [comfy_root] [port]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$HERE/../_healthcheck.sh" "$HERE/ltx25_models_manifest.json" "${1:-/opt/ComfyUI}" "${2:-8188}"
