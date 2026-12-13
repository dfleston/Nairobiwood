#!/usr/bin/env bash
# Shared healthcheck for Nairobiwood role containers.
#
# Asserts (1) ComfyUI answers /system_stats on loopback and (2) every weight in the role's
# pinned manifest resolves on disk. Used by CI smoke tests and, from Phase 4, by the control
# plane to verify a freshly provisioned worker.
#
# Usage: _healthcheck.sh <manifest_path> [comfy_root] [port]
set -euo pipefail

MANIFEST="${1:?usage: _healthcheck.sh <manifest_path> [comfy_root] [port]}"
COMFY_ROOT="${2:-/opt/ComfyUI}"
PORT="${3:-8188}"

echo "[healthcheck] ComfyUI /system_stats on 127.0.0.1:${PORT} ..."
if ! curl -sf -m 5 "http://127.0.0.1:${PORT}/system_stats" >/dev/null; then
  echo "[healthcheck] FAIL: ComfyUI not reachable on 127.0.0.1:${PORT}" >&2
  exit 1
fi

PYTHON_BIN="/opt/venv/bin/python3"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

"$PYTHON_BIN" - "$MANIFEST" "$COMFY_ROOT" <<'PY'
import json
import sys
from pathlib import Path

manifest = Path(sys.argv[1])
comfy_root = Path(sys.argv[2])
if not manifest.exists():
    print(f"[healthcheck] FAIL: manifest {manifest} missing")
    sys.exit(1)

entries = json.loads(manifest.read_text(encoding="utf-8"))
missing = []
for entry in entries:
    target = comfy_root / "models" / entry["target_subdir"] / entry["target_filename"]
    if not target.exists():
        missing.append(f"{entry['target_subdir']}/{entry['target_filename']}")

if missing:
    print("[healthcheck] FAIL: missing model files:")
    for name in missing:
        print(f"  - {name}")
    sys.exit(1)

print(f"[healthcheck] OK: {len(entries)} model file(s) present")
PY

echo "[healthcheck] PASS"
