#!/usr/bin/env bash
# Shared manifest-driven weight bootstrapper for Nairobiwood role containers.
#
# Generalizes experiments/ltx23-phase0/bootstrap_ltx23.sh so every role pulls only its own
# pinned weights at boot (rule 2: no baked weights) and sets up the ephemeral scratch layout.
#
# Usage: _bootstrap.sh <role_name> <manifest_path> [comfy_root]
set -euo pipefail

ROLE_NAME="${1:?usage: _bootstrap.sh <role_name> <manifest_path> [comfy_root]}"
MANIFEST="${2:?manifest path required}"
COMFY_ROOT="${3:-/opt/ComfyUI}"

export PATH="/opt/venv/bin:/root/.local/bin:${PATH}"
export HF_HUB_ENABLE_HF_TRANSFER=1
PYTHON_BIN="/opt/venv/bin/python3"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

echo "=== [${ROLE_NAME} Bootstrap] ComfyUI root: ${COMFY_ROOT} ==="

# --- 1. Resolve ComfyUI root (persistent /workspace/ComfyUI when present) ---------
if [[ -d "/workspace/ComfyUI" && ! -L "/workspace/ComfyUI" ]]; then
  COMFY_ROOT="/workspace/ComfyUI"
elif [[ -d "/workspace" && ! -e "/workspace/ComfyUI" ]]; then
  ln -sfn /opt/ComfyUI /workspace/ComfyUI
fi

# --- 2. Pick the model destination ------------------------------------------------
# Reuse an already-populated /workspace/models: a re-run must NOT flip back to the empty
# /opt/ComfyUI/models just because free space dropped below the threshold after the first pull.
TARGET_DIR="$COMFY_ROOT/models"
if [[ -d "/workspace" ]]; then
  WS_AVAIL_KB=$(df -Pk /workspace 2>/dev/null | awk 'NR==2 {print $4}' || echo 0)
  WS_USED_KB=$(du -sk /workspace/models 2>/dev/null | awk '{print $1}' || echo 0)
  if [[ "${WS_USED_KB:-0}" -gt 10485760 || "${WS_AVAIL_KB:-0}" -ge 83886080 ]]; then
    TARGET_DIR="/workspace/models"
  fi
fi
mkdir -p "$TARGET_DIR"/{diffusion_models,unet,text_encoders,clip,vae,loras,latent_upscale_models,model_patches}
echo "[${ROLE_NAME} Bootstrap] Weight target: ${TARGET_DIR}"

# --- 3. Ephemeral scratch (RAM when available) -----------------------------------
SHM_AVAIL_KB=$(df -Pk /dev/shm 2>/dev/null | awk 'NR==2 {print $4}' || echo 0)
if [[ "${SHM_AVAIL_KB:-0}" -gt 4194304 ]]; then
  SCRATCH_BASE="/dev/shm/factory_scratch"
  echo "[${ROLE_NAME} Bootstrap] Using /dev/shm scratch ($(( SHM_AVAIL_KB / 1024 )) MB free)"
else
  SCRATCH_BASE="/tmp/factory_scratch"
  echo "[${ROLE_NAME} Bootstrap] Using /tmp scratch (/dev/shm=${SHM_AVAIL_KB} KB)"
fi
mkdir -p "$SCRATCH_BASE/active_loras" "$SCRATCH_BASE/temp_renders"
chmod -R 700 "$SCRATCH_BASE"

# Physical input/scratch and output/scratch are required by ComfyUI >= 0.46 realpath checks.
mkdir -p "$COMFY_ROOT/models/loras" "$COMFY_ROOT/input/scratch" "$COMFY_ROOT/output/scratch"
ln -sfn "$SCRATCH_BASE/active_loras" "$COMFY_ROOT/models/loras/scratch"

# --- 4. Pull manifest weights ----------------------------------------------------
echo "[${ROLE_NAME} Bootstrap] Pulling manifest weights from ${MANIFEST}"
"$PYTHON_BIN" - "$MANIFEST" "$TARGET_DIR" "$ROLE_NAME" <<'PY'
import json
import shutil
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download

manifest_path = Path(sys.argv[1])
target_dir = Path(sys.argv[2])
role_name = sys.argv[3]
if not manifest_path.exists():
    print(f"[WARN] Manifest {manifest_path} missing; skipping weight pull.")
    sys.exit(0)

entries = json.loads(manifest_path.read_text(encoding="utf-8"))
for idx, entry in enumerate(entries, start=1):
    repo_id = entry["repo_id"]
    filename = entry["filename"]
    subdir = entry["target_subdir"]
    target_name = entry["target_filename"]
    dest_path = target_dir / subdir / target_name
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if dest_path.exists() and dest_path.stat().st_size > 1024 * 1024:
        print(f"[{idx}/{len(entries)}] [CACHED] {subdir}/{target_name} "
              f"({dest_path.stat().st_size / 1e9:.2f} GB)", flush=True)
        continue

    print(f"[{idx}/{len(entries)}] [DOWNLOADING] {subdir}/{target_name} from {repo_id}...", flush=True)
    stage = dest_path.parent / f".tmp_{target_name}"
    try:
        downloaded = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(stage))
        shutil.move(downloaded, dest_path)
        shutil.rmtree(stage, ignore_errors=True)
    except Exception as exc:  # noqa: BLE001
        shutil.rmtree(stage, ignore_errors=True)
        if entry.get("optional"):
            print(f"[{idx}/{len(entries)}] [SKIP] optional {subdir}/{target_name}: {exc}", flush=True)
            continue
        raise
    print(f"[{idx}/{len(entries)}] [READY] {subdir}/{target_name} "
          f"({dest_path.stat().st_size / 1e9:.2f} GB)", flush=True)
PY

# --- 5. Symlink staged weights into ComfyUI/models --------------------------------
if [[ "$TARGET_DIR" != "$COMFY_ROOT/models" ]]; then
  for sub in diffusion_models unet text_encoders clip vae loras latent_upscale_models model_patches; do
    mkdir -p "$COMFY_ROOT/models/$sub"
    for f in "$TARGET_DIR/$sub"/*; do
      [[ -e "$f" ]] || continue
      ln -sfn "$f" "$COMFY_ROOT/models/$sub/$(basename "$f")"
    done
  done
fi

# Cross-link diffusion_models <-> unet and text_encoders <-> clip so any loader finds the weights.
for f in "$COMFY_ROOT/models/diffusion_models"/*; do
  [[ -e "$f" ]] || continue
  ln -sfn "$f" "$COMFY_ROOT/models/unet/$(basename "$f")"
done
for f in "$COMFY_ROOT/models/text_encoders"/*; do
  [[ -e "$f" ]] || continue
  ln -sfn "$f" "$COMFY_ROOT/models/clip/$(basename "$f")"
done

echo "=== [${ROLE_NAME} Bootstrap] Complete ==="
