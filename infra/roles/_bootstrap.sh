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

# Tiered model cache (2e). The shared volume is the read-only source of truth; the staging tier is
# fast local NVMe that each role promotes only its own weights into. STAGING_MODE=off (or no staging
# mount) leaves the shared volume as the only tier, which is the pre-2e behaviour.
MODEL_STAGING="${MODEL_STAGING:-/mnt/nvme/models}"
STAGING_MODE="${STAGING_MODE:-copy}"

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
from huggingface_hub import hf_hub_download, snapshot_download

manifest_path = Path(sys.argv[1])
target_dir = Path(sys.argv[2])
role_name = sys.argv[3]
if not manifest_path.exists():
    print(f"[WARN] Manifest {manifest_path} missing; skipping weight pull.")
    sys.exit(0)

entries = json.loads(manifest_path.read_text(encoding="utf-8"))


def is_snapshot(entry):
    """A `*` filename (or no target name) means the whole repo, not one file.

    `microsoft/Florence-2-large` ships as a folder - config, processor, tokenizer and weights - and
    the ComfyUI-Florence2 node loads it as one. Passing `*` to hf_hub_download asks HuggingFace for a
    file literally named `*` and gets a 404, which killed the bootstrap before ComfyUI ever started.
    """
    return str(entry.get("filename") or "") in ("", "*") and not entry.get("target_filename")


for idx, entry in enumerate(entries, start=1):
    repo_id = entry["repo_id"]
    subdir = entry["target_subdir"]
    snapshot = is_snapshot(entry)
    dest_dir = target_dir / subdir if snapshot else None
    dest_path = None if snapshot else target_dir / subdir / entry["target_filename"]
    label = f"{subdir}/ (snapshot)" if snapshot else f"{subdir}/{entry['target_filename']}"

    if snapshot:
        done = dest_dir.is_dir() and any(dest_dir.iterdir())
    else:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        done = dest_path.exists() and dest_path.stat().st_size > 1024 * 1024

    if done:
        size = "" if snapshot else f" ({dest_path.stat().st_size / 1e9:.2f} GB)"
        print(f"[{idx}/{len(entries)}] [CACHED] {label}{size}", flush=True)
        continue

    print(f"[{idx}/{len(entries)}] [DOWNLOADING] {label} from {repo_id}...", flush=True)
    stage = target_dir / f".tmp_entry_{idx}"
    try:
        if snapshot:
            # Download into a staging dir and move it into place, so a partial pull is never left
            # behind looking like a completed cache entry.
            shutil.rmtree(stage, ignore_errors=True)
            snapshot_download(repo_id=repo_id, local_dir=str(stage))
            shutil.rmtree(dest_dir, ignore_errors=True)
            dest_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(stage), str(dest_dir))
        else:
            downloaded = hf_hub_download(
                repo_id=repo_id, filename=entry["filename"], local_dir=str(stage)
            )
            shutil.move(downloaded, dest_path)
            shutil.rmtree(stage, ignore_errors=True)
    except Exception as exc:  # noqa: BLE001
        shutil.rmtree(stage, ignore_errors=True)
        if entry.get("optional"):
            print(f"[{idx}/{len(entries)}] [SKIP] optional {label}: {exc}", flush=True)
            continue
        raise
    size = "" if snapshot else f" ({dest_path.stat().st_size / 1e9:.2f} GB)"
    print(f"[{idx}/{len(entries)}] [READY] {label}{size}", flush=True)
PY

# --- 5. Promote this role's weights to the fast tier (local NVMe) ------------------
# The brief's boot contract: /workspace/models is read-only truth, and each role reads its own
# weights from local NVMe. No symlinks for the staged set - a stale link would mask a missing
# weight, which is exactly the failure the tiering exists to avoid.
STAGED_DIR=""
if [[ "$STAGING_MODE" == "off" ]]; then
  echo "[${ROLE_NAME} Bootstrap] Staging off (STAGING_MODE=off); using ${TARGET_DIR} directly."
elif ! mkdir -p "$MODEL_STAGING" 2>/dev/null; then
  echo "[${ROLE_NAME} Bootstrap] No staging tier at ${MODEL_STAGING}; using ${TARGET_DIR} directly."
elif [[ "$(df -Pk "$MODEL_STAGING" 2>/dev/null | awk 'NR==2 {print $6}')" == "$(df -Pk "$TARGET_DIR" 2>/dev/null | awk 'NR==2 {print $6}')" ]]; then
  echo "[${ROLE_NAME} Bootstrap] ${MODEL_STAGING} is the same filesystem as ${TARGET_DIR}; staging skipped."
else
  echo "[${ROLE_NAME} Bootstrap] Promoting role weights to ${MODEL_STAGING} (mode=${STAGING_MODE})."
  mkdir -p "$MODEL_STAGING"/{diffusion_models,unet,text_encoders,clip,vae,loras,latent_upscale_models,model_patches}
  "$PYTHON_BIN" - "$MANIFEST" "$TARGET_DIR" "$MODEL_STAGING" "$STAGING_MODE" <<'PY'
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

manifest_path, shared_dir, staging_dir, mode = (
    Path(sys.argv[1]),
    Path(sys.argv[2]),
    Path(sys.argv[3]),
    sys.argv[4],
)
if not manifest_path.exists():
    sys.exit(0)
entries = json.loads(manifest_path.read_text(encoding="utf-8"))
copied = cached = missing = 0
for entry in entries:
    subdir = entry.get("target_subdir")
    if not subdir:
        continue
    if str(entry.get("filename") or "") in ("", "*") and not entry.get("target_filename"):
        # Repo snapshot (e.g. Florence-2): stage the whole directory as one unit.
        src_dir, dst_dir = shared_dir / subdir, staging_dir / subdir
        if not src_dir.is_dir():
            missing += 1
            print(f"  [STAGE-SKIP] {subdir}/ (snapshot): not on the shared tier yet", flush=True)
            continue
        if dst_dir.is_dir() and any(dst_dir.iterdir()):
            cached += 1
            continue
        dst_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(dst_dir, ignore_errors=True)
        shutil.copytree(src_dir, dst_dir)
        copied += 1
        print(f"  [STAGED] {subdir}/ (snapshot)", flush=True)
        continue
    name = entry.get("target_filename") or Path(str(entry.get("filename", ""))).name
    if not name:
        continue
    src, dst = shared_dir / subdir / name, staging_dir / subdir / name
    if not src.exists():
        missing += 1
        print(f"  [STAGE-SKIP] {subdir}/{name}: not on the shared tier yet", flush=True)
        continue
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        cached += 1
        continue
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.symlink(src, dst)
    else:
        # Reflink when the filesystem supports it (instant, no extra space), else a real copy.
        tmp = dst.with_name(dst.name + ".staging")
        cp = subprocess.run(["cp", "--reflink=auto", str(src), str(tmp)], capture_output=True)
        if cp.returncode != 0:
            shutil.copyfile(src, tmp)
        tmp.replace(dst)
    copied += 1
    print(f"  [STAGED] {subdir}/{name} ({dst.stat().st_size / 1e9:.2f} GB)", flush=True)
print(f"  staging summary: {copied} promoted, {cached} already staged, {missing} not on the shared tier")
PY

  # ComfyUI reads the fast tier first and the shared volume as a fallback, so a weight that was never
  # promoted is still found - the render degrades to slower, never to missing.
  EXTRA_PATHS="$COMFY_ROOT/extra_model_paths.yaml"
  {
    echo "# Generated by infra/roles/_bootstrap.sh - tiered model cache (2e). Do not edit on the pod."
    echo "# The fast tier (local NVMe) is read first; the shared volume is the fallback source of truth."
    echo "nairobiwood_staged:"
    echo "    base_path: $MODEL_STAGING"
    for sub in diffusion_models unet text_encoders clip vae loras latent_upscale_models model_patches; do
      echo "    $sub: $sub"
    done
    echo "nairobiwood_shared:"
    echo "    base_path: $TARGET_DIR"
    for sub in diffusion_models unet text_encoders clip vae loras latent_upscale_models model_patches; do
      echo "    $sub: $sub"
    done
  } > "$EXTRA_PATHS"
  STAGED_DIR="$MODEL_STAGING"
  echo "[${ROLE_NAME} Bootstrap] Wrote $EXTRA_PATHS (fast tier first, shared tier as fallback)."
fi

# --- 6. Symlink staged weights into ComfyUI/models (last-resort fallback) ----------
# extra_model_paths.yaml is the primary wiring; these links keep ComfyUI working even if the config
# is ignored, and they point at the fast tier when staging is active.
LINK_SOURCE="${STAGED_DIR:-$TARGET_DIR}"
if [[ "$LINK_SOURCE" != "$COMFY_ROOT/models" ]]; then
  for sub in diffusion_models unet text_encoders clip vae loras latent_upscale_models model_patches; do
    mkdir -p "$COMFY_ROOT/models/$sub"
    for f in "$LINK_SOURCE/$sub"/*; do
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
