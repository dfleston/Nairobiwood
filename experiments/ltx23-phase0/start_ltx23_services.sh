#!/usr/bin/env bash
set -euo pipefail

export PATH="/opt/venv/bin:/root/.local/bin:${PATH}"

# 1. Initialize ephemeral RAM/tmp scratch workspace
SHM_AVAIL_KB=$(df -Pk /dev/shm 2>/dev/null | awk 'NR==2 {print $4}' || echo 0)
if [[ "${SHM_AVAIL_KB:-0}" -ge 4194304 ]]; then
  SCRATCH_BASE="/dev/shm/factory_scratch"
else
  SCRATCH_BASE="/tmp/factory_scratch"
fi

mkdir -p "$SCRATCH_BASE"/{active_loras,temp_renders,aitoolkit_datasets,aitoolkit_jobs}
chmod -R 700 "$SCRATCH_BASE"

mkdir -p /opt/ComfyUI/models/loras /opt/ComfyUI/input/scratch /opt/ComfyUI/output/scratch
ln -sfn "$SCRATCH_BASE/active_loras" /opt/ComfyUI/models/loras/scratch

# 2. Choose disk-backed model/cache roots (never /dev/shm for large public weights)
AITK_MODELS_DIR="/opt/ai-toolkit/models"
AITK_HF_HOME="/opt/ai-toolkit/hf_cache"
if [[ -d "/workspace" ]]; then
  WS_AVAIL_KB=$(df -Pk /workspace 2>/dev/null | awk 'NR==2 {print $4}' || echo 0)
  if [[ "${WS_AVAIL_KB:-0}" -ge 62914560 ]]; then
    AITK_MODELS_DIR="/workspace/models"
    AITK_HF_HOME="/workspace/hf_cache"
  fi
fi
mkdir -p "$AITK_MODELS_DIR" "$AITK_HF_HOME"

# 3. Configure /opt/ai-toolkit scratch symlinks, SQLite Settings, and loopback UI (:8675)
if [[ -d "/opt/ai-toolkit" ]]; then
  if [[ -d "/opt/ai-toolkit/datasets" && ! -L "/opt/ai-toolkit/datasets" ]]; then
    rm -rf /opt/ai-toolkit/datasets
  fi
  ln -sfn "$SCRATCH_BASE/aitoolkit_datasets" /opt/ai-toolkit/datasets

  if [[ -d "/opt/ai-toolkit/output" && ! -L "/opt/ai-toolkit/output" ]]; then
    rm -rf /opt/ai-toolkit/output
  fi
  ln -sfn "$SCRATCH_BASE/active_loras" /opt/ai-toolkit/output

  PYTHON_SEED="/opt/ai-toolkit/.venv/bin/python"
  if [[ ! -x "$PYTHON_SEED" ]]; then
    PYTHON_SEED="$(command -v python3)"
  fi

  "$PYTHON_SEED" - "$SCRATCH_BASE/aitoolkit_datasets" "$SCRATCH_BASE/active_loras" "$AITK_MODELS_DIR" <<'PY'
import os
import sqlite3
import sys

datasets_dir, training_dir, models_dir = sys.argv[1:4]
db_path = "/opt/ai-toolkit/aitk_db.db"

conn = sqlite3.connect(db_path)
try:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS Settings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            key TEXT NOT NULL UNIQUE,
            value TEXT NOT NULL
        )
        """
    )
    entries = [
        ("DATASETS_FOLDER", datasets_dir),
        ("TRAINING_FOLDER", training_dir),
        ("MODELS_PATH", models_dir),
    ]
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if hf_token:
        entries.append(("HF_TOKEN", hf_token))

    conn.executemany(
        "INSERT INTO Settings (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        entries,
    )
    conn.commit()
finally:
    conn.close()
PY

  if [[ -d "/opt/ai-toolkit/ui" ]]; then
    if ! curl -sf -m 2 http://127.0.0.1:8675 >/dev/null 2>&1 && \
       ! pgrep -f 'dist/cron/fileServer\.js' >/dev/null 2>&1; then
      (
        cd /opt/ai-toolkit/ui
        export PATH="/opt/ai-toolkit/.node/bin:/opt/ai-toolkit/.ffmpeg/bin:/opt/ai-toolkit/.venv/bin:${PATH}"
        export LD_LIBRARY_PATH="/opt/ai-toolkit/.ffmpeg/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        export AI_TOOLKIT_HOST="127.0.0.1"
        export MODELS_PATH="$AITK_MODELS_DIR"
        export HF_HOME="$AITK_HF_HOME"
        export HF_HUB_ENABLE_HF_TRANSFER=1
        nohup npm run start > /tmp/aitoolkit_ui.log 2>&1 </dev/null &
      )
      echo "[start_services] AI Toolkit UI starting on 127.0.0.1:8675"
    fi
  fi
fi

# 4. Conditionally bootstrap weights and launch ComfyUI on 127.0.0.1:8188
if [[ "${SKIP_COMFY_BOOTSTRAP:-0}" == "1" ]]; then
  echo "[start_services] SKIP_COMFY_BOOTSTRAP=1 — skipping ComfyUI inference bootstrap; AI Toolkit UI starting on 127.0.0.1:8675."
  exit 0
fi

if ! pgrep -f 'ComfyUI/main\.py|main\.py --listen|bootstrap_ltx23\.sh' >/dev/null 2>&1; then
  nohup bash -c '
    set -euo pipefail
    /opt/bootstrap_ltx23.sh > /tmp/bootstrap_ltx23.log 2>&1
    cd /opt/ComfyUI
    exec /opt/venv/bin/python3 /opt/ComfyUI/main.py --listen 127.0.0.1 --port 8188 --disable-metadata --reserve-vram 14 > /tmp/comfyui.log 2>&1
  ' >/dev/null 2>&1 &
  echo "[start_services] ComfyUI bootstrap/launch started on 127.0.0.1:8188"
fi
