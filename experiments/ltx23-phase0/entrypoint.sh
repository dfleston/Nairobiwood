#!/usr/bin/env bash
set -uo pipefail

export PATH="/opt/venv/bin:/root/.local/bin:${PATH}"

# 1. Configure SSH authorized_keys from PUBLIC_KEY (Vast.ai / Runpod)
mkdir -p /root/.ssh
chmod 700 /root/.ssh
if [[ -n "${PUBLIC_KEY:-}" ]]; then
  grep -qxF "$PUBLIC_KEY" /root/.ssh/authorized_keys 2>/dev/null || \
    printf '%s\n' "$PUBLIC_KEY" >> /root/.ssh/authorized_keys
  chmod 600 /root/.ssh/authorized_keys
fi

# Start sshd only if Runpod/host runtime has not already started it on :22
mkdir -p /run/sshd
if ! pgrep -x sshd >/dev/null 2>&1; then
  /usr/sbin/sshd || true
fi

echo "=============================================="
echo "   Nairobiwood LTX-2.3 + AI Toolkit Phase 0   "
echo "=============================================="
python3 -c "import torch; print('ComfyUI PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda, 'Avail:', torch.cuda.is_available())" || true
if [[ -x /opt/ai-toolkit/.venv/bin/python ]]; then
  /opt/ai-toolkit/.venv/bin/python -c "import torch; print('AI Toolkit PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda, 'Avail:', torch.cuda.is_available())" || true
fi

# 2. Start AI Toolkit UI (:8675 loopback) and optional ComfyUI (:8188 loopback)
if [[ -x /opt/start_ltx23_services.sh ]]; then
  /opt/start_ltx23_services.sh || {
    echo "[entrypoint] Service supervisor failed; keeping SSH open for diagnostics." >&2
  }
else
  (
    set -euo pipefail
    /opt/bootstrap_ltx23.sh > /tmp/bootstrap_ltx23.log 2>&1
    cd /opt/ComfyUI
    exec /opt/venv/bin/python3 /opt/ComfyUI/main.py --listen 127.0.0.1 --port 8188 --disable-metadata --reserve-vram 14 > /tmp/comfyui.log 2>&1
  ) &
fi

# Keep PID 1 alive cleanly with signal forwarding
trap 'exit 0' TERM INT
while true; do
  sleep 30 &
  wait $!
done
