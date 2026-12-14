#!/usr/bin/env bash
# Nairobiwood role entrypoint: flux3 (FLUX.3 Image Klein + Qwen3-VL-4B encoder).
# Sets up SSH, boots the pinned weights, and runs headless ComfyUI on loopback.
set -uo pipefail

export PATH="/usr/local/bin:/usr/bin:/bin:/root/.local/bin:${PATH}"
NW_ROOT="/opt/nairobiwood"
ROLE_NAME="flux3"
MANIFEST="${NW_ROLE_MANIFEST:-$NW_ROOT/roles/${ROLE_NAME}/flux3_models_manifest.json}"

# 1. Configure SSH authorized_keys from PUBLIC_KEY (Runpod / Vast.ai)
mkdir -p /root/.ssh
chmod 700 /root/.ssh
if [[ -n "${PUBLIC_KEY:-}" ]]; then
  grep -qxF "$PUBLIC_KEY" /root/.ssh/authorized_keys 2>/dev/null || \
    printf '%s\n' "$PUBLIC_KEY" >> /root/.ssh/authorized_keys
  chmod 600 /root/.ssh/authorized_keys
fi

# 2. Start sshd only if the host runtime has not already bound :22
mkdir -p /run/sshd
if ! pgrep -x sshd >/dev/null 2>&1; then
  /usr/sbin/sshd || true
fi

echo "=============================================="
echo "   Nairobiwood role: ${ROLE_NAME} (FLUX.3)    "
echo "=============================================="
python3 -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda, 'Avail:', torch.cuda.is_available())" || true

# 3. Bootstrap weights + launch ComfyUI on 127.0.0.1:8188 in the background so the SSH
#    tunnel stays usable throughout the (long) first-boot weight download.
(
  set -euo pipefail
  "$NW_ROOT/_bootstrap.sh" "$ROLE_NAME" "$MANIFEST" > /tmp/bootstrap.log 2>&1
  cd /opt/ComfyUI
  exec python3 /opt/ComfyUI/main.py --listen 127.0.0.1 --port 8188 --disable-metadata \
    > /tmp/comfyui.log 2>&1
) &

# Keep PID 1 alive cleanly with signal forwarding.
trap 'exit 0' TERM INT
while true; do
  sleep 30 &
  wait $!
done
