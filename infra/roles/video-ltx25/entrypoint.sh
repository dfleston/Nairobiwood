#!/usr/bin/env bash
# Nairobiwood role entrypoint: video-ltx25 (LTX-2.5 22B Joint Audio-Video).
# Sets up SSH, boots the pinned gated weights, and runs headless ComfyUI on loopback.
set -uo pipefail

export PATH="/opt/venv/bin:/root/.local/bin:/usr/local/bin:/usr/bin:/bin:${PATH}"
NW_ROOT="/opt/nairobiwood"
ROLE_NAME="video-ltx25"
MANIFEST="${NW_ROLE_MANIFEST:-$NW_ROOT/roles/${ROLE_NAME}/ltx25_models_manifest.json}"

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
echo "   Nairobiwood role: ${ROLE_NAME} (LTX-2.5)   "
echo "=============================================="
python3 -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda, 'Avail:', torch.cuda.is_available())" || true

# 3. Bootstrap weights + launch ComfyUI on 127.0.0.1:8188 in the background so the SSH
#    tunnel stays usable throughout the (long) first-boot gated weight download.
#    --reserve-vram 14 mirrors the LTX-2.3 image; the workflow also unloads Gemma-4 before
#    the 22B sampler loads (Lever 1b VRAM_Debug node), so the two are defence in depth.
(
  set -euo pipefail
  "$NW_ROOT/_bootstrap.sh" "$ROLE_NAME" "$MANIFEST" > /tmp/bootstrap.log 2>&1
  cd /opt/ComfyUI
  exec /opt/venv/bin/python3 /opt/ComfyUI/main.py --listen 127.0.0.1 --port 8188 \
    --disable-metadata --reserve-vram 14 > /tmp/comfyui.log 2>&1
) &

# Keep PID 1 alive cleanly with signal forwarding.
trap 'exit 0' TERM INT
while true; do
  sleep 30 &
  wait $!
done
