# syntax=docker/dockerfile:1
#
# Nairobiwood role: keyframes  (FLUX.1-dev + FLUX.1-Kontext)
# Headless ComfyUI worker for Start/End keyframe + Master Portrait generation.
# Loopback-only (127.0.0.1:8188); SSH 22/tcp is the only exposed port. No baked weights.
#
# Build (repo context is ./infra so the shared scripts resolve):
#   docker build -f roles/keyframes/Dockerfile -t nairobiwood-keyframes:latest .
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    COMFYUI_DISABLE_ANALYTICS=1

# 1. System packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    git \
    curl \
    wget \
    aria2 \
    ffmpeg \
    tmux \
    jq \
    rsync \
    openssh-server \
    libgl1 \
    libglib2.0-0 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 2. Hardened SSH for cloud GPU access (key auth only)
RUN mkdir -p /run/sshd && \
    sed -i 's/^#\?PermitRootLogin.*/PermitRootLogin prohibit-password/' /etc/ssh/sshd_config && \
    sed -i 's/^#\?PasswordAuthentication.*/PasswordAuthentication no/' /etc/ssh/sshd_config && \
    sed -i 's/^#\?AllowTcpForwarding.*/AllowTcpForwarding yes/' /etc/ssh/sshd_config

# 3. PyTorch 2.6.0 + CUDA 12.4 + core acceleration
RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install \
      torch==2.6.0 torchvision torchaudio \
      --index-url https://download.pytorch.org/whl/cu124 && \
    python3 -m pip install \
      huggingface_hub[hf_transfer] \
      hf-transfer \
      accelerate \
      transformers \
      safetensors \
      einops \
      opencv-python-headless \
      pillow \
      soundfile \
      scipy \
      "numpy<2"

# 4. Patch PyTorch 2.6 schema inference for Python 3.10 typing (PEP 585/604)
COPY patch_torch_schema.py /opt/patch_torch_schema.py
RUN python3 /opt/patch_torch_schema.py

# 5. Clone ComfyUI & install dependencies (FLUX is native — no wrapper needed)
WORKDIR /opt
RUN git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git /opt/ComfyUI && \
    cd /opt/ComfyUI && \
    python3 -m pip install -r requirements.txt

# 6. Node packs for this role: KJNodes (mask/utility + VRAM_Debug), VideoHelperSuite (video IO),
#    Florence2 + SAM2 (the frame-repair mask front-end: phrase grounding -> segmentation).
WORKDIR /opt/ComfyUI/custom_nodes
RUN git clone --depth 1 https://github.com/kijai/ComfyUI-KJNodes.git && \
    git clone --depth 1 https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git && \
    git clone --depth 1 https://github.com/kijai/ComfyUI-Florence2.git && \
    git clone --depth 1 https://github.com/kijai/ComfyUI-segment-anything-2.git && \
    for req in */requirements.txt; do \
      if [ -f "$req" ]; then python3 -m pip install -r "$req" || true; fi; \
    done

# 7. Model dirs + physical scratch dirs (ComfyUI >= 0.46 realpath checks)
RUN mkdir -p /opt/ComfyUI/models/diffusion_models \
             /opt/ComfyUI/models/unet \
             /opt/ComfyUI/models/text_encoders \
             /opt/ComfyUI/models/clip \
             /opt/ComfyUI/models/vae \
             /opt/ComfyUI/models/loras \
             /opt/ComfyUI/input/scratch \
             /opt/ComfyUI/output/scratch && \
    touch /opt/ComfyUI/models/loras/put_loras_here

# 8. Shared bootstrap/healthcheck + role manifest (no weights baked)
RUN mkdir -p /opt/nairobiwood/roles/keyframes
COPY roles/_bootstrap.sh /opt/nairobiwood/_bootstrap.sh
# Keep the same relative layout as the repo so the role healthcheck wrapper resolves
# ../_healthcheck.sh and ./<role>_models_manifest.json unchanged in-image.
COPY roles/_healthcheck.sh /opt/nairobiwood/roles/_healthcheck.sh
COPY roles/keyframes/keyframes_models_manifest.json /opt/nairobiwood/roles/keyframes/keyframes_models_manifest.json
COPY roles/keyframes/healthcheck.sh /opt/nairobiwood/roles/keyframes/healthcheck.sh
COPY roles/keyframes/role.json /opt/nairobiwood/roles/keyframes/role.json
COPY roles/keyframes/entrypoint.sh /entrypoint.sh
RUN chmod +x /opt/nairobiwood/_bootstrap.sh /opt/nairobiwood/roles/_healthcheck.sh \
             /opt/nairobiwood/roles/keyframes/healthcheck.sh /entrypoint.sh

# Strictly SSH only; ComfyUI 8188 is reached exclusively through the tunnel.
EXPOSE 22

ENTRYPOINT ["/entrypoint.sh"]
