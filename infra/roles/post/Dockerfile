# syntax=docker/dockerfile:1
#
# Nairobiwood role: post  (RIFE frame interpolation + MMAudio foley)
# Headless ComfyUI worker for the finishing stage. Model-agnostic, so it fits a cheap GPU
# (RIFE is tiny; MMAudio large is ~4 GB). Loopback-only (127.0.0.1:8188); SSH 22/tcp only.
# No baked weights.
#
# Build (repo context is ./infra so the shared scripts resolve):
#   docker build -f roles/post/Dockerfile -t nairobiwood-post:latest .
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

# 3. PyTorch 2.6.0 + CUDA 12.4 + core deps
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

# 5. ComfyUI
WORKDIR /opt
RUN git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git /opt/ComfyUI && \
    cd /opt/ComfyUI && \
    python3 -m pip install -r requirements.txt

# 6. Node packs: VHS (video IO), Frame-Interpolation (RIFE VFI), MMAudio (foley synthesis)
WORKDIR /opt/ComfyUI/custom_nodes
RUN git clone --depth 1 https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git && \
    git clone --depth 1 https://github.com/Fannovel16/ComfyUI-Frame-Interpolation.git && \
    git clone --depth 1 https://github.com/kijai/ComfyUI-MMAudio.git && \
    for req in */requirements.txt; do \
      if [ -f "$req" ]; then python3 -m pip install -r "$req" || true; fi; \
    done

# 7. Model dirs + physical scratch dirs (ComfyUI >= 0.46 realpath checks)
RUN mkdir -p /opt/ComfyUI/models/rife \
             /opt/ComfyUI/models/mmaudio \
             /opt/ComfyUI/models/vae \
             /opt/ComfyUI/models/loras \
             /opt/ComfyUI/input/scratch \
             /opt/ComfyUI/output/scratch

# 8. Shared bootstrap/healthcheck + role manifest (no weights baked)
RUN mkdir -p /opt/nairobiwood/roles/post
COPY roles/_bootstrap.sh /opt/nairobiwood/_bootstrap.sh
COPY roles/_healthcheck.sh /opt/nairobiwood/roles/_healthcheck.sh
COPY roles/post/post_models_manifest.json /opt/nairobiwood/roles/post/post_models_manifest.json
COPY roles/post/healthcheck.sh /opt/nairobiwood/roles/post/healthcheck.sh
COPY roles/post/role.json /opt/nairobiwood/roles/post/role.json
COPY roles/post/entrypoint.sh /entrypoint.sh
RUN chmod +x /opt/nairobiwood/_bootstrap.sh /opt/nairobiwood/roles/_healthcheck.sh \
             /opt/nairobiwood/roles/post/healthcheck.sh /entrypoint.sh

# Strictly SSH only; ComfyUI 8188 is reached exclusively through the tunnel.
EXPOSE 22

ENTRYPOINT ["/entrypoint.sh"]
