# syntax=docker/dockerfile:1
#
# Nairobiwood role: video-ltx25  (LTX-2.5 22B Joint Audio-Video)
# Version-isolated headless ComfyUI worker for the LTX-2.5 engine. Loopback-only
# (127.0.0.1:8188); SSH 22/tcp is the only exposed port. No baked weights — the gated
# Lightricks/LTX-2.5 stack is pulled from HF at boot (HF_TOKEN must have accepted the gate).
#
# Build (repo context is ./infra so the shared scripts resolve):
#   docker build -f roles/video-ltx25/Dockerfile -t nairobiwood-ltx25:latest .
FROM nvidia/cuda:12.6.3-cudnn-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_NO_CACHE=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    COMFYUI_DISABLE_ANALYTICS=1

# 1. System packages (libsndfile1 & libgomp1 for librosa / onnxruntime / BFSNodes)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    wget \
    aria2 \
    ffmpeg \
    tmux \
    jq \
    rsync \
    openssh-server \
    xz-utils \
    unzip \
    sqlite3 \
    libgl1 \
    libglib2.0-0t64 \
    libsndfile1 \
    libgomp1 \
    ca-certificates \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 2. Hardened SSH for cloud GPU access (key auth only)
RUN mkdir -p /run/sshd && \
    sed -i 's/^#\?PermitRootLogin.*/PermitRootLogin prohibit-password/' /etc/ssh/sshd_config && \
    sed -i 's/^#\?PasswordAuthentication.*/PasswordAuthentication no/' /etc/ssh/sshd_config && \
    sed -i 's/^#\?AllowTcpForwarding.*/AllowTcpForwarding yes/' /etc/ssh/sshd_config

# 3. uv + Python 3.11 virtualenv (required by colour-science>=0.4.7 & modern transformers)
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/opt/venv/bin:/root/.local/bin:${PATH}" \
    VIRTUAL_ENV="/opt/venv"
RUN uv venv /opt/venv --python 3.11

# 4. PyTorch 2.6.0 + CUDA 12.4
RUN uv pip install --no-cache \
      torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
      --index-url https://download.pytorch.org/whl/cu124

# 5. Clone ComfyUI & install requirements
WORKDIR /opt
RUN git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git /opt/ComfyUI && \
    uv pip install --no-cache -r /opt/ComfyUI/requirements.txt

# 6. LTX-2.5 custom nodes (LTXVideo + Best-Face-ID + KJNodes + VideoHelperSuite)
WORKDIR /opt/ComfyUI/custom_nodes
RUN git clone --depth 1 https://github.com/Lightricks/ComfyUI-LTXVideo.git && \
    git clone --depth 1 https://github.com/alisson-anjos/ComfyUI-BFSNodes.git && \
    git clone --depth 1 https://github.com/kijai/ComfyUI-KJNodes.git && \
    git clone --depth 1 https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git && \
    for req in */requirements.txt; do \
      if [ -f "$req" ]; then uv pip install --no-cache -r "$req" || true; fi; \
    done && \
    uv pip install --no-cache \
      "transformers>=4.55.0,<5.0.0" \
      "huggingface_hub[hf_transfer]>=0.26.0" \
      hf-transfer \
      accelerate \
      safetensors \
      einops \
      "colour-science>=0.4.4" \
      openimageio \
      kornia \
      diffusers \
      librosa \
      scenedetect \
      scipy \
      soundfile \
      opencv-python-headless \
      insightface \
      onnxruntime-gpu \
      matplotlib

# 7. Verify Python 3.11 runtime and critical imports at build time
RUN python3 -c "import sys, torch, transformers, OpenImageIO, colour, librosa, insightface; \
    assert sys.version_info[:2] == (3, 11), sys.version; \
    print('LTX-2.5 runtime verified:', torch.__version__, transformers.__version__)"

# 8. Model dirs + physical scratch dirs (ComfyUI >= 0.46 realpath checks)
RUN mkdir -p /opt/ComfyUI/models/diffusion_models \
             /opt/ComfyUI/models/unet \
             /opt/ComfyUI/models/text_encoders \
             /opt/ComfyUI/models/clip \
             /opt/ComfyUI/models/vae \
             /opt/ComfyUI/models/loras \
             /opt/ComfyUI/models/latent_upscale_models \
             /opt/ComfyUI/models/model_patches \
             /opt/ComfyUI/input/scratch \
             /opt/ComfyUI/output/scratch && \
    touch /opt/ComfyUI/models/loras/put_loras_here

COPY patch_torch_schema.py /opt/patch_torch_schema.py
RUN python3 /opt/patch_torch_schema.py

# 9. Shared bootstrap/healthcheck + role manifest (no weights baked)
RUN mkdir -p /opt/nairobiwood/roles/video-ltx25
COPY roles/_bootstrap.sh /opt/nairobiwood/_bootstrap.sh
COPY roles/_healthcheck.sh /opt/nairobiwood/roles/_healthcheck.sh
COPY roles/video-ltx25/ltx25_models_manifest.json /opt/nairobiwood/roles/video-ltx25/ltx25_models_manifest.json
COPY roles/video-ltx25/healthcheck.sh /opt/nairobiwood/roles/video-ltx25/healthcheck.sh
COPY roles/video-ltx25/role.json /opt/nairobiwood/roles/video-ltx25/role.json
COPY roles/video-ltx25/entrypoint.sh /entrypoint.sh
RUN chmod +x /opt/nairobiwood/_bootstrap.sh /opt/nairobiwood/roles/_healthcheck.sh \
             /opt/nairobiwood/roles/video-ltx25/healthcheck.sh /entrypoint.sh

WORKDIR /opt/ComfyUI
EXPOSE 22

ENTRYPOINT ["/entrypoint.sh"]
