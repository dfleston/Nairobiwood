# syntax=docker/dockerfile:1
FROM nvidia/cuda:12.6.3-cudnn-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_NO_CACHE=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    COMFYUI_DISABLE_ANALYTICS=1

# 1. System packages (includes libsndfile1 & libgomp1 for librosa/onnxruntime/BFSNodes)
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

# 3. Install uv + Python 3.11 virtualenv (required by colour-science>=0.4.7 & modern transformers)
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/opt/venv/bin:/root/.local/bin:${PATH}" \
    VIRTUAL_ENV="/opt/venv"
RUN uv venv /opt/venv --python 3.11

# 4. PyTorch 2.6.0 + CUDA 12.4
RUN uv pip install --no-cache \
      torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
      --index-url https://download.pytorch.org/whl/cu124

# 5. Clone ComfyUI (latest main for native LTX-2.3 nodes) & install requirements
WORKDIR /opt
RUN git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git /opt/ComfyUI && \
    uv pip install --no-cache -r /opt/ComfyUI/requirements.txt

# 6. Install required LTX-2.3 + Best-Face-ID custom nodes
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

# 7. Verify Python 3.11 runtime and all critical imports at build time
RUN python3 -c "import sys, torch, transformers, OpenImageIO, colour, librosa, insightface; \
    assert sys.version_info[:2] == (3, 11), sys.version; \
    print('LTX-2.3 Phase 0 runtime verified:', torch.__version__, transformers.__version__)"

# 8. Setup model directories & real physical scratch dirs (required by ComfyUI 0.46+ realpath checks)
RUN mkdir -p /opt/ComfyUI/models/diffusion_models \
             /opt/ComfyUI/models/unet \
             /opt/ComfyUI/models/text_encoders \
             /opt/ComfyUI/models/clip \
             /opt/ComfyUI/models/vae \
             /opt/ComfyUI/models/loras \
             /opt/ComfyUI/models/latent_upscale_models \
             /opt/ComfyUI/input/scratch \
             /opt/ComfyUI/output/scratch && \
    touch /opt/ComfyUI/models/loras/put_loras_here

COPY patch_torch_schema.py /opt/patch_torch_schema.py
RUN python3 /opt/patch_torch_schema.py --verify-nodes

COPY ltx23_models_manifest.json /opt/ltx23_models_manifest.json
COPY bootstrap_ltx23.sh /opt/bootstrap_ltx23.sh
COPY start_ltx23_services.sh /opt/start_ltx23_services.sh
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /opt/bootstrap_ltx23.sh /opt/start_ltx23_services.sh /entrypoint.sh && \
    ln -sf /opt/bootstrap_ltx23.sh /opt/bootstrap_wan22.sh

# 9. Isolated ostris/ai-toolkit + Web UI (:8675 loopback) in /opt/ai-toolkit
RUN git clone --depth 1 https://github.com/ostris/ai-toolkit.git /opt/ai-toolkit && \
    env -u VIRTUAL_ENV python3 - <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, "/opt/ai-toolkit")
from manager import env, spec as spec_mod

detection = {
    "os": "linux",
    "arch": "x86_64",
    "backend": "cuda",
    "nvidia": {"cuda_version": "12.6", "gpus": []},
}
spec = spec_mod.build_spec(detection)
env.sync(spec, detection)

fs_path = Path("/opt/ai-toolkit/ui/cron/fileServer.ts")
fs_txt = fs_path.read_text(encoding="utf-8")
old_listen = "server.listen(publicPort);"
new_listen = "server.listen(publicPort, process.env.AI_TOOLKIT_HOST || '127.0.0.1');"
assert old_listen in fs_txt, f"Expected {old_listen!r} in {fs_path}"
fs_path.write_text(fs_txt.replace(old_listen, new_listen, 1), encoding="utf-8")

run_path = Path("/opt/ai-toolkit/run.py")
run_txt = run_path.read_text(encoding="utf-8")
marker = "# Nairobiwood: pre-flight VRAM flush + lockfile"
hook_def = f"""{marker}
def _nw_prepare_gpu_for_training():
    import atexit
    import json
    import urllib.request
    pid_file = "/tmp/nw_aitoolkit_running.pid"
    try:
        with open(pid_file, "w", encoding="utf-8") as fh:
            fh.write(str(os.getpid()))
        def _cleanup():
            try:
                if os.path.exists(pid_file):
                    os.remove(pid_file)
            except Exception:
                pass
        atexit.register(_cleanup)
    except Exception:
        pass
    try:
        req = urllib.request.Request(
            "http://127.0.0.1:8188/free",
            data=json.dumps({{"unload_models": True, "free_memory": True}}).encode("utf-8"),
            headers={{"Content-Type": "application/json"}},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=5).close()
    except Exception:
        pass
"""
if marker not in run_txt:
    target_main = "def main():\n"
    assert target_main in run_txt, "Expected def main(): in /opt/ai-toolkit/run.py"
    run_txt = run_txt.replace(
        target_main,
        hook_def + "\n\ndef main():\n    _nw_prepare_gpu_for_training()\n",
        1,
    )
    run_path.write_text(run_txt, encoding="utf-8")
PY && \
    cd /opt/ai-toolkit/ui && \
    PATH="/opt/ai-toolkit/.node/bin:/opt/ai-toolkit/.ffmpeg/bin:/opt/ai-toolkit/.venv/bin:${PATH}" npm run update_db && \
    PATH="/opt/ai-toolkit/.node/bin:/opt/ai-toolkit/.ffmpeg/bin:/opt/ai-toolkit/.venv/bin:${PATH}" npm run build && \
    /opt/ai-toolkit/.venv/bin/python -c "import sys; sys.path.insert(0, '/opt/ai-toolkit'); import torch, torchvision, torchaudio, transformers, diffusers, torchcodec, safetensors; from extensions_built_in.diffusion_models.ltx2 import LTX23Model; assert LTX23Model.arch == 'ltx2.3'; print('AI Toolkit verified:', torch.__version__, transformers.__version__)" && \
    grep -q "AI_TOOLKIT_HOST" /opt/ai-toolkit/ui/dist/cron/fileServer.js && \
    test -f /opt/ai-toolkit/ui/.next/BUILD_ID && \
    rm -rf /root/.cache /root/.npm /tmp/*

WORKDIR /opt/ComfyUI
EXPOSE 22

ENTRYPOINT ["/entrypoint.sh"]
