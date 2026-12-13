#!/usr/bin/env python3
"""Train an LTX-2.3 character LoRA on Runpod/Vast.ai (48GB+ GPU) via ostris/ai-toolkit + Web UI (:8675)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shlex
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import httpx

PHASE0_DIR = Path(__file__).resolve().parent
REPO_ROOT = PHASE0_DIR.parents[1]
MCP_SRC = REPO_ROOT / "mcp-server" / "src"
for p in (str(PHASE0_DIR), str(MCP_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from comfy_factory_mcp.cloud_providers import CloudProviderError, RunPodProvider  # noqa: E402
from comfy_factory_mcp.config import FactorySettings  # noqa: E402
from comfy_factory_mcp.ssh_tunnel import SSHTunnelManager  # noqa: E402

from run_phase0 import DEFAULT_IMAGE, LTX23VastProvider, _read_ssh_public_key  # noqa: E402

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm"}

DEFAULT_DATASET_DIR = Path("~/ComfyFactory/datasets/Leinad").expanduser()
DEFAULT_OUT_LORA = Path("~/ComfyFactory/datasets/Leinad/leinad_ltx23_lora.safetensors").expanduser()
DEFAULT_LORA_MIRROR = Path("~/ComfyFactory/loras/Leinad/leinad_ltx23_lora.safetensors").expanduser()
DEFAULT_LTX23_MODEL_PATH = "Lightricks/LTX-2.3/ltx-2.3-22b-dev.safetensors"
DEFAULT_VAST_FAST_IMAGE = "vastai/base-image:@vastai-automatic-tag"
SESSION_STATE_FILE = Path("~/ComfyFactory/outputs/ltx23_phase0/.active_ui_session.json").expanduser()


def _save_session_state(state: dict[str, Any], path: Path = SESSION_STATE_FILE) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(path)
    os.chmod(path, 0o600)
    return path


def _load_session_state(path: Path = SESSION_STATE_FILE) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _clear_session_state(path: Path = SESSION_STATE_FILE) -> None:
    if path.exists():
        path.unlink()


class LTX23TrainVastProvider(LTX23VastProvider):
    """Vast.ai provider for ai-toolkit LTX-2.3 training with strict RAM/CUDA/bandwidth filters."""

    def __init__(
        self,
        *args: Any,
        disk_gb: int = 180,
        with_comfy: bool = False,
        ai_toolkit_auth: str = "",
        **kwargs: Any,
    ) -> None:
        extra_env: dict[str, str] = {
            "SKIP_COMFY_BOOTSTRAP": "0" if with_comfy else "1",
        }
        if ai_toolkit_auth.strip():
            extra_env["AI_TOOLKIT_AUTH"] = ai_toolkit_auth.strip()
        super().__init__(*args, disk_gb=disk_gb, extra_env=extra_env, **kwargs)

    @staticmethod
    def build_bundle_query(min_vram_gb: int = 48, disk_gb: int = 180) -> dict[str, Any]:
        min_gpu_ram_mb = (
            max(1024, int((min_vram_gb - 3.5) * 1024))
            if min_vram_gb >= 48
            else int(min_vram_gb * 1000)
        )
        return {
            "verified": {"eq": True},
            "external": {"eq": False},
            "rentable": {"eq": True},
            "rented": {"eq": False},
            "num_gpus": {"eq": 1},
            "gpu_ram": {"gte": min_gpu_ram_mb},
            "cpu_ram": {"gte": 90000},
            "disk_space": {"gte": disk_gb},
            "cuda_max_good": {"gte": 12.6},
            "direct_port_count": {"gte": 1},
            "inet_down": {"gte": 500},
            "duration": {"gte": 21600},
            "order": [["dph_total", "asc"]],
            "type": "on-demand",
            "allocated_storage": float(disk_gb),
        }

    async def find_best_gpu(
        self,
        gpu_filter: str = "L40S|RTX 6000Ada|RTX 6000 Ada|H100|A100|RTX PRO 6000|A40",
        max_price_hr: float = 1.89,
        min_vram_gb: int = 48,
        disk_gb: int = 180,
    ) -> dict[str, Any]:
        query = self.build_bundle_query(min_vram_gb=min_vram_gb, disk_gb=disk_gb)
        data = await self._request("POST", "/bundles/", json_data=query)
        offers = data.get("offers", []) if isinstance(data, dict) else []
        pattern = re.compile(gpu_filter, re.IGNORECASE)

        candidates: list[dict[str, Any]] = []
        for offer in offers:
            gpu_name = str(offer.get("gpu_name") or "")
            searchable = f"{gpu_name} {gpu_name.replace('6000Ada', '6000 Ada')}"
            if not pattern.search(searchable):
                continue
            price = offer.get("dph_total")
            if price is None:
                continue
            price_f = float(price)
            if price_f > max_price_hr:
                continue
            reliability = float(offer.get("reliability2") or offer.get("reliability") or 0.0)
            if reliability < 0.96:
                continue
            gpu_ram_gib = float(offer.get("gpu_ram") or 0) / 1024.0
            memory_gb = 48 if 44.5 <= gpu_ram_gib <= 48.5 else round(gpu_ram_gib)
            candidates.append(
                {
                    "id": str(offer["id"]),
                    "displayName": gpu_name,
                    "memoryInGb": memory_gb,
                    "effective_price": round(price_f, 4),
                    "inet_down": offer.get("inet_down"),
                    "cpu_ram": offer.get("cpu_ram"),
                    "cuda_max_good": offer.get("cuda_max_good"),
                    "geolocation": offer.get("geolocation"),
                    "_rank": self._gpu_preference_rank(gpu_name)[0],
                    "_geo_tier": 1 if str(offer.get("geolocation") or "").strip().endswith(("CN", "TW")) else 0,
                    "_bw_tier": 0 if float(offer.get("inet_down") or 0.0) >= 500.0 else 1,
                }
            )

        if not candidates:
            raise CloudProviderError(
                f"No Vast.ai verified GPU offer matched filter='{gpu_filter}', "
                f"vram>={min_vram_gb}GB, cpu_ram>=90GB, cuda>=12.6, max_price_hr<=${max_price_hr:.2f}."
            )
        candidates.sort(key=lambda c: (c["_rank"], c["_geo_tier"], c["_bw_tier"], c["effective_price"]))
        cleaned = [{k: v for k, v in item.items() if not k.startswith("_")} for item in candidates]
        best = dict(cleaned[0])
        best["backup_candidates"] = cleaned[1:4]
        return best

    async def _fetch_instance_v1(self, pod_id: str) -> Any:
        instances = await self.list_instances()
        matched = [item for item in instances if str(item.get("id")) == str(pod_id)]
        return {"instances": matched}

    async def wait_for_ssh_endpoint(
        self, pod_id: str, timeout_sec: float = 600.0, poll_interval: float = 4.0
    ) -> tuple[str, int]:
        """Poll Vast.ai (/api/v1/instances/) until instance is running and SSH accepts TCP."""
        return await super().wait_for_ssh_endpoint(
            pod_id, timeout_sec=timeout_sec, poll_interval=poll_interval
        )


class LTX23TrainRunPodProvider(RunPodProvider):
    """Runpod Secure Cloud provider for ai-toolkit LTX-2.3 training (22/tcp only, CUDA >= 12.8 pinned)."""

    ALLOWED_CUDA_VERSIONS = ["12.8", "12.9", "13.0", "13.1", "13.2", "13.3"]

    def __init__(
        self,
        api_key: str,
        *,
        disk_gb: int = 180,
        container_disk_gb: int = 80,
        with_comfy: bool = False,
        ai_toolkit_auth: str = "",
        **kwargs: Any,
    ) -> None:
        super().__init__(api_key, **kwargs)
        self.disk_gb = int(disk_gb)
        self.container_disk_gb = int(container_disk_gb)
        self.with_comfy = bool(with_comfy)
        self.ai_toolkit_auth = ai_toolkit_auth.strip()

    def build_pod_input(
        self,
        *,
        gpu_id: str,
        image_name: str,
        ssh_public_key: str,
        hf_token: str = "",
        network_volume_id: str = "",
        datacenter_id: str = "",
        registry_auth_id: str = "cmwxbl94d00nndc57dnkgk025",
        name: str = "nw-ltx23-train",
        include_cuda_pin: bool = True,
    ) -> dict[str, Any]:
        env_vars: list[dict[str, str]] = [
            {"key": "PUBLIC_KEY", "value": ssh_public_key.strip()},
            {"key": "HF_HUB_ENABLE_HF_TRANSFER", "value": "1"},
            {"key": "SKIP_COMFY_BOOTSTRAP", "value": "0" if self.with_comfy else "1"},
        ]
        if hf_token.strip():
            env_vars.append({"key": "HF_TOKEN", "value": hf_token.strip()})
        if self.ai_toolkit_auth:
            env_vars.append({"key": "AI_TOOLKIT_AUTH", "value": self.ai_toolkit_auth})

        pod_input: dict[str, Any] = {
            "cloudType": "SECURE",
            "gpuCount": 1,
            "volumeInGb": 0 if network_volume_id.strip() else max(160, self.disk_gb),
            "containerDiskInGb": self.container_disk_gb,
            "minVcpuCount": 8,
            "minMemoryInGb": 48,
            "gpuTypeId": gpu_id,
            "name": name,
            "imageName": image_name,
            "ports": "22/tcp",
            "volumeMountPath": "/workspace",
            "startSsh": True,
            "env": env_vars,
        }
        if include_cuda_pin:
            pod_input["allowedCudaVersions"] = list(self.ALLOWED_CUDA_VERSIONS)
        if "ghcr.io" in image_name and registry_auth_id.strip():
            pod_input["containerRegistryAuthId"] = registry_auth_id.strip()
        if network_volume_id.strip():
            pod_input["networkVolumeId"] = network_volume_id.strip()
        if datacenter_id.strip():
            pod_input["dataCenterId"] = datacenter_id.strip()
        return pod_input

    async def provision_pod(
        self,
        *,
        gpu_id: str,
        image_name: str,
        ssh_public_key: str,
        hf_token: str = "",
        network_volume_id: str = "",
        datacenter_id: str = "",
        registry_auth_id: str = "cmwxbl94d00nndc57dnkgk025",
        name: str = "nw-ltx23-train",
    ) -> dict[str, Any]:
        mutation = """
        mutation DeployPod($input: PodFindAndDeployOnDemandInput!) {
          podFindAndDeployOnDemand(input: $input) {
            id
            name
            costPerHr
            desiredStatus
            machine {
              podHostId
            }
          }
        }
        """
        pod_input = self.build_pod_input(
            gpu_id=gpu_id,
            image_name=image_name,
            ssh_public_key=ssh_public_key,
            hf_token=hf_token,
            network_volume_id=network_volume_id,
            datacenter_id=datacenter_id,
            registry_auth_id=registry_auth_id,
            name=name,
            include_cuda_pin=True,
        )
        try:
            data = await self._graphql(mutation, {"input": pod_input})
        except CloudProviderError as exc:
            if "allowedCudaVersions" not in str(exc):
                raise
            pod_input = self.build_pod_input(
                gpu_id=gpu_id,
                image_name=image_name,
                ssh_public_key=ssh_public_key,
                hf_token=hf_token,
                network_volume_id=network_volume_id,
                datacenter_id=datacenter_id,
                registry_auth_id=registry_auth_id,
                name=name,
                include_cuda_pin=False,
            )
            data = await self._graphql(mutation, {"input": pod_input})

        pod = data.get("podFindAndDeployOnDemand")
        if not pod or not pod.get("id"):
            raise CloudProviderError("RunPod podFindAndDeployOnDemand returned no pod id.")
        return pod


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip()).strip("_")
    return cleaned or "ltx23_char"


def parse_resolutions(raw: str) -> list[int]:
    """Parse comma-separated resolution buckets and verify divisibility by 32."""
    values: list[int] = []
    for part in raw.split(","):
        s = part.strip()
        if not s:
            continue
        val = int(s)
        if val <= 0 or val % 32 != 0:
            raise ValueError(f"LTX-2.3 resolution bucket {val} must be a positive multiple of 32.")
        values.append(val)
    if not values:
        raise ValueError("At least one resolution bucket is required.")
    return values


def validate_ltx_num_frames(num_frames: int) -> int:
    """Validate LTX-2.3 frame count rule (1 for images, or 8n + 1 >= 9 for video)."""
    if num_frames == 1:
        return 1
    if num_frames >= 9 and (num_frames - 1) % 8 == 0:
        return num_frames
    raise ValueError(f"num_frames={num_frames} invalid for LTX-2.3 (must be 1 or 8n + 1 >= 9).")


def prepare_dataset_stage(dataset_dir: Path, stage_dir: Path, trigger_word: str) -> dict[str, Any]:
    """Stage curated images/videos + disentangled .txt captions, excluding character_board* files."""
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    stage_dir.mkdir(parents=True, exist_ok=True)
    image_count = 0
    video_count = 0
    staged_files: list[str] = []

    for item in sorted(dataset_dir.iterdir()):
        if not item.is_file():
            continue
        if item.name.lower().startswith("character_board"):
            continue
        suffix = item.suffix.lower()
        if suffix in IMAGE_EXTENSIONS:
            image_count += 1
        elif suffix in VIDEO_EXTENSIONS:
            video_count += 1
        else:
            continue

        shutil.copy2(item, stage_dir / item.name)
        staged_files.append(item.name)

        src_txt = item.with_suffix(".txt")
        dst_txt = stage_dir / f"{item.stem}.txt"
        if src_txt.is_file():
            caption = src_txt.read_text(encoding="utf-8").strip()
            if not caption:
                caption = f"{trigger_word}, natural realistic portrait lighting, 35mm film photograph"
            dst_txt.write_text(caption + "\n", encoding="utf-8")
        else:
            dst_txt.write_text(
                f"{trigger_word}, natural realistic portrait lighting, 35mm film photograph\n",
                encoding="utf-8",
            )

    total = image_count + video_count
    if total == 0:
        raise FileNotFoundError(f"No training images or videos found in {dataset_dir}")

    return {
        "count": total,
        "image_count": image_count,
        "video_count": video_count,
        "files": staged_files,
    }


def _yq(value: Any) -> str:
    """Render a scalar or inline list safely as YAML-compatible JSON."""
    return json.dumps(value)


def build_aitoolkit_ltx23_yaml(
    *,
    job_name: str,
    dataset_path: str,
    output_dir: str,
    trigger_word: str,
    model_path: str = DEFAULT_LTX23_MODEL_PATH,
    te_name_or_path: str | None = None,
    steps: int = 1500,
    save_steps: int = 500,
    rank: int = 32,
    alpha: int = 32,
    lr: float = 1e-4,
    resolutions: list[int] | None = None,
    num_frames: int = 1,
    quantize: bool = True,
    low_vram: bool = True,
    do_i2v: bool = False,
    do_audio: bool = False,
    disable_sampling: bool = True,
    sample_every: int = 500,
) -> str:
    """Build an ostris/ai-toolkit LTX-2.3 (arch: ltx2.3) YAML configuration."""
    validate_ltx_num_frames(num_frames)
    res_list = resolutions or [768, 1024]
    for r in res_list:
        if r <= 0 or r % 32 != 0:
            raise ValueError(f"Resolution {r} must be divisible by 32.")

    te_line = f"\n        te_name_or_path: {_yq(te_name_or_path)}" if te_name_or_path else ""
    audio_loss_line = "\n        audio_loss_multiplier: 1.0" if do_audio else ""
    sample_frames = 1 if num_frames == 1 else num_frames

    return f"""job: "extension"
config:
  name: {_yq(job_name)}
  process:
    - type: "sd_trainer"
      training_folder: {_yq(output_dir)}
      performance_log_every: 50
      device: "cuda:0"
      trigger_word: {_yq(trigger_word)}
      network:
        type: "lora"
        linear: {int(rank)}
        linear_alpha: {int(alpha)}
      save:
        dtype: "bf16"
        save_every: {int(save_steps)}
        max_step_saves_to_keep: 4
        push_to_hub: false
      datasets:
        - folder_path: {_yq(dataset_path)}
          caption_ext: "txt"
          caption_dropout_rate: 0.05
          shuffle_tokens: false
          cache_latents_to_disk: true
          resolution: {_yq(res_list)}
          num_frames: {int(num_frames)}
          do_i2v: {_yq(bool(do_i2v))}
          do_audio: {_yq(bool(do_audio))}
          fps: 24
          auto_frame_count: false
      train:
        batch_size: 1
        steps: {int(steps)}
        gradient_accumulation: 1
        train_unet: true
        train_text_encoder: false
        gradient_checkpointing: true
        noise_scheduler: "flowmatch"
        timestep_type: "weighted"
        optimizer: "adamw8bit"
        lr: {float(lr)}
        skip_first_sample: true
        disable_sampling: {_yq(bool(disable_sampling))}
        dtype: "bf16"
        cache_text_embeddings: true{audio_loss_line}
      model:
        name_or_path: {_yq(model_path)}
        arch: "ltx2.3"
        quantize: {_yq(bool(quantize))}
        qtype: "float8"
        quantize_te: {_yq(bool(quantize))}
        qtype_te: "float8"
        low_vram: {_yq(bool(low_vram))}{te_line}
      sample:
        sampler: "flowmatch"
        sample_every: {int(sample_every)}
        width: 768
        height: 768
        num_frames: {int(sample_frames)}
        fps: 24
        guidance_scale: 3.0
        sample_steps: 20
        seed: 42
        walk_seed: false
        neg: "worst quality, blurry, distorted, artifacts"
        prompts:
          - {_yq(f"{trigger_word}, close-up portrait in warm evening light, 35mm film")}
meta:
  name: "[name]"
  version: "1.0"
"""


def inspect_safetensors_header(path: Path) -> dict[str, Any]:
    """Read safetensors JSON header cleanly with stdlib only to verify non-empty LoRA tensors."""
    with path.open("rb") as fh:
        header_len_bytes = fh.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"Invalid safetensors file (too short): {path}")
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        if header_len <= 0 or header_len > 64 * 1024 * 1024:
            raise ValueError(f"Corrupt safetensors header length ({header_len}): {path}")
        header = json.loads(fh.read(header_len).decode("utf-8"))
    tensor_keys = [k for k in header.keys() if k != "__metadata__"]
    if not tensor_keys:
        raise ValueError(f"Safetensors file contains zero tensors: {path}")
    return {
        "tensor_count": len(tensor_keys),
        "sample_keys": tensor_keys[:6],
        "has_diffusion_model_prefix": any(k.startswith("diffusion_model.") for k in tensor_keys),
    }


def _check_local_port_free(port: int) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(
                f"Local port 127.0.0.1:{port} is already in use. "
                f"Pass --ui-port / --comfy-port or free port {port} first."
            )


def _start_multi_port_ssh_tunnel(
    tunnel: SSHTunnelManager,
    forwards: list[tuple[int, int]],
) -> subprocess.Popen[bytes]:
    """Open encrypted SSH forwarding for one or more local->remote loopback ports."""
    for local_port, _ in forwards:
        _check_local_port_free(local_port)

    cmd = ["ssh", "-N", "-o", "ExitOnForwardFailure=yes"]
    for local_port, remote_port in forwards:
        cmd.extend(["-L", f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}"])
    cmd.extend(tunnel._base_ssh_opts())
    cmd.append(f"root@{tunnel.ssh_host}")

    return subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )


async def detect_remote_paths(tunnel: SSHTunnelManager) -> dict[str, str]:
    """Inspect remote /dev/shm, /workspace, and cached Gemma-3 FP8 text encoder paths."""
    probe = await tunnel.run_remote(
        "SHM_KB=$(df -Pk /dev/shm 2>/dev/null | awk 'NR==2 {print $4}' || echo 0); "
        "if [ \"${SHM_KB:-0}\" -ge 4194304 ]; then SCRATCH=/dev/shm/factory_scratch; "
        "else SCRATCH=/tmp/factory_scratch; fi; "
        "WS_KB=$(df -Pk /workspace 2>/dev/null | awk 'NR==2 {print $4}' || echo 0); "
        "if [ -d /workspace ] && [ \"${WS_KB:-0}\" -ge 62914560 ]; then "
        "MODELS=/workspace/models; HF=/workspace/hf_cache; "
        "else MODELS=/opt/ai-toolkit/models; HF=/opt/ai-toolkit/hf_cache; fi; "
        "TE=''; "
        "for cand in /workspace/models/text_encoders/gemma_3_12B_it_fp8_scaled.safetensors "
        "/opt/ComfyUI/models/text_encoders/gemma_3_12B_it_fp8_scaled.safetensors; do "
        "if [ -f \"$cand\" ] && [ \"$(stat -c%s \"$cand\" 2>/dev/null || echo 0)\" -gt 1048576 ]; then "
        "TE=\"$cand\"; break; fi; done; "
        "CUDA_VER=$(nvidia-smi 2>/dev/null | grep -oE 'CUDA Version: [0-9]+\\.[0-9]+' | awk '{print $3}' | head -n1 || true); "
        "echo \"SCRATCH=$SCRATCH\"; echo \"MODELS=$MODELS\"; echo \"HF=$HF\"; echo \"TE=$TE\"; echo \"CUDA=$CUDA_VER\""
    )
    parsed: dict[str, str] = {}
    for line in probe.splitlines():
        if "=" in line:
            k, _, v = line.partition("=")
            parsed[k.strip()] = v.strip()

    cuda_str = parsed.get("CUDA", "")
    if cuda_str:
        try:
            major, minor = (int(x) for x in cuda_str.split(".")[:2])
            if (major, minor) < (12, 6):
                raise RuntimeError(f"Host NVIDIA CUDA version {cuda_str} is below minimum 12.6 required by ai-toolkit.")
        except ValueError:
            pass
    return parsed


async def ensure_remote_aitoolkit(
    tunnel: SSHTunnelManager,
    *,
    with_comfy: bool,
    ai_toolkit_auth: str = "",
) -> None:
    """Verify /opt/ai-toolkit is ready, or bootstrap it cleanly on base/pre-refactor images."""
    check = await tunnel.run_remote(
        "if [ ! -e /opt/ai-toolkit ] && [ -f /app/ai-toolkit/ui/.next/BUILD_ID ]; then "
        "ln -sfn /app/ai-toolkit /opt/ai-toolkit; fi; "
        "if { [ -x /opt/ai-toolkit/.venv/bin/python ] || command -v python3 >/dev/null 2>&1; } "
        "&& [ -f /opt/ai-toolkit/ui/.next/BUILD_ID ]; then "
        "echo READY; else echo MISSING; fi"
    )
    if "MISSING" in check:
        print("[ltx-train] Installing ostris/ai-toolkit + UI (cu126) on remote host...", flush=True)
        install_cmd = r"""set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
if ! timeout 4 bash -c '</dev/tcp/archive.ubuntu.com/80' 2>/dev/null; then
  sed -i 's|http://archive.ubuntu.com/ubuntu|https://mirrors.edge.kernel.org/ubuntu|g; s|http://security.ubuntu.com/ubuntu|https://mirrors.edge.kernel.org/ubuntu|g' /etc/apt/sources.list /etc/apt/sources.list.d/*.sources 2>/dev/null || true
fi
apt-get update -qq -o Acquire::Retries=2 -o Acquire::http::Timeout=8 -o Acquire::https::Timeout=8
LIBGLIB_PKG="libglib2.0-0t64"
apt-cache show "$LIBGLIB_PKG" >/dev/null 2>&1 || LIBGLIB_PKG="libglib2.0-0"
apt-get install -y --no-install-recommends \
  git curl wget ffmpeg rsync xz-utils unzip sqlite3 python3 ca-certificates \
  procps build-essential libgl1 "$LIBGLIB_PKG" >/dev/null
export PATH="/root/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
if [ ! -d /opt/ai-toolkit/.git ]; then
  git clone --depth 1 https://github.com/ostris/ai-toolkit.git /opt/ai-toolkit
fi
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
if "AI_TOOLKIT_HOST" not in fs_txt:
    fs_txt = fs_txt.replace(
        "server.listen(publicPort);",
        "server.listen(publicPort, process.env.AI_TOOLKIT_HOST || '127.0.0.1');",
        1,
    )
    fs_path.write_text(fs_txt, encoding="utf-8")

run_path = Path("/opt/ai-toolkit/run.py")
run_txt = run_path.read_text(encoding="utf-8")
if "_nw_prepare_gpu_for_training" not in run_txt:
    hook = '''# Nairobiwood: pre-flight VRAM flush + lockfile
def _nw_prepare_gpu_for_training():
    import atexit, json, urllib.request
    pid_file = "/tmp/nw_aitoolkit_running.pid"
    try:
        with open(pid_file, "w", encoding="utf-8") as fh:
            fh.write(str(os.getpid()))
        atexit.register(lambda: os.path.exists(pid_file) and os.remove(pid_file))
    except Exception:
        pass
    try:
        req = urllib.request.Request(
            "http://127.0.0.1:8188/free",
            data=json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=5).close()
    except Exception:
        pass
'''
    run_txt = run_txt.replace("def main():\n", hook + "\n\ndef main():\n    _nw_prepare_gpu_for_training()\n", 1)
    run_path.write_text(run_txt, encoding="utf-8")
PY
cd /opt/ai-toolkit/ui
export PATH="/opt/ai-toolkit/.node/bin:/opt/ai-toolkit/.ffmpeg/bin:/opt/ai-toolkit/.venv/bin:$PATH"
if ! node -e "require('./node_modules/sqlite3')" >/dev/null 2>&1; then
  apt-get install -y --no-install-recommends libsqlite3-dev >/dev/null
  npm rebuild sqlite3 --build-from-source
fi
npm run update_db
npm run build
"""
        await asyncio.wait_for(tunnel.run_remote(install_cmd), timeout=1800)

    has_supervisor = await tunnel.run_remote("test -x /opt/start_ltx23_services.sh && echo YES || echo NO")
    if "NO" in has_supervisor:
        local_sup = PHASE0_DIR / "start_ltx23_services.sh"
        sup_text = local_sup.read_text(encoding="utf-8")
        await tunnel.run_remote(
            f"cat > /opt/start_ltx23_services.sh <<'NW_SUP'\n{sup_text}\nNW_SUP\nchmod +x /opt/start_ltx23_services.sh"
        )

    env_bits = [f"SKIP_COMFY_BOOTSTRAP={'0' if with_comfy else '1'}"]
    if ai_toolkit_auth.strip():
        env_bits.append(f"AI_TOOLKIT_AUTH={shlex.quote(ai_toolkit_auth.strip())}")
    await tunnel.run_remote(" ".join(env_bits) + " /opt/start_ltx23_services.sh")


async def _collect_safetensors(
    *,
    tunnel: SSHTunnelManager,
    search_dirs: list[str],
    out_lora: Path,
    out_mirror: Path | None,
    checkpoints_dir: str,
    allow_empty: bool = False,
) -> tuple[list[str], dict[str, Any] | None]:
    """Find generated .safetensors under scratch dirs, download checkpoints + final LoRA, and verify."""
    quoted_dirs = " ".join(shlex.quote(d) for d in search_dirs)
    find_out = await tunnel.run_remote(
        f"find {quoted_dirs} -name '*.safetensors' -type f 2>/dev/null | sort"
    )
    remote_ckpts = [line.strip() for line in find_out.splitlines() if line.strip()]
    if not remote_ckpts:
        if allow_empty:
            return [], None
        raise RuntimeError(f"No .safetensors LoRA found under {search_dirs}")

    downloaded_ckpts: list[str] = []
    if checkpoints_dir:
        ckpt_dir = Path(checkpoints_dir).expanduser().resolve()
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        for rpath in remote_ckpts:
            rp = Path(rpath)
            parent_tag = rp.parent.name if rp.parent.name not in ("out", "active_loras") else rp.stem
            local_ckpt = ckpt_dir / f"{out_lora.stem}_{parent_tag}_{rp.name}"
            print(f"[ltx-train] Downloading checkpoint {rpath} -> {local_ckpt}", flush=True)
            await tunnel.rsync_download(rpath, local_ckpt)
            downloaded_ckpts.append(str(local_ckpt))

    out_lora.parent.mkdir(parents=True, exist_ok=True)
    remote_final = remote_ckpts[-1]
    print(f"[ltx-train] Downloading final LoRA {remote_final} -> {out_lora}", flush=True)
    await tunnel.rsync_download(remote_final, out_lora)
    header_info = inspect_safetensors_header(out_lora)

    if out_mirror is not None:
        out_mirror.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_lora, out_mirror)

    return downloaded_ckpts, header_info


def _build_provider(
    args: argparse.Namespace,
    settings: FactorySettings,
) -> LTX23TrainRunPodProvider | LTX23TrainVastProvider:
    if args.provider == "vastai":
        vast_key = settings.resolved_vast_api_key()
        if not vast_key:
            raise CloudProviderError("VAST_API_KEY is not configured")
        return LTX23TrainVastProvider(
            vast_key,
            ghcr_username=settings.ghcr_username,
            ghcr_token=settings.ghcr_token,
            disk_gb=args.disk_gb,
            with_comfy=args.with_comfy,
            ai_toolkit_auth=args.ai_toolkit_auth,
        )
    runpod_key = settings.runpod_api_key.strip()
    if not runpod_key:
        raise CloudProviderError("RUNPOD_API_KEY is not configured")
    return LTX23TrainRunPodProvider(
        runpod_key,
        disk_gb=args.disk_gb,
        with_comfy=args.with_comfy,
        ai_toolkit_auth=args.ai_toolkit_auth,
    )


def _http_probe(url: str) -> int | None:
    try:
        with urllib.request.urlopen(url, timeout=2.5) as resp:
            return int(resp.status)
    except Exception:
        return None


def cmd_status(args: argparse.Namespace) -> dict[str, Any]:
    state = _load_session_state()
    if state is None:
        res = {"active": False, "session_file": str(SESSION_STATE_FILE)}
        print(json.dumps(res, indent=2), flush=True)
        return res
    ui_port = int(state.get("ui_port") or args.ui_port)
    tunnel_pid = state.get("tunnel_pid")
    tunnel_alive = SSHTunnelManager.is_pid_alive(int(tunnel_pid)) if tunnel_pid else False
    http_status = _http_probe(f"http://127.0.0.1:{ui_port}/api/datasets/list") if tunnel_alive else None
    res = {
        "active": True,
        **state,
        "tunnel_alive": tunnel_alive,
        "ui_http_status": http_status,
        "ui_url": f"http://127.0.0.1:{ui_port}",
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


async def cmd_collect_and_stop(args: argparse.Namespace) -> dict[str, Any]:
    state = _load_session_state()
    if state is None:
        res = {"status": "idle", "message": "No active UI session file found."}
        print(json.dumps(res, indent=2), flush=True)
        return res

    settings = FactorySettings()
    prov_name = str(state.get("provider") or args.provider)
    args_copy = argparse.Namespace(**vars(args))
    args_copy.provider = prov_name
    provider = _build_provider(args_copy, settings)

    pod_id = str(state.get("pod_id") or "")
    ssh_host = str(state.get("ssh_host") or "")
    ssh_port = int(state.get("ssh_port") or 0)
    scratch_base = str(state.get("scratch_base") or "/dev/shm/factory_scratch")
    tunnel_pid = state.get("tunnel_pid")
    daemon_pid = state.get("daemon_pid")

    collected_ckpts: list[str] = []
    header_info: dict[str, Any] | None = None
    out_lora = Path(args.output_lora).expanduser().resolve()
    out_mirror = Path(args.mirror_lora).expanduser().resolve() if args.mirror_lora else None

    if ssh_host and ssh_port:
        tunnel = SSHTunnelManager(
            ssh_host=ssh_host,
            ssh_port=ssh_port,
            ssh_key_path=settings.resolved_ssh_key(),
            local_port=int(state.get("comfy_port") or args.comfy_port),
        )
        try:
            await tunnel.wait_for_ssh_ready(timeout_sec=30.0)
            collected_ckpts, header_info = await _collect_safetensors(
                tunnel=tunnel,
                search_dirs=[f"{scratch_base}/active_loras"],
                out_lora=out_lora,
                out_mirror=out_mirror,
                checkpoints_dir=args.checkpoints_dir,
                allow_empty=True,
            )
            for d in (
                f"{scratch_base}/aitoolkit_datasets/",
                f"{scratch_base}/aitoolkit_jobs/",
                f"{scratch_base}/active_loras/",
            ):
                try:
                    await tunnel.purge_remote(d)
                except Exception as exc:  # noqa: BLE001
                    print(f"[ltx-train] WARN purge {d}: {exc}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[ltx-train] WARN SSH collect/purge skipped: {exc}", flush=True)

    if tunnel_pid:
        SSHTunnelManager.stop_tunnel(int(tunnel_pid))
    if daemon_pid and int(daemon_pid) != os.getpid():
        try:
            os.kill(int(daemon_pid), signal.SIGTERM)
        except ProcessLookupError:
            pass

    if pod_id:
        print(f"[ltx-train] Terminating {prov_name} pod {pod_id}...", flush=True)
        await provider.terminate_pod(pod_id)
        print(f"[ltx-train] Pod {pod_id} terminated.", flush=True)

    _clear_session_state()
    res = {
        "status": "terminated",
        "provider": prov_name,
        "pod_id": pod_id,
        "safetensors_collected": (len(collected_ckpts) if collected_ckpts else (1 if header_info else 0)),
        "output_lora": str(out_lora) if header_info else None,
        "checkpoints": collected_ckpts,
        "safetensors_header": header_info,
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


async def run_training(args: argparse.Namespace) -> dict[str, Any]:
    settings = FactorySettings()
    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    out_lora = Path(args.output_lora).expanduser().resolve()
    out_mirror = Path(args.mirror_lora).expanduser().resolve() if args.mirror_lora else None
    out_lora.parent.mkdir(parents=True, exist_ok=True)

    resolutions = parse_resolutions(args.resolutions)
    validate_ltx_num_frames(args.num_frames)

    should_stage_dataset = (not args.ui_only) or bool(args.stage_dataset)
    selected_image = args.image
    if (
        args.provider == "vastai"
        and args.ui_only
        and not args.with_comfy
        and selected_image == DEFAULT_IMAGE
    ):
        selected_image = DEFAULT_VAST_FAST_IMAGE

    char_slug = _slugify(args.character_name or dataset_dir.name)
    job_name = f"{char_slug}_ltx23"
    run_id = f"ltx23_aitk_{uuid.uuid4().hex[:8]}"
    ssh_pub = _read_ssh_public_key(settings)

    provider: LTX23TrainRunPodProvider | LTX23TrainVastProvider | None = None
    pod_id = ""
    gpu_name = ""
    price_hr = 0.0
    tunnel: SSHTunnelManager | None = None
    ui_tunnel_proc: subprocess.Popen[bytes] | None = None
    scratch_base = "/dev/shm/factory_scratch"
    cleanup_dirs: list[str] = []
    t_start = time.monotonic()

    try:
        with tempfile.TemporaryDirectory() as stage_tmp:
            stage_dir = Path(stage_tmp) / "dataset"
            stage_info: dict[str, Any] = {"count": 0, "image_count": 0, "video_count": 0, "files": []}
            if should_stage_dataset:
                stage_info = prepare_dataset_stage(dataset_dir, stage_dir, args.trigger_word)
                do_audio = args.do_audio if args.do_audio is not None else (stage_info["video_count"] > 0)
                print(
                    f"[ltx-train] Staged {stage_info['count']} files "
                    f"({stage_info['image_count']} images, {stage_info['video_count']} videos) "
                    f"from {dataset_dir} (trigger='{args.trigger_word}', do_audio={do_audio})",
                    flush=True,
                )
            else:
                do_audio = bool(args.do_audio) if args.do_audio is not None else False
                print(
                    "[ltx-train] --ui-only clean mode: skipping dataset pre-upload so you can upload directly in the Web UI.",
                    flush=True,
                )

            provider = _build_provider(args, settings)
            if isinstance(provider, LTX23TrainVastProvider):
                offer = await provider.find_best_gpu(
                    gpu_filter=args.gpu_filter,
                    max_price_hr=args.max_price,
                    min_vram_gb=args.min_vram,
                    disk_gb=args.disk_gb,
                )
                candidates = [offer, *(offer.get("backup_candidates") or [])]
            else:
                offer = await provider.find_best_gpu(
                    gpu_filter=args.gpu_filter,
                    max_price_hr=args.max_price,
                    min_vram_gb=args.min_vram,
                )
                candidates = [offer]

            if args.pod_id and args.ssh_host and args.ssh_port:
                pod_id = str(args.pod_id)
                gpu_name = "reused-gpu"
                price_hr = float(offer.get("effective_price", 0.0))
                tunnel = SSHTunnelManager(
                    ssh_host=args.ssh_host,
                    ssh_port=int(args.ssh_port),
                    ssh_key_path=settings.resolved_ssh_key(),
                    local_port=args.comfy_port,
                )
                await tunnel.wait_for_ssh_ready(timeout_sec=120.0)
                print(
                    f"[ltx-train] Attached to existing {args.provider} pod {pod_id} at {args.ssh_host}:{args.ssh_port}",
                    flush=True,
                )
            else:
                if isinstance(provider, LTX23TrainVastProvider):
                    existing = await provider.list_instances()
                    blocking = [
                        i
                        for i in existing
                        if str(i.get("label") or "").lower().startswith(("nw-", "nairobiwood"))
                    ]
                    if blocking:
                        desc = ", ".join(
                            f"{i.get('id')} ({i.get('label')}, cur_state={i.get('cur_state')}, actual_status={i.get('actual_status')})"
                            for i in blocking
                        )
                        raise CloudProviderError(
                            f"Refusing to provision duplicate Vast.ai training pod; existing instance(s) found: {desc}. "
                            "Pass --pod-id/--ssh-host/--ssh-port to reuse or run --collect-and-stop first."
                        )
                last_err: Exception | None = None
                for cand in candidates:
                    cand_id = str(cand["id"])
                    gpu_name = str(cand.get("displayName", cand_id))
                    price_hr = float(cand["effective_price"])
                    print(
                        f"[ltx-train] Provisioning {args.provider} {cand_id} ({gpu_name}, "
                        f"${price_hr:.4f}/hr, image={selected_image})...",
                        flush=True,
                    )
                    try:
                        pod_info = await provider.provision_pod(
                            gpu_id=cand_id,
                            image_name=selected_image,
                            ssh_public_key=ssh_pub,
                            hf_token=settings.hf_token,
                            network_volume_id=settings.runpod_network_volume_id if args.provider == "runpod" else "",
                            datacenter_id=settings.runpod_datacenter_id if args.provider == "runpod" else "",
                            registry_auth_id=settings.runpod_registry_auth_id,
                            name=f"nw-{run_id}",
                        )
                        pod_id = str(pod_info["id"])
                        if args.ui_only:
                            _save_session_state(
                                {
                                    "provider": args.provider,
                                    "pod_id": pod_id,
                                    "gpu_name": gpu_name,
                                    "price_hr": price_hr,
                                    "image": selected_image,
                                    "ui_port": args.ui_port,
                                    "comfy_port": args.comfy_port,
                                    "with_comfy": bool(args.with_comfy),
                                    "daemon_pid": os.getpid(),
                                    "status": "provisioning",
                                }
                            )
                        ssh_host, ssh_port = await provider.wait_for_ssh_endpoint(pod_id, timeout_sec=600.0)
                        tunnel = SSHTunnelManager(
                            ssh_host=ssh_host,
                            ssh_port=int(ssh_port),
                            ssh_key_path=settings.resolved_ssh_key(),
                            local_port=args.comfy_port,
                        )
                        await tunnel.wait_for_ssh_ready(timeout_sec=240.0)
                        print(f"[ltx-train] Pod {pod_id} SSH ready at {ssh_host}:{ssh_port}", flush=True)
                        last_err = None
                        break
                    except Exception as exc:  # noqa: BLE001
                        last_err = exc
                        print(f"[ltx-train] Candidate {cand_id} failed ({exc}); trying backup...", flush=True)
                        if pod_id:
                            try:
                                await provider.terminate_pod(pod_id)
                            except Exception:  # noqa: BLE001
                                pass
                            _clear_session_state()
                            pod_id = ""
                            tunnel = None
                if last_err is not None or tunnel is None or not pod_id:
                    raise RuntimeError(f"Failed to provision {args.provider} pod: {last_err}")

            await ensure_remote_aitoolkit(
                tunnel,
                with_comfy=args.with_comfy,
                ai_toolkit_auth=args.ai_toolkit_auth,
            )
            remote_env = await detect_remote_paths(tunnel)
            scratch_base = remote_env.get("SCRATCH") or "/dev/shm/factory_scratch"
            models_dir = remote_env.get("MODELS") or "/opt/ai-toolkit/models"
            hf_home = remote_env.get("HF") or "/opt/ai-toolkit/hf_cache"
            te_path = args.te_path.strip() or remote_env.get("TE") or None

            if not args.with_comfy:
                await tunnel.run_remote(
                    "pkill -f 'bootstrap_ltx23[.]sh' >/dev/null 2>&1 || true; "
                    "curl -s -m 2 -X POST http://127.0.0.1:8188/free "
                    "-H 'Content-Type: application/json' "
                    "-d '{\"unload_models\":true,\"free_memory\":true}' >/dev/null 2>&1 || true"
                )

            if args.ui_only:
                remote_dataset_dir = f"{scratch_base}/aitoolkit_datasets/{char_slug}"
                remote_job_dir = f"{scratch_base}/aitoolkit_jobs/{run_id}"
                cleanup_dirs = [f"{scratch_base}/aitoolkit_datasets/", f"{remote_job_dir}/", f"{scratch_base}/active_loras/"]

                if should_stage_dataset:
                    await tunnel.rsync_upload(stage_dir, remote_dataset_dir)
                else:
                    await tunnel.run_remote(f"mkdir -p {shlex.quote(scratch_base + '/aitoolkit_datasets')}")

                cfg_yaml = build_aitoolkit_ltx23_yaml(
                    job_name=job_name,
                    dataset_path=remote_dataset_dir if should_stage_dataset else f"{scratch_base}/aitoolkit_datasets/<your_dataset>",
                    output_dir=f"{scratch_base}/active_loras",
                    trigger_word=args.trigger_word,
                    model_path=args.model_path,
                    te_name_or_path=te_path,
                    steps=args.steps,
                    save_steps=args.save_steps,
                    rank=args.rank,
                    alpha=args.alpha,
                    lr=args.lr,
                    resolutions=resolutions,
                    num_frames=args.num_frames,
                    quantize=args.quantize,
                    low_vram=args.low_vram,
                    do_i2v=args.do_i2v,
                    do_audio=do_audio,
                    disable_sampling=args.disable_sampling,
                    sample_every=args.sample_every,
                )
                cfg_file = Path(stage_tmp) / f"{run_id}_template.yaml"
                cfg_file.write_text(cfg_yaml, encoding="utf-8")
                await tunnel.rsync_upload(cfg_file, remote_job_dir)

                ui_ready = False
                for _ in range(45):
                    probe = await tunnel.run_remote(
                        "curl -s -o /dev/null -w '%{http_code}' -m 2 http://127.0.0.1:8675 || echo 000"
                    )
                    if probe.strip() in {"200", "302", "307", "401"}:
                        ui_ready = True
                        break
                    await asyncio.sleep(2.0)
                if not ui_ready:
                    log_tail = await tunnel.run_remote("tail -n 40 /tmp/aitoolkit_ui.log 2>/dev/null || true")
                    raise RuntimeError(f"AI Toolkit UI on 127.0.0.1:8675 did not respond:\n{log_tail}")

                forwards = [(args.ui_port, 8675)]
                if args.with_comfy:
                    forwards.append((args.comfy_port, 8188))
                ui_tunnel_proc = _start_multi_port_ssh_tunnel(tunnel, forwards)

                _save_session_state(
                    {
                        "provider": args.provider,
                        "pod_id": pod_id,
                        "gpu_name": gpu_name,
                        "price_hr": price_hr,
                        "image": selected_image,
                        "ssh_host": tunnel.ssh_host,
                        "ssh_port": tunnel.ssh_port,
                        "scratch_base": scratch_base,
                        "models_dir": models_dir,
                        "hf_home": hf_home,
                        "ui_port": args.ui_port,
                        "comfy_port": args.comfy_port,
                        "with_comfy": bool(args.with_comfy),
                        "tunnel_pid": ui_tunnel_proc.pid,
                        "daemon_pid": os.getpid(),
                        "status": "ready",
                    }
                )

                print("\n========================================================", flush=True)
                print(f" AI Toolkit Training UI : http://127.0.0.1:{args.ui_port}", flush=True)
                if args.with_comfy:
                    print(f" ComfyUI Node Canvas    : http://127.0.0.1:{args.comfy_port}", flush=True)
                print(f" Datasets Root (RAM)    : {scratch_base}/aitoolkit_datasets", flush=True)
                print(f" Reference YAML         : {remote_job_dir}/{cfg_file.name}", flush=True)
                print(f" Output LoRA Folder     : {scratch_base}/active_loras", flush=True)
                print(" Press Ctrl+C or run --collect-and-stop to collect .safetensors & clean up.", flush=True)
                print("========================================================\n", flush=True)

                try:
                    while ui_tunnel_proc.poll() is None:
                        await asyncio.sleep(2.0)
                except (KeyboardInterrupt, asyncio.CancelledError):
                    print("\n[ltx-train] Stopping interactive UI session & collecting LoRAs...", flush=True)

                if ui_tunnel_proc.poll() is None:
                    ui_tunnel_proc.terminate()

                downloaded_ckpts, header_info = await _collect_safetensors(
                    tunnel=tunnel,
                    search_dirs=[f"{scratch_base}/active_loras"],
                    out_lora=out_lora,
                    out_mirror=out_mirror,
                    checkpoints_dir=args.checkpoints_dir,
                    allow_empty=True,
                )
                total_sec = round(time.monotonic() - t_start, 2)
                est_cost = round((total_sec / 3600.0) * price_hr, 4)
                res = {
                    "mode": "ui_only",
                    "trainer": "ostris/ai-toolkit",
                    "arch": "ltx2.3",
                    "run_id": run_id,
                    "pod_id": pod_id,
                    "gpu_name": gpu_name,
                    "price_hr": price_hr,
                    "num_items": stage_info["count"],
                    "total_sec": total_sec,
                    "est_cost_usd": est_cost,
                    "safetensors_collected": (len(downloaded_ckpts) if downloaded_ckpts else (1 if header_info else 0)),
                    "output_lora": str(out_lora) if header_info else None,
                    "mirror_lora": str(out_mirror) if (out_mirror and header_info) else None,
                    "checkpoints": downloaded_ckpts,
                    "size_mb": round(out_lora.stat().st_size / 1e6, 2) if header_info else 0.0,
                    "safetensors_header": header_info,
                }
                if header_info:
                    out_lora.with_suffix(".train_results.json").write_text(
                        json.dumps(res, indent=2), encoding="utf-8"
                    )
                    print(
                        f"[ltx-train] UI session collected {out_lora} "
                        f"({res['size_mb']} MB, {header_info['tensor_count']} tensors, est ${est_cost:.4f})",
                        flush=True,
                    )
                else:
                    print(f"[ltx-train] UI session closed with 0 .safetensors generated (est ${est_cost:.4f}).", flush=True)
                return res

            # Automated headless ai-toolkit run
            remote_dataset_dir = f"{scratch_base}/aitoolkit_datasets/{run_id}"
            remote_job_dir = f"{scratch_base}/aitoolkit_jobs/{run_id}"
            remote_out_root = f"{scratch_base}/active_loras/{run_id}"
            cleanup_dirs = [f"{remote_dataset_dir}/", f"{remote_job_dir}/", f"{remote_out_root}/"]

            await tunnel.rsync_upload(stage_dir, remote_dataset_dir)
            cfg_yaml = build_aitoolkit_ltx23_yaml(
                job_name=job_name,
                dataset_path=remote_dataset_dir,
                output_dir=remote_out_root,
                trigger_word=args.trigger_word,
                model_path=args.model_path,
                te_name_or_path=te_path,
                steps=args.steps,
                save_steps=args.save_steps,
                rank=args.rank,
                alpha=args.alpha,
                lr=args.lr,
                resolutions=resolutions,
                num_frames=args.num_frames,
                quantize=args.quantize,
                low_vram=args.low_vram,
                do_i2v=args.do_i2v,
                do_audio=do_audio,
                disable_sampling=args.disable_sampling,
                sample_every=args.sample_every,
            )
            cfg_file = Path(stage_tmp) / "train_config.yaml"
            cfg_file.write_text(cfg_yaml, encoding="utf-8")
            await tunnel.rsync_upload(cfg_file, remote_job_dir)

        print(
            f"[ltx-train] Launching detached ai-toolkit LTX-2.3 run "
            f"(steps={args.steps}, rank={args.rank}, quantize={args.quantize}, low_vram={args.low_vram})...",
            flush=True,
        )
        t_tr = time.monotonic()
        train_log = f"{remote_job_dir}/train.log"
        train_rc = f"{remote_job_dir}/train.rc"
        train_pid_file = f"{remote_job_dir}/train.pid"
        cfg_remote = shlex.quote(f"{remote_job_dir}/train_config.yaml")

        launch_cmd = (
            f"mkdir -p {shlex.quote(remote_out_root)} && "
            f"rm -f {shlex.quote(train_log)} {shlex.quote(train_rc)} {shlex.quote(train_pid_file)} && "
            f"nohup bash -c '"
            f"export PATH=\"/opt/ai-toolkit/.ffmpeg/bin:/opt/ai-toolkit/.venv/bin:$PATH\" && "
            f"export LD_LIBRARY_PATH=\"/opt/ai-toolkit/.ffmpeg/lib${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}\" && "
            f"export MODELS_PATH={shlex.quote(models_dir)} && "
            f"export HF_HOME={shlex.quote(hf_home)} && "
            f"export HF_HUB_ENABLE_HF_TRANSFER=1 && "
            f"export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && "
            f"cd /opt/ai-toolkit && "
            f"/opt/ai-toolkit/.venv/bin/python /opt/ai-toolkit/run.py {cfg_remote} "
            f"> {shlex.quote(train_log)} 2>&1; echo $? > {shlex.quote(train_rc)}' "
            f"</dev/null >/dev/null 2>&1 & echo $! > {shlex.quote(train_pid_file)}"
        )
        await tunnel.run_remote(launch_cmd)

        deadline = time.monotonic() + 7200.0
        last_line = ""
        while time.monotonic() < deadline:
            await asyncio.sleep(30.0)
            poll_out = await tunnel.run_remote(
                f"if [ -f {shlex.quote(train_rc)} ]; then echo DONE:$(cat {shlex.quote(train_rc)}); "
                f"elif [ -f {shlex.quote(train_pid_file)} ] && kill -0 $(cat {shlex.quote(train_pid_file)}) 2>/dev/null; then "
                f"echo RUNNING; else echo LOST; fi; "
                f"tail -n 3 {shlex.quote(train_log)} 2>/dev/null || true"
            )
            lines = [ln.strip() for ln in poll_out.splitlines() if ln.strip()]
            state = lines[0] if lines else "UNKNOWN"
            tail_txt = " | ".join(lines[1:]) if len(lines) > 1 else ""
            if tail_txt and tail_txt != last_line:
                print(f"[ltx-train +{int(time.monotonic() - t_tr)}s] {tail_txt}", flush=True)
                last_line = tail_txt
            if state.startswith("DONE:"):
                rc = int(state.split(":", 1)[1].strip() or "1")
                if rc != 0:
                    full_tail = await tunnel.run_remote(f"tail -n 50 {shlex.quote(train_log)} 2>/dev/null || true")
                    raise RuntimeError(f"ai-toolkit run.py exited with code {rc}:\n{full_tail}")
                break
            if state == "LOST":
                full_tail = await tunnel.run_remote(f"tail -n 50 {shlex.quote(train_log)} 2>/dev/null || true")
                raise RuntimeError(f"ai-toolkit run.py process vanished unexpectedly:\n{full_tail}")
        else:
            raise TimeoutError("Timed out waiting 7200s for ai-toolkit LTX-2.3 training.")

        train_sec = round(time.monotonic() - t_tr, 2)
        print(f"[ltx-train] Training done in {train_sec}s", flush=True)

        downloaded_ckpts, header_info = await _collect_safetensors(
            tunnel=tunnel,
            search_dirs=[remote_out_root],
            out_lora=out_lora,
            out_mirror=out_mirror,
            checkpoints_dir=args.checkpoints_dir,
        )

        if not args.disable_sampling:
            sample_check = await tunnel.run_remote(
                f"find {shlex.quote(remote_out_root)} -path '*/samples/*' -type f 2>/dev/null | head -n 1"
            )
            if sample_check.strip():
                local_samples_dir = out_lora.parent / f"{out_lora.stem}_samples"
                local_samples_dir.mkdir(parents=True, exist_ok=True)
                await tunnel.rsync_download(f"{remote_out_root}/{job_name}/samples/", local_samples_dir)

        total_sec = round(time.monotonic() - t_start, 2)
        est_cost = round((total_sec / 3600.0) * price_hr, 4)
        res = {
            "mode": "headless",
            "trainer": "ostris/ai-toolkit",
            "arch": "ltx2.3",
            "model_path": args.model_path,
            "te_name_or_path": te_path,
            "quantize": args.quantize,
            "low_vram": args.low_vram,
            "run_id": run_id,
            "pod_id": pod_id,
            "gpu_name": gpu_name,
            "price_hr": price_hr,
            "num_items": stage_info["count"],
            "steps": args.steps,
            "rank": args.rank,
            "alpha": args.alpha,
            "train_sec": train_sec,
            "total_sec": total_sec,
            "est_cost_usd": est_cost,
            "output_lora": str(out_lora),
            "mirror_lora": str(out_mirror) if out_mirror else None,
            "checkpoints": downloaded_ckpts,
            "size_mb": round(out_lora.stat().st_size / 1e6, 2),
            "safetensors_header": header_info,
        }
        out_lora.with_suffix(".train_results.json").write_text(
            json.dumps(res, indent=2), encoding="utf-8"
        )
        print(
            f"[ltx-train] Complete! Saved {out_lora} "
            f"({res['size_mb']} MB, {header_info['tensor_count']} tensors, est ${est_cost:.4f})",
            flush=True,
        )
        return res
    finally:
        if ui_tunnel_proc is not None and ui_tunnel_proc.poll() is None:
            ui_tunnel_proc.terminate()
        if tunnel is not None:
            for d in cleanup_dirs:
                try:
                    await tunnel.purge_remote(d)
                except Exception as exc:  # noqa: BLE001
                    print(f"[ltx-train] WARN purge {d}: {exc}", flush=True)
        if pod_id and provider is not None and not args.keep_warm:
            print(f"[ltx-train] Terminating {args.provider} pod {pod_id}...", flush=True)
            await provider.terminate_pod(pod_id)
            print(f"[ltx-train] Pod {pod_id} terminated.", flush=True)
        if args.ui_only and not args.keep_warm:
            _clear_session_state()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train LTX-2.3 character LoRA via ostris/ai-toolkit on 48GB+ Runpod/Vast.ai GPU."
    )
    p.add_argument("--provider", choices=("vastai", "runpod"), default="vastai")
    p.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    p.add_argument("--character-name", default="")
    p.add_argument("--output-lora", default=str(DEFAULT_OUT_LORA))
    p.add_argument("--mirror-lora", default=str(DEFAULT_LORA_MIRROR))
    p.add_argument("--checkpoints-dir", default="")
    p.add_argument("--trigger-word", default="leinad")
    p.add_argument("--model-path", default=DEFAULT_LTX23_MODEL_PATH)
    p.add_argument("--te-path", default="")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--save-steps", type=int, default=500)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--resolutions", default="768,1024")
    p.add_argument("--num-frames", type=int, default=1)
    p.add_argument("--quantize", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--low-vram", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--do-i2v", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--do-audio", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--disable-sampling", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--sample-every", type=int, default=500)
    p.add_argument("--gpu-filter", default="L40S|RTX 6000Ada|RTX 6000 Ada|H100|A100|RTX PRO 6000|A40")
    p.add_argument("--min-vram", type=int, default=48)
    p.add_argument("--max-price", type=float, default=1.89)
    p.add_argument("--disk-gb", type=int, default=180)
    p.add_argument("--image", default=DEFAULT_IMAGE)
    p.add_argument("--pod-id", default="")
    p.add_argument("--ssh-host", default="")
    p.add_argument("--ssh-port", type=int, default=0)
    p.add_argument("--ui-only", action="store_true", help="Open SSH tunnel to AI Toolkit Web UI (:8675).")
    p.add_argument("--stage-dataset", action="store_true", help="Pre-upload --dataset-dir when starting --ui-only.")
    p.add_argument("--ui-port", type=int, default=8675)
    p.add_argument("--with-comfy", action="store_true", help="Also bootstrap/forward ComfyUI (:8188).")
    p.add_argument("--comfy-port", type=int, default=8188)
    p.add_argument("--ai-toolkit-auth", default="")
    p.add_argument("--keep-warm", action="store_true")
    p.add_argument("--status", action="store_true", help="Show active UI session status and exit.")
    p.add_argument("--collect-and-stop", action="store_true", help="Collect LoRAs, shred scratch, and terminate active UI session.")
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    if args.status:
        cmd_status(args)
        return
    if args.collect_and_stop:
        asyncio.run(cmd_collect_and_stop(args))
        return
    asyncio.run(run_training(args))


if __name__ == "__main__":
    main()
