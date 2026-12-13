#!/usr/bin/env python3
"""LTX-2.5 pod validation on the metro-encounter first frames (NO character LoRA).

Purpose: prove the `nairobiwood-ltx25` container + the derived `ltx25_video_from_keyframes`
workflow execute end to end, reusing the metro-encounter bible's already-approved start frame
as the I2V first frame — with **no character LoRA loaded** so the test isolates the engine,
container and graph from any LoRA-transfer question.

Scope (per the owner's instruction):
  - Renders `s01_sh01` only (no dialogue; ambience only).
  - Does NOT render `s02_sh01` (the Spanish-dialogue shot).
  - Does NOT load the character LoRA (`load_character_lora=False`).

Usage:
    uv --directory mcp-server run python experiments/ltx25-phase0/run_metro_ltx25.py
    # or: python experiments/ltx25-phase0/run_metro_ltx25.py
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PHASE0_DIR = Path(__file__).resolve().parent
REPO_ROOT = PHASE0_DIR.parents[1]
MCP_SRC = REPO_ROOT / "mcp-server" / "src"
for p in (str(MCP_SRC),):
    if p not in sys.path:
        sys.path.insert(0, p)

from comfy_factory_mcp.config import FactorySettings, ensure_data_dirs  # noqa: E402
from comfy_factory_mcp.qa_metrics import FFPROBE_BIN, probe_media_info  # noqa: E402
from comfy_factory_mcp.service import FactoryService  # noqa: E402
from comfy_factory_mcp.ssh_tunnel import SSHTunnelManager  # noqa: E402

PROJECT_NAME = os.environ.get("PROJECT_NAME", "metro-encounter")  # e.g. metro-encounter-ltx25
SHOT_ID = os.environ.get("SHOT_ID", "s01_sh01")  # e.g. SHOT_ID=s02_sh01
ENGINE = "ltx25"


async def ensure_ltx25_factory(svc: FactoryService) -> dict:
    """Reuse an active LTX-2.5 pod (waiting for it to finish booting if needed), else provision one."""
    status = await svc.factory_status()
    if status.get("active") and status.get("comfy_reachable"):
        print(f"[ltx25] Reusing active pod {status.get('pod_id')} (engine={status.get('engine')}).", flush=True)
        return status

    if status.get("active"):
        # A pod exists but ComfyUI is not up yet (still pulling the gated stack). Wait for it
        # instead of re-provisioning (and never terminate it — pod lifecycle rule).
        print(f"[ltx25] Active pod {status.get('pod_id')} found; waiting for ComfyUI bootstrap...", flush=True)
        for _ in range(120):  # up to ~60 min
            attached = await svc.factory_attach()
            if attached.get("comfy_reachable"):
                print(f"[ltx25] Pod {attached.get('pod_id')} reachable.", flush=True)
                return attached
            await asyncio.sleep(30)
        raise RuntimeError("Active pod never became reachable; check factory_status / factory_attach.")

    print("[ltx25] Provisioning a fresh LTX-2.5 pod (engine=ltx25, >=48GB)...", flush=True)
    up = await svc.factory_up(engine=ENGINE, bootstrap_models=True)
    print(f"[ltx25] Pod {up.get('pod_id')} ({up.get('gpu_name')}) up.", flush=True)
    return up


async def remote_healthcheck(settings: FactorySettings, status: dict) -> str:
    """Run the video-ltx25 role healthcheck on the pod (proves the gated stack landed)."""
    tunnel = SSHTunnelManager(
        status["ssh_host"],
        status["ssh_port"],
        settings.resolved_ssh_key(),
        local_port=settings.comfy_local_port,
    )
    out = await tunnel.run_remote(
        "export PATH=/opt/venv/bin:/usr/local/bin:/usr/bin:/bin:$PATH; "
        "bash /opt/nairobiwood/roles/video-ltx25/healthcheck.sh 2>&1 || "
        "bash /opt/nairobiwood/roles/_healthcheck.sh /opt/nairobiwood/roles/video-ltx25/"
        "ltx25_models_manifest.json 2>&1"
    )
    return out.strip()


def _has_audio(video: Path) -> bool:
    return bool(
        subprocess.run(
            [FFPROBE_BIN, "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(video)],
            capture_output=True,
            text=True,
        ).stdout.strip()
    )


async def main() -> None:
    cfg = FactorySettings()
    ensure_data_dirs(cfg)
    svc = FactoryService(settings=cfg)

    project_dir = cfg.outputs_dir / PROJECT_NAME
    manifest_path = project_dir / "shots" / SHOT_ID / "shot.manifest.json"
    start_frame = project_dir / "shots" / SHOT_ID / "keyframes" / "start_frame.png"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing metro-encounter shot manifest: {manifest_path}")
    if not start_frame.is_file():
        raise FileNotFoundError(f"Missing metro-encounter start frame: {start_frame}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    duration_sec = float(manifest.get("duration_sec") or 5.0)
    print(
        f"[ltx25] Target {PROJECT_NAME}/{SHOT_ID} | engine={ENGINE} | duration={duration_sec:.2f}s | "
        f"character={manifest.get('character_name')} | LoRA=DISABLED",
        flush=True,
    )

    t0 = time.monotonic()
    status = await ensure_ltx25_factory(svc)

    print("[ltx25] Pod healthcheck:", flush=True)
    print("  " + (await remote_healthcheck(cfg, status)).replace("\n", "\n  "), flush=True)

    print(f"[ltx25] Rendering {SHOT_ID} on LTX-2.5 with NO character LoRA (25-step dev)...", flush=True)
    res = await svc.approve_and_render_video(
        project_name=PROJECT_NAME,
        shot_id=SHOT_ID,
        engine=ENGINE,
        duration_sec=duration_sec,   # match the bible's shot duration (frame count = 8k+1)
        use_fast_distill_lora=False,
        load_character_lora=False,   # <-- no LoRA for this test
        unload_models=True,
    )
    rendered = res["manifest"]
    preview = Path(rendered["preview_video_path"])
    master = Path(rendered["master_video_path"])
    print(f"[ltx25] preview -> {preview}", flush=True)
    print(f"[ltx25] master  -> {master}", flush=True)

    for vid in (preview, master):
        info = probe_media_info(vid)
        has_audio = _has_audio(vid)
        print(f"[verify] {vid.name}: {info} has_audio={has_audio}", flush=True)
        assert vid.stat().st_size > 10_000, f"{vid} too small"
        assert info["width"] == 1280 and info["height"] == 720, f"unexpected size {info}"
        assert has_audio, f"missing audio stream in {vid}"

    print(f"[ltx25] OK in {time.monotonic() - t0:.1f}s. Pod left running for review.", flush=True)
    print("[ltx25] Next: factory_down when finished to stop billing.", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
