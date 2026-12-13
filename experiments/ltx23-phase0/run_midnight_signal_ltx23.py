#!/usr/bin/env python3
"""Generate standardized 1536x1024 Midnight Signal character boards & render dual-mode LTX-2.3 shots."""

from __future__ import annotations

import argparse
import asyncio
import json
import shlex
import shutil
import sys
import tempfile
import time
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

from comfy_factory_mcp.cloud_providers import (  # noqa: E402
    CloudProviderError,
    RunPodProvider,
    VastAIProvider,
)
from comfy_factory_mcp.comfy_client import ComfyUIClient  # noqa: E402
from comfy_factory_mcp.config import FactorySettings  # noqa: E402
from comfy_factory_mcp.ssh_tunnel import SSHTunnelManager  # noqa: E402

from character_board import (  # noqa: E402
    build_dual_ltx23_workflow,
    build_flux_panel_workflow,
    composite_character_board,
    resolve_character_inputs,
)
from run_phase0 import (  # noqa: E402
    DEFAULT_IMAGE,
    LTX23VastProvider,
    _download_comfy_output,
    _extract_video_output,
    _read_ssh_public_key,
    comfy_upload,
    verify_workflow_nodes,
    wait_for_ltx23_comfy,
)

MS_ROOT = Path("~/ComfyFactory/outputs/midnight_signal").expanduser()
OUT_DIR = Path("~/ComfyFactory/outputs/ltx23_phase0/midnight_signal").expanduser()
DEFAULT_D_LESTON_REF_DIR = MS_ROOT / "references" / "characters" / "char_d_leston"
DEFAULT_D_LESTON_DATASET_DIR = Path("~/ComfyFactory/datasets/D_Leston").expanduser()
DEFAULT_ZURI_REF_DIR = MS_ROOT / "references" / "characters" / "char_zuri_vance"


def _extract_saveimage_output(history: dict[str, Any], node_id: str) -> tuple[str, str]:
    outputs = history.get("outputs") or {}
    images = (outputs.get(node_id) or {}).get("images") or []
    if not images:
        raise RuntimeError(f"No SaveImage output found for node {node_id}: {outputs}")
    first = images[0]
    return str(first["filename"]), str(first.get("subfolder") or "")


async def _download_image_output(
    base_url: str,
    tunnel: SSHTunnelManager,
    remote_filename: str,
    remote_subfolder: str,
    local_dest: Path,
) -> Path:
    local_dest.parent.mkdir(parents=True, exist_ok=True)
    rel = f"{remote_subfolder}/{remote_filename}" if remote_subfolder else remote_filename
    remote_path = f"/opt/ComfyUI/output/{rel}"
    if remote_path.startswith("/opt/ComfyUI/output/scratch/"):
        await tunnel.rsync_download(remote_path, local_dest)
        return local_dest
    params = {"filename": remote_filename, "subfolder": remote_subfolder, "type": "output"}
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.get(f"{base_url}/view", params=params)
        resp.raise_for_status()
        local_dest.write_bytes(resp.content)
    return local_dest


async def generate_and_save_character_board(
    *,
    char_key: str,
    subject_desc: str,
    wardrobe_desc: str,
    hair_back_desc: str,
    source_photo: Path,
    dest_board_path: Path,
    extra_mirror_paths: list[Path],
    flux_lora_local: Path | None,
    flux_template: dict[str, Any],
    comfy: ComfyUIClient,
    tunnel: SSHTunnelManager,
    base_url: str,
    run_id: str,
    work_dir: Path,
) -> Path:
    """Generate 4 white-studio turnaround panels with FLUX.1-Kontext and composite 1536x1024 character_board.jpg."""
    sub = f"scratch/{run_id}"
    remote_source = await comfy_upload(
        base_url, tunnel, source_photo, sub, remote_name=f"{char_key}_source.png"
    )

    flux_lora_rel: str | None = None
    if flux_lora_local is not None and flux_lora_local.is_file():
        remote_lora_dir = f"/dev/shm/factory_scratch/active_loras/{run_id}"
        await tunnel.rsync_upload(flux_lora_local, remote_lora_dir)
        flux_lora_rel = f"scratch/{run_id}/{flux_lora_local.name}"
        print(f"[charboard] Uploaded FLUX LoRA for {char_key}: {flux_lora_rel}", flush=True)

    panel_specs = [
        (
            "panel1_face",
            (768, 1024),
            (
                f"Tight close-up headshot portrait from chest-up ONLY of the exact same {subject_desc}, "
                f"upper shoulders and collar of {wardrobe_desc} visible at the bottom edge. Face fills the "
                f"center of frame; NO waist, NO legs, NO lower body. Solid pure uniform white #FFFFFF "
                f"cyclorama background, soft neutral studio lighting, no text, no border."
            ),
            1101,
        ),
        (
            "panel2_front",
            (512, 1024),
            (
                f"Full-length fashion studio photography turnaround: tall slender adult {subject_desc} with "
                f"realistic 1-to-8 adult human head-to-body proportions (normal adult head size, long legs), "
                f"standing straight facing forward head-to-toe in neutral A-pose, wearing {wardrobe_desc}. "
                f"Top of head to leather boots completely inside frame on solid pure uniform white #FFFFFF "
                f"background, even soft studio light, no border, no text."
            ),
            1202,
        ),
        (
            "panel3_side",
            (512, 1024),
            (
                f"Full-length fashion studio photography turnaround: 90-degree RIGHT SIDE PROFILE view of "
                f"the exact same tall adult person from the reference image (identical realistic 1-to-8 adult "
                f"proportions, head size, hair, coat length, trousers, and boots: {wardrobe_desc}), standing "
                f"upright looking right, head-to-toe on solid pure uniform white #FFFFFF background, no border, no text."
            ),
            1303,
        ),
        (
            "panel4_back",
            (512, 1024),
            (
                f"Full-length fashion studio photography turnaround: BACK view facing completely away from "
                f"camera of the exact same tall adult person (realistic 1-to-8 adult proportions), showing the "
                f"back of {hair_back_desc} and the back of the exact identical {wardrobe_desc}, head-to-toe "
                f"on solid pure uniform white #FFFFFF background, no border, no text."
            ),
            1404,
        ),
    ]

    local_panels: dict[str, Path] = {}
    remote_panels: dict[str, str] = {}

    for pname, (pw, ph), prompt, seed in panel_specs:
        if pname in ("panel1_face", "panel2_front"):
            ref_to_use = remote_source
        else:
            ref_to_use = remote_panels["panel2_front"]

        print(f"[charboard] Generating {char_key}/{pname} ({pw}x{ph})...", flush=True)
        wf = build_flux_panel_workflow(
            flux_template,
            ref_image=ref_to_use,
            prompt=prompt,
            prefix=f"scratch/{run_id}/{char_key}_{pname}",
            seed=seed,
            flux_lora_rel=flux_lora_rel,
            lora_strength=0.70,
            width=pw,
            height=ph,
            guidance=2.8,
        )
        t0 = time.monotonic()
        hist = await asyncio.wait_for(comfy.queue_and_wait(wf), timeout=420.0)
        fname, fsub = _extract_saveimage_output(hist, "14")
        local_p = work_dir / f"{char_key}_{pname}.png"
        await _download_image_output(base_url, tunnel, fname, fsub, local_p)
        local_panels[pname] = local_p
        remote_panels[pname] = await comfy_upload(
            base_url, tunnel, local_p, sub, remote_name=f"{char_key}_{pname}.png"
        )
        print(f"[charboard] {char_key}/{pname} done in {time.monotonic() - t0:.1f}s", flush=True)

    panel_list = [
        local_panels["panel1_face"],
        local_panels["panel2_front"],
        local_panels["panel3_side"],
        local_panels["panel4_back"],
    ]
    composite_character_board(panel_list, dest_board_path)
    for mirror in extra_mirror_paths:
        mirror.parent.mkdir(parents=True, exist_ok=True)
        if mirror.resolve() != dest_board_path.resolve():
            shutil.copy2(dest_board_path, mirror)
    print(f"[charboard] Saved 1536x1024 board -> {dest_board_path}", flush=True)
    return dest_board_path


async def _upload_extra_lora(
    local_lora: Path,
    tunnel: SSHTunnelManager,
    run_id: str,
) -> str:
    base = (await tunnel.run_remote("readlink -f /opt/ComfyUI/models/loras/scratch 2>/dev/null || true")).strip()
    if not base.startswith(("/dev/shm/factory_scratch", "/tmp/factory_scratch")):
        base = "/tmp/factory_scratch/active_loras"
    remote_dir = f"{base}/{run_id}"
    await tunnel.rsync_upload(local_lora, remote_dir)
    return f"scratch/{run_id}/{local_lora.name}"


async def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    settings = FactorySettings()
    if args.output_subdir:
        out_dir = Path(f"~/ComfyFactory/outputs/ltx23_phase0/{args.output_subdir}").expanduser()
    elif args.leinad and args.lora:
        out_dir = Path("~/ComfyFactory/outputs/ltx23_phase0/midnight_signal_leinad_lora").expanduser()
    elif args.leinad:
        out_dir = Path("~/ComfyFactory/outputs/ltx23_phase0/midnight_signal_leinad").expanduser()
    else:
        out_dir = OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "panels_tmp"
    work_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"ms_ltx23_{uuid.uuid4().hex[:8]}"

    d_ref_dir = Path(args.d_leston_ref_dir).expanduser().resolve()
    d_dataset_dir = (
        Path("~/ComfyFactory/datasets/Leinad").expanduser().resolve()
        if args.leinad
        else Path(args.d_leston_dataset_dir).expanduser().resolve()
    )
    z_ref_dir = Path(args.zuri_ref_dir).expanduser().resolve()

    if args.leinad:
        d_source = d_dataset_dir / "IMG_0717_closeup_1024.jpg"
        d_flux_lora = None
    else:
        d_source = (d_ref_dir / "master_portrait.png") if (d_ref_dir / "master_portrait.png").exists() else MS_ROOT / "characters" / "char_d_leston" / "master_portrait.png"
        d_flux_lora_cand = Path("~/ComfyFactory/loras/D_Leston/D_Leston_flux.safetensors").expanduser()
        d_flux_lora = d_flux_lora_cand if d_flux_lora_cand.is_file() else None
    z_source = (z_ref_dir / "master_portrait.png") if (z_ref_dir / "master_portrait.png").exists() else MS_ROOT / "characters" / "char_zuri_vance" / "master_portrait.png"
    for p in (d_source, z_source):
        if not p.exists():
            raise FileNotFoundError(f"Missing Midnight Signal character portrait: {p}")

    flux_template = json.loads((PHASE0_DIR / "workflows" / "flux_kontext_panel_api.json").read_text(encoding="utf-8"))
    dual_template = json.loads((PHASE0_DIR / "workflows" / "ltx23_dual_character_2stage_api.json").read_text(encoding="utf-8"))
    charboard_manifest = (PHASE0_DIR / "ltx23_charboard_manifest.json").read_text(encoding="utf-8")

    provider: VastAIProvider | RunPodProvider | None = None
    provider_name = ""
    pod_id = args.pod_id or ""
    ssh_host = args.ssh_host or ""
    ssh_port = int(args.ssh_port or 0)
    price_hr = 0.0
    gpu_name = "reused-pod"
    tunnel: SSHTunnelManager | None = None
    tunnel_pid: int | None = None

    try:
        if not (pod_id and ssh_host and ssh_port):
            ssh_pub = _read_ssh_public_key(settings)
            vast_key = settings.resolved_vast_api_key()
            runpod_key = settings.runpod_api_key.strip()
            order = ["vastai", "runpod"] if args.provider == "auto" else [args.provider]
            last_err: Exception | None = None
            for cand in order:
                try:
                    if cand == "vastai" and vast_key:
                        prov = LTX23VastProvider(
                            vast_key,
                            ghcr_username=settings.ghcr_username,
                            ghcr_token=settings.ghcr_token,
                            disk_gb=args.disk_gb,
                        )
                        offer = await prov.find_best_gpu(
                            gpu_filter=args.gpu_filter,
                            max_price_hr=args.max_price,
                            min_vram_gb=args.min_vram,
                            disk_gb=args.disk_gb,
                        )
                        price_hr = float(offer["effective_price"])
                        gpu_name = str(offer["displayName"])
                        print(f"[midnight] Provisioning Vast.ai offer {offer['id']} ({gpu_name}, ${price_hr:.4f}/hr)...", flush=True)
                        pod = await prov.provision_pod(
                            gpu_id=offer["id"],
                            image_name=args.image,
                            ssh_public_key=ssh_pub,
                            hf_token=settings.hf_token,
                            name=f"nw-{run_id}",
                        )
                        pod_id = str(pod["id"])
                        provider = prov
                        provider_name = "vastai"
                        ssh_host, ssh_port = await prov.wait_for_ssh_endpoint(pod_id, timeout_sec=420.0)
                        break
                    if cand == "runpod" and runpod_key:
                        prov_rp = RunPodProvider(runpod_key)
                        gpu = await prov_rp.find_best_gpu(
                            gpu_filter=args.gpu_filter,
                            max_price_hr=max(args.max_price, 1.69),
                            min_vram_gb=args.min_vram,
                        )
                        price_hr = float(gpu["effective_price"])
                        gpu_name = str(gpu["displayName"])
                        print(f"[midnight] Provisioning Runpod GPU {gpu['id']} ({gpu_name}, ${price_hr:.4f}/hr)...", flush=True)
                        pod = await prov_rp.provision_pod(
                            gpu_id=gpu["id"],
                            image_name=args.image,
                            ssh_public_key=ssh_pub,
                            hf_token=settings.hf_token,
                            registry_auth_id=settings.runpod_registry_auth_id,
                            name=f"nw-{run_id}",
                        )
                        pod_id = str(pod["id"])
                        provider = prov_rp
                        provider_name = "runpod"
                        ssh_host, ssh_port = await prov_rp.wait_for_ssh_endpoint(pod_id, timeout_sec=600.0)
                        break
                except Exception as exc:  # noqa: BLE001
                    last_err = exc
                    print(f"[midnight] Provider {cand} unavailable: {exc}", flush=True)
                    if pod_id and provider is not None:
                        await provider.terminate_pod(pod_id)
                        pod_id = ""
            if not pod_id or not ssh_host:
                raise RuntimeError(f"Failed to provision GPU pod: {last_err}")

        tunnel = SSHTunnelManager(
            ssh_host=ssh_host,
            ssh_port=ssh_port,
            ssh_key_path=settings.resolved_ssh_key(),
            local_port=settings.comfy_local_port,
        )
        await wait_for_ltx23_comfy(tunnel, timeout_sec=1800.0)

        # Extend pod model manifest cleanly with Best_FaceID_CharacterSheet_v1.0_LoRA + FLUX.1-Kontext FP8 weights
        if args.pod_id:
            has_charsheet = (
                await tunnel.run_remote(
                    "test -f /opt/ComfyUI/models/loras/Best_FaceID_CharacterSheet_v1.0_LoRA.safetensors && echo READY || echo MISSING"
                )
            ).strip()
        else:
            has_charsheet = "MISSING"
        if has_charsheet != "READY":
            print("[midnight] Pulling CharacterSheet LoRA + FLUX Kontext weights onto pod...", flush=True)
            await tunnel.run_remote(
                f"cat > /opt/ltx23_models_manifest.json <<'JSON'\n{charboard_manifest}\nJSON\n"
                "PATH=/opt/venv/bin:/root/.local/bin:$PATH /opt/bootstrap_ltx23.sh"
            )
            print("[midnight] Extended weights bootstrapped & linked into ComfyUI.", flush=True)
        else:
            print("[midnight] Reusing warm pod with pre-bootstrapped CharacterSheet + LTX-2.3 weights.", flush=True)
            await tunnel.run_remote(
                "mkdir -p /dev/shm/factory_scratch/active_loras /dev/shm/factory_scratch/temp_renders "
                "&& chmod 700 /dev/shm/factory_scratch/active_loras /dev/shm/factory_scratch/temp_renders"
            )

        tunnel_pid = tunnel.start_tunnel()
        base_url = f"http://127.0.0.1:{settings.comfy_local_port}"
        stats = await tunnel.wait_for_comfyui(timeout_sec=60.0)
        print(f"[midnight] Tunnel active (PID {tunnel_pid}); devices={stats.get('devices')}", flush=True)

        await verify_workflow_nodes(
            base_url,
            {"flux_panel": flux_template, "ltx23_dual": dual_template},
        )
        comfy = ComfyUIClient(PHASE0_DIR / "workflows", base_url=base_url)

        results: dict[str, Any] = {
            "run_id": run_id,
            "provider": provider_name,
            "pod_id": pod_id,
            "gpu_name": gpu_name,
            "price_hr": price_hr,
            "character_boards": {},
            "shots": {},
        }

        try:
            # --- Stage 1: Generate & Save Standardized 1536x1024 Character Boards ---
            d_board_path = (d_dataset_dir / "character_board.jpg") if args.leinad else (d_ref_dir / "character_board.jpg")
            z_board_path = z_ref_dir / "character_board.jpg"
            d_char_key = "char_leinad" if args.leinad else "char_d_leston"
            d_subject_desc = (
                "man in his late 30s with neat cornrow braids, closely faded sides, and a salt-and-pepper beard, intense focused dark eyes"
                if args.leinad
                else (
                    "Hispanic Mediterranean man in his late 30s with loose dark wavy hair with silver "
                    "strands and closely faded sides, salt-and-pepper beard, intense dark eyes"
                )
            )
            d_hair_back_desc = (
                "neat cornrow braids extending cleanly to a tapered nape"
                if args.leinad
                else "dark wavy collar-length hair with subtle silver strands and tapered nape"
            )
            d_extra_mirrors = (
                [d_ref_dir / "character_board_leinad.jpg"]
                if args.leinad
                else [
                    d_dataset_dir / "character_board.jpg",
                    MS_ROOT / "characters" / "char_d_leston" / "character_board.jpg",
                ]
            )

            if args.force_boards or not d_board_path.exists():
                t_b0 = time.monotonic()
                await generate_and_save_character_board(
                    char_key=d_char_key,
                    subject_desc=d_subject_desc,
                    wardrobe_desc=(
                        "charcoal grey tailored wool trench coat unbuttoned over a matte black turtleneck "
                        "sweater, matte-black studio headphones resting around his neck, tailored dark charcoal "
                        "trousers, polished black leather boots"
                    ),
                    hair_back_desc=d_hair_back_desc,
                    source_photo=d_source,
                    dest_board_path=d_board_path,
                    extra_mirror_paths=d_extra_mirrors,
                    flux_lora_local=d_flux_lora,
                    flux_template=flux_template,
                    comfy=comfy,
                    tunnel=tunnel,
                    base_url=base_url,
                    run_id=run_id,
                    work_dir=work_dir,
                )
                results["character_boards"][d_char_key] = {
                    "board_path": str(d_board_path),
                    "mirrors": [str(m) for m in d_extra_mirrors],
                    "gen_sec": round(time.monotonic() - t_b0, 2),
                }
            else:
                for m in d_extra_mirrors:
                    m.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(d_board_path, m)
                results["character_boards"][d_char_key] = {"board_path": str(d_board_path), "cached": True}

            if args.force_boards or not z_board_path.exists():
                t_b1 = time.monotonic()
                await generate_and_save_character_board(
                    char_key="char_zuri_vance",
                    subject_desc=(
                        "East African woman in her early 30s with a sculpted high braided updo woven with subtle "
                        "copper thread, high cheekbones, and calm piercing dark eyes"
                    ),
                    wardrobe_desc=(
                        "tailored ochre-gold leather field jacket over a crisp ivory silk collared shirt, "
                        "sleek dark tailored trousers, dark brown leather ankle boots"
                    ),
                    hair_back_desc="sculpted high braided updo and hanging dark braids woven with subtle copper thread",
                    source_photo=z_source,
                    dest_board_path=z_board_path,
                    extra_mirror_paths=[
                        MS_ROOT / "characters" / "char_zuri_vance" / "character_board.jpg",
                    ],
                    flux_lora_local=None,
                    flux_template=flux_template,
                    comfy=comfy,
                    tunnel=tunnel,
                    base_url=base_url,
                    run_id=run_id,
                    work_dir=work_dir,
                )
                results["character_boards"]["char_zuri_vance"] = {
                    "board_path": str(z_board_path),
                    "mirrors": [str(MS_ROOT / "characters" / "char_zuri_vance" / "character_board.jpg")],
                    "gen_sec": round(time.monotonic() - t_b1, 2),
                }
            else:
                shutil.copy2(z_board_path, MS_ROOT / "characters" / "char_zuri_vance" / "character_board.jpg")
                results["character_boards"]["char_zuri_vance"] = {"board_path": str(z_board_path), "cached": True}

            # Evict FLUX.1-Kontext + T5 completely from VRAM before running LTX-2.3
            print("[midnight] Evicting FLUX Kontext + T5 from VRAM (double flush) before LTX-2.3...", flush=True)
            await comfy.free_vram(unload_models=True, free_memory=True)
            await asyncio.sleep(2.0)
            await comfy.free_vram(unload_models=True, free_memory=True)

            # --- Stage 2: Resolve Dual-Mode Character Routing & Render Midnight Signal Shots ---
            d_routing = resolve_character_inputs(ref_dir=d_dataset_dir, lora_path=args.lora)
            z_routing = resolve_character_inputs(ref_dir=z_ref_dir, lora_path=None)

            sub = f"scratch/{run_id}"
            remote_d_board = await comfy_upload(
                base_url, tunnel, d_routing.board_path or d_board_path, sub, remote_name="d_leston_board.jpg"
            )
            remote_z_board = await comfy_upload(
                base_url, tunnel, z_routing.board_path or z_board_path, sub, remote_name="zuri_board.jpg"
            )
            remote_lora_rel = (
                await _upload_extra_lora(d_routing.lora_path, tunnel, run_id)
                if d_routing.lora_path is not None
                else None
            )

            # Quick 9-frame warmup pass to measure LTX-2.3 cold load cleanly (skip when reusing a warm pod)
            if not args.pod_id:
                print("[midnight] Running 9-frame LTX-2.3 warmup...", flush=True)
                warmup_wf = build_dual_ltx23_workflow(
                    dual_template,
                    mode=d_routing.mode,
                    prompt="ref_t2v: Man in charcoal trench coat on wet night street, close-up, 35mm film.",
                    prefix=f"scratch/{run_id}/warmup",
                    ref_image=remote_d_board,
                    character_lora_rel=remote_lora_rel,
                    width_stage1=256,
                    height_stage1=256,
                    length=9,
                )
                t_w0 = time.monotonic()
                await asyncio.wait_for(comfy.queue_and_wait(warmup_wf), timeout=900.0)
                results["ltx23_warmup_cold_sec"] = round(time.monotonic() - t_w0, 2)
                print(f"[midnight] LTX-2.3 warmup complete in {results['ltx23_warmup_cold_sec']}s", flush=True)
                await comfy.free_vram(unload_models=False, free_memory=True)

            d_actor_desc = (
                "leinad, a man in his late 30s with neat cornrow braids, faded sides, and a salt-and-pepper beard, "
                "intense focused dark eyes, wearing his charcoal wool trench coat over a matte black turtleneck, "
                "dark trousers, black leather boots, and matte-black studio headphones around his neck"
                if args.leinad
                else (
                    "A Hispanic Mediterranean man in his late 30s with loose dark wavy hair with "
                    "silver strands, salt-and-pepper beard, wearing his charcoal wool trench coat over a matte "
                    "black turtleneck, dark trousers, black leather boots, and matte-black studio headphones "
                    "around his neck"
                )
            )
            z_actor_desc = (
                "An East African woman in her early 30s with a sculpted high braided updo woven "
                "with subtle copper thread, high cheekbones, and calm piercing dark eyes, wearing her "
                "tailored ochre-gold leather field jacket over an ivory silk shirt and dark trousers"
            )
            tag = "leinad" if args.leinad else "d_leston"

            core_shots = [
                (
                    f"s01_sh03_{tag}_wide_charsheet",
                    d_routing.mode,
                    remote_d_board,
                    remote_lora_rel,
                    (
                        f"ref_t2v: {d_actor_desc}, carrying a small glowing amber brass transceiver in his right hand. "
                        "Smooth lateral Steadicam tracking medium-wide shot at night as he walks decisively across "
                        "a rain-slicked urban plaza drifting with mist toward an illuminated modernist glass "
                        "transit atrium, his trench coat flowing naturally with his stride. Sound of wet footsteps "
                        "on stone, soft night rain, and a rising warm analog synth bass note."
                    ),
                    1045,
                    out_dir / f"s01_sh03_{tag}.mp4",
                ),
                (
                    "s02_sh01_zuri_atrium_3quarter_charsheet",
                    z_routing.mode,
                    remote_z_board,
                    None,
                    (
                        f"ref_t2v: {z_actor_desc}. "
                        "Medium close-up inside a modernist glass transit atrium at night illuminated by warm "
                        "3200K tungsten light and rain-streaked glass panels behind her. Slow poised camera push-in "
                        "as she turns smoothly into a clear 3/4 view holding a copper-bound ledger, maintaining "
                        "eye contact toward camera as she speaks calmly in resonant English: "
                        '"You followed the carrier wave all the way through the storm." '
                        "Subtle interior glass atrium reverb and distant rain."
                    ),
                    2043,
                    out_dir / "s02_sh01_zuri.mp4",
                ),
                (
                    f"s01_sh02_{tag}_closeup_charsheet",
                    d_routing.mode,
                    remote_d_board,
                    remote_lora_rel,
                    (
                        f"ref_t2v: {d_actor_desc}. "
                        "Tight 35mm anamorphic close-up on a dark rain-blurred overpass at midnight with bokeh "
                        "lights behind him. He raises a vintage brass transceiver glowing with warm 2700K amber light "
                        "near his chin, turns the frequency dial, narrows his eyes with recognition, and speaks "
                        'quietly in intense Spanish: "Ahí está. Pulso analógico puro a trescientos metros." '
                        "Warm analog vacuum-tube hum and soft rain."
                    ),
                    1042,
                    out_dir / f"s01_sh02_{tag}.mp4",
                ),
            ]
            extra_shots = [
                (
                    f"s01_sh01_{tag}_overpass_intro",
                    d_routing.mode,
                    remote_d_board,
                    remote_lora_rel,
                    (
                        f"ref_t2v: {d_actor_desc}. "
                        "Slow cinematic dolly push-in on a rain-slicked concrete pedestrian overpass at midnight; "
                        "fine rain falls past the lens as he looks down at a glowing amber brass transceiver in his "
                        "hands, breath visible in cool night air while distant city traffic bokeh streaks behind him. "
                        "Soft midnight rain and low analog hum."
                    ),
                    1041,
                    out_dir / f"s01_sh01_{tag}.mp4",
                ),
                (
                    f"s02_sh02_{tag}_atrium_dialogue",
                    d_routing.mode,
                    remote_d_board,
                    remote_lora_rel,
                    (
                        f"ref_t2v: {d_actor_desc}. "
                        "Subtle camera arc inside a warm tungsten-lit glass transit atrium at night. He lowers "
                        "the brass transceiver slightly, rain-beaded charcoal trench coat catching the amber light, "
                        "and speaks earnestly toward Zuri across the room. Warm glass atrium room tone."
                    ),
                    2044,
                    out_dir / f"s02_sh02_{tag}.mp4",
                ),
                (
                    "s02_sh03_zuri_tape_reel",
                    z_routing.mode,
                    remote_z_board,
                    None,
                    (
                        f"ref_t2v: {z_actor_desc}. "
                        "Slow camera push-in inside the warm glass transit atrium as she extends a translucent "
                        "amber magnetic tape reel forward; warm tungsten light refracts through the amber reel onto "
                        "her ochre-gold leather jacket as she speaks calmly. Subtle atrium reverb and soft tape click."
                    ),
                    2045,
                    out_dir / "s02_sh03_zuri.mp4",
                ),
                (
                    f"s03_sh01_{tag}_tape_spin",
                    d_routing.mode,
                    remote_d_board,
                    remote_lora_rel,
                    (
                        f"ref_t2v: {d_actor_desc}. "
                        "Slow low-angle hero push-in at dawn under a geodesic glass dome. He presses the brass "
                        "transport switch; a translucent amber magnetic tape reel begins to spin smoothly, casting "
                        "warm golden reflections across his hands and face as he looks up with calm self-mastery. "
                        "Warm analog tape whir and rising dawn synth chord."
                    ),
                    3041,
                    out_dir / f"s03_sh01_{tag}.mp4",
                ),
                (
                    "s03_sh02_zuri_dawn",
                    z_routing.mode,
                    remote_z_board,
                    None,
                    (
                        f"ref_t2v: {z_actor_desc}. "
                        "Gentle camera arc right as golden sunrise flares softly through a geodesic glass dome "
                        "and the amber tape reel spins in the foreground; she looks out over the waking city with "
                        "a quiet, resolute smile. Warm dawn ambient synth swell."
                    ),
                    3042,
                    out_dir / "s03_sh02_zuri.mp4",
                ),
            ]
            shots = (
                [extra_shots[0], core_shots[2], core_shots[0], core_shots[1], extra_shots[1], extra_shots[2], extra_shots[3], extra_shots[4]]
                if args.all_shots
                else core_shots
            )
            if args.shot_filter:
                shots = [s for s in shots if args.shot_filter in s[0]]
                if not shots:
                    raise ValueError(f"No shots matched --shot-filter={args.shot_filter!r}")

            for sname, smode, sref, slora, sprompt, sseed, local_mp4 in shots:
                effective_mode = args.mode_override or smode
                effective_prompt = sprompt
                if effective_mode in ("lora", "i2v_lora") and effective_prompt.startswith("ref_t2v: "):
                    effective_prompt = effective_prompt[len("ref_t2v: "):]
                if args.leinad and effective_mode in ("lora", "i2v_lora"):
                    leinad_clean_desc = (
                        "leinad, wearing a charcoal wool trench coat over a matte black turtleneck, "
                        "dark trousers, black leather boots, and matte-black studio headphones resting around his neck"
                    )
                    effective_prompt = effective_prompt.replace(d_actor_desc, leinad_clean_desc)
                print(
                    f"[midnight] Rendering {sname} (mode={effective_mode}, lora_strength={args.lora_strength})...",
                    flush=True,
                )
                swf = build_dual_ltx23_workflow(
                    dual_template,
                    mode=effective_mode,
                    prompt=effective_prompt,
                    prefix=f"scratch/{run_id}/{sname}",
                    ref_image=sref,
                    character_lora_rel=slora,
                    lora_strength=args.lora_strength,
                    seed_stage1=sseed,
                    seed_stage2=42,
                    trim_frames=1,
                    dev_25step=args.dev_25step,
                )
                t0 = time.monotonic()
                hist = await asyncio.wait_for(comfy.queue_and_wait(swf), timeout=900.0)
                gpu_sec = round(time.monotonic() - t0, 2)
                r_file, r_sub = _extract_video_output(hist, "38")
                t_dl = time.monotonic()
                await _download_comfy_output(base_url, tunnel, r_file, r_sub, local_mp4)
                dl_sec = round(time.monotonic() - t_dl, 2)
                est_cost = round((gpu_sec / 3600.0) * price_hr, 4) if price_hr else 0.0
                results["shots"][sname] = {
                    "mode": effective_mode,
                    "lora_strength": args.lora_strength if slora else None,
                    "gpu_sec": gpu_sec,
                    "download_sec": dl_sec,
                    "est_gpu_cost_usd": est_cost,
                    "local_mp4": str(local_mp4),
                    "size_mb": round(local_mp4.stat().st_size / 1e6, 2),
                }
                print(
                    f"[midnight] {sname} done: gpu={gpu_sec}s cost=${est_cost:.4f} -> {local_mp4}",
                    flush=True,
                )
                await comfy.free_vram(unload_models=False, free_memory=True)

        except Exception:
            try:
                comfy_tail = await tunnel.run_remote("tail -n 45 /tmp/comfyui.log 2>/dev/null || true")
                if comfy_tail.strip():
                    print(f"[midnight] Remote /tmp/comfyui.log tail:\n{comfy_tail.strip()}", flush=True)
            except Exception as log_exc:  # noqa: BLE001
                print(f"[midnight] Could not fetch /tmp/comfyui.log: {log_exc}", flush=True)
            raise

        shutil.rmtree(work_dir, ignore_errors=True)
        out_json = out_dir / "midnight_signal_ltx23_results.json"
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[midnight] Saved results -> {out_json}", flush=True)
        return results
    finally:
        if tunnel is not None:
            for remote_dir in (
                f"/opt/ComfyUI/output/scratch/{run_id}/",
                f"/opt/ComfyUI/input/scratch/{run_id}/",
                f"/dev/shm/factory_scratch/active_loras/{run_id}/",
            ):
                try:
                    await tunnel.purge_remote(remote_dir)
                except Exception as exc:  # noqa: BLE001
                    print(f"[midnight] WARN scratch purge {remote_dir}: {exc}", flush=True)
            tunnel.stop_tunnel(tunnel_pid)
        if pod_id and provider is not None and not args.keep_warm:
            print(f"[midnight] Tearing down {provider_name} pod {pod_id}...", flush=True)
            await provider.terminate_pod(pod_id)
            print(f"[midnight] Pod {pod_id} terminated.", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate Midnight Signal character boards & render dual-mode LTX-2.3 shots.")
    p.add_argument("--provider", choices=("auto", "vastai", "runpod"), default="runpod")
    p.add_argument("--image", default=DEFAULT_IMAGE)
    p.add_argument("--gpu-filter", default="L40S|RTX 6000Ada|RTX 6000 Ada|RTX PRO 6000")
    p.add_argument("--max-price", type=float, default=1.69)
    p.add_argument("--min-vram", type=int, default=48)
    p.add_argument("--disk-gb", type=int, default=160)
    p.add_argument("--d-leston-ref-dir", default=str(DEFAULT_D_LESTON_REF_DIR))
    p.add_argument("--d-leston-dataset-dir", default=str(DEFAULT_D_LESTON_DATASET_DIR))
    p.add_argument("--zuri-ref-dir", default=str(DEFAULT_ZURI_REF_DIR))
    p.add_argument("--lora", default=None, help="Optional LTX-2.3 LoRA file or folder to test LoRA/hybrid routing")
    p.add_argument("--leinad", action="store_true", help="Use /Users/leston/ComfyFactory/datasets/Leinad in place of D_Leston")
    p.add_argument("--all-shots", action="store_true", help="Render all 8 Midnight Signal shots instead of 3 test shots")
    p.add_argument("--shot-filter", default="", help="Optional substring filter on shot name (e.g. s01_sh02)")
    p.add_argument("--mode-override", choices=("", "character_board", "portrait", "lora", "hybrid", "i2v_lora"), default="")
    p.add_argument("--lora-strength", type=float, default=0.85)
    p.add_argument("--dev-25step", action="store_true", help="Use full 25-step dev schedule (CFG 3.0) with distilled LoRA bypassed")
    p.add_argument("--output-subdir", default="", help="Optional output folder name under ~/ComfyFactory/outputs/ltx23_phase0/")
    p.add_argument("--force-boards", action="store_true")
    p.add_argument("--pod-id", default="")
    p.add_argument("--ssh-host", default="")
    p.add_argument("--ssh-port", type=int, default=0)
    p.add_argument("--keep-warm", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(run_pipeline(parse_args()))
