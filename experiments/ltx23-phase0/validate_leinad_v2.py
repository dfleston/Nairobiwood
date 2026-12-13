#!/usr/bin/env python3
"""Single-session L40S validation matrix for v2 Leinad character board (out-of-folder) & LoRA v2."""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

PHASE0_DIR = Path(__file__).resolve().parent
REPO_ROOT = PHASE0_DIR.parents[1]
MCP_SRC = REPO_ROOT / "mcp-server" / "src"
for p in (str(PHASE0_DIR), str(MCP_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from comfy_factory_mcp.cloud_providers import CloudProviderError, RunPodProvider  # noqa: E402
from comfy_factory_mcp.comfy_client import ComfyUIClient  # noqa: E402
from comfy_factory_mcp.config import FactorySettings  # noqa: E402
from comfy_factory_mcp.ssh_tunnel import SSHTunnelManager  # noqa: E402

from character_board import (  # noqa: E402
    build_dual_ltx23_workflow,
    build_flux_panel_workflow,
    composite_character_board,
)
from run_midnight_signal_ltx23 import (  # noqa: E402
    _download_image_output,
    _extract_saveimage_output,
    _upload_extra_lora,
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

DEFAULT_OUT_DIR = Path("~/ComfyFactory/outputs/ltx23_phase0/leinad_v2_validation").expanduser()
DEFAULT_CURATED_DIR = Path("~/ComfyFactory/datasets/Leinad_v2_curated").expanduser()
DEFAULT_REF_PORTRAIT = DEFAULT_CURATED_DIR / "IMG_0718_closeup_1024.jpg"


def _fit_on_white(img: Image.Image, target_size: tuple[int, int]) -> Image.Image:
    tw, th = target_size
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    scale = min(tw / rgb.width, th / rgb.height)
    nw, nh = max(1, int(round(rgb.width * scale))), max(1, int(round(rgb.height * scale)))
    resized = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (tw, th), (255, 255, 255))
    canvas.paste(resized, ((tw - nw) // 2, (th - nh) // 2))
    return canvas


def build_side_by_side_composite(
    left_path: Path,
    right_path: Path,
    dest_path: Path,
    *,
    slot_size: tuple[int, int] = (512, 512),
) -> Path:
    """Place two reference photos side-by-side on a white canvas for multi-angle FLUX Kontext conditioning."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    sw, sh = slot_size
    canvas = Image.new("RGB", (sw * 2, sh), (255, 255, 255))
    with Image.open(left_path) as im_l, Image.open(right_path) as im_r:
        canvas.paste(_fit_on_white(im_l, slot_size), (0, 0))
        canvas.paste(_fit_on_white(im_r, slot_size), (sw, 0))
    canvas.save(dest_path, format="JPEG", quality=95, subsampling=0)
    return dest_path


async def generate_v2_character_board_out_of_folder(
    *,
    curated_dir: Path,
    dest_board_path: Path,
    work_dir: Path,
    flux_template: dict[str, Any],
    comfy: ComfyUIClient,
    tunnel: SSHTunnelManager,
    base_url: str,
    sub: str,
) -> Path:
    """Build 1536x1024 character_board_leinad_v2.jpg strictly outside dataset folders."""
    # Assert destination is NEVER inside datasets/Leinad*
    for part in dest_board_path.resolve().parts:
        if part.lower().startswith("leinad") and "datasets" in [p.lower() for p in dest_board_path.resolve().parts]:
            raise ValueError(f"Refusing to write character board inside dataset tree: {dest_board_path}")

    work_dir.mkdir(parents=True, exist_ok=True)
    frontal_src = curated_dir / "IMG_0717_closeup_1024.jpg"
    crown_src = curated_dir / "vid0746_03_3q_calm.jpg"
    profile_src = curated_dir / "vid0746_06_profile_3q.jpg"
    for p in (frontal_src, crown_src, profile_src):
        if not p.is_file():
            raise FileNotFoundError(f"Missing curated board reference: {p}")

    # 1024x512 frontal + bare-crown composite for panel1_face and panel2_front
    frontal_crown_ref = build_side_by_side_composite(
        frontal_src,
        crown_src,
        work_dir / "frontal_crown_ref.jpg",
        slot_size=(512, 512),
    )
    remote_frontal_crown = await comfy_upload(
        base_url, tunnel, frontal_crown_ref, sub, remote_name="v2_frontal_crown_ref.jpg"
    )

    wardrobe_desc = (
        "charcoal grey tailored wool trench coat unbuttoned over a matte black turtleneck sweater, "
        "matte-black studio headphones resting around his neck, tailored dark charcoal trousers, "
        "polished black leather boots"
    )

    p1_prompt = (
        "Tight close-up vertical headshot portrait from upper chest to just above crown ONLY, filling "
        "the frame cleanly from chin/collar to hairline without wide empty margins above the head. "
        "EXACT same man shown across both reference panels: bare head with NO sunglasses anywhere on "
        "his face or top of head, closely faded sides, neat low-profile straight-back cornrow braids "
        "hugging the scalp, trimmed salt-and-pepper beard, intense focused dark eyes, wearing the upper "
        "collar of a charcoal grey tailored wool trench coat over a matte black turtleneck sweater. "
        "NO waist, NO lower body. Solid pure uniform white #FFFFFF cyclorama background, soft neutral "
        "studio lighting, no text, no border."
    )
    p2_prompt = (
        f"Full-length fashion studio photography turnaround: tall slender adult man from the reference "
        f"panels with realistic 1-to-8 adult human head-to-body proportions (normal adult head size, "
        f"long legs), standing straight facing forward head-to-toe in neutral A-pose. Bare head with NO "
        f"sunglasses anywhere on his face or top of head, closely faded sides, neat low-profile "
        f"straight-back cornrow braids, trimmed salt-and-pepper beard, intense focused dark eyes, "
        f"wearing {wardrobe_desc}. Top of head to leather boots completely inside frame on solid pure "
        f"uniform white #FFFFFF background, even soft studio light, no border, no text."
    )

    local_panels: dict[str, Path] = {}
    remote_panels: dict[str, str] = {}
    for pname, ref_img, prompt, seed in (
        ("panel1_face", remote_frontal_crown, p1_prompt, 2101),
        ("panel2_front", remote_frontal_crown, p2_prompt, 2202),
    ):
        print(f"[charboard-v2] Generating {pname} (512x1024)...", flush=True)
        wf = build_flux_panel_workflow(
            flux_template,
            ref_image=ref_img,
            prompt=prompt,
            prefix=f"{sub}/charboard_v2_{pname}",
            seed=seed,
            flux_lora_rel=None,
            width=512,
            height=1024,
            guidance=2.8,
        )
        t0 = time.monotonic()
        hist = await asyncio.wait_for(comfy.queue_and_wait(wf), timeout=420.0)
        fname, fsub = _extract_saveimage_output(hist, "14")
        local_p = work_dir / f"v2_{pname}.png"
        await _download_image_output(base_url, tunnel, fname, fsub, local_p)
        local_panels[pname] = local_p
        remote_panels[pname] = await comfy_upload(
            base_url, tunnel, local_p, sub, remote_name=f"v2_{pname}.png"
        )
        print(f"[charboard-v2] {pname} done in {time.monotonic() - t0:.1f}s", flush=True)

    # Combine generated panel2_front (wardrobe/proportions) + real profile_src (nose/beard/temple/nape braids)
    side_ref = build_side_by_side_composite(
        local_panels["panel2_front"],
        profile_src,
        work_dir / "side_profile_ref.jpg",
        slot_size=(512, 1024),
    )
    remote_side_ref = await comfy_upload(
        base_url, tunnel, side_ref, sub, remote_name="v2_side_profile_ref.jpg"
    )

    p3_prompt = (
        f"Full-length fashion studio photography turnaround: 90-degree RIGHT SIDE PROFILE view of the "
        f"exact same tall adult man matching the wardrobe and 1-to-8 proportions on the left and the "
        f"exact facial profile, nose bridge, trimmed salt-and-pepper beard, faded temple, and short "
        f"nape-length cornrow braid ends shown on the right (bare head, NO sunglasses). Standing upright "
        f"looking right, head-to-toe wearing {wardrobe_desc}, on solid pure uniform white #FFFFFF "
        f"background, no border, no text."
    )
    p4_prompt = (
        f"Full-length fashion studio photography turnaround: BACK view facing completely away from camera "
        f"of the exact same tall adult man from the reference image (realistic 1-to-8 adult proportions), "
        f"showing closely faded sides and short neat straight-back cornrow braids ending cleanly at the "
        f"upper nape ABOVE the coat collar (NO long hanging shoulder-length braids), and the back of the "
        f"exact identical {wardrobe_desc}, head-to-toe on solid pure uniform white #FFFFFF background, no "
        f"border, no text."
    )

    for pname, ref_img, prompt, seed in (
        ("panel3_side", remote_side_ref, p3_prompt, 2303),
        ("panel4_back", remote_panels["panel2_front"], p4_prompt, 2404),
    ):
        print(f"[charboard-v2] Generating {pname} (512x1024)...", flush=True)
        wf = build_flux_panel_workflow(
            flux_template,
            ref_image=ref_img,
            prompt=prompt,
            prefix=f"{sub}/charboard_v2_{pname}",
            seed=seed,
            flux_lora_rel=None,
            width=512,
            height=1024,
            guidance=2.8,
        )
        t0 = time.monotonic()
        hist = await asyncio.wait_for(comfy.queue_and_wait(wf), timeout=420.0)
        fname, fsub = _extract_saveimage_output(hist, "14")
        local_p = work_dir / f"v2_{pname}.png"
        await _download_image_output(base_url, tunnel, fname, fsub, local_p)
        local_panels[pname] = local_p
        print(f"[charboard-v2] {pname} done in {time.monotonic() - t0:.1f}s", flush=True)

    panel_list = [
        local_panels["panel1_face"],
        local_panels["panel2_front"],
        local_panels["panel3_side"],
        local_panels["panel4_back"],
    ]
    composite_character_board(panel_list, dest_board_path)
    print(f"[charboard-v2] Saved out-of-folder 1536x1024 board -> {dest_board_path}", flush=True)
    return dest_board_path


async def run_validation(args: argparse.Namespace) -> dict[str, Any]:
    settings = FactorySettings()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "panels_tmp"

    curated_dir = Path(args.curated_dir).expanduser().resolve()
    step1500 = Path(args.step1500_lora).expanduser().resolve()
    step2000 = Path(args.step2000_lora).expanduser().resolve()
    ref_portrait = Path(args.ref_portrait).expanduser().resolve()
    for p in (curated_dir, step1500, step2000, ref_portrait):
        if not p.exists():
            raise FileNotFoundError(f"Required validation input missing: {p}")

    flux_template = json.loads((PHASE0_DIR / "workflows" / "flux_kontext_panel_api.json").read_text(encoding="utf-8"))
    dual_template = json.loads((PHASE0_DIR / "workflows" / "ltx23_dual_character_2stage_api.json").read_text(encoding="utf-8"))
    charboard_manifest = (PHASE0_DIR / "ltx23_charboard_manifest.json").read_text(encoding="utf-8")

    run_id = f"val_v2_{uuid.uuid4().hex[:8]}"
    ssh_pub = _read_ssh_public_key(settings)
    provider: RunPodProvider | LTX23VastProvider | None = None
    pod_id = ""
    gpu_name = ""
    price_hr = 0.0
    tunnel: SSHTunnelManager | None = None
    tunnel_pid: int | None = None

    try:
        if args.provider == "vastai":
            vast_key = settings.resolved_vast_api_key()
            if not vast_key:
                raise CloudProviderError("VAST_API_KEY is not configured")
            provider = LTX23VastProvider(
                vast_key,
                ghcr_username=settings.ghcr_username,
                ghcr_token=settings.ghcr_token,
                disk_gb=args.disk_gb,
            )
            gpu = await provider.find_best_gpu(
                gpu_filter=args.gpu_filter,
                max_price_hr=args.max_price,
                min_vram_gb=args.min_vram,
                disk_gb=args.disk_gb,
            )
            candidates = [gpu, *(gpu.get("backup_candidates") or [])]
        else:
            runpod_key = settings.runpod_api_key.strip()
            if not runpod_key:
                raise CloudProviderError("RUNPOD_API_KEY is not configured")
            provider = RunPodProvider(runpod_key)
            gpu = await provider.find_best_gpu(
                gpu_filter=args.gpu_filter,
                max_price_hr=args.max_price,
                min_vram_gb=args.min_vram,
            )
            candidates = [gpu]

        last_err: Exception | None = None
        for cand in candidates:
            cand_id = str(cand["id"])
            gpu_name = str(cand["displayName"])
            price_hr = float(cand["effective_price"])
            print(f"[val-v2] Provisioning {args.provider} GPU {cand_id} ({gpu_name}, ${price_hr:.4f}/hr)...", flush=True)
            try:
                pod = await provider.provision_pod(
                    gpu_id=cand_id,
                    image_name=args.image,
                    ssh_public_key=ssh_pub,
                    hf_token=settings.hf_token,
                    registry_auth_id=settings.runpod_registry_auth_id,
                    name=f"nw-{run_id}",
                )
                pod_id = str(pod["id"])
                ssh_host, ssh_port = await provider.wait_for_ssh_endpoint(pod_id, timeout_sec=600.0)
                tunnel = SSHTunnelManager(
                    ssh_host=ssh_host,
                    ssh_port=ssh_port,
                    ssh_key_path=settings.resolved_ssh_key(),
                    local_port=settings.comfy_local_port,
                )
                await wait_for_ltx23_comfy(tunnel, timeout_sec=1800.0)
                last_err = None
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                print(f"[val-v2] Candidate {cand_id} failed ({exc}); trying backup...", flush=True)
                if pod_id:
                    try:
                        await provider.terminate_pod(pod_id)
                    except Exception:  # noqa: BLE001
                        pass
                    pod_id = ""
                    tunnel = None
        if last_err is not None or tunnel is None or not pod_id:
            raise RuntimeError(f"Failed to provision {args.provider} validation pod: {last_err}")

        print("[val-v2] Pulling FLUX.1-Kontext + CharacterSheet LoRA + extended manifest weights...", flush=True)
        await tunnel.run_remote(
            f"cat > /opt/ltx23_models_manifest.json <<'JSON'\n{charboard_manifest}\nJSON\n"
            "PATH=/opt/venv/bin:/root/.local/bin:$PATH /opt/bootstrap_ltx23.sh"
        )

        tunnel_pid = tunnel.start_tunnel()
        base_url = f"http://127.0.0.1:{settings.comfy_local_port}"
        await tunnel.wait_for_comfyui(timeout_sec=60.0)
        await verify_workflow_nodes(base_url, {"flux_panel": flux_template, "ltx23_dual": dual_template})
        comfy = ComfyUIClient(PHASE0_DIR / "workflows", base_url=base_url)

        sub = f"scratch/{run_id}"

        # 1A. Generate out-of-folder 1536x1024 v2 Character Board from Leinad_v2_curated
        v2_board_local = out_dir / "character_board_leinad_v2.jpg"
        t_b0 = time.monotonic()
        await generate_v2_character_board_out_of_folder(
            curated_dir=curated_dir,
            dest_board_path=v2_board_local,
            work_dir=work_dir,
            flux_template=flux_template,
            comfy=comfy,
            tunnel=tunnel,
            base_url=base_url,
            sub=sub,
        )
        board_sec = round(time.monotonic() - t_b0, 2)
        shutil.rmtree(work_dir, ignore_errors=True)
        remote_v2_board = await comfy_upload(
            base_url, tunnel, v2_board_local, sub, remote_name="character_board_leinad_v2.jpg"
        )

        # 1B. Generate 1280x720 s01_sh02 Start Keyframe with FLUX.1-Kontext
        remote_portrait = await comfy_upload(base_url, tunnel, ref_portrait, sub, remote_name="leinad_source.jpg")
        kf_prompt = (
            "Cinematic 35mm anamorphic film still, chest-up close-up portrait of the EXACT same man from the "
            "reference photo on a dark rain-blurred concrete overpass at midnight with distant city bokeh lights "
            "behind him. Remove the sunglasses from his head completely (bare braided hair visible, clean forehead, "
            "uncovered intense dark eyes). Keep his matte-black studio headphones resting around his neck, dress him "
            "in a tailored charcoal grey wool trench coat over a matte black turtleneck sweater. He holds a small "
            "vintage brass transceiver near chest height casting subtle warm 2700K amber glow across his chin and jacket."
        )
        kf_wf = build_flux_panel_workflow(
            flux_template,
            ref_image=remote_portrait,
            prompt=kf_prompt,
            prefix=f"{sub}/s01_sh02_start_keyframe",
            seed=1042,
            flux_lora_rel=None,
            width=1280,
            height=720,
            guidance=2.8,
        )
        print("[val-v2] Generating 1280x720 Start Keyframe via FLUX.1-Kontext...", flush=True)
        t_kf = time.monotonic()
        kf_hist = await asyncio.wait_for(comfy.queue_and_wait(kf_wf), timeout=420.0)
        kf_file, kf_sub = _extract_saveimage_output(kf_hist, "14")
        local_kf = out_dir / "s01_sh02_start_keyframe.png"
        await _download_image_output(base_url, tunnel, kf_file, kf_sub, local_kf)
        kf_sec = round(time.monotonic() - t_kf, 2)
        remote_kf = await comfy_upload(base_url, tunnel, local_kf, sub, remote_name="s01_sh02_start_keyframe.png")
        print(f"[val-v2] Start Keyframe saved in {kf_sec}s -> {local_kf}", flush=True)

        # Flush FLUX + T5 before loading LTX-2.3
        await comfy.free_vram(unload_models=True, free_memory=True)
        await asyncio.sleep(2.0)
        await comfy.free_vram(unload_models=True, free_memory=True)

        # Upload both v2 checkpoints
        lora_1500_rel = await _upload_extra_lora(step1500, tunnel, run_id)
        lora_2000_rel = await _upload_extra_lora(step2000, tunnel, run_id)

        # Warmup 9-frame LTX-2.3
        print("[val-v2] Running 9-frame LTX-2.3 warmup...", flush=True)
        warm_wf = build_dual_ltx23_workflow(
            dual_template,
            mode="lora",
            prompt="leinad, close-up portrait on wet night street, 35mm film.",
            prefix=f"{sub}/warmup",
            character_lora_rel=lora_1500_rel,
            width_stage1=256,
            height_stage1=256,
            length=9,
        )
        await asyncio.wait_for(comfy.queue_and_wait(warm_wf), timeout=900.0)
        await comfy.free_vram(unload_models=False, free_memory=True)

        action_body = (
            "Tight 35mm anamorphic close-up on a dark rain-blurred overpass at midnight with bokeh "
            "lights behind him. He raises a vintage brass transceiver glowing with warm 2700K amber light "
            "near his chin, turns the frequency dial, narrows his eyes with recognition, and speaks "
            'quietly in intense Spanish: "Ahí está. Pulso analógico puro a trescientos metros." '
            "Warm analog vacuum-tube hum and soft rain."
        )
        lora_prompt = (
            "leinad, wearing a charcoal wool trench coat over a matte black turtleneck, dark trousers, "
            "black leather boots, and matte-black studio headphones resting around his neck. " + action_body
        )
        board_prompt = (
            "ref_t2v: A man in his late 30s with neat straight-back cornrow braids, closely faded sides, "
            "and a trimmed salt-and-pepper beard, wearing a charcoal wool trench coat over a matte black "
            "turtleneck, dark trousers, black leather boots, and matte-black studio headphones resting "
            "around his neck. " + action_body
        )

        i2v_lora_rel = lora_1500_rel if args.i2v_step == 1500 else lora_2000_rel
        jobs = [
            ("s01_sh02_v2_step1500_t2v", "lora", None, lora_1500_rel, 0.95, True, 0, lora_prompt),
            ("s01_sh02_v2_step2000_t2v", "lora", None, lora_2000_rel, 0.95, True, 0, lora_prompt),
            ("s01_sh02_v2_i2v_lora", "i2v_lora", remote_kf, i2v_lora_rel, 0.85, True, 0, lora_prompt),
            ("s01_sh02_v2_board_charsheet", "character_board", remote_v2_board, None, 1.0, False, 1, board_prompt),
        ]

        results: dict[str, Any] = {
            "run_id": run_id,
            "pod_id": pod_id,
            "gpu_name": gpu_name,
            "price_hr": price_hr,
            "character_board_v2": str(v2_board_local),
            "board_sec": board_sec,
            "start_keyframe": str(local_kf),
            "keyframe_sec": kf_sec,
            "renders": {},
        }

        for name, mode, ref_img, lora_rel, strength, use_dev, trim_frames, prompt_text in jobs:
            print(
                f"[val-v2] Rendering {name} (mode={mode}, dev_25step={use_dev}, strength={strength})...",
                flush=True,
            )
            wf = build_dual_ltx23_workflow(
                dual_template,
                mode=mode,  # type: ignore[arg-type]
                prompt=prompt_text,
                prefix=f"{sub}/{name}",
                ref_image=ref_img,
                character_lora_rel=lora_rel,
                lora_strength=strength,
                seed_stage1=1042,
                seed_stage2=42,
                trim_frames=trim_frames,
                dev_25step=use_dev,
            )
            t0 = time.monotonic()
            hist = await asyncio.wait_for(comfy.queue_and_wait(wf), timeout=900.0)
            gpu_sec = round(time.monotonic() - t0, 2)
            r_file, r_sub = _extract_video_output(hist, "38")
            local_mp4 = out_dir / f"{name}.mp4"
            await _download_comfy_output(base_url, tunnel, r_file, r_sub, local_mp4)
            est_cost = round((gpu_sec / 3600.0) * price_hr, 4)
            results["renders"][name] = {
                "mode": mode,
                "dev_25step": use_dev,
                "lora_strength": strength if lora_rel else None,
                "gpu_sec": gpu_sec,
                "est_cost_usd": est_cost,
                "local_mp4": str(local_mp4),
                "size_mb": round(local_mp4.stat().st_size / 1e6, 2),
            }
            print(f"[val-v2] {name} done in {gpu_sec}s (${est_cost:.4f}) -> {local_mp4}", flush=True)
            await comfy.free_vram(unload_models=False, free_memory=True)

        (out_dir / "validation_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        return results
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        if tunnel is not None:
            for remote_dir in (
                f"/opt/ComfyUI/output/scratch/{run_id}/",
                f"/opt/ComfyUI/input/scratch/{run_id}/",
                f"/dev/shm/factory_scratch/active_loras/{run_id}/",
                f"/tmp/factory_scratch/active_loras/{run_id}/",
            ):
                try:
                    await tunnel.purge_remote(remote_dir)
                except Exception as exc:  # noqa: BLE001
                    print(f"[val-v2] WARN purge {remote_dir}: {exc}", flush=True)
            tunnel.stop_tunnel(tunnel_pid)
        if pod_id and provider is not None:
            print(f"[val-v2] Terminating {args.provider} pod {pod_id}...", flush=True)
            await provider.terminate_pod(pod_id)
            print(f"[val-v2] Pod {pod_id} terminated.", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run single-session L40S validation matrix for Leinad v2 board & LoRA.")
    p.add_argument("--provider", choices=("vastai", "runpod"), default="vastai")
    p.add_argument("--step1500-lora", required=True)
    p.add_argument("--step2000-lora", required=True)
    p.add_argument("--i2v-step", type=int, choices=(1500, 2000), default=1500)
    p.add_argument("--curated-dir", default=str(DEFAULT_CURATED_DIR))
    p.add_argument("--ref-portrait", default=str(DEFAULT_REF_PORTRAIT))
    p.add_argument("--output-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--gpu-filter", default="L40S|RTX 6000Ada|RTX 6000 Ada|RTX PRO 6000")
    p.add_argument("--min-vram", type=int, default=48)
    p.add_argument("--max-price", type=float, default=1.69)
    p.add_argument("--disk-gb", type=int, default=180)
    p.add_argument("--image", default=DEFAULT_IMAGE)
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(run_validation(parse_args()))
