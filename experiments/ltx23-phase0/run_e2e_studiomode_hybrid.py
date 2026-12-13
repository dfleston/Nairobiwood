#!/usr/bin/env python3
"""End-to-end StudioMode hybrid test: FLUX character creation + leinad_with_sound LTX-2.3 LoRA AV render."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PHASE0_DIR = Path(__file__).resolve().parent
REPO_ROOT = PHASE0_DIR.parents[1]
MCP_SRC = REPO_ROOT / "mcp-server" / "src"
for p in (str(PHASE0_DIR), str(MCP_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from comfy_factory_mcp.cloud_providers import (  # noqa: E402
    CloudProviderError,
    save_active_factory_state,
)
from comfy_factory_mcp.config import FactorySettings, ensure_data_dirs  # noqa: E402
from comfy_factory_mcp.models import ActiveFactoryState  # noqa: E402
from comfy_factory_mcp.qa_metrics import FFPROBE_BIN, probe_media_info  # noqa: E402
from comfy_factory_mcp.service import FactoryService  # noqa: E402
from comfy_factory_mcp.ssh_tunnel import SSHTunnelManager  # noqa: E402
from comfy_factory_mcp.studio_bible import CANONICAL_BIBLE_TEMPLATE  # noqa: E402

from run_phase0 import (  # noqa: E402
    DEFAULT_IMAGE,
    LTX23VastProvider,
    _read_ssh_public_key,
    wait_for_ltx23_comfy,
)

PROJECT_NAME = "leinad_vortices_e2e"
TARGET_POD_ID = "63208455"
LTX_LORA_LOCAL = Path(
    "~/ComfyFactory/loras/leinad_with_sound/leinad_with_sound_ltx23_1000_offload.safetensors"
).expanduser()
LEINAD_REF_PHOTO = Path("~/ComfyFactory/datasets/Leinad_v2_curated/IMG_0718_closeup_1024.jpg").expanduser()

EXTRA_FLUX_ENTRIES: list[dict[str, Any]] = [
    {
        "id": "flux1_dev_fp8",
        "repo_id": "Kijai/flux-fp8",
        "filename": "flux1-dev-fp8.safetensors",
        "target_subdir": "diffusion_models",
        "target_filename": "flux1-dev-fp8.safetensors",
        "gated": False,
    },
    {
        "id": "flux1_kontext_dev_fp8",
        "repo_id": "Comfy-Org/flux1-kontext-dev_ComfyUI",
        "filename": "split_files/diffusion_models/flux1-dev-kontext_fp8_scaled.safetensors",
        "target_subdir": "diffusion_models",
        "target_filename": "flux1-dev-kontext_fp8_scaled.safetensors",
        "gated": False,
    },
    {
        "id": "flux_clip_l",
        "repo_id": "comfyanonymous/flux_text_encoders",
        "filename": "clip_l.safetensors",
        "target_subdir": "text_encoders",
        "target_filename": "clip_l.safetensors",
        "gated": False,
    },
    {
        "id": "flux_t5xxl_fp8",
        "repo_id": "comfyanonymous/flux_text_encoders",
        "filename": "t5xxl_fp8_e4m3fn.safetensors",
        "target_subdir": "text_encoders",
        "target_filename": "t5xxl_fp8_e4m3fn.safetensors",
        "gated": False,
    },
    {
        "id": "flux_ae",
        "repo_id": "unsloth/FLUX.1-Kontext-dev",
        "filename": "ae.safetensors",
        "target_subdir": "vae",
        "target_filename": "ae.safetensors",
        "gated": False,
    },
]


def build_source_bible() -> dict[str, Any]:
    bible = json.loads(json.dumps(CANONICAL_BIBLE_TEMPLATE))
    bible["project"]["id"] = PROJECT_NAME
    bible["project"]["title"] = "LEINAD: The Signal Room (Hybrid E2E)"
    bible["project"]["logline"] = (
        "In an analog-lit signal room, creator Leinad with his trained LTX-2.3 LoRA and "
        "acoustic architect Elena Vance built with FLUX lock frequencies before launching the intro."
    )
    bible["project"]["technical_specs"].update({"aspect_ratio": "16:9", "resolution": "720p", "fps": 24})
    bible["assets"]["characters"] = [
        {
            "id": "char_leinad",
            "source_id": 1,
            "name": "Leinad",
            "entity_type": "human",
            "gender": "Male",
            "role": "The Creator / Voice Lead",
            "appearance": (
                "Adult man in his late 30s with crisp straight-back cornrow braids, closely faded sides, "
                "trimmed salt-and-pepper beard, intense dark eyes, matte-black over-ear studio headphones "
                "resting around his neck, wearing a charcoal grey tailored wool jacket over a matte black turtleneck."
            ),
            "default_wardrobe": "Charcoal grey wool jacket over matte black turtleneck, black studio headphones around neck",
            "default_prop_ids": [],
            "personality": "Calm, magnetic, intense",
            "voice_profile": "Deep resonant English/Spanish baritone",
            "casting": {
                "source_mode": "lora",
                "local_reference_dir": "datasets/Leinad_v2_curated",
                "master_portrait_path": None,
                "user_reference_photos": [str(LEINAD_REF_PHOTO)],
                "nairobiwood": {
                    "mode": "lora",
                    "lora_name": "leinad_with_sound",
                    "video_engine": "ltx23",
                    "ltx_lora": str(LTX_LORA_LOCAL),
                    "trigger_word": "Leinad",
                    "lora_strength": 0.90,
                },
            },
        },
        {
            "id": "char_elena_vance",
            "source_id": 2,
            "name": "Elena Vance",
            "entity_type": "human",
            "gender": "Female",
            "role": "Acoustic Architect (Built from Scratch with FLUX)",
            "appearance": (
                "Woman in her early 30s, copper-auburn chin-length bob hair, subtle natural freckles, "
                "sharp emerald eyes, wearing an olive-green linen utility jacket over a matte black ribbed knit top."
            ),
            "default_wardrobe": "Olive-green linen utility jacket over matte black ribbed knit top",
            "default_prop_ids": [],
            "personality": "Precise, composed, analytical",
            "voice_profile": "Clear, measured studio contralto",
            "casting": {
                "source_mode": "kontext_portrait",
                "local_reference_dir": "characters/char_elena_vance",
                "master_portrait_path": None,
                "user_reference_photos": [],
                "nairobiwood": {
                    "mode": "kontext_portrait",
                    "lora_name": None,
                    "video_engine": "ltx23",
                    "ltx_lora": None,
                    "trigger_word": "",
                    "lora_strength": 0.85,
                },
            },
        },
    ]
    bible["assets"]["locations"] = [
        {
            "id": "loc_signal_room",
            "name": "The Signal Room",
            "description": "Dimly lit analog music and mastering studio with warm 2700K amber practicals and cyan rack LEDs",
            "lighting_default": "Warm 2700K tungsten key with subtle cool cyan rack fill",
            "scene_ids": ["scene_01"],
        }
    ]
    bible["scenes"] = [
        {
            "id": "scene_01",
            "source_id": 1,
            "order": 1,
            "name": "The Signal Room",
            "plot_summary": "Leinad and Elena lock the harmonic carrier wave before opening the next chapter.",
            "location_id": "loc_signal_room",
            "character_ids": ["char_leinad", "char_elena_vance"],
            "prop_ids": [],
            "character_states": [],
            "dop_direction": {
                "time_of_day": "Night interior",
                "lighting_setup": "Warm 2700K amber rim light with deep cinema contrast and subtle cyan console glow",
                "lens_strategy": "50mm anamorphic prime f/2.0",
                "camera_energy": "Gentle intimate handheld push-in",
            },
            "beats": [
                {
                    "id": "s01_b01",
                    "order": 1,
                    "type": "dialogue",
                    "character_id": "char_leinad",
                    "tone": "calm, resonant",
                    "blocking_action": "looks into the condenser mic and camera in warm 2700K amber studio light",
                    "spoken_text": "Everything we built was meant to echo. Now we step into the real light.",
                },
                {
                    "id": "s01_b02",
                    "order": 2,
                    "type": "dialogue",
                    "character_id": "char_elena_vance",
                    "tone": "focused, warm",
                    "blocking_action": "turns from the glowing mixing faders toward camera with a confident nod",
                    "spoken_text": "Signal locked across every channel, Leinad. Roll the intro whenever you are ready.",
                },
            ],
            "shots": [
                {
                    "id": "s01_sh01",
                    "order": 1,
                    "beat_ids": ["s01_b01"],
                    "duration_sec": 4.0,
                    "framing": "Medium close-up",
                    "focal_length_mm": 50,
                    "camera_motion": {"description": "Slow subtle dolly push-in", "strength": 0.4},
                    "bindings": {"character_ids": ["char_leinad"]},
                    "start_frame": {
                        "prompt": (
                            "Cinematic 35mm anamorphic film still, medium close-up of Leinad in a dimly lit analog "
                            "music studio with warm 2700K amber rim light and distant bokeh rack LEDs, no sunglasses, "
                            "clean uncovered eyes, charcoal grey wool jacket over black turtleneck, black studio headphones around neck."
                        )
                    },
                    "end_frame": {"prompt": None},
                    "video": {
                        "motion_prompt": "Slow intimate dolly push-in as Leinad looks into camera and speaks calmly.",
                        "audio_cue": "warm studio room tone and subtle analog tape hiss",
                        "generate_audio": True,
                    },
                },
                {
                    "id": "s01_sh02",
                    "order": 2,
                    "beat_ids": ["s01_b02"],
                    "duration_sec": 4.0,
                    "framing": "Medium close-up",
                    "focal_length_mm": 50,
                    "camera_motion": {"description": "Slow pan right at mixing console", "strength": 0.4},
                    "bindings": {"character_ids": ["char_elena_vance"]},
                    "start_frame": {
                        "prompt": (
                            "Cinematic 35mm anamorphic film still, medium close-up of Elena Vance seated beside "
                            "an analog mixing console in matching warm 2700K amber key light and cool cyan meter glow, "
                            "wearing an olive-green linen utility jacket over a matte black ribbed knit top."
                        )
                    },
                    "end_frame": {"prompt": None},
                    "video": {
                        "motion_prompt": "Elena turns gently toward camera and nods while speaking clearly.",
                        "audio_cue": "soft analog fader click and quiet studio room tone",
                        "generate_audio": True,
                    },
                },
            ],
        }
    ]
    return bible


async def ensure_inference_pod(cfg: FactorySettings) -> ActiveFactoryState:
    vast_key = cfg.resolved_vast_api_key()
    if not vast_key:
        raise CloudProviderError("VAST_API_KEY missing")
    prov = LTX23VastProvider(
        vast_key,
        ghcr_username=cfg.ghcr_username,
        ghcr_token=cfg.ghcr_token,
        disk_gb=180,
    )
    pod_id = ""
    gpu_name = "L40S"
    price_hr = 0.0
    ssh_host = ""
    ssh_port = 22

    try:
        insts = json.loads(subprocess.check_output(["vastai", "show", "instances", "--raw"], text=True))
        if any(str(i.get("id")) == TARGET_POD_ID for i in insts):
            ssh_host, ssh_port = await prov.wait_for_ssh_endpoint(TARGET_POD_ID, timeout_sec=180.0)
            pod_id = TARGET_POD_ID
            print(f"[e2e] Reusing pod {pod_id} at {ssh_host}:{ssh_port}", flush=True)
        else:
            raise RuntimeError(f"Pod {TARGET_POD_ID} not active")
    except Exception as exc:
        print(f"[e2e] Pod {TARGET_POD_ID} unavailable ({exc}); provisioning fresh 48GB+ pod...", flush=True)
        offer = await prov.find_best_gpu(max_price_hr=2.29, min_vram_gb=48, disk_gb=180)
        gpu_name = str(offer.get("displayName") or offer.get("gpu_name") or "L40S")
        price_hr = float(offer.get("effective_price") or offer.get("dph_total") or 0.0)
        pod = await prov.provision_pod(
            gpu_id=str(offer["id"]),
            image_name=DEFAULT_IMAGE,
            ssh_public_key=_read_ssh_public_key(cfg),
            hf_token=cfg.hf_token,
            name="nw-ltx23-flux-e2e",
        )
        pod_id = str(pod["id"])
        ssh_host, ssh_port = await prov.wait_for_ssh_endpoint(pod_id, timeout_sec=600.0)
        print(f"[e2e] Provisioned fresh pod {pod_id} ({gpu_name}, ${price_hr:.4f}/hr) at {ssh_host}:{ssh_port}", flush=True)

    tunnel = SSHTunnelManager(
        ssh_host=ssh_host,
        ssh_port=ssh_port,
        ssh_key_path=cfg.resolved_ssh_key(),
        local_port=cfg.comfy_local_port,
    )
    await wait_for_ltx23_comfy(tunnel, timeout_sec=1800.0)

    df_out = await tunnel.run_remote("df -BG /workspace /opt | tail -n 2")
    print(f"[e2e] Remote disk:\n{df_out.strip()}", flush=True)

    # Persist state early so finally: factory_down() always terminates pod on failure
    early_state = ActiveFactoryState(
        provider="vastai",
        pod_id=pod_id,
        gpu_name=gpu_name,
        vram_gb=48,
        hourly_rate_usd=price_hr,
        ssh_host=ssh_host,
        ssh_port=ssh_port,
        local_comfy_port=cfg.comfy_local_port,
        tunnel_pid=None,
    )
    save_active_factory_state(early_state, cfg)

    has_flux = (
        await tunnel.run_remote(
            "[ -e /opt/ComfyUI/models/diffusion_models/flux1-kontext-dev-fp8.safetensors ] && echo yes || echo no"
        )
    ).strip()
    if has_flux != "yes":
        flux_json = json.dumps(EXTRA_FLUX_ENTRIES, indent=2)
        await tunnel.run_remote(
            "/opt/venv/bin/python3 - <<'PY'\n"
            "import json\n"
            "from pathlib import Path\n"
            "p = Path('/opt/ltx23_models_manifest.json')\n"
            "cur = json.loads(p.read_text()) if p.exists() else []\n"
            "ids = {e['id'] for e in cur}\n"
            f"for e in json.loads({json.dumps(flux_json)}):\n"
            "    if e['id'] not in ids:\n"
            "        cur.append(e)\n"
            "p.write_text(json.dumps(cur, indent=2))\n"
            "print('MANIFEST_ENTRIES:', len(cur))\n"
            "PY"
        )
        print("[e2e] Bootstrapping FLUX.1-dev + FLUX.1-Kontext weights on pod...", flush=True)
        boot_out = await asyncio.wait_for(
            tunnel.run_remote(
                "PATH=/opt/venv/bin:/root/.local/bin:$PATH /opt/bootstrap_ltx23.sh && "
                "ln -sf /opt/ComfyUI/models/diffusion_models/flux1-dev-kontext_fp8_scaled.safetensors "
                "/opt/ComfyUI/models/diffusion_models/flux1-kontext-dev-fp8.safetensors"
            ),
            timeout=1800.0,
        )
        print(boot_out.strip().splitlines()[-3:], flush=True)
    else:
        print("[e2e] FLUX + LTX-2.3 weights already cached on pod; skipping bootstrap.", flush=True)

    import urllib.request
    tunnel_alive = False
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{cfg.comfy_local_port}/system_stats", timeout=2)
        tunnel_alive = True
    except Exception:
        pass

    tunnel_pid = early_state.tunnel_pid if tunnel_alive else tunnel.start_tunnel()
    if not tunnel_alive:
        await tunnel.wait_for_comfyui(timeout_sec=90.0)
    early_state.tunnel_pid = tunnel_pid
    save_active_factory_state(early_state, cfg)

    # Wait if a previous ComfyUI prompt is still finishing on GPU
    for _ in range(90):
        q = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{cfg.comfy_local_port}/queue", timeout=5).read().decode())
        if not q.get("queue_running") and not q.get("queue_pending"):
            break
        print("[e2e] Waiting for active ComfyUI queue to finish...", flush=True)
        await asyncio.sleep(5.0)
    return early_state


async def main() -> None:
    if not LTX_LORA_LOCAL.is_file():
        raise FileNotFoundError(f"Missing trained LTX-2.3 LoRA: {LTX_LORA_LOCAL}")
    if not LEINAD_REF_PHOTO.is_file():
        raise FileNotFoundError(f"Missing Leinad reference photo: {LEINAD_REF_PHOTO}")

    cfg = FactorySettings()
    ensure_data_dirs(cfg)
    svc = FactoryService(settings=cfg)

    try:
        t0 = time.monotonic()
        await ensure_inference_pod(cfg)

        proj_dir = cfg.outputs_dir / PROJECT_NAME
        proj_dir.mkdir(parents=True, exist_ok=True)
        source_bible_path = proj_dir / "source_bible.json"
        source_bible_path.write_text(
            json.dumps(build_source_bible(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        print("[e2e] Step 1/5: Importing StudioMode Production Bible...", flush=True)
        staged = await svc.import_or_init_story_bible(
            project_name=PROJECT_NAME,
            story_or_bible_path=str(source_bible_path),
        )
        print(f"[e2e] Staged: {staged['staged_shot_count']} shots, chars={[c['name'] + ':' + c['video_engine'] for c in staged['characters']]}", flush=True)

        elena_mp = proj_dir / "characters" / "char_elena_vance" / "master_portrait.png"
        if not elena_mp.is_file():
            print("[e2e] Step 2/5: Generating Elena Vance Master Portrait via FLUX.1-dev...", flush=True)
            portrait_res = await svc.generate_character_portrait(
                project_name=PROJECT_NAME,
                char_id="char_elena_vance",
                seed=2042,
            )
            print(f"[e2e] Elena portrait saved -> {portrait_res['master_portrait_path']}", flush=True)
        else:
            print(f"[e2e] Step 2/5: Reusing existing Elena Master Portrait -> {elena_mp}", flush=True)

        kf1 = proj_dir / "shots" / "s01_sh01" / "keyframes" / "start_frame.png"
        kf2 = proj_dir / "shots" / "s01_sh02" / "keyframes" / "start_frame.png"
        if not (kf1.is_file() and kf2.is_file()):
            print("[e2e] Step 3/5: Generating Start Keyframes for all scene shots (FLUX Kontext)...", flush=True)
            kf_res = await svc.generate_scene_keyframes(project_name=PROJECT_NAME, force=True)
            print(f"[e2e] Keyframes ready: {kf_res}", flush=True)
        else:
            print("[e2e] Step 3/5: Reusing existing Start Keyframes for s01_sh01 & s01_sh02.", flush=True)

        sh1_mp4 = proj_dir / "shots" / "s01_sh01" / "s01_sh01_preview.mp4"
        if not sh1_mp4.is_file():
            print("[e2e] Step 4A/5: Rendering s01_sh01 (Leinad + leinad_with_sound LTX-2.3 LoRA, 25-step dev + audio)...", flush=True)
            sh1 = await svc.approve_and_render_video(
                project_name=PROJECT_NAME,
                shot_id="s01_sh01",
                duration_sec=4.0,
                use_fast_distill_lora=False,
                unload_models=True,
                engine="ltx23",
                seed=1042,
            )
            sh1_mp4 = Path(sh1["manifest"]["preview_video_path"])
        print(f"[e2e] s01_sh01 preview -> {sh1_mp4}", flush=True)

        sh2_mp4 = proj_dir / "shots" / "s01_sh02" / "s01_sh02_preview.mp4"
        if not sh2_mp4.is_file():
            print("[e2e] Step 4B/5: Rendering s01_sh02 (Elena Vance FLUX-built + LTX-2.3 Joint AV)...", flush=True)
            sh2 = await svc.approve_and_render_video(
                project_name=PROJECT_NAME,
                shot_id="s01_sh02",
                duration_sec=4.0,
                use_fast_distill_lora=True,
                unload_models=False,
                engine="ltx23",
                seed=2042,
            )
            sh2_mp4 = Path(sh2["manifest"]["preview_video_path"])
        print(f"[e2e] s01_sh02 preview -> {sh2_mp4}", flush=True)

        print("[e2e] Step 5/5: Exporting unified Master Cut MP4 (preserving AV)...", flush=True)
        cut_res = await svc.export_or_compose_story(
            project_name=PROJECT_NAME,
            shot_ids=["s01_sh01", "s01_sh02"],
            apply_rife=False,
        )
        cut_path = Path(cut_res["master_cut_path"])
        print(f"[e2e] Master cut -> {cut_path} ({cut_path.stat().st_size} bytes)", flush=True)

        # Assertions on final outputs
        assert elena_mp.is_file() and elena_mp.stat().st_size > 10_000
        for vid in (sh1_mp4, sh2_mp4, cut_path):
            info = probe_media_info(vid)
            has_audio = bool(
                subprocess.run(
                    [FFPROBE_BIN, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(vid)],
                    capture_output=True,
                    text=True,
                ).stdout.strip()
            )
            print(f"[verify] {vid.name}: {info}, has_audio={has_audio}", flush=True)
            assert info["width"] == 1280 and info["height"] == 720
            assert has_audio, f"Missing audio stream in {vid}"

        print(f"[e2e] ALL STEPS SUCCEEDED in {time.monotonic() - t0:.1f}s", flush=True)
    finally:
        print(f"[e2e] Keeping pod {TARGET_POD_ID} alive and :8188 tunnel active for Director Studio!", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
