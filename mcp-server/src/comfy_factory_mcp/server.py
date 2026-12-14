"""FastMCP / MCPServer entrypoint exposing Nairobiwood tools and the Director Studio MCP App."""

from __future__ import annotations

import json
from typing import Any, Literal

from mcp.server import MCPServer
from mcp.types import CallToolResult, TextContent

from comfy_factory_mcp.config import FactorySettings
from comfy_factory_mcp.service import FactoryService
from comfy_factory_mcp.studio_init import SessionWizard
from comfy_factory_mcp.video_prep import CaptionTemplateArch
from comfy_factory_mcp.web_studio import ensure_background_studio_server, load_director_html

APP_URI = "ui://comfy-factory/director.html"
INLINE_META: dict[str, Any] = {"ui": {"resourceUri": APP_URI}}
PANE_META: dict[str, Any] = {
    "ui": {"resourceUri": APP_URI},
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "Director Studio"},
            {"type": "global", "title": "Director Studio"},
        ]
    },
}
APP_ONLY_META: dict[str, Any] = {"ui": {"visibility": ["app"]}}


def _tool_result(summary_text: str, payload: dict[str, Any]) -> CallToolResult:
    """Keep model-visible text compact while delivering structured state to the UI app."""
    return CallToolResult(
        content=[TextContent(type="text", text=summary_text)],
        structuredContent=payload,
    )


def create_mcp_server(settings: FactorySettings | None = None) -> tuple[MCPServer, FactoryService]:
    """Build and wire the Nairobiwood MCPServer instance and underlying FactoryService."""
    svc = FactoryService(settings=settings)
    mcp = MCPServer("comfy-factory")

    @mcp.resource(
        APP_URI,
        name="Nairobiwood Director Studio",
        description="Unified Start/End Keyframe Review and Pause-and-Pivot Timeline Studio",
        mime_type="text/html;profile=mcp-app",
        meta={"ui": {"prefersBorder": False}},
    )
    def director_studio_html() -> str:
        return load_director_html(svc.settings)

    @mcp.tool(
        name="open_director_studio",
        title="Director Studio",
        description=(
            "Open the unified Director Studio UI (Antigravity side pane and optional localhost browser "
            "server) to review Start/End keyframes before video creation or scrub/repair/branch clips."
        ),
        meta=PANE_META,
    )
    async def open_director_studio(
        project_name: str | None = None,
        shot_id: str | None = None,
        tab: Literal["keyframes", "timeline"] = "keyframes",
        start_browser_server: bool = True,
    ) -> CallToolResult:
        state = await svc.get_studio_state(project_name=project_name, shot_id=shot_id)
        if start_browser_server:
            state["studio_url"] = ensure_background_studio_server(svc)
        state["requested_tab"] = tab
        return _tool_result(
            f"Director Studio ready (project={state.get('active_project')}, "
            f"shot={state.get('active_shot')}, browser_url={state.get('studio_url')}).",
            state,
        )

    @mcp.prompt(
        name="factory_init",
        description="4-step Nairobiwood Session Boot Wizard & Pre-Flight Prompt Window",
    )
    def factory_init_prompt(
        topology: str = "mixed_hybrid",
        mode: str = "inference",
        objective: str = "A1",
        project_name: str = "",
        character_id: str = "",
        duration_sec: float = 5.0,
    ) -> str:
        wizard = SessionWizard(svc.settings)
        eval_res = wizard.evaluate(
            topology=topology,
            mode=mode,
            objective=objective,
            project_name=project_name or None,
            character_id=character_id or None,
            duration_sec=duration_sec,
        )
        return (
            f"{eval_res['wizard_prompt_markdown']}\n\n"
            f"Pre-flight status: `{eval_res['status']}`\n"
            f"Resolved config:\n```json\n{json.dumps(eval_res['resolved_config'], indent=2)}\n```\n"
            "Call tool `factory_init(shorthand=..., confirm=True)` once selections are confirmed."
        )

    @mcp.tool(
        name="factory_init",
        title="Initialize Studio Session (Pre-Flight Wizard)",
        description=(
            "Run the deterministic 4-step Session Boot Wizard and 4 pre-flight checks "
            "(LoRA<->Engine compatibility, dataset/disentangled schema, 8k+1 frame snap, 30m idle safeguard) "
            "before launching factory_up or offline Director Studio."
        ),
        meta=INLINE_META,
    )
    async def factory_init(
        shorthand: str | None = None,
        topology: str | None = None,
        mode: str | None = None,
        objective: str | None = None,
        project_name: str | None = None,
        character_id: str | None = None,
        trigger_word: str | None = None,
        duration_sec: float | None = None,
        resolution: str | None = None,
        idle_shutdown_minutes: int | None = None,
        allow_zero_lora_fallback: bool = False,
        overrides: dict[str, Any] | None = None,
        confirm: bool = False,
        provider: Literal["runpod", "vastai"] | None = None,
        gpu_filter: str = "L40S|RTX 6000Ada|RTX 6000 Ada|H100|A100|RTX PRO 6000|A40",
        max_price_hr: float = 2.29,
        network_volume_id: str | None = None,
        bootstrap_models: bool = True,
    ) -> CallToolResult:
        res = await svc.factory_init(
            shorthand=shorthand,
            topology=topology,
            mode=mode,
            objective=objective,
            project_name=project_name,
            character_id=character_id,
            trigger_word=trigger_word,
            duration_sec=duration_sec,
            resolution=resolution,
            idle_shutdown_minutes=idle_shutdown_minutes,
            allow_zero_lora_fallback=allow_zero_lora_fallback,
            overrides=overrides,
            confirm=confirm,
            provider=provider,
            gpu_filter=gpu_filter,
            max_price_hr=max_price_hr,
            network_volume_id=network_volume_id,
            bootstrap_models=bootstrap_models,
        )
        proj = res.get("resolved_config", {}).get("project_globals", {}).get("project_name")
        state = await svc.get_studio_state(project_name=proj)
        state["last_action"] = res
        state["boot_wizard"] = res
        summary = (
            f"factory_init status={res['status']} "
            f"(objective={res['resolved_config']['session']['objective']}, "
            f"topology={res['resolved_config']['session']['topology']})"
        )
        if res.get("blocking_errors"):
            summary += f" | blocked: {'; '.join(res['blocking_errors'])}"
        elif res.get("missing_fields"):
            summary += f" | needs_input: {', '.join(res['missing_fields'])}"
        return _tool_result(summary, state)

    @mcp.tool(
        name="factory_status",
        description="Return active RunPod or Vast.ai GPU status, hourly rate, SSH tunnel health, and ComfyUI reachability.",
    )
    async def factory_status() -> str:
        return json.dumps(await svc.factory_status(), indent=2)

    @mcp.tool(
        name="fleet_status",
        description=(
            "Per-stage routing view of the pod fleet: which worker role serves each stage "
            "(keyframes / repair / video / continue / post), whether that role's pod is up, and "
            "which required roles still need a factory_up. Read-only."
        ),
    )
    async def fleet_status() -> str:
        return json.dumps(await svc.fleet_status(), indent=2)

    @mcp.tool(
        name="node_contract_status",
        description=(
            "Verify every registry workflow's node classes against the pod that owns it "
            "(/object_info). Reports the classes a pod does not provide, which is how a renamed "
            "custom node (FLUX.3 Klein, LTX IC-LoRA guide) surfaces before it fails a render. "
            "Read-only."
        ),
    )
    async def node_contract_status() -> str:
        return json.dumps(await svc.node_contract_status(), indent=2)

    @mcp.tool(
        name="node_contract_dump",
        description=(
            "Dump the declared /object_info schema (required and optional input names, outputs) of "
            "one or more ComfyUI node classes from a live pod. Use it to confirm a node's real input "
            "names instead of inferring them from a template or a spec. Read-only."
        ),
    )
    async def node_contract_dump(class_names: list[str], role: str | None = None) -> str:
        return json.dumps(await svc.node_contract_dump(class_names, role), indent=2)

    @mcp.tool(
        name="factory_up",
        description=(
            "Provision a RunPod or Vast.ai GPU instance (>=48GB VRAM, SSH-only), bootstrap ComfyUI "
            "over SSH, and start localhost:8188 tunnel. prompt_enhance (default off) enables "
            "bible-intent prompt expansion: prompt_enhance_backend='openrouter' runs it on the control "
            "plane via an external LLM, 'pod' runs the role's own local upsampler."
        ),
    )
    async def factory_up(
        gpu_filter: str = "L40S|RTX 6000Ada|RTX 6000 Ada|H100|A100|RTX PRO 6000|A40",
        max_price_hr: float = 2.29,
        network_volume_id: str | None = None,
        bootstrap_models: bool = True,
        provider: Literal["runpod", "vastai"] | None = None,
        engine: Literal["wan22", "ltx23", "ltx25"] = "ltx23",
        role: str | None = None,
        prompt_enhance: bool = False,
        prompt_enhance_backend: Literal["openrouter", "pod"] = "openrouter",
    ) -> str:
        return json.dumps(
            await svc.factory_up(
                gpu_filter=gpu_filter,
                max_price_hr=max_price_hr,
                network_volume_id=network_volume_id,
                bootstrap_models=bootstrap_models,
                provider=provider,
                engine=engine,
                role=role,
                prompt_enhance=prompt_enhance,
                prompt_enhance_backend=prompt_enhance_backend,
            ),
            indent=2,
        )

    @mcp.tool(
        name="factory_down",
        description=(
            "TERMINATE the active RunPod/Vast.ai GPU instance (DESTRUCTIVE: destroys the pod and its "
            "/workspace). Requires confirm=True. Per the pod lifecycle rules, never terminate without "
            "explicit user approval — use factory_pause to stop billing while keeping the pod."
        ),
    )
    async def factory_down(confirm: bool = False, role: str | None = None) -> str:
        return json.dumps(await svc.factory_down(confirm=confirm, role=role), indent=2)

    @mcp.tool(
        name="factory_pause",
        description=(
            "Stop the active pod (RunPod podStop / Vast stopped): billing stops while the pod and its "
            "volume are kept. Resume with factory_resume. Preferred over factory_down."
        ),
    )
    async def factory_pause(role: str | None = None) -> str:
        return json.dumps(await svc.factory_pause(role=role), indent=2)

    @mcp.tool(
        name="factory_resume",
        description="Resume a paused pod and reopen its SSH tunnel (ports may change on resume).",
    )
    async def factory_resume(role: str | None = None) -> str:
        return json.dumps(await svc.factory_resume(role=role), indent=2)

    @mcp.tool(
        name="factory_attach",
        description=(
            "Re-attach to an already-provisioned factory pod: reopen the SSH tunnel if it dropped and "
            "report ComfyUI reachability. Recovery path after an interrupted or timed-out factory_up."
        ),
    )
    async def factory_attach(role: str | None = None) -> str:
        return json.dumps(await svc.factory_attach(role=role), indent=2)

    @mcp.tool(
        name="list_local_assets",
        description="List local datasets, trained character LoRAs, workflows, and rendered shot projects.",
    )
    async def list_local_assets() -> str:
        return json.dumps(await svc.list_local_assets(), indent=2)

    @mcp.tool(
        name="push_character_vault",
        description=(
            "Stage + push a character's references/datasets and LoRAs to their private Hugging Face repos "
            "(<HF_USER>/nw-<char>-refs [dataset] and /nw-<char>-lora [model]). Storage only — no training. "
            "Requires HF_USER and a write token (HF_TOKEN_WRITE)."
        ),
    )
    async def push_character_vault(
        character: str,
        photos: str | None = None,
        videos: str | None = None,
        datasets: dict[str, str] | None = None,
        loras: dict[str, list[str]] | None = None,
        manifest: dict[str, Any] | None = None,
    ) -> str:
        res = await svc.push_character_vault(
            character=character, photos=photos, videos=videos, datasets=datasets, loras=loras, manifest=manifest
        )
        return json.dumps(res, indent=2)

    @mcp.tool(
        name="pull_character_vault",
        description="Pull a character's references and/or LoRAs from their private Hugging Face repos into the local vault.",
    )
    async def pull_character_vault(
        character: str,
        what: Literal["all", "refs", "lora"] = "all",
        dest: str | None = None,
    ) -> str:
        return json.dumps(await svc.pull_character_vault(character=character, what=what, dest=dest), indent=2)

    @mcp.tool(
        name="list_character_vault",
        description="List a character's Hugging Face vault repos (refs + lora) and the local mirror summary.",
    )
    async def list_character_vault(character: str) -> str:
        return json.dumps(await svc.list_character_vault(character=character), indent=2)

    @mcp.tool(
        name="prepare_training_videos",
        description=(
            "Slice a folder of raw .mp4 videos at native FPS into 8n+1 training clips in clips/ "
            "(97f for <=45fps, 217f for >45fps, dropping short tails) and optionally emit an "
            "unfilled Disentangled Caption JSON template (dataset_manifest.template.json)."
        ),
    )
    async def prepare_training_videos(
        source_dir: str,
        output_dir: str | None = None,
        character_name: str | None = None,
        trigger_word: str | None = None,
        high_fps_threshold: float = 45.0,
        standard_target_frames: int = 97,
        high_fps_target_frames: int = 217,
        crf: int = 17,
        split_on_scene_cuts: bool = False,
        caption_template: CaptionTemplateArch = "none",
        write_aitoolkit_config: bool = False,
    ) -> str:
        res = await svc.prepare_training_videos(
            source_dir=source_dir,
            output_dir=output_dir,
            character_name=character_name,
            trigger_word=trigger_word,
            high_fps_threshold=high_fps_threshold,
            standard_target_frames=standard_target_frames,
            high_fps_target_frames=high_fps_target_frames,
            crf=crf,
            split_on_scene_cuts=split_on_scene_cuts,
            caption_template=caption_template,
            write_aitoolkit_config=write_aitoolkit_config,
        )
        return json.dumps(res, indent=2)

    @mcp.tool(
        name="start_lora_training",
        description="Upload 15-40 reference images to remote /dev/shm and launch detached FLUX, Wan 2.2, and/or LTX-2.3 LoRA training.",
    )
    async def start_lora_training(
        character_name: str,
        local_dataset_dir: str,
        trigger_word: str,
        train_flux: bool = True,
        train_wan22: bool = False,
        train_ltx23: bool = True,
    ) -> str:
        res = await svc.start_lora_training(
            character_name=character_name,
            local_dataset_dir=local_dataset_dir,
            trigger_word=trigger_word,
            train_flux=train_flux,
            train_wan22=train_wan22,
            train_ltx23=train_ltx23,
        )
        return json.dumps(res, indent=2)

    @mcp.tool(
        name="get_job_status",
        description="Poll detached LoRA training progress and optionally Pull-and-Purge finished .safetensors weights.",
    )
    async def get_job_status(job_id: str, collect_if_complete: bool = True) -> str:
        return json.dumps(
            await svc.get_job_status(job_id=job_id, collect_if_complete=collect_if_complete),
            indent=2,
        )

    @mcp.tool(
        name="import_or_init_story_bible",
        title="Import Story or StudioMode Bible",
        description=(
            "Ingest a raw Story JSON or a StudioMode project.json into ~/ComfyFactory/outputs/<project_name>/, "
            "resolve scene-to-scene wardrobe & prop continuity, and stage the full storyboard in Director Studio."
        ),
        meta=INLINE_META,
    )
    async def import_or_init_story_bible(
        project_name: str,
        story_or_bible_path: str | None = None,
        raw_story_json: str | None = None,
        title: str | None = None,
    ) -> CallToolResult:
        res = await svc.import_or_init_story_bible(
            project_name=project_name,
            story_or_bible_path=story_or_bible_path,
            raw_story_json=raw_story_json,
            title=title,
        )
        state = await svc.get_studio_state(project_name=project_name)
        state["requested_tab"] = "keyframes"
        state["last_action"] = res
        return _tool_result(
            f"Staged '{project_name}' storyboard ({res['scene_count']} scenes, {res['staged_shot_count']} shots).",
            state,
        )

    @mcp.tool(
        name="generate_character_portrait",
        title="Generate Master Character Portrait",
        description="Generate or update a character's Master Portrait (used by FLUX.1-Kontext-dev to anchor identity across scenes).",
        meta=INLINE_META,
    )
    async def generate_character_portrait(
        project_name: str,
        char_id: str,
        prompt: str | None = None,
        seed: int = 42,
        lora_strength: float = 0.85,
    ) -> CallToolResult:
        res = await svc.generate_character_portrait(
            project_name=project_name,
            char_id=char_id,
            prompt=prompt,
            seed=seed,
            lora_strength=lora_strength,
        )
        state = await svc.get_studio_state(project_name=project_name)
        state["requested_tab"] = "keyframes"
        state["last_action"] = res
        return _tool_result(
            f"Master portrait ready for '{char_id}' at {res['master_portrait_path']}.",
            state,
        )

    @mcp.tool(
        name="build_character_sheet",
        title="Build Character Sheet",
        description=(
            "Compile and render a character's reference sheet with FLUX.3 Image Klein "
            "(multi-reference). Call with dry_run=True first: it returns the compiled prompt and the "
            "role of each reference image without touching a pod."
        ),
        meta=INLINE_META,
    )
    async def build_character_sheet(
        project_name: str,
        char_id: str,
        layout: str = "standard",
        seed: int = 42,
        dry_run: bool = False,
        extra_notes: str = "",
    ) -> CallToolResult:
        res = await svc.build_character_sheet(
            project_name=project_name,
            char_id=char_id,
            layout=layout,
            seed=seed,
            dry_run=dry_run,
            extra_notes=extra_notes,
        )
        state = await svc.get_studio_state(project_name=project_name)
        state["requested_tab"] = "keyframes"
        state["last_action"] = res
        if dry_run:
            return _tool_result(
                f"Planned a '{res['layout']['name']}' sheet for '{char_id}' "
                f"({res['width']}x{res['height']}, {res['reference_count']} reference(s)) - "
                "nothing was rendered.",
                state,
            )
        return _tool_result(
            f"Character sheet ready for '{char_id}' at {res['character_sheet_path']}.",
            state,
        )

    @mcp.tool(
        name="generate_scene_keyframes",
        title="Generate Scene First Frames",
        description="Generate first frames (start_frame) for all shots in a scene (or whole storyboard) under Director supervision.",
        meta=INLINE_META,
    )
    async def generate_scene_keyframes(
        project_name: str,
        scene_id: str | None = None,
        shot_ids: list[str] | None = None,
        force: bool = False,
    ) -> CallToolResult:
        res = await svc.generate_scene_keyframes(
            project_name=project_name,
            scene_id=scene_id,
            shot_ids=shot_ids,
            force=force,
        )
        first_shot = res["shot_ids"][0] if res.get("shot_ids") else None
        state = await svc.get_studio_state(project_name=project_name, shot_id=first_shot)
        state["requested_tab"] = "keyframes"
        state["last_action"] = res
        return _tool_result(
            f"Generated {res['count']} keyframe(s) for '{project_name}' (scene={scene_id or 'all'}).",
            state,
        )

    @mcp.tool(
        name="generate_shot_keyframes",
        title="Generate Start/End Keyframes",
        description="Generate FLUX Start Frame (and optional Kontext-anchored End Frame) for pre-render review.",
        meta=INLINE_META,
    )
    async def generate_shot_keyframes(
        project_name: str,
        shot_id: str,
        character_name: str,
        start_prompt: str,
        end_prompt: str | None = None,
        negative_prompt: str = "blurry, deformed hands, extra fingers, plastic skin, watermark",
        lora_strength: float = 0.85,
        seed: int = 42,
        last_frame_handoff_shot_id: str | None = None,
    ) -> CallToolResult:
        res = await svc.generate_shot_keyframes(
            project_name=project_name,
            shot_id=shot_id,
            character_name=character_name,
            start_prompt=start_prompt,
            end_prompt=end_prompt,
            negative_prompt=negative_prompt,
            lora_strength=lora_strength,
            seed=seed,
            last_frame_handoff_shot_id=last_frame_handoff_shot_id,
        )
        state = await svc.get_studio_state(project_name=project_name, shot_id=shot_id)
        state["requested_tab"] = "keyframes"
        state["last_action"] = res
        return _tool_result(
            f"Keyframes ready for '{project_name}/{shot_id}' (awaiting approval before video render).",
            state,
        )

    @mcp.tool(
        name="regenerate_shot_keyframe",
        title="Regenerate Keyframe",
        description="Re-roll, rebuild with editing suggestions (FLUX Kontext), or mask-inpaint (Brush/SAM2) a Start or End keyframe.",
        meta=INLINE_META,
    )
    async def regenerate_shot_keyframe(
        project_name: str,
        shot_id: str,
        which: Literal["start", "end"] = "start",
        prompt: str | None = None,
        edit_suggestion: str | None = None,
        mask_image_path: str | None = None,
        mask_target_text: str | None = None,
        repair_engine: Literal["kontext", "fill"] = "kontext",
        denoise: float = 0.65,
        seed: int | None = None,
    ) -> CallToolResult:
        res = await svc.regenerate_shot_keyframe(
            project_name=project_name,
            shot_id=shot_id,
            which=which,
            prompt=prompt,
            edit_suggestion=edit_suggestion,
            mask_image_path=mask_image_path,
            mask_target_text=mask_target_text,
            repair_engine=repair_engine,
            denoise=denoise,
            seed=seed,
        )
        state = await svc.get_studio_state(project_name=project_name, shot_id=shot_id)
        state["requested_tab"] = "keyframes"
        state["last_action"] = res
        return _tool_result(f"Regenerated {which} keyframe for '{project_name}/{shot_id}'.", state)

    @mcp.tool(
        name="approve_and_render_video",
        title="Approve & Render Video",
        description=(
            "Approve Start/End keyframes and render LTX-2.3/LTX-2.5 joint AV (25-step hero dev + FLF2V "
            "guides by default) or Wan 2.2 MoE video. duration_sec is the BIBLE length; the render is "
            "longer by length_buffer_sec (default +2 s) so the editor trims to the beat — pass 0 for an "
            "exact-length render. LTX Stage-2 refine: stage2_mode='distilled' "
            "(default, Stage-2 distilled LoRA) / 'dev_refine' (longer dev refine) / 'baseline'; "
            "diagnostic_stage1_decode=True also saves <shot>_stage1_preview.mp4."
        ),
        meta=INLINE_META,
    )
    async def approve_and_render_video(
        project_name: str,
        shot_id: str,
        prompt: str | None = None,
        duration_sec: float = 5.0,
        driving_video_path: str | None = None,
        audio_wav_path: str | None = None,
        use_fast_distill_lora: bool | None = None,
        lora_strength: float | None = None,
        seed: int | None = None,
        engine: Literal["wan22", "ltx23", "ltx25"] | None = None,
        enable_flf2v_guides: bool | None = None,
        start_guide_strength: float = 1.0,
        end_guide_strength: float = 0.80,
        ic_lora_name: str | None = None,
        ic_lora_strength: float = 0.85,
        load_character_lora: bool = True,
        stage2_mode: Literal["distilled", "dev_refine", "baseline"] = "distilled",
        stage2_steps: int | None = None,
        stage2_cfg: float | None = None,
        stage2_sigmas: str | None = None,
        stage2_strength: float | None = None,
        diagnostic_stage1_decode: bool = False,
        length_buffer_sec: float | None = None,
    ) -> CallToolResult:
        res = await svc.approve_and_render_video(
            project_name=project_name,
            shot_id=shot_id,
            prompt=prompt,
            duration_sec=duration_sec,
            driving_video_path=driving_video_path,
            audio_wav_path=audio_wav_path,
            use_fast_distill_lora=use_fast_distill_lora,
            lora_strength=lora_strength,
            seed=seed,
            engine=engine,
            enable_flf2v_guides=enable_flf2v_guides,
            start_guide_strength=start_guide_strength,
            end_guide_strength=end_guide_strength,
            ic_lora_name=ic_lora_name,
            ic_lora_strength=ic_lora_strength,
            load_character_lora=load_character_lora,
            stage2_mode=stage2_mode,
            stage2_steps=stage2_steps,
            stage2_cfg=stage2_cfg,
            stage2_sigmas=stage2_sigmas,
            stage2_strength=stage2_strength,
            diagnostic_stage1_decode=diagnostic_stage1_decode,
            length_buffer_sec=length_buffer_sec,
        )
        state = await svc.get_studio_state(project_name=project_name, shot_id=shot_id)
        state["requested_tab"] = "timeline"
        state["last_action"] = res
        resolved_eng = res.get("manifest", {}).get("engine", engine or "auto")
        return _tool_result(f"Rendered {resolved_eng} shot '{project_name}/{shot_id}'.", state)

    @mcp.tool(
        name="render_shot",
        title="Render Shot",
        description=(
            "Generate Start/End keyframes and either pause for review in Director Studio "
            "(require_keyframe_approval=True) or render Wan 2.2 / LTX-2.3 immediately."
        ),
        meta=INLINE_META,
    )
    async def render_shot(
        project_name: str,
        shot_id: str,
        character_name: str,
        start_prompt: str,
        end_prompt: str | None = None,
        negative_prompt: str = "blurry, deformed hands, extra fingers, plastic skin, watermark",
        duration_sec: float = 5.0,
        driving_video_path: str | None = None,
        audio_wav_path: str | None = None,
        lora_strength: float = 0.85,
        seed: int = 42,
        require_keyframe_approval: bool = True,
        use_fast_distill_lora: bool | None = None,
        last_frame_handoff_shot_id: str | None = None,
        engine: Literal["wan22", "ltx23", "ltx25"] | None = None,
        enable_flf2v_guides: bool | None = None,
        start_guide_strength: float = 1.0,
        end_guide_strength: float = 0.80,
        ic_lora_name: str | None = None,
        ic_lora_strength: float = 0.85,
    ) -> CallToolResult:
        res = await svc.render_shot(
            project_name=project_name,
            shot_id=shot_id,
            character_name=character_name,
            start_prompt=start_prompt,
            end_prompt=end_prompt,
            negative_prompt=negative_prompt,
            duration_sec=duration_sec,
            driving_video_path=driving_video_path,
            audio_wav_path=audio_wav_path,
            lora_strength=lora_strength,
            seed=seed,
            require_keyframe_approval=require_keyframe_approval,
            use_fast_distill_lora=use_fast_distill_lora,
            last_frame_handoff_shot_id=last_frame_handoff_shot_id,
            engine=engine,
            enable_flf2v_guides=enable_flf2v_guides,
            start_guide_strength=start_guide_strength,
            end_guide_strength=end_guide_strength,
            ic_lora_name=ic_lora_name,
            ic_lora_strength=ic_lora_strength,
        )
        state = await svc.get_studio_state(project_name=project_name, shot_id=shot_id)
        state["requested_tab"] = "keyframes" if require_keyframe_approval else "timeline"
        state["last_action"] = res
        return _tool_result(
            f"render_shot status={res['status']} for '{project_name}/{shot_id}'.",
            state,
        )

    @mcp.tool(
        name="extract_and_repair_frame",
        title="Extract & Repair Frame K",
        description="Lock frames 0..K-1 losslessly and repair Frame K via Kontext or Fill + Florence-2/SAM2.",
        meta=INLINE_META,
    )
    async def extract_and_repair_frame(
        source_video_path: str,
        frame_index: int,
        character_name: str,
        repair_prompt: str,
        mask_target_text: str | None = None,
        mask_image_path: str | None = None,
        repair_engine: Literal["kontext", "fill"] = "kontext",
        inpaint_denoise: float = 0.65,
        project_name: str | None = None,
        shot_id: str | None = None,
    ) -> CallToolResult:
        res = await svc.extract_and_repair_frame(
            source_video_path=source_video_path,
            frame_index=frame_index,
            character_name=character_name,
            repair_prompt=repair_prompt,
            mask_target_text=mask_target_text,
            mask_image_path=mask_image_path,
            repair_engine=repair_engine,
            inpaint_denoise=inpaint_denoise,
            project_name=project_name,
            shot_id=shot_id,
        )
        state = await svc.get_studio_state(project_name=project_name, shot_id=shot_id)
        state["requested_tab"] = "timeline"
        state["last_action"] = res
        return _tool_result(
            f"Repaired frame {frame_index} (seam_score={res['checkpoint']['seam_continuity_score']}).",
            state,
        )

    @mcp.tool(
        name="continue_from_repaired_frame",
        title="Continue Branch From Frame K",
        description="Continue forward from repaired Frame K: carry/pivot on Wan 2.2 (4k+1), or the LTX video stage when the shot's engine is LTX.",
        meta=INLINE_META,
    )
    async def continue_from_repaired_frame(
        checkpoint_dir: str,
        character_name: str,
        mode: Literal["carry", "pivot"],
        continuation_prompt: str | None = None,
        audio_wav_path: str | None = None,
        end_keyframe_prompt: str | None = None,
        driving_video_path: str | None = None,
        target_total_frames: int | None = None,
        lora_strength: float = 0.85,
        seed: int = 42,
        project_name: str | None = None,
        shot_id: str | None = None,
    ) -> CallToolResult:
        res = await svc.continue_from_repaired_frame(
            checkpoint_dir=checkpoint_dir,
            character_name=character_name,
            mode=mode,
            continuation_prompt=continuation_prompt,
            audio_wav_path=audio_wav_path,
            end_keyframe_prompt=end_keyframe_prompt,
            driving_video_path=driving_video_path,
            target_total_frames=target_total_frames,
            lora_strength=lora_strength,
            seed=seed,
        )
        state = await svc.get_studio_state(project_name=project_name, shot_id=shot_id)
        state["requested_tab"] = "timeline"
        state["last_action"] = res
        return _tool_result(
            f"Created branch {res['branch']['branch_id']} (mode={mode}).",
            state,
        )

    @mcp.tool(
        name="export_or_compose_story",
        description="Concatenate shots and optionally apply RIFE VFI + MMAudio foley into final project MP4.",
    )
    async def export_or_compose_story(
        project_name: str,
        shot_ids: list[str] | None = None,
        apply_rife: bool = True,
        target_fps: int = 48,
        add_mmaudio_prompt: str | None = None,
    ) -> str:
        return json.dumps(
            await svc.export_or_compose_story(
                project_name=project_name,
                shot_ids=shot_ids,
                apply_rife=apply_rife,
                target_fps=target_fps,
                add_mmaudio_prompt=add_mmaudio_prompt,
            ),
            indent=2,
        )

    @mcp.tool(
        name="inspect_or_patch_node",
        description="Surgically patch a single node input in a ComfyUI workflow JSON.",
    )
    async def inspect_or_patch_node(
        workflow_name: str,
        node_id: str,
        input_key: str,
        new_value: Any,
        save_copy_name: str | None = None,
    ) -> str:
        return json.dumps(
            await svc.inspect_or_patch_node(
                workflow_name=workflow_name,
                node_id=node_id,
                input_key=input_key,
                new_value=new_value,
                save_copy_name=save_copy_name,
            ),
            indent=2,
        )

    @mcp.tool(
        name="pull_live_workflow",
        description="Pull the active or most recent ComfyUI API graph from localhost:8188 into workflows/.",
    )
    async def pull_live_workflow(output_name: str) -> str:
        return json.dumps(await svc.pull_live_workflow(output_name), indent=2)

    # --- App-Only Tools (Hidden from LLM trajectory; keep large media payloads out of model context) ---

    @mcp.tool(name="app_get_studio_state", meta=APP_ONLY_META)
    async def app_get_studio_state(
        project_name: str | None = None,
        shot_id: str | None = None,
    ) -> CallToolResult:
        state = await svc.get_studio_state(project_name=project_name, shot_id=shot_id)
        return _tool_result("studio state", state)

    @mcp.tool(name="app_get_media_data_url", meta=APP_ONLY_META)
    def app_get_media_data_url(file_path: str, max_width: int = 1280) -> CallToolResult:
        res = svc.get_media_data_url(file_path=file_path, max_width=max_width)
        return _tool_result("media payload", res)

    @mcp.tool(name="app_extract_video_frame", meta=APP_ONLY_META)
    def app_extract_video_frame(video_path: str, frame_index: int) -> CallToolResult:
        res = svc.extract_video_frame_data_url(video_path=video_path, frame_index=frame_index)
        return _tool_result("frame payload", res)

    @mcp.tool(name="app_save_painted_mask", meta=APP_ONLY_META)
    def app_save_painted_mask(
        project_name: str,
        shot_id: str,
        mask_data_url: str,
        label: str = "brush_mask",
    ) -> CallToolResult:
        res = svc.save_painted_mask(
            project_name=project_name,
            shot_id=shot_id,
            mask_data_url=mask_data_url,
            label=label,
        )
        return _tool_result("mask saved", res)

    return mcp, svc


def main() -> None:
    mcp, _ = create_mcp_server()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
