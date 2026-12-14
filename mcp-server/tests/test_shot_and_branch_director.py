"""End-to-end director tests using real FFmpeg synthetic video/audio + mocked cloud execution."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from comfy_factory_mcp.comfy_client import ComfyUIClient
from comfy_factory_mcp.config import FactorySettings, ensure_data_dirs
from comfy_factory_mcp.lora_trainer import LoRATrainer
from comfy_factory_mcp.models import CharacterSpec, KeyframeState, ShotManifest
from comfy_factory_mcp.qa_metrics import FFMPEG_BIN, probe_media_info
from comfy_factory_mcp.shot_director import (
    MAX_SHOT_LENGTH_BUFFER_SEC,
    ShotDirector,
    compute_ltx_shot_frames,
    compute_wan_continuation_frames,
    compute_wan_shot_frames,
    resolve_render_duration,
)


def _make_synthetic_clip(out_mp4: Path, duration_sec: float = 3.375, fps: int = 24) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            FFMPEG_BIN,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={duration_sec}:size=320x180:rate={fps}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ],
        check=True,
    )


def _make_synthetic_wav(out_wav: Path, duration_sec: float = 2.0) -> None:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            FFMPEG_BIN,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={duration_sec}",
            str(out_wav),
        ],
        check=True,
    )


class FakeTunnel:
    """Mock SSH tunnel transferring synthetic test artifacts on upload/download."""

    def __init__(self, work_tmp: Path) -> None:
        self.work_tmp = work_tmp
        self.purged_paths: list[str] = []

    async def rsync_upload(self, local_path: Path, remote_dir: str) -> None:
        assert local_path.exists()

    async def rsync_download(self, remote_path: str, local_dest: Path) -> None:
        local_dest.parent.mkdir(parents=True, exist_ok=True)
        if local_dest.suffix == ".png":
            color = (30, 120, 220) if "start" in local_dest.name else (220, 110, 40)
            Image.new("RGB", (320, 180), color).save(local_dest)
        elif local_dest.suffix == ".mkv":
            tmp_mp4 = self.work_tmp / f"gen_{local_dest.stem}.mp4"
            _make_synthetic_clip(tmp_mp4, duration_sec=1.5, fps=24)
            subprocess.run(
                [FFMPEG_BIN, "-y", "-v", "error", "-i", str(tmp_mp4), "-c:v", "ffv1", str(local_dest)],
                check=True,
            )
        elif local_dest.suffix == ".mp4":
            _make_synthetic_clip(local_dest, duration_sec=3.375, fps=24)

    async def purge_remote(self, remote_path: str) -> None:
        self.purged_paths.append(remote_path)


class FakeComfyClient(ComfyUIClient):
    def __init__(self, workflows_dir: Path) -> None:
        super().__init__(workflows_dir)
        self.freed_vram = 0
        self.queued: list[dict] = []

    async def free_vram(self, unload_models: bool = True, free_memory: bool = True) -> None:
        self.freed_vram += 1

    async def upload_image(self, image_path: Path, subfolder: str = "") -> str:
        assert image_path.exists()
        return f"{subfolder}/{image_path.name}" if subfolder else image_path.name

    async def queue_and_wait(self, workflow: dict, *, timeout_sec: float = 900.0) -> dict:
        self.queued.append(workflow)
        return {"ok": True}


def test_wan_4k_plus_1_frame_math() -> None:
    assert compute_wan_continuation_frames(36) == (37, 36)
    assert compute_wan_continuation_frames(1) == (5, 1)
    assert compute_wan_continuation_frames(37) == (41, 37)
    assert compute_wan_continuation_frames(40) == (41, 40)
    assert (compute_wan_shot_frames(5.0, 24) - 1) % 4 == 0


def test_shot_length_buffer_math() -> None:
    """The +2 s studio buffer: render = bible + buffer, floored by any supplied voice track."""
    # Buffer disabled reproduces the pre-buffer behaviour exactly (opt-out path).
    assert resolve_render_duration(3.5, 0.0) == 3.5
    # The studio default: a 3.5 s beat renders 5.5 s so the editor trims to the beat.
    assert resolve_render_duration(3.5, 2.0) == 5.5
    # A voice track longer than the buffered render floors it (the line must fit).
    assert resolve_render_duration(3.5, 2.0, audio_duration_sec=7.0) == 7.0
    # A shorter voice track must not shrink the buffered render.
    assert resolve_render_duration(3.5, 2.0, audio_duration_sec=4.0) == 5.5
    # Guardrails.
    with pytest.raises(ValueError):
        resolve_render_duration(3.5, -1.0)
    with pytest.raises(ValueError):
        resolve_render_duration(3.5, MAX_SHOT_LENGTH_BUFFER_SEC + 1)

    # Buffered durations still land on each engine's valid frame grid.
    ltx_frames = compute_ltx_shot_frames(resolve_render_duration(3.5, 2.0), 24)
    assert ltx_frames == 137  # 5.5 s @ 24 fps -> 8k+1
    assert (ltx_frames - 1) % 8 == 0
    wan_frames = compute_wan_shot_frames(resolve_render_duration(3.5, 2.0), 24)
    assert (wan_frames - 1) % 4 == 0


async def test_prompt_enhancement_defaults_off_and_degrades_cleanly(tmp_path: Path) -> None:
    """Enhancement must be inert unless enabled, and must never fail a render when it fails."""
    workflows_dir = Path(__file__).resolve().parents[2] / "workflows"
    settings = FactorySettings(factory_data_dir=tmp_path / "factory")
    ensure_data_dirs(settings)
    director = ShotDirector(settings, FakeComfyClient(workflows_dir), tunnel=FakeTunnel(tmp_path))
    manifest = ShotManifest(
        project_name="p",
        shot_id="s01",
        character_name="c",
        characters=[CharacterSpec(name="c", trigger_word="Leinad")],
        keyframes=KeyframeState(width=1280, height=720),
    )

    # Off by default: the beat passes through untouched and no provenance is recorded.
    prompt, provenance = await director._maybe_expand_prompt(
        manifest=manifest, project={}, stage="video", beat="a beat", target="ltx25", mode="i2v"
    )
    assert prompt == "a beat"
    assert provenance is None

    # Enabled without a key: degrades to the beat but records why (never fails the render).
    enabled = FactorySettings(factory_data_dir=tmp_path / "factory", prompt_enhance=True)
    director2 = ShotDirector(enabled, FakeComfyClient(workflows_dir), tunnel=FakeTunnel(tmp_path))
    prompt2, provenance2 = await director2._maybe_expand_prompt(
        manifest=manifest, project={}, stage="video", beat="a beat", target="ltx25", mode="i2v"
    )
    assert prompt2 == "a beat"
    assert provenance2 is not None
    assert provenance2["stage"] == "video"
    assert provenance2["source"] == "fallback"
    assert any("openrouter_api_key" in w for w in provenance2["warnings"])


async def test_keyframe_gate_and_pause_and_pivot_flow(tmp_path: Path) -> None:
    workflows_dir = Path(__file__).resolve().parents[2] / "workflows"
    settings = FactorySettings(factory_data_dir=tmp_path / "factory")
    ensure_data_dirs(settings)
    tunnel = FakeTunnel(tmp_path)
    comfy = FakeComfyClient(workflows_dir)
    director = ShotDirector(settings, comfy, tunnel=tunnel)  # type: ignore[arg-type]

    # 1. Start/End Keyframe Generation (Pre-Creation Gate)
    kf_manifest = await director.generate_shot_keyframes(
        project_name="pilot",
        shot_id="shot_01",
        character_name="elena",
        start_prompt="elena standing by window",
        end_prompt="elena looking toward doorway",
    )
    assert kf_manifest.keyframes.approved is False
    assert kf_manifest.keyframes.has_end_frame is True
    assert Path(kf_manifest.keyframes.start_frame_path or "").exists()
    assert Path(kf_manifest.keyframes.end_frame_path or "").exists()

    # 2. Re-roll Start Frame only
    rerolled = await director.regenerate_shot_keyframe(
        project_name="pilot",
        shot_id="shot_01",
        which="start",
        prompt="elena standing by sunlit window",
    )
    assert rerolled.keyframes.approved is False
    assert rerolled.keyframes.seed != kf_manifest.keyframes.seed

    # 3. Approve & Render Video (explicitly exercising Wan 2.2 path & 4k+1 continuation)
    rendered = await director.approve_and_render_video(
        project_name="pilot",
        shot_id="shot_01",
        duration_sec=3.375,
        engine="wan22",
    )
    assert comfy.freed_vram >= 1
    assert rendered.keyframes.approved is True
    assert Path(rendered.master_video_path or "").exists()
    assert Path(rendered.contact_strip_path or "").exists()

    # Replace synthetic master with exact 81-frame clip to verify frame-exact slicing
    master = Path(rendered.master_video_path or "")
    tmp_src = tmp_path / "exact_81.mp4"
    _make_synthetic_clip(tmp_src, duration_sec=81 / 24.0, fps=24)
    subprocess.run([FFMPEG_BIN, "-y", "-v", "error", "-i", str(tmp_src), "-c:v", "ffv1", str(master)], check=True)
    assert probe_media_info(master)["frame_count"] == 81

    # 4. Extract & Repair Frame 45
    ckpt = await director.extract_and_repair_frame(
        source_video_path=str(master),
        frame_index=45,
        character_name="elena",
        repair_prompt="fix right hand gripping mug",
        mask_target_text="right hand",
        project_name="pilot",
        shot_id="shot_01",
    )
    assert Path(ckpt.locked_prefix_path).exists()
    assert probe_media_info(Path(ckpt.locked_prefix_path))["frame_count"] == 45
    assert ckpt.seam_continuity_score is not None and 0.0 <= ckpt.seam_continuity_score <= 1.0

    # 5. Continue forward (pivot, then carry with a voice track)
    pivot_branch = await director.continue_from_repaired_frame(
        checkpoint_dir=ckpt.checkpoint_dir,
        character_name="elena",
        mode="pivot",
        continuation_prompt="looks suspiciously toward the door",
        engine="wan22",
    )
    assert pivot_branch.wan_frames_requested == 37
    assert pivot_branch.tail_frames_kept == 36
    assert Path(pivot_branch.branched_preview_path).exists()

    # C2: the LatentSync bypass is gone; a supplied voice track is still muxed onto the branch.
    wav_file = settings.voices_dir / "line_01.wav"
    _make_synthetic_wav(wav_file, duration_sec=2.0)
    carry_branch = await director.continue_from_repaired_frame(
        checkpoint_dir=ckpt.checkpoint_dir,
        character_name="elena",
        mode="carry",
        audio_wav_path=str(wav_file),
    )
    assert carry_branch.mode == "carry"
    assert carry_branch.audio_wav_path == str(wav_file)
    assert Path(carry_branch.branched_preview_path).exists()
    assert len(tunnel.purged_paths) > 0


async def test_ltx23_shot_math_dev25_and_lean_lora_script(tmp_path: Path) -> None:
    assert compute_ltx_shot_frames(5.0, 24) == 121
    for dur in (2.0, 3.375, 5.0):
        assert (compute_ltx_shot_frames(dur, 24) - 1) % 8 == 0

    workflows_dir = Path(__file__).resolve().parents[2] / "workflows"
    settings = FactorySettings(factory_data_dir=tmp_path / "factory")
    ensure_data_dirs(settings)
    (settings.loras_dir / "leinad").mkdir(parents=True, exist_ok=True)
    (settings.loras_dir / "leinad" / "leinad_ltx23.safetensors").write_bytes(b"stub")

    tunnel = FakeTunnel(tmp_path)
    comfy = FakeComfyClient(workflows_dir)
    director = ShotDirector(settings, comfy, tunnel=tunnel)  # type: ignore[arg-type]

    kf = await director.generate_shot_keyframes(
        project_name="ltx_test",
        shot_id="sh01",
        character_name="leinad",
        start_prompt="close-up on overpass",
    )
    kf.characters = [CharacterSpec(name="leinad", trigger_word="leinad", mode="lora")]
    director.save_shot_manifest(director.shot_dir("ltx_test", "sh01"), kf)

    rendered = await director.approve_and_render_video(
        project_name="ltx_test",
        shot_id="sh01",
        prompt="rain falls in close-up as he speaks",
        duration_sec=5.0,
        use_fast_distill_lora=False,
    )
    assert rendered.engine == "ltx23"
    # Render provenance is registered on the manifest
    assert rendered.render_engine == "ltx23"
    assert rendered.rendered_at is not None
    assert rendered.render_run_id and rendered.render_run_id.startswith("vid_")
    assert rendered.prompt.startswith("leinad, ")

    wf = comfy.queued[-1]
    assert "2" not in wf  # Distilled LoRA bypassed in 25-step dev mode
    assert "3" in wf and "leinad_ltx23.safetensors" in wf["3"]["inputs"]["lora_name"]
    assert wf["20"]["inputs"]["steps"] == 25
    assert wf["21"]["inputs"]["cfg"] == 3.0
    assert wf["35"]["class_type"] == "LTXVTiledVAEDecode"
    assert wf["35"]["inputs"]["working_dtype"] == "float32"
    assert wf["17"]["class_type"] == "LTXVAddGuide"
    assert wf["17"]["inputs"]["strength"] == 1.0
    assert wf["24"]["class_type"] == "LTXVCropGuides"
    assert wf["34"]["class_type"] == "LTXVCropGuides"
    assert "9" not in wf and "40" not in wf and "41" not in wf
    assert "301" not in wf
    assert all("CharacterSheet" not in str(n.get("inputs", {}).get("lora_name", "")) for n in wf.values())

    # Test FLF2V End Keyframe + default Hero Dev (use_fast_distill_lora=None -> False) + IC-LoRA
    kf_flf = await director.generate_shot_keyframes(
        project_name="ltx_test",
        shot_id="sh02_flf2v",
        character_name="leinad",
        start_prompt="close-up looking left",
        end_prompt="close-up looking right",
    )
    kf_flf.characters = [CharacterSpec(name="leinad", trigger_word="leinad", mode="lora")]
    director.save_shot_manifest(director.shot_dir("ltx_test", "sh02_flf2v"), kf_flf)

    await director.approve_and_render_video(
        project_name="ltx_test",
        shot_id="sh02_flf2v",
        prompt="slowly turns head toward camera",
        duration_sec=5.0,
        engine="ltx23",
        ic_lora_name="ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors",
    )
    wf_flf = comfy.queued[-1]
    assert "2" not in wf_flf  # Defaults to 25-step hero dev on ltx23
    assert wf_flf["20"]["inputs"]["steps"] == 25
    assert wf_flf["21"]["inputs"]["cfg"] == 3.0
    assert wf_flf["17"]["inputs"]["strength"] == 1.0
    assert wf_flf["40"]["class_type"] == "LTXVAddGuide"
    assert wf_flf["40"]["inputs"]["frame_idx"] == -1
    assert wf_flf["40"]["inputs"]["strength"] == 0.8
    assert wf_flf["41"]["class_type"] == "LTXVAddGuide"
    assert wf_flf["41"]["inputs"]["frame_idx"] == -1
    assert wf_flf["34"]["class_type"] == "LTXVCropGuides"
    assert wf_flf["35"]["inputs"]["latents"] == ["34", 2]
    assert wf_flf["35"]["inputs"]["working_dtype"] == "float32"
    assert "301" in wf_flf and "ic-lora-union-control" in wf_flf["301"]["inputs"]["lora_name"]

    script = LoRATrainer.build_remote_training_script(
        job_id="job_1",
        character_name="leinad",
        trigger_word="leinad",
        remote_dataset_dir="/dev/shm/factory_scratch/datasets/job_1",
        remote_job_dir="/dev/shm/factory_scratch/jobs/job_1",
        train_flux=False,
        train_wan22=False,
        train_ltx23=True,
    )
    assert "rank: 32" in script
    assert "type: first_frame" in script
    assert "probability: 0.5" in script
    assert "[1024, 1024, 1]" in script
    assert "Qwen" not in script
    assert "Qwen" not in script


async def test_ltx25_render_without_character_lora(tmp_path: Path) -> None:
    """LTX-2.5 render with load_character_lora=False: 2.5 loaders, no LoRA node, no distilled node."""
    workflows_dir = Path(__file__).resolve().parents[2] / "workflows"
    settings = FactorySettings(factory_data_dir=tmp_path / "factory")
    ensure_data_dirs(settings)
    # A matching character LoRA exists on disk, but the test must NOT load it.
    (settings.loras_dir / "leinad").mkdir(parents=True, exist_ok=True)
    (settings.loras_dir / "leinad" / "leinad_ltx23.safetensors").write_bytes(b"stub")

    tunnel = FakeTunnel(tmp_path)
    comfy = FakeComfyClient(workflows_dir)
    director = ShotDirector(settings, comfy, tunnel=tunnel)  # type: ignore[arg-type]

    kf = await director.generate_shot_keyframes(
        project_name="ltx25_test",
        shot_id="sh01",
        character_name="leinad",
        start_prompt="packed metro car interior",
    )
    kf.characters = [CharacterSpec(name="leinad", trigger_word="leinad", mode="lora")]
    director.save_shot_manifest(director.shot_dir("ltx25_test", "sh01"), kf)

    rendered = await director.approve_and_render_video(
        project_name="ltx25_test",
        shot_id="sh01",
        prompt="packed metro car ambience",
        duration_sec=5.0,
        use_fast_distill_lora=False,
        engine="ltx25",
        load_character_lora=False,
    )
    assert rendered.engine == "ltx25"
    assert rendered.render_engine == "ltx25"
    assert rendered.rendered_at is not None
    assert rendered.render_run_id and rendered.render_run_id.startswith("vid_")

    # Test-phase registry: parameters + executed graph are persisted next to the shot
    assert rendered.render_params is not None
    assert (
        rendered.render_params["graph"]["unet"]
        == "ltx-2.5-22b-dev-transformer-comfy-int8-convrot.safetensors"
    )
    shot_dir = director.shot_dir("ltx25_test", "sh01")
    assert (shot_dir / "workflow_executed.json").exists()
    assert (shot_dir / "render_log.jsonl").read_text(encoding="utf-8").strip()

    wf = comfy.queued[-1]
    # LTX-2.5 loaders (transformer + Gemma-4 CLIPLoader type=ltxv)
    assert wf["1"]["inputs"]["unet_name"] == "ltx-2.5-22b-dev-transformer-comfy-int8-convrot.safetensors"
    assert wf["4"]["class_type"] == "CLIPLoader"
    assert wf["4"]["inputs"]["type"] == "ltxv"
    # No character LoRA loaded -> node 3 bypassed; distilled bypassed in 25-step dev
    assert "3" not in wf
    assert "2" not in wf
    # Stage-1 guider model rewired down to the base transformer
    assert wf["21"]["inputs"]["model"] == ["1", 0]
    assert wf["35"]["inputs"]["working_dtype"] == "float32"

