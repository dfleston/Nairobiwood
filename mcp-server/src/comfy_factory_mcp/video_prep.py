"""Native-FPS 8n+1 video slicing for LTX-2.3 LoRA datasets and selectable unfilled caption templates."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any, Literal

from PIL import Image

from comfy_factory_mcp.config import FactorySettings, resolve_safe_path, resolve_safe_user_media_dir
from comfy_factory_mcp.qa_metrics import FFMPEG_BIN, FFPROBE_BIN

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

CaptionTemplateArch = Literal["none", "ltx23_av", "flux_dev", "wan22_low_noise"]

DISENTANGLED_MANIFEST_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "Nairobiwood Disentangled Dataset Manifest",
    "type": "object",
    "required": ["character_id", "trigger_word", "target_architecture", "samples"],
    "properties": {
        "character_id": {"type": "string", "pattern": "^[a-zA-Z0-9_-]+$"},
        "trigger_word": {"type": "string"},
        "target_architecture": {
            "type": "string",
            "enum": ["ltx23_av", "flux_dev", "wan22_low_noise"],
        },
        "samples": {
            "type": "array",
            "minItems": 15,
            "maxItems": 30,
            "items": {
                "type": "object",
                "required": [
                    "file",
                    "resolution",
                    "framing",
                    "disentangled_tags",
                    "compiled_caption",
                ],
                "properties": {
                    "file": {"type": "string"},
                    "resolution": {"type": "string", "pattern": "^(768|1024)x(768|1024)$"},
                    "framing": {
                        "type": "string",
                        "enum": ["tight_head_and_shoulders", "close_up", "medium_close_up"],
                    },
                    "disentangled_tags": {
                        "type": "object",
                        "required": ["pose_and_gaze", "wardrobe", "lighting_and_env"],
                        "properties": {
                            "pose_and_gaze": {"type": "string"},
                            "wardrobe": {"type": "string"},
                            "lighting_and_env": {"type": "string"},
                            "vocal_and_audio_action": {"type": "string"},
                        },
                    },
                    "compiled_caption": {"type": "string"},
                },
            },
        },
    },
}


def _parse_rate(rate_raw: str | None) -> float:
    if not rate_raw:
        return 0.0
    if "/" in rate_raw:
        num_s, den_s = rate_raw.split("/", 1)
        num = float(num_s)
        den = float(den_s)
        return num / den if den > 0 else 0.0
    return float(rate_raw)


def _probe_video_for_prep(video_path: Path) -> dict[str, Any]:
    """Probe native avg_frame_rate (avoiding VFR r_frame_rate container traps), resolution, and audio."""
    cmd = [
        FFPROBE_BIN,
        "-v",
        "error",
        "-show_entries",
        "stream=codec_type,width,height,avg_frame_rate,r_frame_rate,nb_frames,duration",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    payload = json.loads(res.stdout)
    streams = payload.get("streams") or []
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v_stream is None:
        raise RuntimeError(f"No video stream found in {video_path}")
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    avg_fps = _parse_rate(v_stream.get("avg_frame_rate"))
    r_fps = _parse_rate(v_stream.get("r_frame_rate"))
    fps = avg_fps if 1.0 <= avg_fps <= 240.0 else r_fps
    if fps <= 0.0:
        fps = 24.0

    dur = float(v_stream.get("duration") or (payload.get("format") or {}).get("duration") or 0.0)
    nb_raw = v_stream.get("nb_frames")
    if nb_raw and str(nb_raw).isdigit():
        frame_count = int(nb_raw)
    elif dur > 0:
        frame_count = max(1, round(dur * fps))
    else:
        frame_count = _count_encoded_packets(video_path)

    return {
        "fps": fps,
        "fps_round": max(1, round(fps)),
        "width": int(v_stream.get("width") or 0),
        "height": int(v_stream.get("height") or 0),
        "duration_sec": dur,
        "frame_count": frame_count,
        "has_audio": has_audio,
    }


def _count_encoded_packets(video_path: Path) -> int:
    """Count exact encoded video packets/frames via ffprobe."""
    cmd = [
        FFPROBE_BIN,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_packets",
        "-show_entries",
        "stream=nb_read_packets",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    return int(out) if out.isdigit() else 0


def _detect_scene_cut_timestamps(video_path: Path, threshold: float = 12.0) -> list[float]:
    """Detect hard scene-cut timestamps (in seconds) using FFmpeg scdet filter."""
    cmd = [
        FFMPEG_BIN,
        "-v",
        "info",
        "-i",
        str(video_path),
        "-vf",
        f"scdet=t={threshold}",
        "-f",
        "null",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    cuts: list[float] = []
    for line in res.stderr.splitlines():
        m = re.search(r"lavfi\.scd\.time:\s*([0-9]+(?:\.[0-9]+)?)", line)
        if m:
            t = float(m.group(1))
            if t > 0.1:
                cuts.append(t)
    return sorted(set(cuts))


def _trim_exact_frames(
    clip_path: Path,
    target_frames: int,
    *,
    crf: int,
    has_audio: bool,
) -> Path:
    """Trim a clip cleanly to an exact 8n + 1 frame count."""
    tmp_trimmed = clip_path.with_name(f".trim_{clip_path.name}")
    cmd = [
        FFMPEG_BIN,
        "-y",
        "-v",
        "error",
        "-i",
        str(clip_path),
        "-frames:v",
        str(target_frames),
        "-c:v",
        "libx264",
        "-crf",
        str(crf),
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
    ]
    if has_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest"])
    else:
        cmd.append("-an")
    cmd.append(str(tmp_trimmed))
    subprocess.run(cmd, check=True)
    tmp_trimmed.replace(clip_path)
    return clip_path


def build_unfilled_caption_template(
    *,
    sample_entries: list[dict[str, str]],
    target_architecture: Literal["ltx23_av", "flux_dev", "wan22_low_noise"],
    character_name: str | None = None,
    trigger_word: str | None = None,
) -> dict[str, Any]:
    """Generate a clean, unfilled Disentangled Dataset Manifest template ready for captioning."""
    samples: list[dict[str, Any]] = []
    for entry in sample_entries:
        tags: dict[str, str] = {
            "pose_and_gaze": "",
            "wardrobe": "",
            "lighting_and_env": "",
        }
        if target_architecture == "ltx23_av":
            tags["vocal_and_audio_action"] = ""
        samples.append(
            {
                "file": entry["file"],
                "resolution": entry["resolution"],
                "framing": "",
                "disentangled_tags": tags,
                "compiled_caption": "",
            }
        )

    return {
        "$schema_reference": DISENTANGLED_MANIFEST_SCHEMA["$schema"],
        "title": DISENTANGLED_MANIFEST_SCHEMA["title"],
        "note": (
            "Unfilled caption template. Populate 'framing', 'disentangled_tags' "
            "(transient pose, wardrobe, lighting, and vocal action only — never permanent facial traits), "
            "and 'compiled_caption' containing trigger_word before training."
        ),
        "character_id": character_name or "",
        "trigger_word": trigger_word or "",
        "target_architecture": target_architecture,
        "samples": samples,
    }


def _build_aitoolkit_yaml(
    *,
    clips_dir: Path,
    character_name: str,
    trigger_word: str,
    num_frames: int,
    frame_step: int,
) -> str:
    char_slug = character_name or "character"
    trig = trigger_word or char_slug.lower()
    return (
        "job: extension\n"
        "config:\n"
        f'  name: "{char_slug}_ltx23_lora"\n'
        "  process:\n"
        "    - type: 'sd_trainer'\n"
        f'      training_folder: "./out/{char_slug}_ltx23"\n'
        "      device: cuda:0\n"
        f'      trigger_word: "{trig}"\n'
        "      network:\n"
        '        type: "lora"\n'
        "        linear: 32\n"
        "        linear_alpha: 32\n"
        "      datasets:\n"
        f'        - folder_path: "{clips_dir}"\n'
        '          caption_ext: "txt"\n'
        "          caption_dropout_rate: 0.05\n"
        f"          num_frames: {num_frames}\n"
        f"          frame_step: {frame_step}\n"
        "          do_audio: true\n"
        "          resolution: [ 768, 1024 ]\n"
        "      train:\n"
        "        batch_size: 1\n"
        "        steps: 1500\n"
        "        gradient_checkpointing: true\n"
        '        optimizer: "adamw8bit"\n'
        "        lr: 1e-4\n"
        '        dtype: "bf16"\n'
        "      model:\n"
        '        name_or_path: "Lightricks/LTX-2.3"\n'
        "        layer_offloading: true\n"
    )


def prepare_training_videos(
    *,
    source_dir: str,
    settings: FactorySettings,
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
) -> dict[str, Any]:
    """Slice raw .mp4 footage into native-FPS 8n+1 training clips and optional unfilled caption template."""
    if standard_target_frames < 9 or (standard_target_frames - 1) % 8 != 0:
        raise ValueError(f"standard_target_frames={standard_target_frames} must satisfy 8n + 1 (>= 9).")
    if high_fps_target_frames < 9 or (high_fps_target_frames - 1) % 8 != 0:
        raise ValueError(f"high_fps_target_frames={high_fps_target_frames} must satisfy 8n + 1 (>= 9).")

    safe_src = resolve_safe_user_media_dir(source_dir, settings, must_exist=True)
    if not safe_src.is_dir():
        raise NotADirectoryError(f"source_dir must be a directory: {safe_src}")

    if output_dir:
        safe_out = resolve_safe_user_media_dir(output_dir, settings)
    elif character_name:
        safe_out = resolve_safe_path(settings.datasets_dir / character_name / "clips", settings)
    else:
        safe_out = safe_src / "clips"
    safe_out.mkdir(parents=True, exist_ok=True)

    mp4_files = [p for p in sorted(safe_src.iterdir()) if p.is_file() and p.suffix.lower() == ".mp4"]
    image_files = [p for p in sorted(safe_src.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    if not mp4_files and not (caption_template != "none" and image_files):
        raise FileNotFoundError(f"No .mp4 videos found in {safe_src}")

    kept_clips: list[dict[str, Any]] = []
    discarded_tails: list[dict[str, Any]] = []
    source_summaries: list[dict[str, Any]] = []
    has_high_fps = False

    tmp_work = safe_out / f".prep_tmp_{uuid.uuid4().hex[:6]}"
    tmp_work.mkdir(parents=True, exist_ok=True)
    try:
        for src_mp4 in mp4_files:
            info = _probe_video_for_prep(src_mp4)
            fps = float(info["fps"])
            fps_round = int(info["fps_round"])
            has_audio = bool(info["has_audio"])
            is_high_fps = fps > high_fps_threshold
            if is_high_fps:
                has_high_fps = True
                target_frames = high_fps_target_frames
                min_usable = max(standard_target_frames, (standard_target_frames - 1) * 2 + 1)
            else:
                target_frames = standard_target_frames
                min_usable = standard_target_frames

            # Optional scene-cut pre-split into continuous takes
            take_inputs: list[Path] = [src_mp4]
            if split_on_scene_cuts:
                cuts = _detect_scene_cut_timestamps(src_mp4)
                if cuts:
                    take_inputs = []
                    boundaries = [0.0, *cuts, float(info["duration_sec"] or 0.0)]
                    for t_idx in range(len(boundaries) - 1):
                        t_start, t_end = boundaries[t_idx], boundaries[t_idx + 1]
                        if t_end - t_start < (min_usable / max(fps, 1.0)):
                            continue
                        take_path = tmp_work / f"{src_mp4.stem}_take_{t_idx:03d}.mp4"
                        cmd_take = [
                            FFMPEG_BIN,
                            "-y",
                            "-v",
                            "error",
                            "-ss",
                            f"{t_start:.6f}",
                            "-to",
                            f"{t_end:.6f}",
                            "-i",
                            str(src_mp4),
                            "-fps_mode",
                            "cfr",
                            "-r",
                            f"{fps:.6f}",
                            "-c:v",
                            "libx264",
                            "-crf",
                            str(crf),
                            "-preset",
                            "fast",
                            "-pix_fmt",
                            "yuv420p",
                        ]
                        if has_audio:
                            cmd_take.extend(["-c:a", "aac", "-b:a", "192k", "-ar", "48000"])
                        else:
                            cmd_take.append("-an")
                        cmd_take.append(str(take_path))
                        subprocess.run(cmd_take, check=True)
                        take_inputs.append(take_path)

            src_kept_count = 0
            src_discarded_count = 0
            global_seg_idx = 0

            for take_file in take_inputs:
                take_info = info if take_file == src_mp4 else _probe_video_for_prep(take_file)
                est_frames = max(target_frames, int(take_info["frame_count"]) + target_frames)
                split_points = [str(k) for k in range(target_frames, est_frames + target_frames, target_frames)]
                seg_pattern = str(tmp_work / f"{take_file.stem}_seg_%03d.mp4")

                cmd_seg = [
                    FFMPEG_BIN,
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(take_file),
                    "-fps_mode",
                    "cfr",
                    "-r",
                    f"{fps:.6f}",
                    "-c:v",
                    "libx264",
                    "-crf",
                    str(crf),
                    "-preset",
                    "fast",
                    "-pix_fmt",
                    "yuv420p",
                    "-g",
                    str(target_frames),
                    "-keyint_min",
                    str(target_frames),
                    "-sc_threshold",
                    "0",
                    "-x264-params",
                    f"keyint={target_frames}:min-keyint={target_frames}:scenecut=0",
                ]
                if has_audio:
                    cmd_seg.extend(["-c:a", "aac", "-b:a", "192k", "-ar", "48000"])
                else:
                    cmd_seg.append("-an")
                cmd_seg.extend(
                    [
                        "-f",
                        "segment",
                        "-segment_frames",
                        ",".join(split_points),
                        "-reset_timestamps",
                        "1",
                        seg_pattern,
                    ]
                )
                subprocess.run(cmd_seg, check=True)

                seg_files = sorted(tmp_work.glob(f"{take_file.stem}_seg_*.mp4"))
                for seg in seg_files:
                    actual_frames = _count_encoded_packets(seg)
                    if actual_frames < min_usable:
                        discarded_tails.append(
                            {
                                "source": src_mp4.name,
                                "temp_segment": seg.name,
                                "actual_frames": actual_frames,
                                "min_usable_frames": min_usable,
                            }
                        )
                        seg.unlink(missing_ok=True)
                        src_discarded_count += 1
                        continue

                    capped = min(actual_frames, target_frames)
                    snapped = ((capped - 1) // 8) * 8 + 1
                    if snapped < min_usable:
                        discarded_tails.append(
                            {
                                "source": src_mp4.name,
                                "temp_segment": seg.name,
                                "actual_frames": actual_frames,
                                "min_usable_frames": min_usable,
                            }
                        )
                        seg.unlink(missing_ok=True)
                        src_discarded_count += 1
                        continue

                    if actual_frames != snapped:
                        _trim_exact_frames(seg, snapped, crf=crf, has_audio=has_audio)
                        actual_frames = _count_encoded_packets(seg)

                    final_name = f"{src_mp4.stem}_{actual_frames}f_{fps_round}fps_{global_seg_idx:03d}.mp4"
                    final_path = safe_out / final_name
                    shutil.move(str(seg), str(final_path))
                    global_seg_idx += 1
                    src_kept_count += 1
                    kept_clips.append(
                        {
                            "file": final_path.name,
                            "path": str(final_path),
                            "source_file": src_mp4.name,
                            "actual_frames": actual_frames,
                            "fps": round(fps, 3),
                            "fps_round": fps_round,
                            "resolution": f"{info['width']}x{info['height']}",
                            "has_audio": has_audio,
                            "is_8n_plus_1": (actual_frames - 1) % 8 == 0,
                        }
                    )

            source_summaries.append(
                {
                    "source": src_mp4.name,
                    "native_fps": round(fps, 3),
                    "fps_round": fps_round,
                    "target_frames": target_frames,
                    "min_usable_frames": min_usable,
                    "kept_clips": src_kept_count,
                    "discarded_tails": src_discarded_count,
                }
            )
    finally:
        shutil.rmtree(tmp_work, ignore_errors=True)

    dataset_root = safe_out.parent if safe_out.name == "clips" else safe_out
    caption_template_path: str | None = None
    if caption_template != "none":
        sample_entries: list[dict[str, str]] = []
        rel_prefix = "clips/" if safe_out.name == "clips" else ""
        for clip in kept_clips:
            sample_entries.append(
                {
                    "file": f"{rel_prefix}{clip['file']}",
                    "resolution": clip["resolution"],
                }
            )
        if not sample_entries and image_files:
            for img_p in image_files:
                with Image.open(img_p) as im:
                    res_str = f"{im.width}x{im.height}"
                sample_entries.append({"file": img_p.name, "resolution": res_str})

        template_obj = build_unfilled_caption_template(
            sample_entries=sample_entries,
            target_architecture=caption_template,
            character_name=character_name,
            trigger_word=trigger_word,
        )
        tpl_path = dataset_root / "dataset_manifest.template.json"
        tpl_path.write_text(json.dumps(template_obj, indent=2), encoding="utf-8")
        caption_template_path = str(tpl_path)

    recommended_sampling = {
        "num_frames": standard_target_frames,
        "frame_step": 2 if has_high_fps else 1,
        "high_vram_option": {
            "num_frames": high_fps_target_frames if has_high_fps else standard_target_frames,
            "frame_step": 1,
        },
    }

    aitoolkit_config_path: str | None = None
    if write_aitoolkit_config:
        cfg_path = dataset_root / "ai_toolkit_ltx23.yaml"
        cfg_path.write_text(
            _build_aitoolkit_yaml(
                clips_dir=safe_out,
                character_name=character_name or safe_src.name,
                trigger_word=trigger_word or "",
                num_frames=standard_target_frames,
                frame_step=2 if has_high_fps else 1,
            ),
            encoding="utf-8",
        )
        aitoolkit_config_path = str(cfg_path)

    return {
        "status": "prepared",
        "source_dir": str(safe_src),
        "output_dir": str(safe_out),
        "source_count": len(mp4_files),
        "kept_clip_count": len(kept_clips),
        "discarded_tail_count": len(discarded_tails),
        "sources": source_summaries,
        "clips": kept_clips,
        "discarded_tails": discarded_tails,
        "caption_template": caption_template,
        "caption_template_path": caption_template_path,
        "aitoolkit_config_path": aitoolkit_config_path,
        "recommended_aitoolkit_sampling": recommended_sampling,
    }
