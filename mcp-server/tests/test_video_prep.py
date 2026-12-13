"""Tests for native-FPS 8n+1 video slicing and selectable unfilled caption JSON templates."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from comfy_factory_mcp.config import FactorySettings, ensure_data_dirs
from comfy_factory_mcp.qa_metrics import FFMPEG_BIN, probe_media_info
from comfy_factory_mcp.video_prep import prepare_training_videos


def _make_video(out_mp4: Path, *, num_frames: int, fps: int, with_audio: bool = False) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    dur = num_frames / fps
    cmd = [
        FFMPEG_BIN,
        "-y",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=duration={dur:.6f}:size=320x180:rate={fps}",
    ]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency=440:duration={dur:.6f}"])
    cmd.extend(["-frames:v", str(num_frames), "-c:v", "libx264", "-pix_fmt", "yuv420p"])
    if with_audio:
        cmd.extend(["-c:a", "aac", "-shortest"])
    cmd.append(str(out_mp4))
    subprocess.run(cmd, check=True)


def test_prepare_training_videos_24fps_and_60fps_8n_plus_1(tmp_path: Path) -> None:
    settings = FactorySettings(factory_data_dir=tmp_path / "factory")
    ensure_data_dirs(settings)
    raw_dir = tmp_path / "raw_footage"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 220 frames @ 24fps -> two 97-frame clips (0..96, 97..193) + 26-frame tail dropped (<97)
    _make_video(raw_dir / "actor_24.mp4", num_frames=220, fps=24, with_audio=True)
    # 425 frames @ 60fps -> one 217-frame clip + 208-frame tail snapped down to 201 (8*25+1 >= 193)
    _make_video(raw_dir / "actor_60.mp4", num_frames=425, fps=60, with_audio=False)
    # 250 frames @ 60fps -> one 217-frame clip + 33-frame tail dropped (<193)
    _make_video(raw_dir / "actor_60_shorttail.mp4", num_frames=250, fps=60, with_audio=False)

    res = prepare_training_videos(
        source_dir=str(raw_dir),
        settings=settings,
        character_name="D_Leston",
        trigger_word="dleston",
        caption_template="ltx23_av",
        write_aitoolkit_config=True,
    )

    assert res["status"] == "prepared"
    assert res["source_count"] == 3
    assert res["kept_clip_count"] == 5
    assert res["discarded_tail_count"] == 2

    clip_names = [c["file"] for c in res["clips"]]
    assert "actor_24_97f_24fps_000.mp4" in clip_names
    assert "actor_24_97f_24fps_001.mp4" in clip_names
    assert "actor_60_217f_60fps_000.mp4" in clip_names
    assert "actor_60_201f_60fps_001.mp4" in clip_names
    assert "actor_60_shorttail_217f_60fps_000.mp4" in clip_names

    for clip in res["clips"]:
        clip_path = Path(clip["path"])
        assert clip_path.exists()
        assert clip["is_8n_plus_1"] is True
        info = probe_media_info(clip_path)
        assert (int(info["frame_count"]) - 1) % 8 == 0

    # Verify selectable unfilled Disentangled Caption JSON template
    tpl_path = Path(res["caption_template_path"])
    assert tpl_path.exists()
    tpl = json.loads(tpl_path.read_text(encoding="utf-8"))
    assert tpl["character_id"] == "D_Leston"
    assert tpl["trigger_word"] == "dleston"
    assert tpl["target_architecture"] == "ltx23_av"
    assert len(tpl["samples"]) == 5
    for sample in tpl["samples"]:
        assert sample["file"].startswith("clips/")
        assert sample["framing"] == ""
        assert sample["compiled_caption"] == ""
        assert sample["disentangled_tags"] == {
            "pose_and_gaze": "",
            "wardrobe": "",
            "lighting_and_env": "",
            "vocal_and_audio_action": "",
        }

    # Verify AI-Toolkit YAML recommends frame_step: 2 when high-FPS clips exist
    yaml_path = Path(res["aitoolkit_config_path"])
    assert yaml_path.exists()
    yaml_txt = yaml_path.read_text(encoding="utf-8")
    assert "num_frames: 97" in yaml_txt
    assert "frame_step: 2" in yaml_txt
