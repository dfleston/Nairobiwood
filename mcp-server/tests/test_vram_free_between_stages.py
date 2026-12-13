"""Regression: heavy stages must free VRAM between them (FLUX keyframes -> video render).

Rationale: an earlier investigation found that the *first* generated image reflected the
character LoRA while later ones did not — a symptom of VRAM not being released between stages.
`ShotDirector` guards this by calling `ComfyUIClient.free_vram()` after the keyframe stage and
before the video stage. This test locks that ordering in.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from PIL import Image

from comfy_factory_mcp.comfy_client import ComfyUIClient
from comfy_factory_mcp.config import FactorySettings, ensure_data_dirs
from comfy_factory_mcp.qa_metrics import FFMPEG_BIN
from comfy_factory_mcp.shot_director import ShotDirector


def _make_clip(out_mp4: Path, duration_sec: float = 3.375, fps: int = 24) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            FFMPEG_BIN, "-y", "-v", "error", "-f", "lavfi",
            "-i", f"testsrc=duration={duration_sec}:size=320x180:rate={fps}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_mp4),
        ],
        check=True,
    )


class _Tunnel:
    """Minimal tunnel fake that materialises PNG/MKV/MP4 artifacts on download."""

    def __init__(self, work_tmp: Path) -> None:
        self.work_tmp = work_tmp
        self.purged: list[str] = []

    async def rsync_upload(self, local_path: Path, remote_dir: str) -> None:
        assert local_path.exists()

    async def rsync_download(self, remote_path: str, local_dest: Path) -> None:
        local_dest.parent.mkdir(parents=True, exist_ok=True)
        if local_dest.suffix == ".png":
            Image.new("RGB", (320, 180), (30, 120, 220)).save(local_dest)
        elif local_dest.suffix == ".mkv":
            tmp = self.work_tmp / f"g_{local_dest.stem}.mp4"
            _make_clip(tmp, duration_sec=1.5)
            subprocess.run(
                [FFMPEG_BIN, "-y", "-v", "error", "-i", str(tmp), "-c:v", "ffv1", str(local_dest)],
                check=True,
            )
        elif local_dest.suffix == ".mp4":
            _make_clip(local_dest)

    async def purge_remote(self, remote_path: str) -> None:
        self.purged.append(remote_path)


class _RecordingComfy(ComfyUIClient):
    """ComfyUI client that records the ordered 'queue'/'free' events it receives."""

    def __init__(self, workflows_dir: Path) -> None:
        super().__init__(workflows_dir)
        self.events: list[str] = []

    async def free_vram(self, unload_models: bool = True, free_memory: bool = True) -> None:
        self.events.append("free")

    async def upload_image(self, image_path: Path, subfolder: str = "") -> str:
        return f"{subfolder}/{image_path.name}" if subfolder else image_path.name

    async def queue_and_wait(self, workflow: dict, *, timeout_sec: float = 900.0) -> dict:
        self.events.append("queue")
        return {"ok": True}


async def test_vram_freed_between_keyframe_and_video_stages(tmp_path: Path) -> None:
    workflows_dir = Path(__file__).resolve().parents[2] / "workflows"
    settings = FactorySettings(factory_data_dir=tmp_path / "factory")
    ensure_data_dirs(settings)
    comfy = _RecordingComfy(workflows_dir)
    director = ShotDirector(settings, comfy, tunnel=_Tunnel(tmp_path))  # type: ignore[arg-type]

    await director.generate_shot_keyframes(
        project_name="pilot",
        shot_id="s01",
        character_name="elena",
        start_prompt="elena standing by the window",
        end_prompt="elena looking toward the doorway",
    )
    await director.approve_and_render_video(
        project_name="pilot",
        shot_id="s01",
        duration_sec=3.375,
        engine="wan22",
    )

    events = comfy.events
    queue_idx = [i for i, e in enumerate(events) if e == "queue"]
    assert len(queue_idx) >= 2, f"expected a keyframe stage and a video stage: {events}"

    # A free_vram must occur strictly between the keyframe stage and the video stage...
    assert any(events[i] == "free" for i in range(queue_idx[0] + 1, queue_idx[1])), (
        f"no VRAM free between keyframe and video stages: {events}"
    )
    # ...and every heavy stage must be followed by at least one free overall.
    assert events.count("free") >= events.count("queue"), f"frees < queues: {events}"
    # No two heavy stages may run back-to-back without a free in between.
    for a, b in zip(events, events[1:]):
        assert not (a == "queue" and b == "queue"), f"back-to-back queues: {events}"
