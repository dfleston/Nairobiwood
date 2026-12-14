"""Regression: character LoRAs are cached in remote RAM scratch and not re-uploaded per shot.

`ShotDirector._upload_character_lora` checks the remote ``session_cache/<char>/`` file size before
uploading, so a batch of shots for the same character uploads the LoRA exactly once. This test locks
that reuse in (the debug scripts in ``experiments/archive/`` were manually validating it).
"""

from __future__ import annotations

import re
from pathlib import Path

from comfy_factory_mcp.comfy_client import ComfyUIClient
from comfy_factory_mcp.config import FactorySettings, ensure_data_dirs
from comfy_factory_mcp.shot_director import ShotDirector


class _CachingTunnel:
    """Simulates the remote /dev/shm scratch filesystem for LoRA cache size checks."""

    def __init__(self) -> None:
        self.remote_files: dict[str, int] = {}
        self.uploads: list[str] = []

    async def run_remote(self, command: str) -> str:
        # Emulates:  if [ "$(stat -c%s '<file>' 2>/dev/null || echo 0)" = '<size>' ]; then echo cached; fi
        tokens = re.findall(r"'([^']*)'", command)
        if len(tokens) >= 2 and tokens[0] in self.remote_files:
            if str(self.remote_files[tokens[0]]) == tokens[1]:
                return "cached"
        return ""

    async def rsync_upload(self, local_path: Path, remote_dir: str) -> None:
        self.uploads.append(str(local_path))
        self.remote_files[f"{remote_dir}/{local_path.name}"] = local_path.stat().st_size

    async def purge_remote(self, remote_path: str) -> None:  # pragma: no cover - not exercised
        pass


async def test_character_lora_uploads_once_then_hits_session_cache(tmp_path: Path) -> None:
    workflows_dir = Path(__file__).resolve().parents[2] / "workflows"
    settings = FactorySettings(factory_data_dir=tmp_path / "factory")
    ensure_data_dirs(settings)

    char_dir = settings.loras_dir / "elena"
    char_dir.mkdir(parents=True, exist_ok=True)
    lora = char_dir / "elena_ltx23.safetensors"
    lora.write_bytes(b"ltx23" * 1024)  # name hints the architecture to lora_compat

    tunnel = _CachingTunnel()
    director = ShotDirector(settings, ComfyUIClient(workflows_dir), tunnel=tunnel)  # type: ignore[arg-type]

    rel_first = await director._upload_character_lora("elena", "ltx23", "kf_shot_01")
    assert len(tunnel.uploads) == 1, "first call must upload the LoRA"
    assert rel_first.endswith("elena_ltx23.safetensors")

    rel_second = await director._upload_character_lora("elena", "ltx23", "kf_shot_02")
    assert rel_second == rel_first, "second call must resolve to the same cached remote path"
    assert len(tunnel.uploads) == 1, "second call must NOT re-upload (session cache hit)"


async def test_upload_character_lora_delegates_when_hf_ref_given(tmp_path: Path, monkeypatch) -> None:
    """When an hf_ref is supplied, resolution delegates to the HF fetch (no local path lookup)."""
    workflows_dir = Path(__file__).resolve().parents[2] / "workflows"
    settings = FactorySettings(factory_data_dir=tmp_path / "factory")
    ensure_data_dirs(settings)
    tunnel = _CachingTunnel()
    director = ShotDirector(settings, ComfyUIClient(workflows_dir), tunnel=tunnel)  # type: ignore[arg-type]

    seen: dict[str, str] = {}

    async def fake_fetch(self, hf_ref: str, character_name: str, *, tunnel=None) -> str:  # noqa: ANN001
        seen["ref"], seen["char"] = hf_ref, character_name
        return f"scratch/session_cache/{character_name}/x.safetensors"

    monkeypatch.setattr(ShotDirector, "_fetch_lora_from_hf", fake_fetch)
    rel = await director._upload_character_lora("D_Leston", "flux", "tag", hf_ref="repo|file.safetensors")
    assert seen == {"ref": "repo|file.safetensors", "char": "D_Leston"}
    assert rel == "scratch/session_cache/D_Leston/x.safetensors"
