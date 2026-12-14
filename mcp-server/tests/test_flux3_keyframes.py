"""FLUX.3 keyframe graph: the patch path that makes the flux3 role actually runnable.

`test_worker_roles.py` proves the flux3 role and its registry entries are consistent; this proves the
orchestrator can drive the graph - reference upload, bounding boxes, canvas, seeds, and dropping the
End Frame branch when a shot has none.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from comfy_factory_mcp.comfy_client import ComfyUIClient
from comfy_factory_mcp.config import FactorySettings, ensure_data_dirs
from comfy_factory_mcp.shot_director import _KEYFRAME_STAGE_IDS, ShotDirector
from comfy_factory_mcp.worker_roles import stage_by_id

WORKFLOWS = Path(__file__).resolve().parents[2] / "workflows"


class _FakeComfy(ComfyUIClient):
    """Real workflow loading/on-disk patching, but no network: uploads are recorded."""

    def __init__(self, workflows_dir: Path) -> None:
        super().__init__(workflows_dir)
        self.uploaded: list[str] = []

    async def upload_image(self, image_path: Path, subfolder: str = "", overwrite: bool = True) -> str:
        self.uploaded.append(str(image_path))
        return f"{subfolder}/{image_path.name}" if subfolder else image_path.name


def _director(tmp_path: Path) -> ShotDirector:
    settings = FactorySettings(factory_data_dir=tmp_path / "factory")
    ensure_data_dirs(settings)
    return ShotDirector(settings, _FakeComfy(WORKFLOWS))


def test_flux3_stage_ids_resolve_to_the_registry_entries() -> None:
    assert stage_by_id(_KEYFRAME_STAGE_IDS["flux3"]).workflow == "flux3_keyframes"
    assert stage_by_id(_KEYFRAME_STAGE_IDS["flux1"]).workflow == "flux_keyframes"
    # "auto" deliberately has no entry: it follows the registry default.
    assert "auto" not in _KEYFRAME_STAGE_IDS


async def test_flux3_patch_sets_references_boxes_and_canvas(tmp_path: Path) -> None:
    director = _director(tmp_path)
    ref = tmp_path / "master_portrait.png"
    ref.write_bytes(b"png")

    workflow, node_map = director.comfy.load_workflow_and_map("flux3_keyframes")
    patched = await director._patch_flux3_keyframes(  # type: ignore[attr-defined]
        comfy=director.comfy,
        workflow=workflow,
        node_map=node_map,
        anchor_local=ref,
        start_prompt="start beat",
        end_prompt="end beat",
        seed=7,
        width=1280,
        height=720,
        scratch_tag="kf_test",
    )

    # The character reference is uploaded and wired into the encode node.
    assert director.comfy.uploaded == [str(ref)]  # type: ignore[attr-defined]
    assert patched["10"]["inputs"]["image"].endswith("master_portrait.png")
    # Prompts, seeds and canvas land on the right nodes.
    assert patched["21"]["inputs"]["prompt"] == "start beat"
    assert patched["30"]["inputs"]["prompt"] == "end beat"
    assert patched["23"]["inputs"]["seed"] == 7
    assert patched["32"]["inputs"]["seed"] == 8
    assert patched["22"]["inputs"]["width"] == 1280
    assert patched["31"]["inputs"]["height"] == 720
    # The bounding box grounds reference 0 across the canvas.
    boxes = json.loads(patched["20"]["inputs"]["boxes_json"])
    assert boxes == [{"id": "char_0", "ref_idx": 0, "bbox": [0, 0, 1280, 720], "label": "the character"}]
    # The un-staged prop reference node is dropped along with its wiring.
    assert "11" not in patched
    assert "ref_image_1" not in patched["21"]["inputs"]
    # No character LoRA node exists in this graph: identity is reference-based.
    assert not any(
        str(node.get("class_type", "")).startswith("LoraLoader") for node in patched.values()
    )


async def test_flux3_patch_drops_the_end_branch_without_an_end_prompt(tmp_path: Path) -> None:
    director = _director(tmp_path)
    ref = tmp_path / "anchor.png"
    ref.write_bytes(b"png")

    workflow, node_map = director.comfy.load_workflow_and_map("flux3_keyframes")
    patched = await director._patch_flux3_keyframes(  # type: ignore[attr-defined]
        comfy=director.comfy,
        workflow=workflow,
        node_map=node_map,
        anchor_local=ref,
        start_prompt="start beat",
        end_prompt=None,
        seed=1,
        width=1280,
        height=720,
        scratch_tag="kf_test",
    )
    for end_nid in ("30", "31", "32", "33", "34"):
        assert end_nid not in patched, f"node {end_nid} must be dropped for a single-frame shot"


async def test_flux3_patch_requires_a_reference_image(tmp_path: Path) -> None:
    """FLUX.3 has no LoRA, so without a reference there is no identity source at all."""
    director = _director(tmp_path)
    workflow, node_map = director.comfy.load_workflow_and_map("flux3_keyframes")
    with pytest.raises(FileNotFoundError):
        await director._patch_flux3_keyframes(  # type: ignore[attr-defined]
            comfy=director.comfy,
            workflow=workflow,
            node_map=node_map,
            anchor_local=None,
            start_prompt="start beat",
            end_prompt=None,
            seed=1,
            width=1280,
            height=720,
            scratch_tag="kf_test",
        )


async def test_flux3_patch_rejects_a_missing_reference_file(tmp_path: Path) -> None:
    director = _director(tmp_path)
    workflow, node_map = director.comfy.load_workflow_and_map("flux3_keyframes")
    with pytest.raises(FileNotFoundError):
        await director._patch_flux3_keyframes(  # type: ignore[attr-defined]
            comfy=director.comfy,
            workflow=workflow,
            node_map=node_map,
            anchor_local=tmp_path / "does_not_exist.png",
            start_prompt="start beat",
            end_prompt=None,
            seed=1,
            width=1280,
            height=720,
            scratch_tag="kf_test",
        )
