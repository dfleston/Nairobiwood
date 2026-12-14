"""FLUX.3 keyframe graph: the patch path that makes the flux3 role actually runnable.

`test_worker_roles.py` proves the flux3 role and its registry entries are consistent; this proves the
orchestrator can drive the graph - reference upload, canvas, seeds, and dropping the End Frame branch
when a shot has none.

The graph is asserted against the *verified* contract in `flux3_ground_truth.md`, established by
reading ComfyUI's own source. The architecture brief's FLUX.3 spec was fabricated (it named a node
class that does not exist), so several assertions here exist specifically to stop that spec creeping
back in.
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


def _graph(stem: str) -> dict:
    return json.loads((WORKFLOWS / f"{stem}_pipeline.json").read_text(encoding="utf-8"))


def test_flux3_stage_ids_resolve_to_the_registry_entries() -> None:
    assert stage_by_id(_KEYFRAME_STAGE_IDS["flux3"]).workflow == "flux3_keyframes"
    assert stage_by_id(_KEYFRAME_STAGE_IDS["flux1"]).workflow == "flux_keyframes"
    # "auto" deliberately has no entry: it follows the registry default.
    assert "auto" not in _KEYFRAME_STAGE_IDS


def test_flux3_graph_uses_the_verified_node_contract() -> None:
    """The real FLUX.3 graph: Qwen3-VL CLIPLoader, ReferenceMultiLatent, Flux2 latent."""
    graph = _graph("flux3_keyframes")
    classes = {node["class_type"] for node in graph.values()}

    assert "CLIPLoader" in classes
    assert graph["2"]["inputs"]["type"] == "flux3"
    # The fabricated encoder from the architecture brief must never reappear.
    assert "Flux3KleinEncode" not in classes
    # FLUX.1's dual text encoders are gone: FLUX.3 has one Qwen3-VL encoder.
    assert "DualCLIPLoader" not in classes
    assert "ReferenceMultiLatent" in classes
    # The Flux 2/3 latent is 128-channel; an SD3 latent would be wrong.
    assert "EmptyFlux2LatentImage" in classes
    assert "EmptySD3LatentImage" not in classes
    # No character LoRA anywhere: identity is reference-based.
    assert not any(str(c).startswith("LoraLoader") for c in classes)


def test_flux3_graph_wires_the_alpha_derived_timestep_shift() -> None:
    """Omitting ModelSamplingFlux gives a wrong shift with no error, so pin the whole chain."""
    graph = _graph("flux3_keyframes")

    assert graph["14"]["class_type"] == "PrimitiveFloat"
    assert graph["14"]["inputs"]["value"] == 16.0
    assert graph["15"]["class_type"] == "ComfyMathExpression"
    assert graph["15"]["inputs"]["expression"] == "log(a)"
    assert graph["15"]["inputs"]["values.a"] == ["14", 0]
    assert graph["16"]["class_type"] == "ModelSamplingFlux"
    # Both shifts come from mu, not from the node's own 1.15/0.5 defaults.
    assert graph["16"]["inputs"]["max_shift"] == ["15", 0]
    assert graph["16"]["inputs"]["base_shift"] == ["15", 0]
    assert graph["16"]["inputs"]["model"] == ["1", 0]


def test_flux3_graph_connects_the_vae_to_the_reference_node() -> None:
    """ReferenceMultiLatent silently ignores references when no VAE is connected."""
    graph = _graph("flux3_keyframes")
    for ref_nid in ("13", "31"):
        node = graph[ref_nid]
        assert node["class_type"] == "ReferenceMultiLatent"
        assert node["inputs"]["vae"] == ["3", 0], f"node {ref_nid} lost its VAE"
        assert "images.image0" in node["inputs"], f"node {ref_nid} lost its reference"


def test_flux3_graphs_carry_no_layout_boxes() -> None:
    """Boxes are opt-in: the nodes are experimental and the coordinate units are unconfirmed."""
    for stem in ("flux3_keyframes", "flux3_frame_repair"):
        graph = _graph(stem)
        classes = {node["class_type"] for node in graph.values()}
        assert "CreateBoundingBoxes" not in classes, f"{stem} must not default to boxes"
        assert "Flux3LayoutPrompt" not in classes, f"{stem} must not default to boxes"
        for nid, node in graph.items():
            assert "boxes_json" not in node["inputs"], f"{stem} node {nid} has a boxes_json input"
            assert "bounding_boxes" not in node["inputs"], f"{stem} node {nid} has bounding_boxes"


async def test_flux3_patch_sets_reference_prompts_and_canvas(tmp_path: Path) -> None:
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

    # The character reference is uploaded and wired into the reference node.
    assert director.comfy.uploaded == [str(ref)]  # type: ignore[attr-defined]
    assert patched["10"]["inputs"]["image"].endswith("master_portrait.png")
    assert patched["13"]["inputs"]["images.image0"] == ["10", 0]
    # Prompts, seeds and canvas land on the right nodes.
    assert patched["11"]["inputs"]["text"] == "start beat"
    assert patched["30"]["inputs"]["text"] == "end beat"
    assert patched["19"]["inputs"]["seed"] == 7
    assert patched["32"]["inputs"]["seed"] == 8
    assert patched["19"]["inputs"]["steps"] == 16
    assert patched["19"]["inputs"]["cfg"] == 1.0
    assert patched["17"]["inputs"]["width"] == 1280
    assert patched["17"]["inputs"]["height"] == 720
    # The shift node's canvas is a raw override, so it must track the latent node.
    assert patched["16"]["inputs"]["width"] == 1280
    assert patched["16"]["inputs"]["height"] == 720
    # The End Frame is anchored to the *generated* Start Frame, not to the character reference.
    assert patched["31"]["inputs"]["images.image0"] == ["20", 0]
    # Output prefixes are namespaced per run.
    assert patched["21"]["inputs"]["filename_prefix"] == "scratch/kf_test/start_frame"
    assert patched["34"]["inputs"]["filename_prefix"] == "scratch/kf_test/end_frame"


async def test_flux3_patch_applies_an_explicit_negative_prompt(tmp_path: Path) -> None:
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
        end_prompt=None,
        seed=1,
        width=1280,
        height=720,
        scratch_tag="kf_test",
        negative_prompt="extra fingers",
    )
    assert patched["12"]["inputs"]["text"] == "extra fingers"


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
