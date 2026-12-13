"""Structural invariants for the LTX-2.5 keyframe-to-AV workflow.

The LTX-2.5 pipeline is derived from the proven LTX-2.3 pair by swapping only the loaders
proven by the official ComfyUI template (Comfy-Org/workflow_templates/templates/
video_ltx2_5_i2v.json): UNETLoader -> LTX-2.5 dev transformer, DualCLIPLoader -> CLIPLoader
(type ``ltxv``) with the LTX-2.5 Gemma-4 encoder, and the LTX-2.5 VAEs/upscaler. This test
locks the 2.5-specific loaders, the Lever-1b VRAM unload, the float32 tiled decode and the
8k+1 frame contract so the integration cannot silently regress.
"""

from __future__ import annotations

import json
from pathlib import Path

from comfy_factory_mcp.comfy_client import strip_virtual_ui_nodes

WORKFLOWS = Path(__file__).resolve().parents[2] / "workflows"
PIPELINE = WORKFLOWS / "ltx25_video_from_keyframes_pipeline.json"
NODE_MAP = WORKFLOWS / "ltx25_video_from_keyframes_node_map.json"


def _load() -> tuple[dict[str, dict], dict[str, dict]]:
    return (
        json.loads(PIPELINE.read_text(encoding="utf-8")),
        json.loads(NODE_MAP.read_text(encoding="utf-8")),
    )


def _ids_of(workflow: dict[str, dict], class_type: str) -> list[str]:
    return [nid for nid, node in workflow.items() if node.get("class_type") == class_type]


def test_ltx25_loads_the_2_5_stack() -> None:
    workflow, _ = _load()
    unets = [
        n["inputs"]["unet_name"]
        for n in workflow.values()
        if n.get("class_type") == "UNETLoader"
    ]
    assert any("ltx-2.5" in name for name in unets), unets

    clip_loaders = [
        n for n in workflow.values() if n.get("class_type") == "CLIPLoader"
    ]
    assert clip_loaders, "LTX-2.5 must load its text encoder via CLIPLoader"
    assert clip_loaders[0]["inputs"]["type"] == "ltxv"
    assert "gemma4-12b-with-proj-ltx-2.5" in clip_loaders[0]["inputs"]["clip_name"]

    vae_names = {
        n["inputs"]["vae_name"]
        for n in workflow.values()
        if n.get("class_type") == "VAELoader"
    }
    assert "ltx-2.5-video-vae-bf16.safetensors" in vae_names
    assert "ltx-2.5-audio-vae-bf16.safetensors" in vae_names


def test_ltx25_has_exactly_one_vram_debug_node() -> None:
    workflow, _ = _load()
    ids = _ids_of(workflow, "VRAM_Debug")
    assert len(ids) == 1, f"expected exactly one VRAM_Debug node, found {ids}"
    inputs = workflow[ids[0]]["inputs"]
    assert inputs["unload_all_models"] is True
    assert inputs["empty_cache"] is True
    assert inputs["gc_collect"] is True


def test_ltx25_unload_runs_before_stage1_sampler() -> None:
    workflow, _ = _load()
    (vram_id,) = _ids_of(workflow, "VRAM_Debug")
    fed = [
        nid
        for nid, node in workflow.items()
        if node.get("class_type") == "CFGGuider"
        and node["inputs"].get("positive") == [vram_id, 0]
    ]
    assert len(fed) == 1
    guider = fed[0]
    samplers = [
        nid
        for nid, node in workflow.items()
        if node.get("class_type") == "SamplerCustomAdvanced"
        and node["inputs"].get("guider") == [guider, 0]
    ]
    assert samplers


def test_ltx25_unload_trigger_is_the_guided_conditioning() -> None:
    workflow, _ = _load()
    (vram_id,) = _ids_of(workflow, "VRAM_Debug")
    src_node, src_slot = workflow[vram_id]["inputs"]["any_input"]
    assert src_slot == 0
    assert workflow[src_node]["class_type"] == "LTXVAddGuide"


def test_ltx25_tiled_decode_is_float32() -> None:
    workflow, _ = _load()
    (decode_id,) = _ids_of(workflow, "LTXVTiledVAEDecode")
    assert workflow[decode_id]["inputs"]["working_dtype"] == "float32"


def test_ltx25_frames_are_8k_plus_1() -> None:
    workflow, node_map = _load()
    spec = node_map["ltx_frames"]
    node = workflow[str(spec["node_id"])]
    assert node["class_type"] == "EmptyLTXVLatentVideo"
    length = node["inputs"][spec["input_key"]]
    assert length % 8 == 1, f"LTX frame count must satisfy 8k+1, got {length}"


def test_ltx25_node_map_documents_the_unload_switch() -> None:
    workflow, node_map = _load()
    spec = node_map["vram_unload_before_sampler"]
    assert spec["node_id"] in workflow
    assert workflow[spec["node_id"]]["class_type"] == "VRAM_Debug"


def test_ltx25_unload_node_survives_ui_stripping() -> None:
    workflow, _ = _load()
    executable = strip_virtual_ui_nodes(workflow)
    assert any(node.get("class_type") == "VRAM_Debug" for node in executable.values())


def test_ltx25_every_node_reference_resolves() -> None:
    workflow, _ = _load()
    for nid, node in workflow.items():
        for key, value in node.get("inputs", {}).items():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int):
                assert value[0] in workflow, f"node {nid}.{key} references missing node {value[0]}"
