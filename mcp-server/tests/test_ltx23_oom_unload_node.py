"""Regression: the LTX-2.3 workflow frees Gemma-3 *before* the 22B transformer loads.

Rationale: on a 45 GiB L40S the joint audio-video pipeline OOM'd inside
``SamplerCustomAdvanced`` — the 14.8 GB Gemma-3 text encoder stayed resident while the 22B
transformer (~26 GB) loaded. Node ``950`` (KJNodes ``VRAM_Debug``) now sits in the Stage-1
conditioning path: it returns its input unchanged (a *trigger* only) while calling
``model_management.unload_all_models()``. Measured on the pod: 17.0 GB freed, render completes.

This test locks the unload node, its trigger wiring, its node-map entry and its survival of
UI-node stripping in, so the OOM fix cannot silently regress.
"""

from __future__ import annotations

import json
from pathlib import Path

from comfy_factory_mcp.comfy_client import strip_virtual_ui_nodes

WORKFLOWS = Path(__file__).resolve().parents[2] / "workflows"
PIPELINE = WORKFLOWS / "ltx23_video_from_keyframes_pipeline.json"
NODE_MAP = WORKFLOWS / "ltx23_video_from_keyframes_node_map.json"


def _load() -> tuple[dict[str, dict], dict[str, dict]]:
    return (
        json.loads(PIPELINE.read_text(encoding="utf-8")),
        json.loads(NODE_MAP.read_text(encoding="utf-8")),
    )


def _ids_of(workflow: dict[str, dict], class_type: str) -> list[str]:
    return [nid for nid, node in workflow.items() if node.get("class_type") == class_type]


def test_ltx23_has_exactly_one_vram_debug_node() -> None:
    workflow, _ = _load()
    ids = _ids_of(workflow, "VRAM_Debug")
    assert len(ids) == 1, f"expected exactly one VRAM_Debug node, found {ids}"


def test_vram_debug_unloads_all_models() -> None:
    workflow, _ = _load()
    (vram_id,) = _ids_of(workflow, "VRAM_Debug")
    inputs = workflow[vram_id]["inputs"]
    assert inputs["unload_all_models"] is True, "Lever 1b unload must be enabled"
    assert inputs["empty_cache"] is True
    assert inputs["gc_collect"] is True


def test_vram_debug_runs_before_stage1_sampler() -> None:
    """The Stage-1 guider consumes the unload output, forcing the unload to run first."""
    workflow, _ = _load()
    (vram_id,) = _ids_of(workflow, "VRAM_Debug")

    fed = [
        nid
        for nid, node in workflow.items()
        if node.get("class_type") == "CFGGuider"
        and node["inputs"].get("positive") == [vram_id, 0]
    ]
    assert len(fed) == 1, f"exactly one guider must consume the unload output, got {fed}"

    guider = fed[0]
    samplers = [
        nid
        for nid, node in workflow.items()
        if node.get("class_type") == "SamplerCustomAdvanced"
        and node["inputs"].get("guider") == [guider, 0]
    ]
    assert samplers, "the unload-fed guider must drive a SamplerCustomAdvanced"


def test_vram_debug_trigger_is_the_guided_conditioning() -> None:
    """``any_input`` must come from the guide chain so the unload happens after text encoding."""
    workflow, _ = _load()
    (vram_id,) = _ids_of(workflow, "VRAM_Debug")
    src_node, src_slot = workflow[vram_id]["inputs"]["any_input"]
    assert src_slot == 0
    assert workflow[src_node]["class_type"] == "LTXVAddGuide", (
        f"unload trigger should hang off the Stage-1 guide, got {workflow[src_node]['class_type']}"
    )


def test_node_map_documents_the_unload_switch() -> None:
    workflow, node_map = _load()
    spec = node_map["vram_unload_before_sampler"]
    assert spec["node_id"] in workflow
    assert workflow[spec["node_id"]]["class_type"] == "VRAM_Debug"
    assert spec["input_key"] == "unload_all_models"


def test_unload_node_survives_ui_stripping() -> None:
    """``strip_virtual_ui_nodes`` may only drop Note/MarkdownNote before /prompt submission."""
    workflow, _ = _load()
    executable = strip_virtual_ui_nodes(workflow)
    assert any(node.get("class_type") == "VRAM_Debug" for node in executable.values())


def test_every_node_reference_resolves() -> None:
    """Graph sanity: no input may point at a node id that does not exist."""
    workflow, _ = _load()
    for nid, node in workflow.items():
        for key, value in node.get("inputs", {}).items():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int):
                assert value[0] in workflow, f"node {nid}.{key} references missing node {value[0]}"
