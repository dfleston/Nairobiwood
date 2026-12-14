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
from comfy_factory_mcp.shot_director import (
    ShotDirector,
    compute_stage2_sigmas,
    resolve_stage2_schedule,
)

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
    # Node 35 is the delivery decode. A second LTXVTiledVAEDecode (node 50) is the
    # default-off Stage-1 diagnostic, so select the delivery node by id (not the only one).
    decode_ids = _ids_of(workflow, "LTXVTiledVAEDecode")
    assert "35" in decode_ids
    for nid in decode_ids:
        assert workflow[nid]["inputs"]["working_dtype"] == "float32"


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


# --------------------------------------------------------------------------------------
# Stage-2 refine: distilled routing, dev-refine control and the default-off diagnostic.
# These exercise the REAL orchestrator helpers (ShotDirector._apply_ltx_lora_routing /
# _apply_diagnostic_nodes) so a silent bypass-regression is caught offline.
# --------------------------------------------------------------------------------------


def _patched() -> dict:
    workflow, _ = _load()
    return json.loads(json.dumps(workflow))


def _trace(patched: dict, start: list | None) -> str:
    """Follow a guider's ``model`` chain to its source UNETLoader (id '1')."""
    chain: list[str] = []
    cur = start
    seen: set[str] = set()
    while isinstance(cur, list) and len(cur) == 2 and isinstance(cur[0], str):
        nid = cur[0]
        chain.append(nid)
        if nid in seen or nid not in patched:
            break
        seen.add(nid)
        cur = patched[nid]["inputs"].get("model")
    return " -> ".join(chain)


def test_ltx25_stage2_distilled_lora_is_wired_into_the_guider() -> None:
    workflow, node_map = _load()
    assert workflow["31"]["inputs"]["model"] == ["42", 0]
    assert workflow["42"]["class_type"] == "LoraLoaderModelOnly"
    assert workflow["42"]["inputs"]["model"] == ["301", 0]
    assert "distilled-lora-450" in workflow["42"]["inputs"]["lora_name"]
    # Stage-1 stays on the character/IC chain — the fast distilled LoRA is never in Stage 1.
    assert workflow["21"]["inputs"]["model"] == ["301", 0]
    for key in ("distilled_stage2_strength", "sigmas_stage2", "cfg_stage2", "diag_stage1_preview_prefix"):
        assert key in node_map


def test_ltx25_hero_stage2_reaches_distilled_and_stage1_does_not() -> None:
    g = _patched()
    ShotDirector._apply_ltx_lora_routing(
        g, fast_distill=False, has_ic_lora=False, has_character_lora=False, stage2_distilled=True
    )
    assert _trace(g, g["21"]["inputs"]["model"]) == "1"
    assert _trace(g, g["31"]["inputs"]["model"]) == "42 -> 1"


def test_ltx25_fast_avoids_double_applying_distilled() -> None:
    g = _patched()
    ShotDirector._apply_ltx_lora_routing(
        g, fast_distill=True, has_ic_lora=False, has_character_lora=False, stage2_distilled=True
    )
    # Fast already carries distilled via node 2 in the shared chain; node 42 is bypassed.
    assert "42" not in g
    assert _trace(g, g["21"]["inputs"]["model"]) == "2 -> 1"
    assert _trace(g, g["31"]["inputs"]["model"]) == "2 -> 1"


def test_ltx25_dev_refine_bypasses_stage2_distilled() -> None:
    g = _patched()
    ShotDirector._apply_ltx_lora_routing(
        g, fast_distill=False, has_ic_lora=False, has_character_lora=False, stage2_distilled=False
    )
    assert "42" not in g
    assert _trace(g, g["31"]["inputs"]["model"]) == "1"


def test_ltx25_hero_keeps_character_and_ic_in_both_stages() -> None:
    g = _patched()
    ShotDirector._apply_ltx_lora_routing(
        g, fast_distill=False, has_ic_lora=True, has_character_lora=True, stage2_distilled=True
    )
    assert _trace(g, g["21"]["inputs"]["model"]) == "301 -> 3 -> 1"
    assert _trace(g, g["31"]["inputs"]["model"]) == "42 -> 301 -> 3 -> 1"


def test_ltx25_diagnostic_branch_toggle() -> None:
    g = _patched()
    ShotDirector._apply_diagnostic_nodes(g, enabled=False, scratch_tag="tag")
    assert "50" not in g and "51" not in g and "52" not in g  # node 52 (output) must go too
    g = _patched()
    ShotDirector._apply_diagnostic_nodes(g, enabled=True, scratch_tag="runx")
    assert g["52"]["inputs"]["filename_prefix"] == "scratch/runx/stage1_preview"
    assert g["50"]["inputs"]["latents"] == ["24", 2]
    assert g["51"]["inputs"]["samples"] == ["23", 1]


def test_stage2_schedule_modes() -> None:
    sigmas, cfg, keep = resolve_stage2_schedule("distilled")
    assert sigmas == "0.85, 0.7250, 0.4219, 0.0" and cfg == 1.0 and keep is True
    sigmas, cfg, keep = resolve_stage2_schedule("dev_refine", steps=10)
    assert keep is False and cfg == 2.0
    assert sigmas.count(",") == 10 and sigmas.strip().endswith("0.0")
    sigmas, cfg, keep = resolve_stage2_schedule("baseline")
    assert sigmas == "0.85, 0.7250, 0.4219, 0.0" and cfg == 1.0 and keep is False
    assert compute_stage2_sigmas(3, 0.85) == "0.8500, 0.5667, 0.2833, 0.0"
    # explicit overrides win
    assert resolve_stage2_schedule("dev_refine", cfg=1.5, sigmas="0.5, 0.0") == ("0.5, 0.0", 1.5, False)
