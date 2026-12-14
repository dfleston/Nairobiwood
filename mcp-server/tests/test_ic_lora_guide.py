"""IC-LoRA union control: the depth/canny/pose guide branch, injected only when asked for.

Contract confirmed against ComfyUI-LTXVideo (`iclora.py` and the official
`LTX-2.3_ICLoRA_Union_Control_Distilled.json` example): the node is `LTXAddVideoICLoRAGuide`
(category `Lightricks/IC-LoRA`), it takes a 5D video latent plus a control IMAGE, and there is **no**
"Advanced" variant. The control IMAGE comes from a separate preprocessor node, whose class name is a
parameter because upstream renames these wrappers.
"""

from __future__ import annotations

import json
from pathlib import Path

from comfy_factory_mcp.shot_director import IC_LORA_PREPROCESSORS, ShotDirector

WORKFLOWS = Path(__file__).resolve().parents[2] / "workflows"


def _ltx_graph(stem: str = "ltx23_video_from_keyframes") -> dict:
    return json.loads((WORKFLOWS / f"{stem}_pipeline.json").read_text(encoding="utf-8"))


def test_ltx_graphs_do_not_pre_wire_the_ic_lora_guide() -> None:
    """A pod without the preprocessor pack must still run ordinary renders.

    Pre-wiring the guide would put its class in every /prompt, so a pod lacking it would fail every
    render - the same failure the removed LatentSync subgraph caused.
    """
    for stem in ("ltx23_video_from_keyframes", "ltx25_video_from_keyframes"):
        classes = {str(node.get("class_type")) for node in _ltx_graph(stem).values()}
        assert "LTXAddVideoICLoRAGuide" not in classes, f"{stem} must not pre-wire the guide"
        assert "302" not in _ltx_graph(stem) and "303" not in _ltx_graph(stem)


def test_injection_adds_the_branch_with_the_confirmed_contract() -> None:
    graph = _ltx_graph()
    ShotDirector._apply_ltx_ic_lora_guide(
        graph,
        control_rel="scratch/kf/start_frame.png",
        preprocessor_class=IC_LORA_PREPROCESSORS["depth"],
        strength=0.9,
    )

    assert graph["302"]["class_type"] == "LoadImage"
    assert graph["302"]["inputs"]["image"] == "scratch/kf/start_frame.png"
    assert graph["303"]["class_type"] == IC_LORA_PREPROCESSORS["depth"]
    assert graph["303"]["inputs"]["image"] == ["302", 0]

    guide = graph["304"]
    assert guide["class_type"] == "LTXAddVideoICLoRAGuide"
    # The confirmed input set: conditioning + vae + a 5D video latent + the annotation image.
    assert guide["inputs"]["positive"] == ["40", 0]
    assert guide["inputs"]["negative"] == ["40", 1]
    assert guide["inputs"]["vae"] == ["5", 0]
    assert guide["inputs"]["latent"] == ["40", 2]
    assert guide["inputs"]["image"] == ["303", 0]
    assert guide["inputs"]["strength"] == 0.9
    assert guide["inputs"]["frame_idx"] == 0
    assert guide["inputs"]["latent_downscale_factor"] == 1.0
    assert guide["inputs"]["crop"] == "disabled"


def test_injection_rewires_every_consumer_of_the_last_guide() -> None:
    """Node 40's conditioning and latent must flow through the guide, not around it."""
    graph = _ltx_graph()
    ShotDirector._apply_ltx_ic_lora_guide(
        graph, control_rel="c.png", preprocessor_class=IC_LORA_PREPROCESSORS["canny"]
    )

    # Stage-1 guider, the AV concat that feeds the sampler, and the VRAM debug node.
    assert graph["21"]["inputs"]["negative"] == ["304", 1]
    assert graph["16"]["inputs"]["video_latent"] == ["304", 2]
    assert graph["950"]["inputs"]["any_input"] == ["304", 0]
    # Nothing still consumes node 40 except the guide itself.
    consumers = {
        nid
        for nid, node in graph.items()
        if nid != "304"
        for value in (node.get("inputs") or {}).values()
        if isinstance(value, list) and len(value) == 2 and value[0] == "40"
    }
    assert consumers == set(), f"nodes {sorted(consumers)} still bypass the guide"


def test_every_control_selector_has_a_preprocessor_class() -> None:
    assert set(IC_LORA_PREPROCESSORS) == {"depth", "canny", "pose"}
    assert all(name.endswith("Preprocessor") for name in IC_LORA_PREPROCESSORS.values())
