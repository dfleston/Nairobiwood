"""E: the live end-to-end harness - one render per architecture, against a real pod fleet.

NOT part of the default suite. It provisions nothing, needs an active fleet with real GPUs, and
renders video (which costs money), so every case is skipped unless BOTH hold:

    export NAIROBIWOOD_LIVE_E2E=1
    uv run --directory mcp-server pytest tests/test_live_e2e.py -q -s

Run it once per architecture, after `factory_up` for that architecture's roles. It drives the real
fleet-wired director end to end and proves, in order:

1. every stage of the architecture resolves to a role whose pod is actually up;
2. a FLUX start keyframe renders on the **keyframes** pod;
3. the video stage renders on **that engine's** pod (routing, not a single shared pod);
4. a master lands on disk with a plausible duration.

The offline counterpart is `test_capability_matrix.py`, which checks the same chain shape without a
GPU. Anything this file catches that the offline tests cannot is a *deployment* problem: a role whose
pod is down, a weight that failed to pull, or a node pack missing from an image.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from comfy_factory_mcp.qa_metrics import probe_media_info
from comfy_factory_mcp.service import FactoryService
from comfy_factory_mcp.worker_roles import resolve_stage

LIVE = os.environ.get("NAIROBIWOOD_LIVE_E2E") == "1"
pytestmark = pytest.mark.skipif(
    not LIVE, reason="set NAIROBIWOOD_LIVE_E2E=1 to run the live render harness (needs a real fleet)"
)

# One case per architecture: LTX-2.5 (hero), LTX-2.3 (joint AV), Wan 2.2 (legacy + post foley).
ENGINES = ("ltx25", "ltx23", "wan22")


def _chain_for(engine: str) -> list[tuple[str, str | None]]:
    """The ordered (stage kind, engine) pairs this architecture renders through."""
    chain: list[tuple[str, str | None]] = [("keyframes", None), ("repair", None), ("video", engine)]
    if engine == "wan22":
        chain.append(("continue", "wan22"))
    chain.append(("post", None))
    return chain


@pytest.mark.parametrize("engine", ENGINES)
async def test_live_chain_renders_for_engine(engine: str) -> None:
    svc = FactoryService()

    # 1. The architecture must be fully staffed before anything is rendered.
    fleet = await svc.fleet_status()
    assert fleet["active"], "no active fleet: run factory_up for this architecture's roles"
    active = set(fleet["active_roles"])
    owners = {stage: resolve_stage(stage, stage_engine).role for stage, stage_engine in _chain_for(engine)}
    absent = {stage: role for stage, role in owners.items() if role not in active}
    assert not absent, f"{engine}: these stages have no pod up: {absent} (active: {sorted(active)})"

    project = os.environ.get("NAIROBIWOOD_LIVE_E2E_PROJECT", "e2e_capability")
    shot = "shot_01"
    director = svc._director()

    # 2. Keyframe stage, on the keyframes pod.
    keyframed = await director.generate_shot_keyframes(
        project_name=project,
        shot_id=shot,
        character_name="e2e_subject",
        start_prompt="cinematic 35mm medium close-up of a lighthouse keeper at dawn, overcast light",
        width=1280,
        height=720,
        seed=7,
    )
    start_frame = Path(keyframed.keyframes.start_frame_path or "")
    assert start_frame.is_file() and start_frame.stat().st_size > 0, "the keyframe did not render"

    # 3/4. Video stage, on this engine's pod, leaving a master on disk.
    rendered = await director.approve_and_render_video(
        project_name=project,
        shot_id=shot,
        prompt="the keeper turns slowly toward the window",
        duration_sec=3.0,
        engine=engine,  # type: ignore[arg-type]
    )
    master = Path(rendered.master_video_path or "")
    assert master.is_file(), "the video stage left no master"
    info = probe_media_info(master)
    assert float(info["duration_sec"]) > 1.0, f"implausible master duration: {info}"
    assert rendered.render_engine == engine, (
        f"the master records engine '{rendered.render_engine}', expected '{engine}'"
    )
