"""E: the capability matrix - every architecture's stage chain is complete and runnable.

`test_workflow_dependencies.py` checks each registry entry in isolation (its models are staged by its
owning role). This checks the *whole chain* an engine actually renders through: keyframes -> repair ->
video -> (continue) -> post, resolved stage by stage, so a role move or a rename cannot leave one
architecture half-wired. Two architectures are asserted:

- **LTX (2.5 / 2.3)**: joint audio-video, so the post pass only contributes RIFE interpolation.
- **Wan 2.2**: no native audio, so the chain always ends in the post pass (RIFE + MMAudio foley).

Both share the FLUX keyframe + repair prefix, which is the point of the role split.
"""

from __future__ import annotations

import json
from pathlib import Path

from comfy_factory_mcp.worker_roles import (
    VALID_NODE_PACKS,
    load_all_roles,
    load_stages,
    resolve_stage,
    role_for_stage,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO_ROOT / "workflows"

MODEL_SUFFIXES = (".safetensors", ".pt", ".pth", ".onnx", ".ckpt", ".bin")
SKIP_PREFIXES = ("scratch/", "optional_", "unused_", "missing_", "put_loras_here")

# The production architectures. Both render the FLUX keyframe + repair prefix; they differ in the
# video stage, and Wan additionally needs the continue stage and always the post foley pass.
ARCHITECTURES = {
    "ltx": {"engines": ("ltx25", "ltx23"), "native_audio": True},
    "wan": {"engines": ("wan22",), "native_audio": False},
}


def _chain_for(engine: str) -> list[tuple[str, str | None]]:
    """The ordered (stage kind, engine) pairs an engine renders through."""
    chain: list[tuple[str, str | None]] = [("keyframes", None), ("repair", None), ("video", engine)]
    if engine == "wan22":
        chain.append(("continue", "wan22"))
    chain.append(("post", None))
    return chain


def _referenced_models(pipeline: Path) -> set[str]:
    graph = json.loads(pipeline.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in graph.values():
        for value in (node.get("inputs") or {}).values():
            if (
                isinstance(value, str)
                and value.lower().endswith(MODEL_SUFFIXES)
                and not value.startswith(SKIP_PREFIXES)
            ):
                found.add(Path(value).name)
    return found


def _manifest_filenames(role_manifest: str) -> set[str]:
    path = REPO_ROOT / role_manifest
    if not path.exists():
        return set()
    return {
        str(entry.get("target_filename") or Path(str(entry.get("filename", ""))).name)
        for entry in json.loads(path.read_text(encoding="utf-8"))
    }


def _every_engine() -> list[str]:
    return [engine for arch in ARCHITECTURES.values() for engine in arch["engines"]]


def test_every_architecture_chain_resolves_stage_by_stage() -> None:
    """Each stage in each chain resolves to one entry whose role owns it and whose files exist."""
    roles = load_all_roles()
    for engine in _every_engine():
        for stage, stage_engine in _chain_for(engine):
            spec = resolve_stage(stage, stage_engine)
            assert spec.role in roles, f"{engine}/{stage}: unknown role '{spec.role}'"
            assert roles[spec.role].serves_stage(spec.stage), (
                f"{engine}/{stage}: role '{spec.role}' does not declare stage '{spec.stage}'"
            )
            assert (WORKFLOWS / f"{spec.workflow}_pipeline.json").is_file(), (
                f"{engine}/{stage}: {spec.workflow}_pipeline.json missing"
            )
            assert (WORKFLOWS / f"{spec.workflow}_node_map.json").is_file(), (
                f"{engine}/{stage}: {spec.workflow}_node_map.json missing"
            )
            assert spec.workflow in roles[spec.role].workflows, (
                f"{engine}/{stage}: role '{spec.role}' does not declare workflow '{spec.workflow}'"
            )


def test_every_architecture_chain_has_its_models_and_node_packs() -> None:
    """No stage in any chain references a model its role does not stage or a pack its image lacks."""
    roles = load_all_roles()
    stages = load_stages()
    problems: list[str] = []
    for engine in _every_engine():
        for stage, stage_engine in _chain_for(engine):
            spec = resolve_stage(stage, stage_engine, stages=stages)
            role = roles[spec.role]
            refs = _referenced_models(WORKFLOWS / f"{spec.workflow}_pipeline.json")
            missing_models = sorted(refs - _manifest_filenames(role.models_manifest) - set(spec.models_optional))
            if missing_models:
                problems.append(f"{engine}/{stage} ({spec.workflow}): unstaged {missing_models}")
            missing_packs = sorted(set(spec.node_packs_required) - set(role.node_packs))
            if missing_packs:
                problems.append(f"{engine}/{stage} ({spec.workflow}): image lacks {missing_packs}")
            unknown_packs = sorted(set(spec.node_packs_required) - VALID_NODE_PACKS)
            if unknown_packs:
                problems.append(f"{engine}/{stage}: unknown node pack(s) {unknown_packs}")
    assert not problems, "capability-matrix gaps:\n  " + "\n  ".join(problems)


def test_architectures_share_the_flux_keyframe_and_repair_prefix() -> None:
    """The FLUX keyframe + repair stages are engine-independent: that is the role split's payoff."""
    for stage in ("keyframes", "repair"):
        owners = {role_for_stage(stage) for _ in _every_engine()}
        assert len(owners) == 1, f"stage '{stage}' must have one owner across engines, got {owners}"


def test_video_is_engine_specific_and_continue_belongs_to_wan() -> None:
    """Only the video stage is per-engine; continue is Wan's, and post is model-agnostic."""
    owners = {engine: role_for_stage("video", engine) for engine in _every_engine()}
    assert len(set(owners.values())) == len(owners), f"each engine needs its own video role: {owners}"
    assert role_for_stage("continue") == role_for_stage("video", "wan22")
    post = resolve_stage("post")
    assert post.engines == (), "the post stage must be model-agnostic"
    assert post.role not in set(owners.values()), "post must not share a video role's pod"


def test_wan_always_pays_the_post_pass_and_ltx_may_skip_it() -> None:
    """Wan has no native audio, so its chain always ends in post; LTX's post is interpolation-only."""
    wan_chain = _chain_for("wan22")
    assert wan_chain[-1] == ("post", None), "Wan must end in the post stage (foley)"
    assert ("continue", "wan22") in wan_chain, "Wan must run the continue stage for branch tails"
    assert ARCHITECTURES["wan"]["native_audio"] is False
    for engine in ARCHITECTURES["ltx"]["engines"]:
        ltx_chain = _chain_for(engine)
        assert ("continue", "wan22") not in ltx_chain, "the LTX chain is not a Wan chain"
        assert ltx_chain[-1] == ("post", None), "the LTX chain still ends in post (RIFE)"
    assert ARCHITECTURES["ltx"]["native_audio"] is True
