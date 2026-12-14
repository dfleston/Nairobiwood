"""Workflow/role dependency integrity (A4).

Guards against the class of breakage the role split introduced: a pipeline that references model
files its owning role's manifest does not stage (``flux_frame_repair`` and ``post_export``
were silently unrunnable after the split).

Each registry entry in ``workflows/_stages.json`` may acknowledge known gaps. The test fails when a
**new** gap appears, and also when an acknowledged gap has been fixed but not removed from the list -
so the debt can only shrink.
"""

from __future__ import annotations

import json
from pathlib import Path

from comfy_factory_mcp.worker_roles import VALID_NODE_PACKS, load_all_roles

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO_ROOT / "workflows"
STAGES_PATH = WORKFLOWS / "_stages.json"

MODEL_SUFFIXES = (".safetensors", ".pt", ".pth", ".onnx", ".ckpt", ".bin")
# Per-run session LoRAs and template placeholders are injected by the orchestrator, not staged by a
# role manifest, so they are not dependency gaps.
SKIP_PREFIXES = ("scratch/", "optional_", "unused_", "missing_", "put_loras_here")


def _stages() -> list[dict]:
    return json.loads(STAGES_PATH.read_text(encoding="utf-8"))["stages"]


def _referenced_models(pipeline: Path) -> set[str]:
    """Every model file a pipeline names in a node input (basename only)."""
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
    """The model file names a role's manifest stages."""
    path = REPO_ROOT / role_manifest
    if not path.exists():
        return set()
    names: set[str] = set()
    for entry in json.loads(path.read_text(encoding="utf-8")):
        target = str(entry.get("target_filename") or "").strip()
        names.add(target if target else Path(str(entry.get("filename", ""))).name)
    return names


def test_registry_covers_every_pipeline_exactly_once() -> None:
    pipelines = {p.name.removesuffix("_pipeline.json") for p in WORKFLOWS.glob("*_pipeline.json")}
    claimed = [stage["workflow"] for stage in _stages()]
    assert sorted(claimed) == sorted(set(claimed)), "a workflow is claimed twice in _stages.json"
    assert set(claimed) == pipelines, (
        "registry/portfolio mismatch: "
        f"only in registry {sorted(set(claimed) - pipelines)}, "
        f"only on disk {sorted(pipelines - set(claimed))}"
    )


def test_every_stage_has_its_workflow_node_map_and_role() -> None:
    roles = load_all_roles()
    for stage in _stages():
        stem = stage["workflow"]
        assert (WORKFLOWS / f"{stem}_pipeline.json").is_file(), f"{stem}: pipeline missing"
        assert (WORKFLOWS / f"{stem}_node_map.json").is_file(), f"{stem}: node map missing"
        role = stage["role"]
        assert role in roles, f"{stem}: unknown role '{role}'"
        assert stem in roles[role].workflows, (
            f"{stem}: role '{role}' does not declare it "
            f"(role.json workflows: {list(roles[role].workflows)})"
        )


def test_pipeline_model_dependencies_resolve_in_the_owning_role() -> None:
    """Every model a pipeline names is staged by its role, acknowledged, or declared optional."""
    roles = load_all_roles()
    problems: list[str] = []
    for stage in _stages():
        stem = stage["workflow"]
        refs = _referenced_models(WORKFLOWS / f"{stem}_pipeline.json")
        have = _manifest_filenames(roles[stage["role"]].models_manifest)
        acknowledged = set(stage.get("models_missing_acknowledged") or [])
        optional = set(stage.get("models_optional") or [])

        new_gaps = sorted(refs - have - acknowledged - optional)
        if new_gaps:
            problems.append(
                f"{stem} (role {stage['role']}): unstaged {new_gaps} - add them to the role's "
                "models manifest, or acknowledge them in workflows/_stages.json"
            )
        fixed = sorted(acknowledged & have)
        if fixed:
            problems.append(
                f"{stem}: acknowledged but now staged (remove from models_missing_acknowledged): {fixed}"
            )
        staged_optional = sorted(optional & have)
        if staged_optional:
            problems.append(f"{stem}: optional but now staged (move out of models_optional): {staged_optional}")
        unused_optional = sorted(optional - refs)
        if unused_optional:
            problems.append(f"{stem}: models_optional not referenced by the pipeline: {unused_optional}")
    assert not problems, "workflow dependency gaps:\n  " + "\n  ".join(problems)


def test_stage_node_packs_are_provided_by_the_owning_role() -> None:
    """The owning role's image must contain the custom-node packs its workflows need."""
    roles = load_all_roles()
    problems: list[str] = []
    for stage in _stages():
        required = set(stage.get("node_packs_required") or [])
        provided = set(roles[stage["role"]].node_packs)
        missing = sorted(required - provided)
        if missing:
            problems.append(
                f"{stage['workflow']} (role {stage['role']}): image lacks {missing} - add them to "
                "the role's node_packs and its Dockerfile"
            )
        unknown = sorted(required - VALID_NODE_PACKS)
        if unknown:
            problems.append(f"{stage['workflow']}: unknown node pack(s) {unknown}")
    assert not problems, "node-pack gaps:\n  " + "\n  ".join(problems)


def test_registry_entries_are_well_formed() -> None:
    valid_stages = {"keyframes", "video", "repair", "continue", "post"}
    valid_engines = {"wan22", "ltx23", "ltx25"}
    for stage in _stages():
        ident = stage["id"]
        assert stage["stage"] in valid_stages, f"{ident}: bad stage '{stage['stage']}'"
        assert set(stage["engines"]) <= valid_engines, f"{ident}: unknown engine in {stage['engines']}"
        assert stage["outputs"], f"{ident}: no declared outputs"
        assert stage["label"], f"{ident}: no label"
        # Presence, not truthiness: a pipeline built entirely from core ComfyUI legitimately
        # declares an empty list (e.g. flux3-keyframes), while a missing key is still an error.
        assert "node_packs_required" in stage, f"{ident}: no node_packs_required"
