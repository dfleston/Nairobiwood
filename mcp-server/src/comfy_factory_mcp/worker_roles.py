"""Headless GPU worker role registry.

Loads and validates ``infra/roles/<role>/role.json`` manifests (contract in
``infra/roles/_contract.md``) and exposes the engine → role routing the control plane uses to
pick which headless ComfyUI worker renders a stage.

This is Phase 1 of the "modelized container" work: it introduces the role abstraction and the
keyframes/video split without changing the single-pod provisioning path yet.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from comfy_factory_mcp.model_staging import DEFAULT_STAGING_DIR, VALID_STAGING_MODES

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ROLES_DIR = REPO_ROOT / "infra" / "roles"

KEYFRAMES_ROLE = "keyframes"

VALID_STAGES = frozenset({"keyframes", "video", "repair", "continue", "post", "character_sheet"})
VALID_ENGINES = frozenset({"wan22", "ltx23", "ltx25"})
VALID_MODEL_FAMILIES = frozenset({"flux", "flux3", "wan22", "ltx23", "ltx25", "aux"})
VALID_CAPABILITIES = frozenset({"infer", "train"})
# Custom-node packs a role's image must contain for its declared workflows (see _contract.md §2).
# Each name is the directory the role's Dockerfile clones, so the label tracks the upstream repo:
# kijai renamed ComfyUI-SAM2 to ComfyUI-segment-anything-2 and the stale label kept a dead clone URL
# out of sight, behind the build cache. infra/audit_clone_urls.py now checks these URLs in CI.
VALID_NODE_PACKS = frozenset(
    {
        "ComfyUI-KJNodes",
        "ComfyUI-VideoHelperSuite",
        "ComfyUI-WanVideoWrapper",
        "ComfyUI-LTXVideo",
        "ComfyUI-BFSNodes",
        "ComfyUI-Florence2",
        "ComfyUI-segment-anything-2",
        "ComfyUI-MMAudio",
        "ComfyUI-Frame-Interpolation",
        "comfyui_controlnet_aux",
    }
)

_REQUIRED_FIELDS = (
    "role",
    "label",
    "model_family",
    "serves_stages",
    "serves_engines",
    "capabilities",
    "min_vram_gb",
    "comfy_port",
    "comfy_bind",
    "models_manifest",
    "model_cache",
    "model_staging",
    "staging_mode",
    "workflows",
    "node_packs",
    "launch_flags",
    "healthcheck",
    "container_image_env",
    "dockerfile",
)


class RoleManifestError(ValueError):
    """Raised when a worker role manifest is missing, malformed, or self-inconsistent."""


@dataclass(frozen=True)
class WorkerRole:
    """A validated headless GPU worker role manifest."""

    role: str
    label: str
    model_family: str
    serves_stages: tuple[str, ...]
    serves_engines: tuple[str, ...]
    capabilities: tuple[str, ...]
    min_vram_gb: int
    comfy_port: int
    comfy_bind: str
    models_manifest: str
    model_cache: str
    model_staging: str
    staging_mode: str
    workflows: tuple[str, ...]
    node_packs: tuple[str, ...]
    launch_flags: tuple[str, ...]
    healthcheck: str
    container_image_env: str
    dockerfile: str
    path: Path

    @property
    def role_dir(self) -> Path:
        return self.path.parent

    def serves_stage(self, stage: str) -> bool:
        return stage in self.serves_stages

    def serves_engine(self, engine: str) -> bool:
        return engine in self.serves_engines

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "label": self.label,
            "model_family": self.model_family,
            "serves_stages": list(self.serves_stages),
            "serves_engines": list(self.serves_engines),
            "capabilities": list(self.capabilities),
            "min_vram_gb": self.min_vram_gb,
            "comfy_port": self.comfy_port,
            "comfy_bind": self.comfy_bind,
            "models_manifest": self.models_manifest,
            "model_cache": self.model_cache,
            "model_staging": self.model_staging,
            "staging_mode": self.staging_mode,
            "workflows": list(self.workflows),
            "node_packs": list(self.node_packs),
            "launch_flags": list(self.launch_flags),
            "healthcheck": self.healthcheck,
            "container_image_env": self.container_image_env,
            "dockerfile": self.dockerfile,
        }


def _as_str_tuple(value: Any, field: str, role_path: Path) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise RoleManifestError(f"{role_path}: '{field}' must be a list of strings.")
    return tuple(value)


def load_role(role_path: Path) -> WorkerRole:
    """Parse and validate a single ``role.json``."""
    if not role_path.exists():
        raise RoleManifestError(f"Role manifest not found: {role_path}")
    try:
        raw = json.loads(role_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RoleManifestError(f"{role_path}: invalid JSON ({exc})") from exc
    if not isinstance(raw, dict):
        raise RoleManifestError(f"{role_path}: role manifest must be a JSON object.")

    missing = [field for field in _REQUIRED_FIELDS if field not in raw]
    if missing:
        raise RoleManifestError(f"{role_path}: missing required field(s): {', '.join(missing)}")

    role = str(raw["role"])
    if role != role_path.parent.name:
        raise RoleManifestError(
            f"{role_path}: role '{role}' must equal its directory name '{role_path.parent.name}'."
        )

    model_family = str(raw["model_family"])
    if model_family not in VALID_MODEL_FAMILIES:
        raise RoleManifestError(
            f"{role_path}: model_family '{model_family}' not in {sorted(VALID_MODEL_FAMILIES)}."
        )

    serves_stages = _as_str_tuple(raw["serves_stages"], "serves_stages", role_path)
    if not serves_stages or not set(serves_stages) <= VALID_STAGES:
        raise RoleManifestError(
            f"{role_path}: serves_stages {list(serves_stages)} must be a non-empty subset of "
            f"{sorted(VALID_STAGES)}."
        )

    serves_engines = _as_str_tuple(raw["serves_engines"], "serves_engines", role_path)
    if not set(serves_engines) <= VALID_ENGINES:
        raise RoleManifestError(
            f"{role_path}: serves_engines {list(serves_engines)} must be a subset of "
            f"{sorted(VALID_ENGINES)}."
        )

    capabilities = _as_str_tuple(raw["capabilities"], "capabilities", role_path)
    if not capabilities or not set(capabilities) <= VALID_CAPABILITIES:
        raise RoleManifestError(
            f"{role_path}: capabilities {list(capabilities)} must be a non-empty subset of "
            f"{sorted(VALID_CAPABILITIES)}."
        )

    try:
        min_vram_gb = int(raw["min_vram_gb"])
        comfy_port = int(raw["comfy_port"])
    except (TypeError, ValueError) as exc:
        raise RoleManifestError(f"{role_path}: min_vram_gb/comfy_port must be integers.") from exc
    if min_vram_gb < 0:
        raise RoleManifestError(f"{role_path}: min_vram_gb must be >= 0.")

    staging_mode = str(raw["staging_mode"])
    if staging_mode not in VALID_STAGING_MODES:
        raise RoleManifestError(
            f"{role_path}: staging_mode '{staging_mode}' not in {sorted(VALID_STAGING_MODES)}."
        )

    return WorkerRole(
        role=role,
        label=str(raw["label"]),
        model_family=model_family,
        serves_stages=serves_stages,
        serves_engines=serves_engines,
        capabilities=capabilities,
        min_vram_gb=min_vram_gb,
        comfy_port=comfy_port,
        comfy_bind=str(raw["comfy_bind"]),
        models_manifest=str(raw["models_manifest"]),
        model_cache=str(raw["model_cache"]),
        model_staging=str(raw["model_staging"]),
        staging_mode=staging_mode,
        workflows=_as_str_tuple(raw["workflows"], "workflows", role_path),
        node_packs=_as_str_tuple(raw["node_packs"], "node_packs", role_path),
        launch_flags=_as_str_tuple(raw["launch_flags"], "launch_flags", role_path),
        healthcheck=str(raw["healthcheck"]),
        container_image_env=str(raw["container_image_env"]),
        dockerfile=str(raw["dockerfile"]),
        path=role_path,
    )


def load_all_roles(roles_dir: Path | None = None) -> dict[str, WorkerRole]:
    """Load and validate every ``infra/roles/<role>/role.json`` manifest."""
    base = roles_dir or DEFAULT_ROLES_DIR
    if not base.is_dir():
        raise RoleManifestError(f"Roles directory not found: {base}")
    roles: dict[str, WorkerRole] = {}
    for child in sorted(base.iterdir()):
        manifest = child / "role.json"
        if child.is_dir() and manifest.exists():
            role = load_role(manifest)
            roles[role.role] = role
    if not roles:
        raise RoleManifestError(f"No role manifests found under {base}.")
    return roles


def role_by_engine(roles: dict[str, WorkerRole] | None = None) -> dict[str, str]:
    """Return an ``engine -> role`` map for every role that serves a video engine."""
    resolved = roles or load_all_roles()
    mapping: dict[str, str] = {}
    for role in resolved.values():
        if not role.serves_stage("video"):
            continue
        for engine in role.serves_engines:
            existing = mapping.get(engine)
            if existing is not None and existing != role.role:
                raise RoleManifestError(
                    f"Engine '{engine}' is claimed by both '{existing}' and '{role.role}'."
                )
            mapping[engine] = role.role
    return mapping


def role_for_engine(engine: str, roles: dict[str, WorkerRole] | None = None) -> str:
    """Resolve a video engine to the role that serves it."""
    mapping = role_by_engine(roles)
    try:
        return mapping[engine]
    except KeyError as exc:
        raise RoleManifestError(
            f"No worker role serves engine '{engine}'. Available: {sorted(mapping)}."
        ) from exc


def keyframes_role(roles: dict[str, WorkerRole] | None = None) -> WorkerRole:
    """Return the role that serves the *default* keyframe stage.

    More than one role can serve the keyframe stage (the FLUX.1 role and the FLUX.3 role), so the
    registry's default entry decides - falling back to declaration order only if the registry is
    unavailable.
    """
    resolved = roles or load_all_roles()
    try:
        owner = role_for_stage("keyframes")
    except RoleManifestError:
        owner = ""
    if owner and owner in resolved:
        return resolved[owner]
    for role in resolved.values():
        if role.serves_stage("keyframes"):
            return role
    raise RoleManifestError("No worker role serves the 'keyframes' stage.")


# --------------------------------------------------------------------------------------
# Stage registry (workflows/_stages.json)
#
# The routing table the orchestrator uses instead of hard-coded workflow stems: it joins a
# *stage kind* (+ engine, for the video kind) to the workflow to run and the worker role that
# owns it. mcp-server/tests/test_workflow_dependencies.py keeps it honest against the role
# manifests and the pipelines themselves.
# --------------------------------------------------------------------------------------

DEFAULT_STAGES_PATH = REPO_ROOT / "workflows" / "_stages.json"


@dataclass(frozen=True)
class StageSpec:
    """One entry of the stage registry: a runnable pipeline and the role that owns it."""

    id: str
    label: str
    stage: str
    role: str
    workflow: str
    engines: tuple[str, ...]
    node_packs_required: tuple[str, ...]
    outputs: tuple[str, ...]
    models_optional: tuple[str, ...]
    default: bool
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "stage": self.stage,
            "role": self.role,
            "workflow": self.workflow,
            "engines": list(self.engines),
            "node_packs_required": list(self.node_packs_required),
            "outputs": list(self.outputs),
            "models_optional": list(self.models_optional),
            "default": self.default,
            "notes": self.notes,
        }


def load_stages(path: Path | None = None) -> dict[str, StageSpec]:
    """Load and validate ``workflows/_stages.json``, keyed by entry id."""
    stages_path = path or DEFAULT_STAGES_PATH
    if not stages_path.exists():
        raise RoleManifestError(f"Stage registry not found: {stages_path}")
    try:
        raw = json.loads(stages_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RoleManifestError(f"{stages_path}: invalid JSON ({exc})") from exc
    entries = raw.get("stages") if isinstance(raw, dict) else None
    if not isinstance(entries, list) or not entries:
        raise RoleManifestError(f"{stages_path}: 'stages' must be a non-empty list.")

    specs: dict[str, StageSpec] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise RoleManifestError(f"{stages_path}: every stage entry must be an object.")
        for field in ("id", "stage", "role", "workflow"):
            if not entry.get(field):
                raise RoleManifestError(f"{stages_path}: stage entry missing '{field}': {entry!r}")
        spec = StageSpec(
            id=str(entry["id"]),
            label=str(entry.get("label", "")),
            stage=str(entry["stage"]),
            role=str(entry["role"]),
            workflow=str(entry["workflow"]),
            engines=_as_str_tuple(entry.get("engines", []), "engines", stages_path),
            node_packs_required=_as_str_tuple(
                entry.get("node_packs_required", []), "node_packs_required", stages_path
            ),
            outputs=_as_str_tuple(entry.get("outputs", []), "outputs", stages_path),
            models_optional=_as_str_tuple(entry.get("models_optional", []), "models_optional", stages_path),
            default=bool(entry.get("default", False)),
            notes=str(entry.get("notes", "")),
        )
        if spec.id in specs:
            raise RoleManifestError(f"{stages_path}: duplicate stage id '{spec.id}'.")
        if spec.stage not in VALID_STAGES:
            raise RoleManifestError(f"{stages_path}: stage '{spec.stage}' not in {sorted(VALID_STAGES)}.")
        if not set(spec.engines) <= VALID_ENGINES:
            raise RoleManifestError(f"{stages_path}: unknown engine in {list(spec.engines)}.")
        specs[spec.id] = spec
    return specs


def resolve_stage(
    stage: str,
    engine: str | None = None,
    *,
    stages: dict[str, StageSpec] | None = None,
) -> StageSpec:
    """Resolve a stage *kind* (+ optional engine) to exactly one registry entry.

    ``id`` is unique; ``stage`` is the kind of work, and several entries may share one (two
    ``keyframes`` entries, three ``video`` entries). ``engine`` disambiguates the entries that
    declare engines; a kind whose entries declare none resolves without one. Exactly one
    candidate must remain - an ambiguous or empty result raises, naming the candidates, rather
    than silently guessing which pipeline to run.
    """
    resolved = stages if stages is not None else load_stages()
    candidates = [spec for spec in resolved.values() if spec.stage == stage]
    if not candidates:
        kinds = sorted({spec.stage for spec in resolved.values()})
        raise RoleManifestError(f"No stage registry entry for stage '{stage}'. Kinds: {kinds}.")
    if engine is not None:
        engine_matches = [spec for spec in candidates if engine in spec.engines]
        if not engine_matches:
            available = sorted({e for spec in candidates for e in spec.engines})
            raise RoleManifestError(
                f"No stage registry entry for stage '{stage}' on engine '{engine}'. Available: {available}."
            )
        candidates = engine_matches
    elif len(candidates) > 1:
        defaults = [spec for spec in candidates if spec.default]
        if len(defaults) == 1:
            candidates = defaults
    if len(candidates) != 1:
        suffix = f" on engine '{engine}'" if engine else ""
        raise RoleManifestError(
            f"Stage '{stage}'{suffix} is ambiguous: {sorted(spec.id for spec in candidates)}. "
            "Pass an engine, or mark exactly one entry as default."
        )
    return candidates[0]


def resolve_workflow(
    stage: str,
    engine: str | None = None,
    *,
    stages: dict[str, StageSpec] | None = None,
) -> str:
    """Return the workflow stem to run for a stage kind (+ optional engine)."""
    return resolve_stage(stage, engine, stages=stages).workflow


def stage_by_id(stage_id: str, *, stages: dict[str, StageSpec] | None = None) -> StageSpec:
    """Return a registry entry by its id - how an alternate implementation is selected.

    A stage kind may have more than one implementation (the FLUX.1 and FLUX.3 keyframe graphs), so
    ``resolve_stage`` returns the default and this returns a specific one by name.
    """
    resolved = stages if stages is not None else load_stages()
    try:
        return resolved[stage_id]
    except KeyError as exc:
        raise RoleManifestError(
            f"No stage registry entry with id '{stage_id}'. Known: {sorted(resolved)}."
        ) from exc


def role_for_stage(
    stage: str,
    engine: str | None = None,
    *,
    stages: dict[str, StageSpec] | None = None,
) -> str:
    """Return the worker role that owns a stage kind (+ optional engine)."""
    return resolve_stage(stage, engine, stages=stages).role
