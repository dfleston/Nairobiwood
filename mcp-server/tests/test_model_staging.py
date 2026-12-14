"""2e: the tiered model cache - shared read-only volume plus per-role local NVMe staging.

The boot contract (architecture brief): `/workspace/models` is the read-only source of truth, and on
boot each role promotes **only its own** weights to local NVMe and points ComfyUI at that fast tier
via `extra_model_paths.yaml`, with no symlinks so a stale link can never mask a missing weight.

The plan is computed in `model_staging.py` (testable without a pod) and executed by
`infra/roles/_bootstrap.sh`. The last test here is the drift guard between the two.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from comfy_factory_mcp.model_staging import (
    MODEL_SUBDIRS,
    VALID_STAGING_MODES,
    extra_model_paths_yaml,
    manifest_targets,
    staging_plan,
)
from comfy_factory_mcp.worker_roles import load_all_roles

REPO_ROOT = Path(__file__).resolve().parents[2]
BOOTSTRAP = REPO_ROOT / "infra" / "roles" / "_bootstrap.sh"


def test_manifest_targets_reads_subdir_and_filename(tmp_path: Path) -> None:
    manifest = tmp_path / "m.json"
    manifest.write_text(
        json.dumps(
            [
                {"target_subdir": "loras", "target_filename": "a.safetensors"},
                {"target_subdir": "vae", "filename": "path/to/b.safetensors"},
                {"target_subdir": "", "target_filename": "ignored.safetensors"},
            ]
        ),
        encoding="utf-8",
    )
    assert manifest_targets(manifest) == [("loras", "a.safetensors"), ("vae", "b.safetensors")]
    assert manifest_targets(tmp_path / "missing.json") == []


def test_staging_plan_promotes_every_manifest_weight(tmp_path: Path) -> None:
    manifest = tmp_path / "m.json"
    manifest.write_text(
        json.dumps([{"target_subdir": "loras", "target_filename": "a.safetensors"}]),
        encoding="utf-8",
    )
    plan = staging_plan(manifest, "/shared/models", "/mnt/nvme/models")
    assert plan.active is True
    assert plan.skipped_reason is None
    assert len(plan.steps) == 1
    step = plan.steps[0]
    assert step.source == Path("/shared/models/loras/a.safetensors")
    assert step.dest == Path("/mnt/nvme/models/loras/a.safetensors")
    # The fast tier is listed first, the shared tier second, and every subdir is covered.
    yaml_text = plan.extra_model_paths_yaml or ""
    assert yaml_text.index("/mnt/nvme/models") < yaml_text.index("/shared/models")
    for sub in MODEL_SUBDIRS:
        assert f"    {sub}: {sub}" in yaml_text


def test_staging_plan_degrades_to_the_shared_tier(tmp_path: Path) -> None:
    """No local NVMe (or STAGING_MODE=off) leaves the shared volume as the only tier."""
    manifest = tmp_path / "m.json"
    manifest.write_text(
        json.dumps([{"target_subdir": "loras", "target_filename": "a.safetensors"}]),
        encoding="utf-8",
    )
    unmounted = staging_plan(manifest, "/shared/models", "/mnt/nvme/models", available=False)
    assert unmounted.active is False
    assert unmounted.steps == ()
    assert "no staging tier" in (unmounted.skipped_reason or "")

    disabled = staging_plan(manifest, "/shared/models", "/mnt/nvme/models", mode="off")
    assert disabled.active is False
    assert disabled.steps == ()
    assert "off" in (disabled.skipped_reason or "")


def test_staging_plan_rejects_an_unknown_mode(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        staging_plan(tmp_path / "m.json", mode="hardlink")


def test_extra_model_paths_yaml_is_well_formed() -> None:
    text = extra_model_paths_yaml("/fast", "/shared")
    assert text.endswith("\n")
    assert "nairobiwood_staged:" in text and "nairobiwood_shared:" in text
    assert text.count("base_path:") == 2


def test_every_role_declares_a_valid_staging_contract() -> None:
    for role in load_all_roles().values():
        assert role.model_staging.startswith("/"), f"{role.role}: model_staging must be absolute"
        assert role.staging_mode in VALID_STAGING_MODES, f"{role.role}: bad staging_mode"


def test_role_manifests_stage_real_weights() -> None:
    """A role with a staging tier must have weights to promote, or the tier is pointless."""
    for role in load_all_roles().values():
        targets = manifest_targets(REPO_ROOT / role.models_manifest)
        assert targets, f"{role.role}: manifest {role.models_manifest} stages no weights"


def test_bootstrap_subdir_list_matches_the_contract() -> None:
    """Drift guard: the shell's subdir list must equal model_staging.MODEL_SUBDIRS.

    The planner lives in Python and the execution in shell, so this is the one place the two could
    silently disagree - and a subdir missing from the shell would leave weights unstaged.
    """
    script = BOOTSTRAP.read_text(encoding="utf-8")
    matches = re.findall(r"for sub in ([a-z_ ]+); do", script)
    assert matches, "no 'for sub in ...' loop found in _bootstrap.sh"
    for listed in matches:
        assert tuple(listed.split()) == MODEL_SUBDIRS, (
            f"_bootstrap.sh lists {listed.split()} but the contract says {list(MODEL_SUBDIRS)}"
        )
    # And the mkdir brace expansion must cover the same set.
    for braces in re.findall(r"mkdir -p \"\$(?:MODEL_STAGING|TARGET_DIR)\"/\{([a-z_,]+)\}", script):
        assert tuple(braces.split(",")) == MODEL_SUBDIRS, f"brace list drift: {braces}"
