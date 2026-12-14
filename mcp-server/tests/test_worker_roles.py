"""Validate the headless GPU worker role registry (infra/roles/<role>/role.json).

Locks in the Phase 1 "modelized container" contract: every role validates, the keyframes/video
split routes correctly, and every referenced workflow / manifest / Dockerfile exists in the repo.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from comfy_factory_mcp import worker_roles as wr

REPO_ROOT = Path(__file__).resolve().parents[2]
ROLES_DIR = REPO_ROOT / "infra" / "roles"
WORKFLOWS_DIR = REPO_ROOT / "workflows"

PHASE1_ROLES = {"keyframes", "video-ltx23", "video-wan22"}


def test_all_roles_load_and_validate() -> None:
    roles = wr.load_all_roles()
    assert set(roles) >= PHASE1_ROLES
    for name, role in roles.items():
        assert role.role == name == role.path.parent.name
        assert role.model_family in wr.VALID_MODEL_FAMILIES
        assert set(role.serves_stages) <= wr.VALID_STAGES
        assert set(role.serves_engines) <= wr.VALID_ENGINES
        assert set(role.capabilities) <= wr.VALID_CAPABILITIES


def test_engine_routing_resolves_to_the_video_role() -> None:
    assert wr.role_for_engine("ltx23") == "video-ltx23"
    assert wr.role_for_engine("wan22") == "video-wan22"
    assert wr.role_for_engine("ltx25") == "video-ltx25"


def test_unmapped_engine_is_rejected() -> None:
    with pytest.raises(wr.RoleManifestError):
        wr.role_for_engine("totally-unknown-engine")


def test_keyframes_role_serves_the_keyframe_stage_only_for_stills() -> None:
    """The keyframes role owns the keyframe + repair (FLUX) stages and no video engine."""
    role = wr.keyframes_role()
    assert role.role == wr.KEYFRAMES_ROLE
    assert role.serves_stage("keyframes")
    assert role.serves_stage("repair")  # the FLUX frame-repair stage moved here (A2)
    assert role.serves_engines == ()


def test_post_role_is_model_agnostic_and_cheap() -> None:
    """The post/aux role runs the finishing stage (RIFE + MMAudio) on a cheap GPU."""
    role = wr.load_all_roles()["post"]
    assert role.model_family == "aux"
    assert role.serves_stage("post")
    assert role.serves_engines == ()
    assert role.min_vram_gb <= 24


def test_roles_bind_comfyui_to_loopback() -> None:
    for role in wr.load_all_roles().values():
        assert role.comfy_bind == "127.0.0.1", f"{role.role} must bind ComfyUI to loopback"
        assert role.comfy_port == 8188


def test_container_image_env_names_are_unique() -> None:
    envs = [role.container_image_env for role in wr.load_all_roles().values()]
    assert len(envs) == len(set(envs))


def test_every_referenced_workflow_exists() -> None:
    for role in wr.load_all_roles().values():
        for stem in role.workflows:
            assert (WORKFLOWS_DIR / f"{stem}_pipeline.json").exists(), (
                f"{role.role} references missing workflow {stem}_pipeline.json"
            )
            assert (WORKFLOWS_DIR / f"{stem}_node_map.json").exists(), (
                f"{role.role} references missing node map {stem}_node_map.json"
            )


def test_every_manifest_and_dockerfile_exists() -> None:
    for role in wr.load_all_roles().values():
        assert (REPO_ROOT / role.models_manifest).exists(), (
            f"{role.role} references missing manifest {role.models_manifest}"
        )
        assert (REPO_ROOT / role.dockerfile).exists(), (
            f"{role.role} references missing Dockerfile {role.dockerfile}"
        )


def _write_role(tmp_path: Path, name: str, manifest: dict) -> Path:
    role_dir = tmp_path / name
    role_dir.mkdir(parents=True)
    role_path = role_dir / "role.json"
    role_path.write_text(json.dumps(manifest), encoding="utf-8")
    return role_path


def _valid_manifest(name: str) -> dict:
    return {
        "role": name,
        "label": "Test role",
        "model_family": "ltx25",
        "serves_stages": ["video"],
        "serves_engines": ["ltx25"],
        "capabilities": ["infer"],
        "min_vram_gb": 48,
        "comfy_port": 8188,
        "comfy_bind": "127.0.0.1",
        "models_manifest": "infra/roles/keyframes/keyframes_models_manifest.json",
        "model_cache": "/workspace/models",
        "workflows": [],
        "node_packs": ["ComfyUI-VideoHelperSuite"],
        "launch_flags": ["--disable-metadata"],
        "healthcheck": "healthcheck.sh",
        "container_image_env": "LTX25_CONTAINER_IMAGE",
        "dockerfile": "infra/roles/keyframes/Dockerfile",
    }


def test_valid_temp_role_loads(tmp_path: Path) -> None:
    role_path = _write_role(tmp_path, "video-ltx25", _valid_manifest("video-ltx25"))
    role = wr.load_role(role_path)
    assert role.role == "video-ltx25"
    assert role.serves_engine("ltx25")


def test_role_name_must_match_directory(tmp_path: Path) -> None:
    role_path = _write_role(tmp_path, "wrong-dir", _valid_manifest("some-other-role"))
    with pytest.raises(wr.RoleManifestError):
        wr.load_role(role_path)


def test_missing_field_is_rejected(tmp_path: Path) -> None:
    manifest = _valid_manifest("video-ltx25")
    del manifest["models_manifest"]
    role_path = _write_role(tmp_path, "video-ltx25", manifest)
    with pytest.raises(wr.RoleManifestError):
        wr.load_role(role_path)


def test_invalid_engine_is_rejected(tmp_path: Path) -> None:
    manifest = _valid_manifest("video-ltx25")
    manifest["serves_engines"] = ["not-a-real-engine"]
    role_path = _write_role(tmp_path, "video-ltx25", manifest)
    with pytest.raises(wr.RoleManifestError):
        wr.load_role(role_path)


def test_duplicate_engine_claim_is_rejected(tmp_path: Path) -> None:
    a = _write_role(tmp_path, "video-a", _valid_manifest("video-a"))
    b = _write_role(tmp_path, "video-b", _valid_manifest("video-b"))
    roles = {r.role: r for r in (wr.load_role(a), wr.load_role(b))}
    with pytest.raises(wr.RoleManifestError):
        wr.role_by_engine(roles)
