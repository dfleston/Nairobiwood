"""Validate the headless GPU worker role registry (infra/roles/<role>/role.json).

Locks in the Phase 1 "modelized container" contract: every role validates, the keyframes/video
split routes correctly, and every referenced workflow / manifest / Dockerfile exists in the repo.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

from comfy_factory_mcp import worker_roles as wr

REPO_ROOT = Path(__file__).resolve().parents[2]
ROLES_DIR = REPO_ROOT / "infra" / "roles"
WORKFLOWS_DIR = REPO_ROOT / "workflows"
WORKFLOWS_CI_DIR = REPO_ROOT / ".github" / "workflows"


def _load_clone_audit():
    """Import infra/audit_clone_urls.py by path - it lives outside the package tree."""
    spec = importlib.util.spec_from_file_location(
        "audit_clone_urls", REPO_ROOT / "infra" / "audit_clone_urls.py"
    )
    assert spec and spec.loader, "could not load infra/audit_clone_urls.py"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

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


# --- Stage registry (workflows/_stages.json) ------------------------------------------------


def test_stage_registry_resolves_every_stage_kind() -> None:
    """Every stage kind has exactly one default entry, so a bare kind resolves."""
    stages = wr.load_stages()
    kinds = {spec.stage for spec in stages.values()}
    assert kinds == set(wr.VALID_STAGES)
    for kind in sorted(kinds):
        assert wr.resolve_stage(kind).stage == kind


def test_stage_registry_has_one_default_per_kind() -> None:
    stages = wr.load_stages()
    for kind in {spec.stage for spec in stages.values()}:
        defaults = [spec.id for spec in stages.values() if spec.stage == kind and spec.default]
        assert len(defaults) == 1, f"stage kind '{kind}' needs exactly one default, got {defaults}"


def test_stage_registry_resolves_video_by_engine() -> None:
    assert wr.resolve_workflow("video", "ltx25") == "ltx25_video_from_keyframes"
    assert wr.resolve_workflow("video", "ltx23") == "ltx23_video_from_keyframes"
    assert wr.resolve_workflow("video", "wan22") == "wan22_video_from_keyframes"
    # The video stage's default engine is LTX-2.5, so a bare kind resolves to it.
    assert wr.resolve_workflow("video") == "ltx25_video_from_keyframes"


def test_stage_registry_resolves_the_engine_agnostic_stages() -> None:
    assert wr.resolve_workflow("keyframes") == "flux_keyframes"
    assert wr.resolve_workflow("repair") == "flux_frame_repair"
    assert wr.resolve_workflow("continue") == "wan22_frame_continue"
    assert wr.resolve_workflow("post") == "post_export"
    assert wr.resolve_workflow("character_sheet") == "flux3_character_sheet"


def test_stage_registry_rejects_unknown_and_ambiguous() -> None:
    with pytest.raises(wr.RoleManifestError):
        wr.resolve_stage("not-a-stage")
    with pytest.raises(wr.RoleManifestError):
        wr.resolve_stage("video", "not-an-engine")


def test_stage_registry_role_matches_the_engine_router() -> None:
    """The registry's video role and the engine router must agree on every engine."""
    for engine in ("wan22", "ltx23", "ltx25"):
        assert wr.role_for_stage("video", engine) == wr.role_for_engine(engine)


# --- FLUX.3 Image Klein: the successor keyframe/repair implementation ------------------------


def test_flux3_alternates_are_registered_but_not_default() -> None:
    """FLUX.3 lands as a non-default alternate, so nothing changes until a live test validates it."""
    stages = wr.load_stages()
    assert "flux3-keyframes" in stages and "flux3-repair" in stages
    for stage_id in ("flux3-keyframes", "flux3-repair"):
        assert stages[stage_id].default is False, f"{stage_id} must not be the default yet"
        assert stages[stage_id].role == "flux3"
    # The defaults are still the FLUX.1 implementations.
    assert wr.resolve_stage("keyframes").role == "keyframes"
    assert wr.resolve_stage("repair").role == "keyframes"
    assert wr.resolve_workflow("keyframes") == "flux_keyframes"
    assert wr.resolve_workflow("repair") == "flux_frame_repair"


def test_flux3_role_serves_every_flux3_workflow() -> None:
    """The flux3 role must own exactly the pipelines its registry entries name."""
    role = wr.load_all_roles()["flux3"]
    assert role.model_family == "flux3"
    assert set(role.serves_stages) == {"keyframes", "repair", "character_sheet"}
    assert role.serves_engines == ()
    assert set(role.workflows) == {"flux3_keyframes", "flux3_frame_repair", "flux3_character_sheet"}
    # The mask front-end is unchanged, so the same node packs are needed.
    assert {"ComfyUI-Florence2", "ComfyUI-segment-anything-2"} <= set(role.node_packs)


def test_keyframes_role_follows_the_registry_default() -> None:
    """Two roles now serve the keyframe stage, so the registry's default must decide."""
    assert wr.keyframes_role().role == "keyframes"


def test_roles_bind_comfyui_to_loopback() -> None:
    for role in wr.load_all_roles().values():
        assert role.comfy_bind == "127.0.0.1", f"{role.role} must bind ComfyUI to loopback"
        assert role.comfy_port == 8188


def test_manifest_entries_are_either_a_file_or_a_repo_snapshot() -> None:
    """A `*` filename means "the whole repo"; every other entry must name a file and its target.

    `_bootstrap.sh` used to hand `*` straight to `hf_hub_download`, which asked HuggingFace for a
    file literally named `*` and got a 404 - the bootstrap died there and ComfyUI never started,
    so a `flux3` pod booted with every weight staged except Florence-2 and no server.
    """
    manifests = sorted((REPO_ROOT / "infra").rglob("*models_manifest.json"))
    assert manifests, "no weight manifests found"
    for manifest in manifests:
        for entry in json.loads(manifest.read_text(encoding="utf-8")):
            filename = entry.get("filename", "")
            target = entry.get("target_filename", "")
            where = f"{manifest.relative_to(REPO_ROOT)}:{entry.get('id')}"
            if filename in ("", "*"):
                assert not target, f"{where}: a repo snapshot must not set target_filename"
            else:
                assert target, f"{where}: a single-file entry needs target_filename"


def test_bootstrapper_supports_the_repo_snapshots_the_manifests_declare() -> None:
    """Florence-2 and Qwen2.5-VL are declared as snapshots, so the bootstrapper must pull them."""
    script = (REPO_ROOT / "infra" / "roles" / "_bootstrap.sh").read_text(encoding="utf-8")
    assert "snapshot_download" in script, (
        "infra/roles/_bootstrap.sh must handle a `*` manifest entry with snapshot_download"
    )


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


def test_every_publish_workflow_pre_flights_the_clone_urls() -> None:
    """Each publish workflow must audit the clone URLs before starting the expensive build.

    A dead node-pack repo otherwise fails 20 minutes into a build, and only in CI: nothing local
    builds these images. `infra/audit_clone_urls.py` turns that into a few-second failure.
    """
    workflows = sorted(WORKFLOWS_CI_DIR.glob("docker-publish*.yml"))
    assert workflows, "no publish workflows found"
    for workflow in workflows:
        text = workflow.read_text(encoding="utf-8")
        assert "infra/audit_clone_urls.py" in text, (
            f"{workflow.name} does not run infra/audit_clone_urls.py before building"
        )


def test_clone_url_audit_scans_every_dockerfile_ci_builds() -> None:
    """The audit must cover every Dockerfile a publish workflow builds, wherever it lives.

    Scanning only `infra/` would miss `experiments/ltx23-phase0/Dockerfile`, which its own workflow
    builds - leaving the guard blind exactly where a dead URL would bite.
    """
    audit = _load_clone_audit()
    scanned = {path.resolve() for path in audit.dockerfiles()}

    built: set[Path] = set()
    for workflow in sorted(WORKFLOWS_CI_DIR.glob("docker-publish*.yml")):
        for target in re.findall(r"^\s*file:\s*(\S+)", workflow.read_text(encoding="utf-8"), re.M):
            built.add((REPO_ROOT / target.lstrip("./")).resolve())

    assert built, "no Dockerfile build targets found in the publish workflows"
    uncovered = sorted(str(p.relative_to(REPO_ROOT)) for p in built - scanned)
    assert not uncovered, (
        f"publish workflows build Dockerfiles the clone-URL audit does not scan: {uncovered}"
    )


def test_role_dockerfiles_clone_comfyui_before_using_its_subdirectories() -> None:
    """`WORKDIR` creates the directory it names, so a node-pack step placed before the ComfyUI clone
    makes the clone itself fail with "destination path already exists and is not an empty directory".

    That is not hypothetical: it is how the flux3 image silently failed to publish for three commits,
    which is only visible in CI (nothing local builds these images). A role that does not clone
    ComfyUI itself - one built on a base image that already has it - is out of scope.
    """
    clone_marker = "git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git"
    workdir_marker = "WORKDIR /opt/ComfyUI/custom_nodes"
    for role in wr.load_all_roles().values():
        dockerfile = (REPO_ROOT / role.dockerfile).read_text(encoding="utf-8")
        clone_at = dockerfile.find(clone_marker)
        workdir_at = dockerfile.find(workdir_marker)
        if clone_at == -1 or workdir_at == -1:
            continue
        assert workdir_at > clone_at, (
            f"{role.role}: '{workdir_marker}' appears before the ComfyUI clone, which creates "
            "/opt/ComfyUI and makes the clone fail"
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
        "model_staging": "/mnt/nvme/models",
        "staging_mode": "copy",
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
