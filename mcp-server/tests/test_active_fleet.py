"""Phase 2a: the multi-pod fleet state, its legacy migration, and the single-pod compat view."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from comfy_factory_mcp.cloud_providers import (
    clear_active_factory_state,
    load_active_factory_state,
    load_active_fleet,
    remove_fleet_role,
    save_active_factory_state,
    save_active_fleet,
)
from comfy_factory_mcp.config import FactorySettings, ensure_data_dirs
from comfy_factory_mcp.models import ActiveFactoryState, ActiveFleet
from comfy_factory_mcp.service import FactoryService
from comfy_factory_mcp.ssh_tunnel import SSHTunnelManager
from comfy_factory_mcp.worker_roles import load_stages


def _pod(role: str, engine: str = "ltx25", pod_id: str = "pod_1") -> ActiveFactoryState:
    return ActiveFactoryState(
        provider="runpod",
        engine=engine,  # type: ignore[arg-type]
        role=role,
        pod_id=pod_id,
        gpu_name="A40",
        vram_gb=48,
        hourly_rate_usd=0.59,
        ssh_host="198.51.100.7",
        ssh_port=22022,
    )


def _settings(tmp_path: Path) -> FactorySettings:
    settings = FactorySettings(factory_data_dir=tmp_path / "factory")
    ensure_data_dirs(settings)
    return settings


def test_fleet_round_trip_and_permissions(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    fleet = ActiveFleet()
    fleet.upsert(_pod("video-ltx25", pod_id="pod_video"))
    fleet.upsert(_pod("keyframes", engine="ltx23", pod_id="pod_kf"))

    saved = save_active_fleet(fleet, settings)
    assert saved == settings.active_fleet_path
    assert stat.S_IMODE(os.stat(saved).st_mode) == 0o600

    loaded = load_active_fleet(settings)
    assert loaded is not None
    assert loaded.roles() == ["video-ltx25", "keyframes"]
    assert loaded.get("video-ltx25").pod_id == "pod_video"  # type: ignore[union-attr]
    assert loaded.get("keyframes").pod_id == "pod_kf"  # type: ignore[union-attr]


def test_legacy_single_pod_file_migrates_to_a_fleet(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    # Only the pre-Phase-2a file exists, with no role recorded.
    legacy_state = _pod("", engine="ltx25", pod_id="pod_legacy")
    settings.active_factory_path.write_text(legacy_state.model_dump_json(indent=2), encoding="utf-8")
    assert not settings.active_fleet_path.exists()

    loaded = load_active_factory_state(settings)
    assert loaded is not None
    assert loaded.pod_id == "pod_legacy"
    # The engine's worker role is resolved and the fleet file is written.
    assert loaded.role == "video-ltx25"
    assert settings.active_fleet_path.exists()
    fleet = load_active_fleet(settings)
    assert fleet is not None and fleet.roles() == ["video-ltx25"]


def test_upsert_preserves_other_roles(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    save_active_factory_state(_pod("video-ltx25", pod_id="pod_video"), settings)
    save_active_factory_state(_pod("keyframes", engine="ltx23", pod_id="pod_kf"), settings)

    fleet = load_active_fleet(settings)
    assert fleet is not None
    assert fleet.roles() == ["video-ltx25", "keyframes"]
    assert fleet.get("video-ltx25").pod_id == "pod_video"  # type: ignore[union-attr]


def test_compat_view_prefers_the_video_role(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    fleet = ActiveFleet()
    fleet.upsert(_pod("keyframes", engine="ltx23", pod_id="pod_kf"))
    fleet.upsert(_pod("video-ltx25", pod_id="pod_video"))
    save_active_fleet(fleet, settings)

    view = load_active_factory_state(settings)
    assert view is not None
    assert view.role == "video-ltx25"
    assert view.pod_id == "pod_video"


def test_remove_role_then_clear(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    fleet = ActiveFleet()
    fleet.upsert(_pod("video-ltx25", pod_id="pod_video"))
    fleet.upsert(_pod("keyframes", engine="ltx23", pod_id="pod_kf"))
    save_active_fleet(fleet, settings)

    assert remove_fleet_role("keyframes", settings) is True
    remaining = load_active_fleet(settings)
    assert remaining is not None and remaining.roles() == ["video-ltx25"]

    # Removing the last pod deletes the state file entirely.
    assert remove_fleet_role("video-ltx25", settings) is True
    assert load_active_fleet(settings) is None
    assert not settings.active_fleet_path.exists()
    assert remove_fleet_role("video-ltx25", settings) is False


def test_clear_removes_fleet_and_legacy_files(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    save_active_fleet(ActiveFleet(pods={"video-ltx25": _pod("video-ltx25")}), settings)
    settings.active_factory_path.write_text("{}", encoding="utf-8")

    clear_active_factory_state(settings)
    assert not settings.active_fleet_path.exists()
    assert not settings.active_factory_path.exists()
    assert load_active_fleet(settings) is None


def test_corrupt_legacy_file_is_not_mistaken_for_a_fleet(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    # A missing file is None; an unreadable one raises rather than silently returning a fleet.
    assert load_active_fleet(settings) is None
    settings.active_factory_path.write_text(json.dumps({"pod_id": "x"}), encoding="utf-8")
    try:
        load_active_fleet(settings)
    except Exception as exc:  # noqa: BLE001 - pydantic validation error is the expected outcome
        assert "validation" in str(exc).lower() or "field required" in str(exc).lower()
    else:  # pragma: no cover - defensive
        raise AssertionError("a partial legacy state should not validate into a pod")


# --- 2b: per-role ports, clients and tunnels -------------------------------------------------


def test_allocate_local_port_skips_ports_in_use(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    svc = FactoryService(settings=settings)
    assert svc.allocate_local_port() == 8188

    save_active_factory_state(_pod("video-ltx25", pod_id="pod_video"), settings)
    # 8188 is taken by the video pod, so the next role is pushed to 8189.
    assert svc.allocate_local_port() == 8189
    # A role may reuse its own port when re-provisioning.
    assert svc.allocate_local_port(exclude_role="video-ltx25") == 8188
    # An explicit request is honoured when free.
class _FakeGPUProvider:
    """Provider double for factory_up: one cheap GPU, one pod, one SSH endpoint."""

    async def find_best_gpu(self, gpu_filter: str, max_price_hr: float, min_vram_gb: int) -> dict:
        return {
            "id": "NVIDIA A40",
            "displayName": "A40",
            "memoryInGb": 48,
            "effective_price": 0.59,
        }

    async def provision_pod(self, **kwargs: object) -> dict:
        return {
            "id": "pod_new",
            "name": "nairobiwood-factory",
            "costPerHr": 0.59,
            "desiredStatus": "RUNNING",
        }

    async def wait_for_ssh_endpoint(self, pod_id: str) -> tuple[str, int]:
        return ("198.51.100.9", 22033)


class _RecordingTunnel:
    """Tunnel double that records the local port it was asked to bind."""

    instances: list[_RecordingTunnel] = []

    def __init__(
        self,
        host: str,
        port: int,
        key: Path,
        local_port: int | None = None,
        **kwargs: object,
    ) -> None:
        self.local_port = local_port
        _RecordingTunnel.instances.append(self)

    def start_tunnel(self) -> int:
        return 4242

    async def bootstrap_remote_host(self, infra_dir: Path, bootstrap_models: bool = True) -> None:
        return None

    async def wait_for_comfyui(self) -> None:
        return None

    @staticmethod
    def stop_tunnel(pid: int | None) -> None:
        return None

    @staticmethod
    def is_pid_alive(pid: int | None) -> bool:
        return bool(pid)


async def test_factory_up_binds_the_tunnel_to_the_port_it_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tunnel must bind the port that then gets recorded in the state.

    allocate_local_port() gives every role its own tunnel port, and the ComfyUI client,
    factory_attach and factory_resume all read that port back from the state. Binding
    settings.comfy_local_port here instead left the tunnel on 8188 while the state said 8189, so
    every client dialled a port with nothing listening on it.
    """
    ssh_key = tmp_path / "id_test"
    ssh_key.write_text("PRIVATE", encoding="utf-8")
    ssh_key.with_suffix(".pub").write_text("ssh-ed25519 AAAA test", encoding="utf-8")
    settings = FactorySettings(
        _env_file=None,
        factory_data_dir=tmp_path / "factory",
        cloud_provider="runpod",
        runpod_api_key="rp_key",
        ssh_key_path=ssh_key,
    )
    ensure_data_dirs(settings)
    save_active_factory_state(_pod("video-ltx25", pod_id="pod_video"), settings)  # holds 8188
    svc = FactoryService(settings=settings)
    monkeypatch.setattr(svc, "_get_provider", lambda provider: _FakeGPUProvider())
    monkeypatch.setattr("comfy_factory_mcp.service.SSHTunnelManager", _RecordingTunnel)
    _RecordingTunnel.instances.clear()

    result = await svc.factory_up(role="flux3", provider="runpod")

    assert result["local_comfy_port"] == 8189  # 8188 is held by the existing role
    assert [tunnel.local_port for tunnel in _RecordingTunnel.instances] == [8189]



    assert svc.allocate_local_port(8200) == 8200


def test_per_role_clients_and_tunnels_use_each_pods_port(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    video = _pod("video-ltx25", pod_id="pod_video")
    video.local_comfy_port = 8188
    keyframes = _pod("keyframes", engine="ltx23", pod_id="pod_kf")
    keyframes.local_comfy_port = 8189
    fleet = ActiveFleet()
    fleet.upsert(video)
    fleet.upsert(keyframes)
    save_active_fleet(fleet, settings)

    svc = FactoryService(settings=settings)
    assert svc._comfy_for_role("keyframes").base_url.endswith(":8189")
    assert svc._comfy_for_role("video-ltx25").base_url.endswith(":8188")
    # role=None resolves to the primary pod (a video role wins).
    assert svc._comfy_for_role(None).base_url.endswith(":8188")

    tunnel = svc._tunnel_for_role("keyframes")
    assert tunnel is not None
    assert tunnel.local_port == 8189
    assert tunnel.ssh_port == keyframes.ssh_port
    assert svc._tunnel_for_role("does-not-exist") is None


async def test_factory_status_reports_the_fleet(tmp_path: Path, monkeypatch) -> None:
    settings = _settings(tmp_path)
    fleet = ActiveFleet()
    fleet.upsert(_pod("video-ltx25", pod_id="pod_video"))
    fleet.upsert(_pod("keyframes", engine="ltx23", pod_id="pod_kf"))
    save_active_fleet(fleet, settings)

    # No live tunnels in a test, so reachability stays False without touching the network.
    monkeypatch.setattr(SSHTunnelManager, "is_pid_alive", staticmethod(lambda pid: False))
    svc = FactoryService(settings=settings)
    status = await svc.factory_status()

    assert status["active"] is True
    assert status["fleet_size"] == 2
    assert {pod["role"] for pod in status["fleet"]} == {"video-ltx25", "keyframes"}
    # The single-pod compat keys still describe the primary (video) pod.
    assert status["role"] == "video-ltx25"
    assert status["pod_id"] == "pod_video"
    assert status["comfy_reachable"] is False
    assert status["comfy_url"].endswith(":8188")


# --- 2c: role-aware lifecycle ----------------------------------------------------------------


class _Recorder:
    """Minimal provider stub recording pause/resume calls."""

    def __init__(self) -> None:
        self.paused: list[str] = []
        self.resumed: list[str] = []
        self.terminated: list[str] = []

    async def pause_pod(self, pod_id: str) -> None:
        self.paused.append(pod_id)

    async def resume_pod(self, pod_id: str) -> None:
        self.resumed.append(pod_id)

    async def wait_for_ssh_endpoint(self, pod_id: str) -> tuple[str, int]:
        return ("198.51.100.7", 22022)


class _NoopTunnel:
    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def start_tunnel(self) -> int:
        return 4242

    @staticmethod
    def stop_tunnel(pid: int | None) -> None:
        return None

    @staticmethod
    def is_pid_alive(pid: int | None) -> bool:
        return bool(pid)


def test_resolve_role_from_engine_or_explicit(tmp_path: Path) -> None:
    svc = FactoryService(settings=_settings(tmp_path))
    assert svc._resolve_role(None, "ltx25").role == "video-ltx25"
    assert svc._resolve_role(None, "ltx23").role == "video-ltx23"
    assert svc._resolve_role(None, "wan22").role == "video-wan22"
    assert svc._resolve_role("keyframes", "ltx23").role == "keyframes"
    with pytest.raises(ValueError):
        svc._resolve_role("not-a-role", "ltx23")


async def test_per_role_lifecycle_targets_one_pod(tmp_path: Path, monkeypatch) -> None:
    """Phase 2c: pause/down with a role affect only that role's pod; no role means every pod."""
    settings = _settings(tmp_path)
    fleet = ActiveFleet()
    fleet.upsert(_pod("video-ltx25", pod_id="pod_video"))
    fleet.upsert(_pod("keyframes", engine="ltx23", pod_id="pod_kf"))
    save_active_fleet(fleet, settings)

    recorder = _Recorder()
    svc = FactoryService(settings=settings)
    monkeypatch.setattr(svc, "_get_provider", lambda p: recorder)
    monkeypatch.setattr("comfy_factory_mcp.service.SSHTunnelManager", _NoopTunnel)
    terminated: list[str] = []

    async def _fake_terminate(state: ActiveFactoryState) -> None:
        terminated.append(state.pod_id)

    monkeypatch.setattr(svc, "_terminate_pod", _fake_terminate)

    paused = await svc.factory_pause(role="keyframes")
    assert paused["status"] == "paused"
    assert recorder.paused == ["pod_kf"]
    after_pause = load_active_fleet(settings)
    assert after_pause is not None
    assert after_pause.get("keyframes").paused is True  # type: ignore[union-attr]
    assert after_pause.get("video-ltx25").paused is False  # type: ignore[union-attr]

    # The refusal still applies, and lists every tracked role.
    refusal = await svc.factory_down()
    assert refusal["status"] == "confirmation_required"
    assert sorted(refusal["roles"]) == ["keyframes", "video-ltx25"]

    # A role-scoped down leaves the other pod tracked.
    res = await svc.factory_down(confirm=True, role="keyframes")
    assert res["status"] == "terminated"
    assert res["count"] == 1
    assert terminated == ["pod_kf"]
    left = load_active_fleet(settings)
    assert left is not None and left.roles() == ["video-ltx25"]

    # Omitting the role terminates everything.
    all_down = await svc.factory_down(confirm=True)
    assert all_down["count"] == 1
    assert terminated == ["pod_kf", "pod_video"]
    assert load_active_fleet(settings) is None


async def test_pause_every_role_when_no_role_is_given(tmp_path: Path, monkeypatch) -> None:
    settings = _settings(tmp_path)
    fleet = ActiveFleet()
    fleet.upsert(_pod("video-ltx25", pod_id="pod_video"))
    fleet.upsert(_pod("keyframes", engine="ltx23", pod_id="pod_kf"))
    save_active_fleet(fleet, settings)

    recorder = _Recorder()
    svc = FactoryService(settings=settings)
    monkeypatch.setattr(svc, "_get_provider", lambda p: recorder)
    monkeypatch.setattr("comfy_factory_mcp.service.SSHTunnelManager", _NoopTunnel)

    res = await svc.factory_pause()
    assert res["status"] == "paused"
    assert res["count"] == 2
    assert sorted(recorder.paused) == ["pod_kf", "pod_video"]


# --- D: the orchestrator contract (director wiring + the Fleet panel view) -------------------


def test_director_wires_the_fleet_into_stage_routing(tmp_path: Path) -> None:
    """_director must hand ShotDirector the fleet, so each stage routes to its own role's pod."""
    settings = _settings(tmp_path)
    fleet = ActiveFleet()
    fleet.upsert(_pod("keyframes", engine="ltx23", pod_id="pod_kf"))
    fleet.upsert(_pod("video-ltx23", engine="ltx23", pod_id="pod_video"))
    save_active_fleet(fleet, settings)

    svc = FactoryService(settings=settings)
    director = svc._director()
    assert set(director.fleet) == {"keyframes", "video-ltx23"}
    # A stage resolves to its owning role's client, and the two roles are distinct pods.
    assert director.comfy_for("flux_keyframes") is director.fleet["keyframes"][0]
    assert director.comfy_for("ltx23_video_from_keyframes") is director.fleet["video-ltx23"][0]
    assert director.comfy_for("flux_keyframes") is not director.comfy_for("ltx23_video_from_keyframes")
    # The registry decides the owner, so a role move is a data change, not a code change.
    assert director.role_for_workflow("flux_frame_repair") == "keyframes"


def test_director_stays_single_pod_without_a_fleet(tmp_path: Path) -> None:
    """No fleet means every stage uses self.comfy, so engine-only callers are unchanged."""
    settings = _settings(tmp_path)
    svc = FactoryService(settings=settings)
    director = svc._director()
    assert director.fleet == {}
    assert director.comfy_for("flux_keyframes") is director.comfy
    assert director.comfy_for("post_export") is director.comfy


async def test_fleet_status_covers_every_stage_and_reports_gaps(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    svc = FactoryService(settings=settings)

    empty = await svc.fleet_status()
    assert empty["active"] is False
    assert empty["fleet_size"] == 0
    assert empty["missing_roles"] == empty["required_roles"]
    # Every registry stage kind is represented, and every role is listed whether up or not.
    # Derived from the registry rather than hard-coded, so adding a stage kind cannot leave this
    # assertion silently checking a stale list.
    assert {row["stage"] for row in empty["stages"]} == {
        spec.stage for spec in load_stages().values()
    }
    assert {row["role"] for row in empty["roles"]} >= {"keyframes", "post", "video-ltx23", "video-wan22"}

    fleet = ActiveFleet()
    fleet.upsert(_pod("keyframes", engine="ltx23"))
    fleet.upsert(_pod("post", engine="ltx25"))
    save_active_fleet(fleet, settings)

    status = await svc.fleet_status()
    assert status["active"] is True
    assert status["fleet_size"] == 2
    assert set(status["active_roles"]) == {"keyframes", "post"}
    # Whatever is up, the gap is exactly the required roles that are not - including `flux3`, which
    # owns the character-sheet stage as well as the FLUX.3 keyframes/repair alternates.
    assert set(status["missing_roles"]) == set(status["required_roles"]) - {"keyframes", "post"}
    assert "video-ltx25" in status["missing_roles"]
    assert "video-wan22" in status["missing_roles"]
    # A stage row reflects its owner's pod state.
    keyframes_row = next(row for row in status["stages"] if row["stage"] == "keyframes" and row["is_default"])
    assert keyframes_row["pod_active"] is True
    video_row = next(row for row in status["stages"] if row["id"] == "video-ltx25")
    assert video_row["pod_active"] is False
