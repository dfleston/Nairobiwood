"""Pod lifecycle rules: never terminate without explicit confirmation; pause stops billing.

See ``.vscode/AGENT_INSTRUCTIONS.md`` (Pod lifecycle rules) and ``architecture_planes.md`` §9.
"""

from __future__ import annotations

from pathlib import Path

from comfy_factory_mcp.cloud_providers import load_active_factory_state, save_active_factory_state
from comfy_factory_mcp.config import FactorySettings, ensure_data_dirs
from comfy_factory_mcp.models import ActiveFactoryState
from comfy_factory_mcp.service import FactoryService


class _FakeProvider:
    def __init__(self, *args: object, **kwargs: object) -> None:
        self.terminated: list[str] = []
        self.paused: list[str] = []
        self.resumed: list[str] = []

    async def terminate_pod(self, pod_id: str) -> None:
        self.terminated.append(pod_id)

    async def pause_pod(self, pod_id: str) -> None:
        self.paused.append(pod_id)

    async def resume_pod(self, pod_id: str) -> None:
        self.resumed.append(pod_id)

    async def wait_for_ssh_endpoint(self, pod_id: str) -> tuple[str, int]:
        return ("198.51.100.7", 22022)


class _FakeTunnel:
    stopped: list[int | None] = []
    started: list[int] = []

    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def start_tunnel(self) -> int:
        _FakeTunnel.started.append(1)
        return 777

    @staticmethod
    def stop_tunnel(pid: int | None) -> None:
        _FakeTunnel.stopped.append(pid)

    @staticmethod
    def is_pid_alive(pid: int | None) -> bool:
        return bool(pid)


def _svc_with_pod(tmp_path: Path) -> tuple[FactoryService, FactorySettings, _FakeProvider]:
    settings = FactorySettings(
        _env_file=None,
        factory_data_dir=tmp_path / "data",
        cloud_provider="runpod",
        runpod_api_key="rp_key",
    )
    ensure_data_dirs(settings)
    save_active_factory_state(
        ActiveFactoryState(
            provider="runpod",
            engine="ltx25",
            pod_id="pod_x",
            gpu_name="A40",
            vram_gb=48,
            hourly_rate_usd=0.59,
            ssh_host="1.2.3.4",
            ssh_port=22,
            local_comfy_port=8188,
            tunnel_pid=1234,
        ),
        settings,
    )
    return FactoryService(settings=settings), settings, _FakeProvider()


async def test_factory_down_requires_confirmation(tmp_path: Path, monkeypatch) -> None:
    svc, settings, fake = _svc_with_pod(tmp_path)
    monkeypatch.setattr("comfy_factory_mcp.service.RunPodProvider", lambda *a, **k: fake)
    monkeypatch.setattr("comfy_factory_mcp.service.SSHTunnelManager", _FakeTunnel)

    res = await svc.factory_down()
    assert res["status"] == "confirmation_required"
    assert fake.terminated == []  # nothing destroyed
    assert load_active_factory_state(settings) is not None  # pod still tracked


async def test_factory_down_with_confirm_terminates(tmp_path: Path, monkeypatch) -> None:
    svc, settings, fake = _svc_with_pod(tmp_path)
    monkeypatch.setattr("comfy_factory_mcp.service.RunPodProvider", lambda *a, **k: fake)
    monkeypatch.setattr("comfy_factory_mcp.service.SSHTunnelManager", _FakeTunnel)

    res = await svc.factory_down(confirm=True)
    assert res["status"] == "terminated"
    assert fake.terminated == ["pod_x"]
    assert load_active_factory_state(settings) is None


async def test_factory_pause_stops_billing_and_keeps_pod(tmp_path: Path, monkeypatch) -> None:
    svc, settings, fake = _svc_with_pod(tmp_path)
    monkeypatch.setattr(svc, "_get_provider", lambda p: fake)
    monkeypatch.setattr("comfy_factory_mcp.service.SSHTunnelManager", _FakeTunnel)

    res = await svc.factory_pause()
    assert res["status"] == "paused"
    assert fake.paused == ["pod_x"]
    state = load_active_factory_state(settings)
    assert state is not None
    assert state.paused is True
    assert state.tunnel_pid is None


async def test_factory_resume_reopens_tunnel(tmp_path: Path, monkeypatch) -> None:
    svc, settings, fake = _svc_with_pod(tmp_path)
    state = load_active_factory_state(settings)
    assert state is not None
    state.paused = True
    state.tunnel_pid = None
    save_active_factory_state(state, settings)
    monkeypatch.setattr(svc, "_get_provider", lambda p: fake)
    monkeypatch.setattr("comfy_factory_mcp.service.SSHTunnelManager", _FakeTunnel)

    res = await svc.factory_resume()
    assert res["status"] == "resumed"
    assert fake.resumed == ["pod_x"]
    state = load_active_factory_state(settings)
    assert state is not None
    assert state.paused is False
    assert state.tunnel_pid == 777
