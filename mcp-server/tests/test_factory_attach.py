"""Recovery path for an interrupted ``factory_up``: ``FactoryService.factory_attach``.

The heavy paths (reopening a real SSH tunnel, polling ComfyUI) are covered by the provider/tunnel
suites; here we lock the deterministic state branches that guard them.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from comfy_factory_mcp.cloud_providers import save_active_factory_state
from comfy_factory_mcp.config import FactorySettings, ensure_data_dirs
from comfy_factory_mcp.models import ActiveFactoryState
from comfy_factory_mcp.service import FactoryService


def _settings(tmp_path: Path) -> FactorySettings:
    settings = FactorySettings(factory_data_dir=tmp_path / "factory")
    ensure_data_dirs(settings)
    return settings


async def test_factory_attach_is_idle_without_active_state(tmp_path: Path) -> None:
    svc = FactoryService(settings=_settings(tmp_path))
    res = await svc.factory_attach()
    assert res["status"] == "idle"


async def test_factory_attach_unresolved_when_ssh_endpoint_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    # A pod was provisioned but its SSH endpoint was never resolved (interrupted factory_up).
    save_active_factory_state(
        ActiveFactoryState(
            provider="vastai",
            engine="ltx23",
            pod_id="pod_interrupted",
            gpu_name="NVIDIA L40S",
            vram_gb=48,
            hourly_rate_usd=0.8,
            ssh_host="",
            ssh_port=22,
        ),
        settings,
    )
    svc = FactoryService(settings=settings)

    class _NoEndpointProvider:
        async def wait_for_ssh_endpoint(self, pod_id: str) -> tuple[str, int]:
            raise RuntimeError("SSH endpoint not ready")

    # Never hit the real Vast.ai API from a unit test.
    monkeypatch.setattr(svc, "_get_provider", lambda _p: _NoEndpointProvider())

    res = await svc.factory_attach()
    assert res["status"] == "unresolved"
    assert res["pod_id"] == "pod_interrupted"
