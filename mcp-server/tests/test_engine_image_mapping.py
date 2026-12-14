"""factory_up must provision the container image that matches the requested engine.

Regression guard for the LTX-2.5 integration: engine="ltx25" must select
``ltx25_container_image`` (not fall through to the legacy Wan 2.2 image).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from comfy_factory_mcp.config import FactorySettings
from comfy_factory_mcp.service import FactoryService


class _FakeVastProvider:
    def __init__(self, api_key: str, *, ghcr_username: str = "", ghcr_token: str = "") -> None:
        pass

    async def list_instances(self) -> list[dict]:
        return []

    async def find_best_gpu(self, gpu_filter: str, max_price_hr: float, min_vram_gb: int = 48) -> dict:
        return {"id": "offer_1", "displayName": "L40S", "memoryInGb": 48, "effective_price": 0.8}

    async def provision_pod(self, **kwargs: object) -> dict:
        _provisioned.append(str(kwargs["image_name"]))
        return {"id": "vast_1"}

    async def wait_for_ssh_endpoint(self, pod_id: str) -> tuple[str, int]:
        return ("198.51.100.9", 22022)

    async def terminate_pod(self, pod_id: str) -> None:
        return None


class _FakeTunnel:
    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    async def bootstrap_remote_host(self, infra_dir: Path, *, bootstrap_models: bool = False) -> str:
        return "ok"

    def start_tunnel(self) -> int:
        return 4242

    async def wait_for_comfyui(self) -> dict:
        return {"system": "ok"}

    @staticmethod
    def stop_tunnel(pid: int | None) -> None:
        return None


_provisioned: list[str] = []


@pytest.mark.parametrize(
    ("engine", "expected_attr"),
    [
        ("ltx23", "ltx23_container_image"),
        ("ltx25", "ltx25_container_image"),
        ("wan22", "container_image"),
    ],
)
async def test_factory_up_selects_image_per_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine: str, expected_attr: str
) -> None:
    ssh_priv = tmp_path / "id_ed25519_factory"
    ssh_priv.write_text("PRIVATE", encoding="utf-8")
    (tmp_path / "id_ed25519_factory.pub").write_text("ssh-ed25519 AAAA test\n", encoding="utf-8")

    settings = FactorySettings(
        _env_file=None,
        factory_data_dir=tmp_path / "data",
        cloud_provider="vastai",
        vast_api_key="vast_key_123",
        ghcr_token="ghp_token",
        ssh_key_path=ssh_priv,
    )
    monkeypatch.setattr("comfy_factory_mcp.service.VastAIProvider", _FakeVastProvider)
    monkeypatch.setattr("comfy_factory_mcp.service.SSHTunnelManager", _FakeTunnel)

    svc = FactoryService(settings=settings)
    _provisioned.clear()
    try:
        up = await svc.factory_up(engine=engine)  # type: ignore[arg-type]
        assert up["engine"] == engine
        assert _provisioned == [getattr(settings, expected_attr)]
    finally:
        await svc.factory_down(confirm=True)


async def test_factory_up_uses_the_roles_image_and_min_vram(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Phase 2c: an explicit worker role drives the image (via its .env key) and the VRAM floor."""
    from comfy_factory_mcp.cloud_providers import load_active_fleet

    ssh_priv = tmp_path / "id_ed25519_factory"
    ssh_priv.write_text("PRIVATE", encoding="utf-8")
    (tmp_path / "id_ed25519_factory.pub").write_text("ssh-ed25519 AAAA test\n", encoding="utf-8")

    settings = FactorySettings(
        _env_file=None,
        factory_data_dir=tmp_path / "data",
        cloud_provider="vastai",
        vast_api_key="vast_key_123",
        ghcr_token="ghp_token",
        ssh_key_path=ssh_priv,
        keyframes_container_image="ghcr.io/dfleston/nairobiwood-keyframes:test",
    )
    seen_min_vram: list[int] = []

    class _Provider(_FakeVastProvider):
        async def find_best_gpu(
            self, gpu_filter: str, max_price_hr: float, min_vram_gb: int = 48
        ) -> dict:
            seen_min_vram.append(min_vram_gb)
            return await super().find_best_gpu(gpu_filter, max_price_hr, min_vram_gb)

    monkeypatch.setattr("comfy_factory_mcp.service.VastAIProvider", _Provider)
    monkeypatch.setattr("comfy_factory_mcp.service.SSHTunnelManager", _FakeTunnel)

    svc = FactoryService(settings=settings)
    _provisioned.clear()
    try:
        await svc.factory_up(role="keyframes")
        # The role's image env key wins over the engine fallback, and its VRAM floor is honoured
        # (the keyframes role declares min_vram_gb = 24).
        assert _provisioned == ["ghcr.io/dfleston/nairobiwood-keyframes:test"]
        assert seen_min_vram == [24]
        fleet = load_active_fleet(settings)
        assert fleet is not None and fleet.roles() == ["keyframes"]
    finally:
        await svc.factory_down(confirm=True)


async def test_factory_up_resolves_the_post_roles_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The post role must resolve POST_CONTAINER_IMAGE, not fall through to a video engine image.

    The role's image is looked up as ``settings.<container_image_env.lower()>``; before
    ``post_container_image`` existed that lookup returned None and the pod silently got an engine
    fallback image (e.g. LTX-2.5) that does not carry the RIFE/MMAudio node packs.
    """
    from comfy_factory_mcp.cloud_providers import load_active_fleet

    ssh_priv = tmp_path / "id_ed25519_factory"
    ssh_priv.write_text("PRIVATE", encoding="utf-8")
    (tmp_path / "id_ed25519_factory.pub").write_text("ssh-ed25519 AAAA test\n", encoding="utf-8")

    settings = FactorySettings(
        _env_file=None,
        factory_data_dir=tmp_path / "data",
        cloud_provider="vastai",
        vast_api_key="vast_key_123",
        ghcr_token="ghp_token",
        ssh_key_path=ssh_priv,
        post_container_image="ghcr.io/dfleston/nairobiwood-post:test",
    )
    seen_min_vram: list[int] = []

    class _Provider(_FakeVastProvider):
        async def find_best_gpu(
            self, gpu_filter: str, max_price_hr: float, min_vram_gb: int = 48
        ) -> dict:
            seen_min_vram.append(min_vram_gb)
            return await super().find_best_gpu(gpu_filter, max_price_hr, min_vram_gb)

    monkeypatch.setattr("comfy_factory_mcp.service.VastAIProvider", _Provider)
    monkeypatch.setattr("comfy_factory_mcp.service.SSHTunnelManager", _FakeTunnel)

    svc = FactoryService(settings=settings)
    _provisioned.clear()
    try:
        await svc.factory_up(role="post")
        assert _provisioned == ["ghcr.io/dfleston/nairobiwood-post:test"]
        assert seen_min_vram == [16]  # the post role is deliberately cheap
        fleet = load_active_fleet(settings)
        assert fleet is not None and fleet.roles() == ["post"]
    finally:
        await svc.factory_down(confirm=True)

