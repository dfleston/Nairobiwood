"""Tests for Vast.ai GPU selection, SSH-only provisioning, and lifecycle integration."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx

from comfy_factory_mcp.cloud_providers import (
    VASTAI_API_URL,
    VASTAI_API_V1_URL,
    CloudProviderError,
    VastAIProvider,
    load_active_factory_state,
)
from comfy_factory_mcp.config import FactorySettings


@respx.mock
async def test_find_best_gpu_handles_ecc_45gb_l40s_and_ranks_l40s_first() -> None:
    captured_query: dict = {}

    def bundles_handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_query
        captured_query = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={
                "offers": [
                    {
                        "id": 1001,
                        "gpu_name": "RTX A6000",
                        "gpu_ram": 49152,
                        "dph_total": 0.43,
                        "inet_down": 750.0,
                        "reliability2": 0.99,
                        "geolocation": "US",
                    },
                    {
                        "id": 1002,
                        "gpu_name": "RTX 6000Ada",
                        "gpu_ram": 49152,
                        "dph_total": 0.63,
                        "inet_down": 600.0,
                        "reliability2": 0.99,
                        "geolocation": "TR",
                    },
                    {
                        "id": 1003,
                        "gpu_name": "L40S",
                        "gpu_ram": 46068,  # 45.0 GiB with ECC enabled
                        "dph_total": 0.82,
                        "inet_down": 772.0,
                        "reliability2": 0.98,
                        "geolocation": "TW",
                    },
                    {
                        "id": 1004,
                        "gpu_name": "L40S",
                        "gpu_ram": 46068,
                        "dph_total": 2.50,  # over budget
                        "inet_down": 1000.0,
                        "reliability2": 0.99,
                        "geolocation": "US",
                    },
                ]
            },
        )

    respx.post(f"{VASTAI_API_URL}/bundles/").mock(side_effect=bundles_handler)
    provider = VastAIProvider("vast_test_key")
    best = await provider.find_best_gpu("L40S|RTX 6000Ada|RTX A6000", max_price_hr=1.69, min_vram_gb=48)

    assert captured_query["gpu_ram"]["gte"] <= 46068
    assert best["id"] == "1003"
    assert best["displayName"] == "L40S"
    assert best["memoryInGb"] == 48
    assert best["effective_price"] == pytest.approx(0.82)
    assert len(best["backup_candidates"]) == 2


@respx.mock
async def test_provision_pod_uses_ghcr_login_ssh_only_and_localhost_comfy() -> None:
    captured_create: dict = {}
    captured_ssh_post: dict = {}

    respx.get(f"{VASTAI_API_URL}/ssh/").mock(return_value=httpx.Response(200, json=[]))

    def ssh_post_handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_ssh_post
        captured_ssh_post = json.loads(request.content.decode())
        return httpx.Response(200, json={"success": True})

    def create_handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_create
        captured_create = json.loads(request.content.decode())
        return httpx.Response(200, json={"success": True, "new_contract": 987654})

    respx.post(f"{VASTAI_API_URL}/ssh/").mock(side_effect=ssh_post_handler)
    respx.put(f"{VASTAI_API_URL}/asks/1003/").mock(side_effect=create_handler)
    respx.get(f"{VASTAI_API_V1_URL}/instances/").mock(
        return_value=httpx.Response(
            200,
            json={
                "instances": [
                    {
                        "id": 987654,
                        "actual_status": "running",
                        "cur_state": "running",
                        "public_ipaddr": "198.51.100.20",
                        "ports": {"22/tcp": [{"HostPort": "31222"}]},
                        "ssh_host": "ssh5.vast.ai",
                        "ssh_port": 11222,
                    }
                ]
            },
        )
    )
    respx.delete(f"{VASTAI_API_URL}/instances/987654/").mock(
        return_value=httpx.Response(200, json={"success": True})
    )

    async with httpx.AsyncClient() as client:
        provider = VastAIProvider(
            "vast_test_key",
            ghcr_username="dfleston",
            ghcr_token="ghp_test_pat",
            client=client,
        )
        pod = await provider.provision_pod(
            gpu_id="1003",
            image_name="ghcr.io/dfleston/nairobiwood-wan22:latest",
            ssh_public_key="ssh-ed25519 AAAA_VAST_TEST",
            hf_token="hf_test",
        )
        assert pod["id"] == "987654"
        assert captured_ssh_post["ssh_key"] == "ssh-ed25519 AAAA_VAST_TEST"
        assert captured_create["runtype"] == "ssh_direc ssh_proxy"
        assert captured_create["image_login"] == "-u dfleston -p ghp_test_pat ghcr.io"
        assert "8188" not in json.dumps(captured_create["env"])
        assert "--listen 127.0.0.1 --port 8188" in captured_create["onstart"]
        assert "0.0.0.0" not in captured_create["onstart"]

        host, port = await provider.wait_for_ssh_endpoint("987654", timeout_sec=5.0, poll_interval=0.01)
        assert (host, port) == ("198.51.100.20", 31222)
        await provider.terminate_pod("987654")


@respx.mock
async def test_wait_for_ssh_endpoint_fails_fast_on_exited_or_stopped_instance() -> None:
    respx.get(f"{VASTAI_API_V1_URL}/instances/").mock(
        return_value=httpx.Response(
            200,
            json={
                "instances": [
                    {
                        "id": 555,
                        "actual_status": "exited",
                        "status_msg": "Error response from daemon: pull access denied",
                    }
                ]
            },
        )
    )
    provider = VastAIProvider("vast_test_key")
    with pytest.raises(CloudProviderError, match="exited"):
        await provider.wait_for_ssh_endpoint("555", timeout_sec=5.0, poll_interval=0.01)

    respx.get(f"{VASTAI_API_V1_URL}/instances/").mock(
        return_value=httpx.Response(
            200,
            json={
                "instances": [
                    {
                        "id": 556,
                        "actual_status": "loading",
                        "cur_state": "stopped",
                        "intended_status": "stopped",
                        "status_msg": "Insufficient credit",
                    }
                ]
            },
        )
    )
    with pytest.raises(CloudProviderError, match="stopped"):
        await provider.wait_for_ssh_endpoint("556", timeout_sec=5.0, poll_interval=0.01)


async def test_factory_up_and_down_with_vastai_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from comfy_factory_mcp.service import FactoryService

    ssh_priv = tmp_path / "id_ed25519_test"
    ssh_priv.write_text("PRIVATE", encoding="utf-8")
    ssh_priv.with_suffix(".pub").write_text("ssh-ed25519 AAAA_TEST", encoding="utf-8")

    settings = FactorySettings(
        _env_file=None,
        factory_data_dir=tmp_path / "data",
        cloud_provider="vastai",
        vast_api_key="vast_key_123",
        ghcr_token="ghp_token",
        ssh_key_path=ssh_priv,
    )
    svc = FactoryService(settings=settings)
    events: list[str] = []
    provisioned_images: list[str] = []

    class FakeVastProvider:
        def __init__(self, api_key: str, *, ghcr_username: str = "", ghcr_token: str = "") -> None:
            assert api_key == "vast_key_123"
            assert ghcr_token == "ghp_token"

        async def list_instances(self) -> list[dict]:
            events.append("list_instances")
            return []

        async def find_best_gpu(self, gpu_filter: str, max_price_hr: float, min_vram_gb: int = 48) -> dict:
            events.append("find_best_gpu")
            return {
                "id": "offer_1",
                "displayName": "L40S",
                "memoryInGb": 48,
                "effective_price": 0.82,
                "backup_candidates": [
                    {"id": "offer_2", "displayName": "L40S", "memoryInGb": 48, "effective_price": 0.85}
                ],
            }

        async def provision_pod(self, **kwargs: object) -> dict:
            events.append(f"provision:{kwargs['gpu_id']}")
            provisioned_images.append(str(kwargs["image_name"]))
            return {"id": f"vast_{kwargs['gpu_id']}"}

        async def wait_for_ssh_endpoint(self, pod_id: str) -> tuple[str, int]:
            events.append(f"wait_ssh:{pod_id}")
            if pod_id == "vast_offer_1":
                raise CloudProviderError("host died")
            return ("198.51.100.99", 22022)

        async def terminate_pod(self, pod_id: str) -> None:
            events.append(f"terminate:{pod_id}")

    class FakeTunnel:
        def __init__(self, host: str, port: int, key: Path, local_port: int = 8188) -> None:
            pass

        async def bootstrap_remote_host(self, infra_dir: Path, *, bootstrap_models: bool = False) -> str:
            events.append("bootstrap")
            return "ok"

        def start_tunnel(self) -> int:
            events.append("start_tunnel")
            return 5150

        async def wait_for_comfyui(self) -> dict:
            events.append("wait_for_comfyui")
            return {"system": "ok"}

        @staticmethod
        def stop_tunnel(pid: int | None) -> None:
            events.append(f"stop_tunnel:{pid}")

    monkeypatch.setattr("comfy_factory_mcp.service.VastAIProvider", FakeVastProvider)
    monkeypatch.setattr("comfy_factory_mcp.service.SSHTunnelManager", FakeTunnel)

    up_res = await svc.factory_up()
    assert up_res["provider"] == "vastai"
    assert up_res["engine"] == "ltx23"
    assert up_res["pod_id"] == "vast_offer_2"
    assert all(img == settings.ltx23_container_image for img in provisioned_images)
    assert load_active_factory_state(settings) is not None

    down_res = await svc.factory_down(confirm=True)
    assert down_res["status"] == "terminated"
    assert down_res["provider"] == "vastai"
    assert events == [
        "list_instances",
        "find_best_gpu",
        "provision:offer_1",
        "wait_ssh:vast_offer_1",
        "terminate:vast_offer_1",
        "provision:offer_2",
        "wait_ssh:vast_offer_2",
        "start_tunnel",
        "bootstrap",
        "wait_for_comfyui",
        "stop_tunnel:5150",
        "terminate:vast_offer_2",
    ]


async def test_factory_up_terminates_last_candidate_and_bootstrap_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from comfy_factory_mcp.service import FactoryService

    ssh_priv = tmp_path / "id_ed25519_test"
    ssh_priv.write_text("PRIVATE", encoding="utf-8")
    ssh_priv.with_suffix(".pub").write_text("ssh-ed25519 AAAA_TEST", encoding="utf-8")

    settings = FactorySettings(
        _env_file=None,
        factory_data_dir=tmp_path / "data",
        cloud_provider="vastai",
        vast_api_key="vast_key_123",
        ssh_key_path=ssh_priv,
    )
    svc = FactoryService(settings=settings)
    terminated: list[str] = []

    class AllFailVastProvider:
        def __init__(self, api_key: str, **kwargs: object) -> None:
            pass

        async def list_instances(self) -> list[dict]:
            return []

        async def find_best_gpu(self, gpu_filter: str, max_price_hr: float, min_vram_gb: int = 48) -> dict:
            return {
                "id": "offer_a",
                "displayName": "L40S",
                "memoryInGb": 48,
                "effective_price": 0.75,
                "backup_candidates": [
                    {"id": "offer_b", "displayName": "L40S", "memoryInGb": 48, "effective_price": 0.80}
                ],
            }

        async def provision_pod(self, **kwargs: object) -> dict:
            return {"id": f"pod_{kwargs['gpu_id']}"}

        async def wait_for_ssh_endpoint(self, pod_id: str) -> tuple[str, int]:
            raise CloudProviderError(f"{pod_id} unreachable")

        async def terminate_pod(self, pod_id: str) -> None:
            terminated.append(pod_id)

    monkeypatch.setattr("comfy_factory_mcp.service.VastAIProvider", AllFailVastProvider)

    with pytest.raises(CloudProviderError, match="pod_offer_b unreachable"):
        await svc.factory_up()
    assert terminated == ["pod_offer_a", "pod_offer_b"]
    assert load_active_factory_state(settings) is None

    # Now test post-SSH bootstrap failure terminates pod cleanly
    terminated.clear()

    class BootstrapFailVastProvider(AllFailVastProvider):
        async def wait_for_ssh_endpoint(self, pod_id: str) -> tuple[str, int]:
            return ("198.51.100.10", 2222)

    class FailBootstrapTunnel:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def start_tunnel(self) -> int:
            return 9001

        async def bootstrap_remote_host(self, *args: object, **kwargs: object) -> str:
            raise RuntimeError("remote bootstrap failed")

        @staticmethod
        def stop_tunnel(pid: int | None) -> None:
            pass

    monkeypatch.setattr("comfy_factory_mcp.service.VastAIProvider", BootstrapFailVastProvider)
    monkeypatch.setattr("comfy_factory_mcp.service.SSHTunnelManager", FailBootstrapTunnel)

    with pytest.raises(RuntimeError, match="remote bootstrap failed"):
        await svc.factory_up()
    assert terminated == ["pod_offer_a"]
    assert load_active_factory_state(settings) is None


async def test_factory_up_blocks_duplicate_vastai_instance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from comfy_factory_mcp.service import FactoryService

    ssh_priv = tmp_path / "id_ed25519_test"
    ssh_priv.write_text("PRIVATE", encoding="utf-8")
    ssh_priv.with_suffix(".pub").write_text("ssh-ed25519 AAAA_TEST", encoding="utf-8")

    settings = FactorySettings(
        _env_file=None,
        factory_data_dir=tmp_path / "data",
        cloud_provider="vastai",
        vast_api_key="vast_key_123",
        ssh_key_path=ssh_priv,
    )
    svc = FactoryService(settings=settings)
    provision_called = False

    class ExistingVastProvider:
        def __init__(self, api_key: str, **kwargs: object) -> None:
            pass

        async def list_instances(self) -> list[dict]:
            return [
                {
                    "id": 63295982,
                    "label": "nairobiwood-factory",
                    "gpu_name": "L40S",
                    "actual_status": "exited",
                    "cur_state": "stopped",
                }
            ]

        async def provision_pod(self, **kwargs: object) -> dict:
            nonlocal provision_called
            provision_called = True
            return {"id": "should_not_happen"}

    monkeypatch.setattr("comfy_factory_mcp.service.VastAIProvider", ExistingVastProvider)

    with pytest.raises(CloudProviderError, match="Refusing to provision duplicate Vast.ai instance"):
        await svc.factory_up()
    assert provision_called is False
