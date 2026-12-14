"""Cloud GPU provider protocol and RunPod Secure Cloud GraphQL implementation."""

from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any, Protocol

import httpx

from comfy_factory_mcp.config import FactorySettings
from comfy_factory_mcp.models import ActiveFactoryState, ActiveFleet, utc_now_iso
from comfy_factory_mcp.worker_roles import role_for_engine

RUNPOD_GRAPHQL_URL = "https://api.runpod.io/graphql"
VASTAI_API_URL = "https://console.vast.ai/api/v0"
VASTAI_API_V1_URL = "https://console.vast.ai/api/v1"


class CloudProviderError(RuntimeError):
    """Raised when cloud GPU provisioning or API queries fail."""


class CloudProvider(Protocol):
    """Provider-agnostic interface so Vast.ai or other providers can be plugged in cleanly."""

    async def find_best_gpu(
        self, gpu_filter: str, max_price_hr: float, min_vram_gb: int = 48
    ) -> dict[str, Any]: ...

    async def provision_pod(
        self,
        *,
        gpu_id: str,
        image_name: str,
        ssh_public_key: str,
        hf_token: str = "",
        network_volume_id: str = "",
        datacenter_id: str = "",
        registry_auth_id: str = "cmwxbl94d00nndc57dnkgk025",
        name: str = "nairobiwood-factory",
    ) -> dict[str, Any]: ...

    async def wait_for_ssh_endpoint(
        self, pod_id: str, timeout_sec: float = 300.0, poll_interval: float = 3.0
    ) -> tuple[str, int]: ...

    async def terminate_pod(self, pod_id: str) -> None: ...

    async def pause_pod(self, pod_id: str) -> None: ...

    async def resume_pod(self, pod_id: str) -> None: ...


class RunPodProvider:
    """RunPod Secure Cloud GraphQL adapter (strictly SSH 22/tcp, never exposing 8188)."""

    def __init__(
        self,
        api_key: str,
        *,
        graphql_url: str = RUNPOD_GRAPHQL_URL,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key.strip():
            raise CloudProviderError("RUNPOD_API_KEY is required.")
        self.api_key = api_key.strip()
        self.graphql_url = graphql_url
        self._external_client = client

    async def _graphql(self, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {"query": query, "variables": variables or {}}

        if self._external_client is not None:
            resp = await self._external_client.post(self.graphql_url, json=payload, headers=headers)
        else:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(self.graphql_url, json=payload, headers=headers)

        resp.raise_for_status()
        body = resp.json()
        if body.get("errors"):
            raise CloudProviderError(f"RunPod GraphQL error: {body['errors']}")
        return body.get("data", {})

    async def find_best_gpu(
        self,
        gpu_filter: str = "L40S|RTX 6000 Ada|A100",
        max_price_hr: float = 1.69,
        min_vram_gb: int = 48,
    ) -> dict[str, Any]:
        """Select the cheapest RunPod Secure Cloud GPU matching VRAM, regex filter, and budget."""
        query = """
        query GpuTypes {
          gpuTypes {
            id
            displayName
            memoryInGb
            secureCloud
            securePrice
            lowestPrice(input: {gpuCount: 1}) {
              minimumBidPrice
              uninterruptablePrice
            }
          }
        }
        """
        data = await self._graphql(query)
        gpu_types = data.get("gpuTypes", [])
        pattern = re.compile(gpu_filter, re.IGNORECASE)

        candidates: list[dict[str, Any]] = []
        for gpu in gpu_types:
            if not gpu.get("secureCloud"):
                continue
            vram = int(gpu.get("memoryInGb") or 0)
            if vram < min_vram_gb:
                continue
            name = f"{gpu.get('id', '')} {gpu.get('displayName', '')}"
            if not pattern.search(name):
                continue
            price = gpu.get("securePrice")
            if price is None:
                price = (gpu.get("lowestPrice") or {}).get("uninterruptablePrice")
            if price is None:
                continue
            price_f = float(price)
            if price_f <= max_price_hr:
                candidates.append({**gpu, "effective_price": price_f})

        if not candidates:
            raise CloudProviderError(
                f"No RunPod Secure Cloud GPU matched filter='{gpu_filter}', "
                f"vram>={min_vram_gb}GB, max_price_hr<=${max_price_hr:.2f}."
            )
        candidates.sort(key=lambda item: (item["effective_price"], -int(item["memoryInGb"])))
        return candidates[0]

    async def provision_pod(
        self,
        *,
        gpu_id: str,
        image_name: str,
        ssh_public_key: str,
        hf_token: str = "",
        network_volume_id: str = "",
        datacenter_id: str = "",
        registry_auth_id: str = "cmwxbl94d00nndc57dnkgk025",
        name: str = "nairobiwood-factory",
    ) -> dict[str, Any]:
        """Deploy an on-demand RunPod Secure Cloud pod exposing ONLY 22/tcp."""
        env_vars = [{"key": "PUBLIC_KEY", "value": ssh_public_key.strip()}]
        if hf_token.strip():
            env_vars.append({"key": "HF_TOKEN", "value": hf_token.strip()})

        pod_input: dict[str, Any] = {
            "cloudType": "SECURE",
            "gpuCount": 1,
            "volumeInGb": 0 if network_volume_id.strip() else 120,
            "containerDiskInGb": 40,
            "minVcpuCount": 8,
            "minMemoryInGb": 48,
            "gpuTypeId": gpu_id,
            "name": name,
            "imageName": image_name,
            "ports": "22/tcp",
            "volumeMountPath": "/workspace",
            "startSsh": True,
            "env": env_vars,
        }
        # If pulling from a private GHCR registry, attach the configured RunPod containerRegistryAuthId
        if "ghcr.io" in image_name and registry_auth_id.strip():
            pod_input["containerRegistryAuthId"] = registry_auth_id.strip()
        if network_volume_id.strip():
            pod_input["networkVolumeId"] = network_volume_id.strip()
        if datacenter_id.strip():
            pod_input["dataCenterId"] = datacenter_id.strip()

        mutation = """
        mutation DeployPod($input: PodFindAndDeployOnDemandInput!) {
          podFindAndDeployOnDemand(input: $input) {
            id
            name
            costPerHr
            desiredStatus
            machine {
              podHostId
            }
          }
        }
        """
        data = await self._graphql(mutation, {"input": pod_input})
        pod = data.get("podFindAndDeployOnDemand")
        if not pod or not pod.get("id"):
            raise CloudProviderError("RunPod podFindAndDeployOnDemand returned no pod id.")
        return pod

    async def wait_for_ssh_endpoint(
        self, pod_id: str, timeout_sec: float = 300.0, poll_interval: float = 3.0
    ) -> tuple[str, int]:
        """Poll RunPod until public IP + mapped port for privatePort 22 are ready."""
        query = """
        query PodStatus($input: PodFilter!) {
          pod(input: $input) {
            id
            desiredStatus
            runtime {
              uptimeInSeconds
              ports {
                ip
                isIpPublic
                privatePort
                publicPort
                type
              }
            }
          }
        }
        """
        deadline = asyncio.get_running_loop().time() + timeout_sec
        while asyncio.get_running_loop().time() < deadline:
            data = await self._graphql(query, {"input": {"podId": pod_id}})
            pod = data.get("pod") or {}
            runtime = pod.get("runtime") or {}
            for port_info in runtime.get("ports") or []:
                if (
                    int(port_info.get("privatePort") or 0) == 22
                    and port_info.get("isIpPublic")
                    and port_info.get("ip")
                    and port_info.get("publicPort")
                ):
                    return str(port_info["ip"]), int(port_info["publicPort"])
            await asyncio.sleep(poll_interval)
        raise CloudProviderError(f"Timed out waiting for RunPod SSH endpoint on pod {pod_id}.")

    async def terminate_pod(self, pod_id: str) -> None:
        """Terminate an active RunPod pod immediately to stop hourly billing.

        DESTRUCTIVE: destroys the pod and its /workspace. Prefer ``pause_pod``.
        """
        mutation = """
        mutation TerminatePod($input: PodTerminateInput!) {
          podTerminate(input: $input)
        }
        """
        await self._graphql(mutation, {"input": {"podId": pod_id}})

    async def pause_pod(self, pod_id: str) -> None:
        """Stop a RunPod pod (podStop): billing stops; the pod and its volume are kept."""
        mutation = """
        mutation StopPod($input: PodStopInput!) {
          podStop(input: $input) { id desiredStatus }
        }
        """
        await self._graphql(mutation, {"input": {"podId": pod_id}})

    async def resume_pod(self, pod_id: str) -> None:
        """Resume a stopped RunPod pod (podResume)."""
        mutation = """
        mutation ResumePod($input: PodResumeInput!) {
          podResume(input: $input) { id desiredStatus }
        }
        """
        await self._graphql(mutation, {"input": {"podId": pod_id}})


class VastAIProvider:
    """Vast.ai REST v0/v1 adapter (strictly SSH-tunneled, never exposing 8188)."""

    def __init__(
        self,
        api_key: str,
        *,
        api_url: str = VASTAI_API_URL,
        api_v1_url: str = VASTAI_API_V1_URL,
        ghcr_username: str = "dfleston",
        ghcr_token: str = "",
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key.strip():
            raise CloudProviderError("VAST_API_KEY / VAT_AI_API is required.")
        self.api_key = api_key.strip()
        self.api_url = api_url.rstrip("/")
        self.api_v1_url = api_v1_url.rstrip("/")
        self.ghcr_username = ghcr_username.strip() or "dfleston"
        self.ghcr_token = ghcr_token.strip()
        self._external_client = client

    async def _raw_request(
        self,
        method: str,
        url: str,
        *,
        json_data: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        retries: int = 3,
    ) -> httpx.Response:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        for attempt in range(retries):
            if self._external_client is not None:
                resp = await self._external_client.request(
                    method, url, json=json_data, params=params, headers=headers
                )
            else:
                async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
                    resp = await client.request(
                        method, url, json=json_data, params=params, headers=headers
                    )
            if resp.status_code != 429 or attempt + 1 >= retries:
                return resp
            await asyncio.sleep(1.5 * (attempt + 1))
        return resp

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json_data: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        url = f"{self.api_url}{path}"
        resp = await self._raw_request(method, url, json_data=json_data, params=params)
        if resp.status_code >= 400:
            raise CloudProviderError(
                f"Vast.ai API {method} {path} failed ({resp.status_code}): {resp.text[:300]}"
            )
        return resp.json() if resp.content else {}

    async def list_instances(self) -> list[dict[str, Any]]:
        """List all Vast.ai instances on the account via GET /api/v1/instances/."""
        url = f"{self.api_v1_url}/instances/"
        resp = await self._raw_request("GET", url, params={"owner": "me"})
        if resp.status_code >= 400:
            raise CloudProviderError(
                f"Vast.ai API GET /api/v1/instances/ failed ({resp.status_code}): {resp.text[:300]}"
            )
        body = resp.json() if resp.content else {}
        raw = body.get("instances", []) if isinstance(body, dict) else body
        if isinstance(raw, dict):
            raw = [raw]
        if not isinstance(raw, list):
            return []
        return [item for item in raw if isinstance(item, dict)]

    @staticmethod
    def _gpu_preference_rank(gpu_name: str) -> tuple[int, int]:
        norm = gpu_name.upper().replace(" ", "")
        if "L40S" in norm:
            tier = 0
        elif any(tok in norm for tok in ("6000ADA", "L40", "H100", "PRO6000")):
            tier = 1
        else:
            tier = 2
        return tier, 0

    async def find_best_gpu(
        self,
        gpu_filter: str = "L40S|RTX 6000Ada|RTX 6000 Ada|L40|RTX A6000|A40|A100",
        max_price_hr: float = 1.69,
        min_vram_gb: int = 48,
        disk_gb: int = 120,
    ) -> dict[str, Any]:
        """Select the best verified Vast.ai GPU offer matching VRAM, regex filter, and budget."""
        # ECC-enabled 48 GB GPUs (e.g., NVIDIA L40S) report ~46068 MiB (45.0 GiB) on Vast.ai
        min_gpu_ram_mb = (
            max(1024, int((min_vram_gb - 3.5) * 1024))
            if min_vram_gb >= 48
            else int(min_vram_gb * 1000)
        )
        query = {
            "verified": {"eq": True},
            "external": {"eq": False},
            "rentable": {"eq": True},
            "rented": {"eq": False},
            "num_gpus": {"eq": 1},
            "gpu_ram": {"gte": min_gpu_ram_mb},
            "disk_space": {"gte": disk_gb},
            "cuda_max_good": {"gte": 12.4},
            "direct_port_count": {"gte": 1},
            "inet_down": {"gte": 250},
            "order": [["dph_total", "asc"]],
            "type": "on-demand",
            "allocated_storage": float(disk_gb),
        }
        data = await self._request("POST", "/bundles/", json_data=query)
        offers = data.get("offers", []) if isinstance(data, dict) else []
        pattern = re.compile(gpu_filter, re.IGNORECASE)

        candidates: list[dict[str, Any]] = []
        for offer in offers:
            gpu_name = str(offer.get("gpu_name") or "")
            searchable = f"{gpu_name} {gpu_name.replace('6000Ada', '6000 Ada')}"
            if not pattern.search(searchable):
                continue
            price = offer.get("dph_total")
            if price is None:
                continue
            price_f = float(price)
            if price_f > max_price_hr:
                continue
            reliability = float(offer.get("reliability2") or offer.get("reliability") or 0.0)
            if reliability < 0.96:
                continue
            gpu_ram_gib = float(offer.get("gpu_ram") or 0) / 1024.0
            memory_gb = 48 if 44.5 <= gpu_ram_gib <= 48.5 else round(gpu_ram_gib)
            candidates.append(
                {
                    "id": str(offer["id"]),
                    "displayName": gpu_name,
                    "memoryInGb": memory_gb,
                    "effective_price": round(price_f, 4),
                    "inet_down": offer.get("inet_down"),
                    "geolocation": offer.get("geolocation"),
                    "_rank": self._gpu_preference_rank(gpu_name)[0],
                    "_bw_tier": 0 if float(offer.get("inet_down") or 0.0) >= 400.0 else 1,
                }
            )

        if not candidates:
            raise CloudProviderError(
                f"No Vast.ai verified GPU offer matched filter='{gpu_filter}', "
                f"vram>={min_vram_gb}GB, max_price_hr<=${max_price_hr:.2f}."
            )
        candidates.sort(key=lambda c: (c["_rank"], c["_bw_tier"], c["effective_price"]))
        cleaned = [
            {k: v for k, v in item.items() if not k.startswith("_")}
            for item in candidates
        ]
        best = dict(cleaned[0])
        best["backup_candidates"] = cleaned[1:4]
        return best

    async def ensure_ssh_key(self, ssh_public_key: str) -> None:
        """Register the local SSH public key on the Vast.ai account if not already present."""
        pub = ssh_public_key.strip()
        if not pub:
            raise CloudProviderError("SSH public key is empty.")
        parts = pub.split()
        key_body = parts[1] if len(parts) >= 2 else pub
        existing = await self._request("GET", "/ssh/")
        keys = existing if isinstance(existing, list) else existing.get("ssh_keys", [])
        if any(key_body in str(item.get("public_key", "")) for item in keys if isinstance(item, dict)):
            return
        await self._request("POST", "/ssh/", json_data={"ssh_key": pub})

    @staticmethod
    def _build_onstart_script() -> str:
        return (
            "mkdir -p /root/.ssh && chmod 700 /root/.ssh && "
            "if [ -n \"${PUBLIC_KEY:-}\" ]; then "
            "grep -qxF \"$PUBLIC_KEY\" /root/.ssh/authorized_keys 2>/dev/null || "
            "printf '%s\\n' \"$PUBLIC_KEY\" >> /root/.ssh/authorized_keys; "
            "chmod 600 /root/.ssh/authorized_keys; fi; "
            "env | grep -E '^(HF_|COMFYUI_|SKIP_COMFY_BOOTSTRAP|AI_TOOLKIT_|PATH=|VIRTUAL_ENV=)' >> /etc/environment || true; "
            "if [ -x /opt/start_ltx23_services.sh ]; then "
            "/opt/start_ltx23_services.sh; "
            "elif [ -f /opt/bootstrap_ltx23.sh ] && "
            "! pgrep -f 'main\\.py --listen|bootstrap_ltx23\\.sh' >/dev/null 2>&1; then "
            "nohup bash -c 'PATH=/opt/venv/bin:/root/.local/bin:$PATH /opt/bootstrap_ltx23.sh "
            "> /tmp/bootstrap_ltx23.log 2>&1 && "
            "cd /opt/ComfyUI && exec /opt/venv/bin/python3 main.py --listen 127.0.0.1 "
            "--port 8188 --disable-metadata --reserve-vram 14 > /tmp/comfyui.log 2>&1' >/dev/null 2>&1 & "
            "elif [ -f /opt/bootstrap_wan22.sh ] && "
            "! pgrep -f 'main\\.py --listen|bootstrap_wan22\\.sh' >/dev/null 2>&1; then "
            "nohup bash -c '/opt/bootstrap_wan22.sh > /tmp/bootstrap_wan22.log 2>&1 && "
            "cd /opt/ComfyUI && exec python3 main.py --listen 127.0.0.1 --port 8188 --disable-metadata "
            "> /tmp/comfyui.log 2>&1' >/dev/null 2>&1 & "
            "elif [ -f /opt/nairobiwood/_bootstrap.sh ] && "
            "! pgrep -f 'main\\.py --listen|_bootstrap\\.sh' >/dev/null 2>&1; then "
            "nohup /entrypoint.sh > /tmp/entrypoint.log 2>&1 & fi"
        )

    async def provision_pod(
        self,
        *,
        gpu_id: str,
        image_name: str,
        ssh_public_key: str,
        hf_token: str = "",
        network_volume_id: str = "",
        datacenter_id: str = "",
        registry_auth_id: str = "",
        name: str = "nairobiwood-factory",
    ) -> dict[str, Any]:
        """Rent a Vast.ai offer with SSH-only access and localhost-bound ComfyUI."""
        await self.ensure_ssh_key(ssh_public_key)
        env_map: dict[str, str] = {
            "PUBLIC_KEY": ssh_public_key.strip(),
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
        }
        if hf_token.strip():
            env_map["HF_TOKEN"] = hf_token.strip()

        payload: dict[str, Any] = {
            "client_id": "me",
            "image": image_name,
            "disk": 120,
            "label": name,
            "runtype": "ssh_direc ssh_proxy",
            "cancel_unavail": True,
            "env": env_map,
            "onstart": self._build_onstart_script(),
        }
        if "ghcr.io" in image_name and self.ghcr_token:
            payload["image_login"] = f"-u {self.ghcr_username} -p {self.ghcr_token} ghcr.io"

        body = await self._request("PUT", f"/asks/{gpu_id}/", json_data=payload)
        if not isinstance(body, dict) or not body.get("success") or not body.get("new_contract"):
            raise CloudProviderError(f"Vast.ai instance creation failed for offer {gpu_id}: {body}")
        return {"id": str(body["new_contract"])}

    @staticmethod
    async def _probe_tcp(host: str, port: int, timeout_sec: float = 5.0) -> bool:
        try:
            _, writer = await asyncio.wait_for(
                asyncio.open_connection(host, port), timeout=timeout_sec
            )
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:  # noqa: BLE001
                pass
            return True
        except Exception:  # noqa: BLE001
            return False

    async def wait_for_ssh_endpoint(
        self, pod_id: str, timeout_sec: float = 600.0, poll_interval: float = 4.0
    ) -> tuple[str, int]:
        """Poll Vast.ai (/api/v1/instances/) until instance is running and SSH accepts TCP."""
        fatal_statuses = {"exited", "unknown", "offline", "stopped"}
        fatal_msg_tokens = (
            "error response from daemon",
            "unauthorized",
            "manifest unknown",
            "out of credit",
            "insufficient credit",
        )
        deadline = asyncio.get_running_loop().time() + timeout_sec
        last_status = "unknown"
        while asyncio.get_running_loop().time() < deadline:
            instances = await self.list_instances()
            inst = next((item for item in instances if str(item.get("id")) == str(pod_id)), None)
            if isinstance(inst, dict):
                actual_status = str(inst.get("actual_status") or "").lower()
                cur_state = str(inst.get("cur_state") or "").lower()
                intended_status = str(inst.get("intended_status") or "").lower()
                last_status = actual_status or cur_state or "pending"
                status_msg = str(inst.get("status_msg") or "")
                if (
                    actual_status in fatal_statuses
                    or cur_state == "stopped"
                    or intended_status == "stopped"
                ):
                    raise CloudProviderError(
                        f"Vast.ai instance {pod_id} stopped/exited (actual_status='{actual_status}', "
                        f"cur_state='{cur_state}', intended_status='{intended_status}'): {status_msg}"
                    )
                if any(tok in status_msg.lower() for tok in fatal_msg_tokens):
                    raise CloudProviderError(
                        f"Vast.ai instance {pod_id} failed during image pull/boot: {status_msg}"
                    )
                if actual_status == "running":
                    candidates: list[tuple[str, int]] = []
                    public_ip = inst.get("public_ipaddr")
                    port_22 = (inst.get("ports") or {}).get("22/tcp") or []
                    if public_ip and port_22 and isinstance(port_22[0], dict) and port_22[0].get("HostPort"):
                        candidates.append((str(public_ip), int(port_22[0]["HostPort"])))
                    if inst.get("ssh_host") and inst.get("ssh_port"):
                        candidates.append((str(inst["ssh_host"]), int(inst["ssh_port"])))
                    for host, port in candidates:
                        if self._external_client is not None or await self._probe_tcp(host, port):
                            return host, port
            await asyncio.sleep(poll_interval)
        raise CloudProviderError(
            f"Timed out waiting for Vast.ai SSH endpoint on instance {pod_id} (last_status={last_status})."
        )

    async def pause_pod(self, pod_id: str) -> None:
        """Stop a Vast.ai instance (billing stops; instance + disk are kept)."""
        url = f"{self.api_url}/instances/{pod_id}/"
        resp = await self._raw_request("PUT", url, json_data={"state": "stopped"})
        if resp.status_code >= 400:
            raise CloudProviderError(
                f"Vast.ai stop /instances/{pod_id}/ failed ({resp.status_code}): {resp.text[:300]}"
            )

    async def resume_pod(self, pod_id: str) -> None:
        """Start a stopped Vast.ai instance again."""
        url = f"{self.api_url}/instances/{pod_id}/"
        resp = await self._raw_request("PUT", url, json_data={"state": "running"})
        if resp.status_code >= 400:
            raise CloudProviderError(
                f"Vast.ai start /instances/{pod_id}/ failed ({resp.status_code}): {resp.text[:300]}"
            )

    async def terminate_pod(self, pod_id: str) -> None:
        """Destroy an active Vast.ai instance immediately to stop billing.

        DESTRUCTIVE: destroys the instance and its disk. Prefer ``pause_pod``.
        """
        url_v0 = f"{self.api_url}/instances/{pod_id}/"
        resp = await self._raw_request("DELETE", url_v0, json_data={})
        if resp.status_code in (404, 410):
            url_v1 = f"{self.api_v1_url}/instances/{pod_id}/"
            resp_v1 = await self._raw_request("DELETE", url_v1, json_data={})
            if resp_v1.status_code < 400:
                return
            resp = resp_v1
        if resp.status_code < 400:
            return
        # Confirm whether instance is already gone before failing
        try:
            existing = await self.list_instances()
            if all(str(item.get("id")) != str(pod_id) for item in existing):
                return
        except Exception:  # noqa: BLE001
            pass
        raise CloudProviderError(
            f"Vast.ai API DELETE /instances/{pod_id}/ failed ({resp.status_code}): {resp.text[:300]}"
        )


def _write_json_0600(path: Path, payload: str) -> Path:
    """Atomically write ``payload`` to ``path`` with 0600 permissions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(payload, encoding="utf-8")
    os.chmod(tmp_path, 0o600)
    tmp_path.replace(path)
    os.chmod(path, 0o600)
    return path


def _legacy_role(engine: str) -> str:
    """Map a legacy single-pod state's engine to its worker role (engine name if unresolvable)."""
    try:
        return role_for_engine(engine)
    except Exception:  # noqa: BLE001 - role manifests may be unavailable in a bare install
        return engine


def load_active_fleet(settings: FactorySettings) -> ActiveFleet | None:
    """Load the multi-pod fleet state, migrating a legacy single-pod file on first read.

    The fleet file is the single source of truth. If only the pre-Phase-2a ``.active_factory.json``
    exists, its pod is imported under its engine's worker role and the fleet file is written.
    """
    path = settings.active_fleet_path
    if path.exists():
        return ActiveFleet.model_validate(json.loads(path.read_text(encoding="utf-8")))

    legacy = settings.active_factory_path
    if not legacy.exists():
        return None
    state = ActiveFactoryState.model_validate(json.loads(legacy.read_text(encoding="utf-8")))
    fleet = ActiveFleet()
    state.role = state.role or _legacy_role(state.engine)
    fleet.upsert(state)
    save_active_fleet(fleet, settings)
    return fleet


def save_active_fleet(fleet: ActiveFleet, settings: FactorySettings) -> Path:
    """Persist the fleet atomically with 0600 file permissions."""
    fleet.updated_at = utc_now_iso()
    return _write_json_0600(settings.active_fleet_path, fleet.model_dump_json(indent=2))


def save_active_factory_state(state: ActiveFactoryState, settings: FactorySettings) -> Path:
    """Upsert one pod into the fleet (other roles preserved) and persist it.

    Kept for compatibility with single-pod callers; the pod is keyed by its worker role, which is
    resolved from the engine when the caller did not set one (so legacy states and role-driven
    callers agree on the key).
    """
    state.role = state.role or _legacy_role(state.engine)
    fleet = load_active_fleet(settings) or ActiveFleet()
    fleet.upsert(state)
    return save_active_fleet(fleet, settings)


def load_active_factory_state(settings: FactorySettings) -> ActiveFactoryState | None:
    """Compatibility view: the fleet's primary pod (a video role wins when several are tracked)."""
    fleet = load_active_fleet(settings)
    return fleet.primary() if fleet is not None else None


def remove_fleet_role(role: str, settings: FactorySettings) -> bool:
    """Drop one pod from the fleet; deletes the state file when the fleet becomes empty."""
    fleet = load_active_fleet(settings)
    if fleet is None or role not in fleet.pods:
        return False
    fleet.pods.pop(role, None)
    if fleet.pods:
        save_active_fleet(fleet, settings)
    else:
        clear_active_factory_state(settings)
    return True


def clear_active_factory_state(settings: FactorySettings) -> None:
    """Delete the fleet state file (and any legacy single-pod file) if they exist."""
    for path in (settings.active_fleet_path, settings.active_factory_path):
        if path.exists():
            path.unlink()
