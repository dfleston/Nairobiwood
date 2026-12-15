"""Shared service layer backing both MCP tools (Antigravity) and HTTP REST (Browser Studio)."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import mimetypes
import uuid
from pathlib import Path
from typing import Any, Literal

from PIL import Image

from comfy_factory_mcp.cloud_providers import (
    CloudProvider,
    CloudProviderError,
    RunPodProvider,
    VastAIProvider,
    clear_active_factory_state,
    load_active_factory_state,
    load_active_fleet,
    remove_fleet_role,
    save_active_factory_state,
    save_active_fleet,
)
from comfy_factory_mcp.comfy_client import ComfyUIClient
from comfy_factory_mcp.config import FactorySettings, ensure_data_dirs, resolve_safe_path
from comfy_factory_mcp.lora_compat import inspect_lora_architecture
from comfy_factory_mcp.lora_trainer import LoRATrainer
from comfy_factory_mcp.models import ActiveFactoryState, ActiveFleet, ShotManifest
from comfy_factory_mcp.node_contract import (
    missing_node_classes,
    missing_node_inputs,
    node_schema,
)
from comfy_factory_mcp.qa_metrics import extract_single_frame, probe_media_info
from comfy_factory_mcp.shot_director import ShotDirector
from comfy_factory_mcp.ssh_tunnel import SSHTunnelManager
from comfy_factory_mcp.worker_roles import WorkerRole, load_all_roles, load_stages, role_for_engine
from comfy_factory_mcp.studio_bible import (
    parse_raw_story_into_bible,
    resolve_scene_continuity,
    stage_bible_into_comfy_project,
)
from comfy_factory_mcp.studio_init import (
    SessionWizard,
    is_session_idle_expired,
    load_active_session,
    save_active_session,
    touch_session_activity,
)
from comfy_factory_mcp.video_prep import (
    CaptionTemplateArch,
    prepare_training_videos as run_prepare_training_videos,
)


class FactoryService:
    """Unified controller for RunPod lifecycle, LoRA training, rendering, and Director UI state."""

    def __init__(self, settings: FactorySettings | None = None) -> None:
        self.settings = settings or FactorySettings()
        ensure_data_dirs(self.settings)
        self.comfy = ComfyUIClient(
            self.settings.resolved_workflows_dir(),
            base_url=f"http://127.0.0.1:{self.settings.comfy_local_port}",
        )
        self._idle_monitor_task: asyncio.Task[None] | None = None

    def _active_tunnel(self) -> SSHTunnelManager | None:
        return self._tunnel_for_role(None)

    def _fleet(self) -> ActiveFleet | None:
        """The tracked fleet, or None when no pod is active."""
        return load_active_fleet(self.settings)

    def _state_for_role(self, role: str | None = None) -> ActiveFactoryState | None:
        """The tracked pod for ``role``; the primary pod when ``role`` is None."""
        fleet = self._fleet()
        if fleet is None:
            return None
        return fleet.primary() if role is None else fleet.get(role)

    def _tunnel_for_role(self, role: str | None = None) -> SSHTunnelManager | None:
        """An SSH tunnel to a role's pod (the primary pod when ``role`` is None)."""
        state = self._state_for_role(role)
        if state is None:
            return None
        return SSHTunnelManager(
            state.ssh_host,
            state.ssh_port,
            self.settings.resolved_ssh_key(),
            local_port=state.local_comfy_port,
        )

    def _comfy_for_role(self, role: str | None = None) -> ComfyUIClient:
        """A ComfyUI client bound to a role's tunnel port (the primary pod when ``role`` is None)."""
        state = self._state_for_role(role)
        port = state.local_comfy_port if state is not None else self.settings.comfy_local_port
        return ComfyUIClient(
            self.settings.resolved_workflows_dir(),
            base_url=f"http://127.0.0.1:{port}",
        )

    def allocate_local_port(self, requested: int | None = None, *, exclude_role: str | None = None) -> int:
        """First free local tunnel port at or above the base, skipping ports already in use.

        Each role pod needs its own localhost port; the allocated port is persisted on the pod so a
        later resume reuses it.
        """
        fleet = self._fleet()
        used = {
            pod.local_comfy_port
            for role, pod in (fleet.pods.items() if fleet is not None else [])
            if role != exclude_role
        }
        port = int(requested or self.settings.comfy_local_port)
        while port in used:
            port += 1
        return port

    def _director(self) -> ShotDirector:
        """Build a ShotDirector wired to the active fleet, so each stage routes to its own pod.

        With no fleet this is exactly the single-pod director: ``self.comfy`` plus the active
        tunnel, so every engine-only caller behaves as before. With a fleet, each tracked role gets
        its own client/tunnel pair and ``ShotDirector.comfy_for``/``tunnel_for`` send a stage's
        pod-bound calls (upload_image / free_vram / queue_and_wait) to the pod that owns it.
        """
        fleet = self._fleet()
        if fleet is None or not fleet.pods:
            return ShotDirector(self.settings, self.comfy, tunnel=self._active_tunnel())
        clients: dict[str, tuple[ComfyUIClient, SSHTunnelManager | None]] = {
            role: (self._comfy_for_role(role), self._tunnel_for_role(role)) for role in fleet.pods
        }
        return ShotDirector(
            self.settings,
            self._comfy_for_role(None),
            tunnel=self._active_tunnel(),
            fleet=clients,
        )

    def _resolve_role(self, role: str | None, engine: str) -> WorkerRole:
        """Resolve a worker role from an explicit role, else from the requested video engine.

        The engine fallback keeps engine-based callers working unchanged.
        """
        roles = load_all_roles()
        if role:
            if role not in roles:
                raise ValueError(f"Unknown worker role '{role}'. Available: {sorted(roles)}.")
            return roles[role]
        return roles[role_for_engine(engine)]

    def _fleet_targets(self, role: str | None) -> dict[str, ActiveFactoryState]:
        """Pods a lifecycle call applies to: every tracked role, or just ``role``."""
        fleet = self._fleet()
        if fleet is None or not fleet.pods:
            return {}
        if role is None:
            return dict(fleet.pods)
        return {role: fleet.pods[role]} if role in fleet.pods else {}

    async def _terminate_pod(self, state: ActiveFactoryState) -> None:
        """Terminate one pod through its provider (the caller owns the confirmation rule)."""
        if state.provider == "vastai":
            vast_key = self.settings.resolved_vast_api_key()
            if vast_key:
                provider = VastAIProvider(
                    vast_key,
                    ghcr_username=self.settings.ghcr_username,
                    ghcr_token=self.settings.ghcr_token,
                )
                await provider.terminate_pod(state.pod_id)
        elif self.settings.runpod_api_key:
            provider = RunPodProvider(self.settings.runpod_api_key)
            await provider.terminate_pod(state.pod_id)

    def _get_provider(self, provider_name: Literal["runpod", "vastai"]) -> CloudProvider:
        if provider_name == "vastai":
            return VastAIProvider(
                self.settings.resolved_vast_api_key(),
                ghcr_username=self.settings.ghcr_username,
                ghcr_token=self.settings.ghcr_token,
            )
        return RunPodProvider(self.settings.runpod_api_key)

    def _ensure_idle_monitor(self) -> None:
        """Arm a background idle watchdog that runs factory_down when inactivity exceeds threshold."""
        if self._idle_monitor_task is not None and not self._idle_monitor_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _watch_idle() -> None:
            while True:
                await asyncio.sleep(60)
                if load_active_factory_state(self.settings) is None:
                    break
                if is_session_idle_expired(self.settings):
                    # Pod lifecycle rule: never terminate without user approval. Pause instead
                    # (stops billing; keeps the pod + volume so it can be resumed).
                    try:
                        await self.factory_pause()
                    except Exception:  # noqa: BLE001
                        pass
                    break

        self._idle_monitor_task = loop.create_task(_watch_idle())

    async def factory_init(
        self,
        *,
        shorthand: str | None = None,
        topology: str | None = None,
        mode: str | None = None,
        objective: str | None = None,
        project_name: str | None = None,
        character_id: str | None = None,
        trigger_word: str | None = None,
        duration_sec: float | None = None,
        resolution: str | None = None,
        idle_shutdown_minutes: int | None = None,
        allow_zero_lora_fallback: bool = False,
        overrides: dict[str, Any] | None = None,
        confirm: bool = False,
        provider: Literal["runpod", "vastai"] | None = None,
        gpu_filter: str = "L40S|RTX 6000Ada|RTX 6000 Ada|H100|A100|RTX PRO 6000|A40",
        max_price_hr: float = 2.29,
        network_volume_id: str | None = None,
        bootstrap_models: bool = True,
    ) -> dict[str, Any]:
        """Run the 4-step Session Boot Wizard + pre-flight checks, and optionally launch factory_up."""
        wizard = SessionWizard(self.settings)
        eval_res = wizard.evaluate(
            shorthand=shorthand,
            topology=topology,
            mode=mode,
            objective=objective,
            project_name=project_name,
            character_id=character_id,
            trigger_word=trigger_word,
            duration_sec=duration_sec,
            resolution=resolution,
            idle_shutdown_minutes=idle_shutdown_minutes,
            allow_zero_lora_fallback=allow_zero_lora_fallback,
            overrides=overrides,
        )
        if not confirm or eval_res["status"] != "preflight_ready":
            return eval_res

        save_active_session(eval_res, self.settings)
        chosen_topo = eval_res["resolved_config"]["session"]["topology"]
        if chosen_topo == "offline_prep":
            return {
                **eval_res,
                "status": "launched_offline",
                "factory": await self.factory_status(),
            }

        cur_status = await self.factory_status()
        if cur_status.get("active") and cur_status.get("tunnel_alive"):
            self._ensure_idle_monitor()
            return {
                **eval_res,
                "status": "launched",
                "factory": cur_status,
            }

        engine_val: Literal["wan22", "ltx23", "ltx25"] = eval_res["resolved_config"]["stage2_video_engine"]["engine"]
        up_res = await self.factory_up(
            gpu_filter=gpu_filter,
            max_price_hr=max_price_hr,
            network_volume_id=network_volume_id,
            bootstrap_models=bootstrap_models,
            provider=provider,
            engine=engine_val,
        )
        self._ensure_idle_monitor()
        return {
            **eval_res,
            "status": "launched",
            "factory": up_res,
        }

    async def prepare_training_videos(
        self,
        *,
        source_dir: str,
        output_dir: str | None = None,
        character_name: str | None = None,
        trigger_word: str | None = None,
        high_fps_threshold: float = 45.0,
        standard_target_frames: int = 97,
        high_fps_target_frames: int = 217,
        crf: int = 17,
        split_on_scene_cuts: bool = False,
        caption_template: CaptionTemplateArch = "none",
        write_aitoolkit_config: bool = False,
    ) -> dict[str, Any]:
        """Slice raw .mp4 videos into native-FPS 8n+1 clips and optional unfilled caption template."""
        return run_prepare_training_videos(
            source_dir=source_dir,
            settings=self.settings,
            output_dir=output_dir,
            character_name=character_name,
            trigger_word=trigger_word,
            high_fps_threshold=high_fps_threshold,
            standard_target_frames=standard_target_frames,
            high_fps_target_frames=high_fps_target_frames,
            crf=crf,
            split_on_scene_cuts=split_on_scene_cuts,
            caption_template=caption_template,
            write_aitoolkit_config=write_aitoolkit_config,
        )

    async def _pod_status(self, role: str, state: ActiveFactoryState) -> dict[str, Any]:
        """Tunnel health + ComfyUI reachability for one tracked pod."""
        tunnel_alive = SSHTunnelManager.is_pid_alive(state.tunnel_pid)
        reachable = False
        if tunnel_alive:
            try:
                reachable = await self._comfy_for_role(role).system_stats() is not None
            except Exception:  # noqa: BLE001
                reachable = False
        return {
            "role": role,
            "engine": state.engine,
            "pod_id": state.pod_id,
            "gpu_name": state.gpu_name,
            "vram_gb": state.vram_gb,
            "hourly_rate_usd": state.hourly_rate_usd,
            "local_comfy_port": state.local_comfy_port,
            "comfy_url": f"http://127.0.0.1:{state.local_comfy_port}",
            "tunnel_alive": tunnel_alive,
            "comfy_reachable": reachable,
            "paused": state.paused,
        }

    async def factory_status(self) -> dict[str, Any]:
        fleet = self._fleet()
        if fleet is None or not fleet.pods:
            return {"active": False, "provider": self.settings.cloud_provider, "comfy_url": None}
        pods = [await self._pod_status(role, pod) for role, pod in fleet.pods.items()]
        primary = fleet.primary()
        primary_role = fleet.primary_role()
        if primary is None:  # pragma: no cover - a non-empty fleet always has a primary
            return {"active": False, "provider": self.settings.cloud_provider, "comfy_url": None}
        primary_pod = next((p for p in pods if p["role"] == primary_role), pods[0])
        # Single-pod keys are preserved (the primary pod) so existing callers keep working; the
        # `fleet` list is the multi-pod view.
        return {
            "active": True,
            "provider": primary.provider,
            "engine": primary.engine,
            "role": primary_role,
            "pod_id": primary.pod_id,
            "gpu_name": primary.gpu_name,
            "vram_gb": primary.vram_gb,
            "hourly_rate_usd": primary.hourly_rate_usd,
            "ssh_host": primary.ssh_host,
            "ssh_port": primary.ssh_port,
            "tunnel_alive": primary_pod["tunnel_alive"],
            "comfy_reachable": primary_pod["comfy_reachable"],
            "comfy_url": primary_pod["comfy_url"],
            "network_volume_id": primary.network_volume_id,
            "paused": primary.paused,
            "prompt_enhance": primary.prompt_enhance,
            "prompt_enhance_backend": primary.prompt_enhance_backend,
            "fleet_size": len(pods),
            "fleet": pods,
        }

    async def node_contract_status(self) -> dict[str, Any]:
        """Check each registry workflow's node classes against the pod that owns it.

        The FLUX.3 Klein graph and the LTX IC-LoRA union-control branch depend on custom-node class
        names that BFL and Lightricks rename between releases, and a wrong name does not fail at load:
        ComfyUI rejects the whole /prompt with "node does not exist", which reads like a mystery
        render failure. This probes each live pod's /object_info once per role and reports, per
        workflow, the classes the pod does not provide. Read-only.
        """
        fleet = self._fleet()
        pods = fleet.pods if fleet is not None else {}

        # Group the registry's workflows by owning role so each live pod is probed once.
        by_role: dict[str, list[tuple[str, str]]] = {}
        for spec in load_stages().values():
            by_role.setdefault(spec.role, []).append((spec.id, spec.workflow))

        rows: list[dict[str, Any]] = []
        for role, entries in sorted(by_role.items()):
            info: dict[str, Any] | None = None
            probe_error: str | None = None
            if role in pods:
                try:
                    info = await self._comfy_for_role(role).object_info()
                except Exception as exc:  # noqa: BLE001
                    probe_error = str(exc)[:200]
            for stage_id, workflow in entries:
                row: dict[str, Any] = {
                    "role": role,
                    "stage_id": stage_id,
                    "workflow": workflow,
                    "pod_active": role in pods,
                    "checked": info is not None,
                    "missing": [],
                }
                if info is not None:
                    path = self.settings.resolved_workflows_dir() / f"{workflow}_pipeline.json"
                    if path.exists():
                        graph = json.loads(path.read_text(encoding="utf-8"))
                        row["missing"] = missing_node_classes(graph, info)
                        # A wrong *input name* on an existing class fails just as hard as a missing
                        # class, and is far easier to write by accident.
                        row["bad_inputs"] = missing_node_inputs(graph, info)
                    else:
                        row["missing"] = [f"<workflow file {path.name} missing>"]
                elif probe_error is not None:
                    row["error"] = probe_error
                rows.append(row)

        offenders = [row for row in rows if row["missing"] or row.get("bad_inputs")]
        return {
            "active": bool(pods),
            "checked": sum(1 for row in rows if row["checked"]),
            "workflows": rows,
            "missing_any": bool(offenders),
            "ok": bool(pods) and not offenders,
        }

    async def node_contract_dump(self, class_names: list[str], role: str | None = None) -> dict[str, Any]:
        """Dump the declared schema of one or more node classes from a live pod's /object_info.

        This is the tool that ends guesswork: rather than inferring a node's input names from a
        template or a brief, read what the pod actually registers. Defaults to the keyframe role's pod
        when several are up.
        """
        fleet = self._fleet()
        pods = fleet.pods if fleet is not None else {}
        if not pods:
            return {"active": False, "role": None, "schemas": [], "note": "no active pod to query"}

        target = role or ("flux3" if "flux3" in pods else ("keyframes" if "keyframes" in pods else sorted(pods)[0]))
        if target not in pods:
            return {
                "active": True,
                "role": target,
                "schemas": [],
                "note": f"role '{target}' has no pod; active roles: {sorted(pods)}",
            }
        try:
            info = await self._comfy_for_role(target).object_info()
        except Exception as exc:  # noqa: BLE001
            return {"active": True, "role": target, "schemas": [], "error": str(exc)[:300]}
        return {
            "active": True,
            "role": target,
            "node_count": len(info),
            "schemas": [node_schema(info, name) for name in class_names],
        }

    async def fleet_status(self) -> dict[str, Any]:
        """Per-stage routing view for the Director Studio Fleet panel.

        Answers "what will render where, and what still needs a factory_up": one row per registry
        stage with its owning role and whether that role's pod is up, plus one row per role with its
        stage/engine ownership. Nothing here provisions anything - it is a read.
        """
        fleet = self._fleet()
        pods = fleet.pods if fleet is not None else {}
        stages = load_stages()
        roles = load_all_roles()

        stage_rows = [
            {
                "stage": spec.stage,
                "id": spec.id,
                "label": spec.label,
                "role": spec.role,
                "workflow": spec.workflow,
                "engines": list(spec.engines),
                "is_default": spec.default,
                "pod_active": spec.role in pods,
                "local_port": pods[spec.role].local_comfy_port if spec.role in pods else None,
                "paused": pods[spec.role].paused if spec.role in pods else None,
            }
            for spec in stages.values()
        ]
        # The default entry of each stage kind is what a bare kind resolves to, so those roles are
        # the ones a default render needs up.
        required_roles = sorted(
            {spec.role for spec in stages.values() if spec.default}
        )
        active_roles = sorted(pods)
        return {
            "active": bool(pods),
            "fleet_size": len(pods),
            "active_roles": active_roles,
            "required_roles": required_roles,
            "missing_roles": sorted(set(required_roles) - set(active_roles)),
            "stages": stage_rows,
            "roles": [
                {
                    "role": role,
                    "label": manifest.label,
                    "model_family": manifest.model_family,
                    "serves_stages": list(manifest.serves_stages),
                    "serves_engines": list(manifest.serves_engines),
                    "min_vram_gb": manifest.min_vram_gb,
                    "node_packs": list(manifest.node_packs),
                    "pod_active": role in pods,
                    "pod_id": pods[role].pod_id if role in pods else None,
                    "gpu_name": pods[role].gpu_name if role in pods else None,
                    "hourly_rate_usd": pods[role].hourly_rate_usd if role in pods else None,
                    "local_port": pods[role].local_comfy_port if role in pods else None,
                    "paused": pods[role].paused if role in pods else None,
                }
                for role, manifest in sorted(roles.items())
            ],
        }

    async def factory_up(
        self,
        gpu_filter: str = "L40S|RTX 6000Ada|RTX 6000 Ada|H100|A100|RTX PRO 6000|A40",
        max_price_hr: float = 2.29,
        network_volume_id: str | None = None,
        bootstrap_models: bool = True,
        provider: Literal["runpod", "vastai"] | None = None,
        engine: Literal["wan22", "ltx23", "ltx25"] = "ltx23",
        role: str | None = None,
        prompt_enhance: bool = False,
        prompt_enhance_backend: Literal["openrouter", "pod"] = "openrouter",
    ) -> dict[str, Any]:
        ssh_pub = self.settings.resolved_ssh_key().with_suffix(".pub")
        if not ssh_pub.exists():
            raise FileNotFoundError(f"SSH public key missing: {ssh_pub}")

        resolved_role = self._resolve_role(role, engine)
        existing_state = self._state_for_role(resolved_role.role)
        if existing_state is not None:
            cur = await self._pod_status(resolved_role.role, existing_state)
            if cur["tunnel_alive"] and cur["comfy_reachable"]:
                return {
                    **existing_state.model_dump(),
                    "reused_existing": True,
                    "bootstrap_models_started": False,
                }
            raise CloudProviderError(
                f"Role '{resolved_role.role}' already tracks {existing_state.provider} instance "
                f"{existing_state.pod_id} (tunnel_alive={cur['tunnel_alive']}). "
                "Run factory_down for that role before provisioning a new instance, or resume it."
            )

        resolved_provider: Literal["runpod", "vastai"] = provider or self.settings.cloud_provider
        vol_id = network_volume_id if network_volume_id is not None else self.settings.runpod_network_volume_id
        # The role manifest names the .env key that overrides its container image; the engine map is
        # the fallback so engine-only callers behave exactly as before.
        image_by_engine = {
            "ltx23": self.settings.ltx23_container_image,
            "ltx25": self.settings.ltx25_container_image,
            "wan22": self.settings.container_image,
        }
        selected_image = (
            getattr(self.settings, resolved_role.container_image_env.lower(), None)
            or image_by_engine.get(engine, self.settings.container_image)
        )
        cloud = self._get_provider(resolved_provider)

        if resolved_provider == "vastai" and hasattr(cloud, "list_instances"):
            live_instances = await cloud.list_instances()
            blocking = [
                inst
                for inst in live_instances
                if str(inst.get("label") or "").lower().startswith(("nairobiwood", "nw-"))
                or "nairobiwood" in str(inst.get("image_uuid") or inst.get("image") or "").lower()
            ]
            if blocking:
                desc = ", ".join(
                    f"{inst.get('id')} ({inst.get('gpu_name', '?')}, "
                    f"actual_status={inst.get('actual_status')}, cur_state={inst.get('cur_state')})"
                    for inst in blocking
                )
                raise CloudProviderError(
                    f"Refusing to provision duplicate Vast.ai instance; existing Nairobiwood instance(s) "
                    f"already present on account: {desc}. Reuse or terminate them before calling factory_up."
                )

        gpu = await cloud.find_best_gpu(gpu_filter, max_price_hr, min_vram_gb=resolved_role.min_vram_gb)

        candidate_gpus: list[dict[str, Any]] = [gpu]
        if resolved_provider == "vastai":
            backups = gpu.get("backup_candidates") or []
            if isinstance(backups, list) and backups:
                candidate_gpus.append(backups[0])

        ssh_pub_text = ssh_pub.read_text(encoding="utf-8")
        last_exc: Exception | None = None
        state: ActiveFactoryState | None = None
        ssh_host = ""
        ssh_port = 22

        for idx, gpu_cand in enumerate(candidate_gpus):
            pod = await cloud.provision_pod(
                gpu_id=gpu_cand["id"],
                image_name=selected_image,
                ssh_public_key=ssh_pub_text,
                hf_token=self.settings.hf_token,
                network_volume_id=vol_id,
                datacenter_id=self.settings.runpod_datacenter_id,
                registry_auth_id=self.settings.runpod_registry_auth_id,
            )
            # Persist provisional state immediately so factory_down can terminate orphan instances on failure
            state = ActiveFactoryState(
                provider=resolved_provider,
                engine=engine,
                role=resolved_role.role,
                pod_id=pod["id"],
                gpu_name=gpu_cand.get("displayName", gpu_cand["id"]),
                vram_gb=int(gpu_cand.get("memoryInGb", 48)),
                hourly_rate_usd=float(gpu_cand["effective_price"]),
                ssh_host="",
                ssh_port=22,
                local_comfy_port=self.allocate_local_port(exclude_role=resolved_role.role),
                tunnel_pid=None,
                network_volume_id=(vol_id or None) if resolved_provider == "runpod" else None,
                datacenter_id=(self.settings.runpod_datacenter_id or None) if resolved_provider == "runpod" else None,
                prompt_enhance=prompt_enhance,
                prompt_enhance_backend=prompt_enhance_backend,
            )
            save_active_factory_state(state, self.settings)

            try:
                ssh_host, ssh_port = await cloud.wait_for_ssh_endpoint(pod["id"])
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                try:
                    await cloud.terminate_pod(pod["id"])
                except Exception as term_exc:  # noqa: BLE001
                    raise CloudProviderError(
                        f"Failed provisioning pod {pod['id']} ({exc}) AND failed terminating it "
                        f"({term_exc}); state preserved in .active_factory.json."
                    ) from exc
                # Remove ONLY this role. Clearing the whole fleet here would orphan every other
                # role's pod - which is a live, billing instance with no bookkeeping left to reach
                # it. It happened: provisioning flux3 wiped a running video-ltx25.
                remove_fleet_role(resolved_role.role, self.settings)
                state = None
                err_lower = str(exc).lower()
                can_retry_backup = (
                    resolved_provider == "vastai"
                    and idx + 1 < len(candidate_gpus)
                    and "credit" not in err_lower
                    and "stopped" not in err_lower
                )
                if can_retry_backup:
                    continue
                raise

        if state is None:
            raise CloudProviderError(f"Failed to provision GPU on {resolved_provider}: {last_exc}")

        state.ssh_host = ssh_host
        state.ssh_port = ssh_port
        save_active_factory_state(state, self.settings)

        tunnel = SSHTunnelManager(
            ssh_host,
            ssh_port,
            self.settings.resolved_ssh_key(),
            # The allocated port, not the global default: allocate_local_port() gives every role its
            # own tunnel port, and the ComfyUI client, factory_attach and factory_resume all read it
            # back from the state. Binding the global port here left the two disagreeing (tunnel on
            # 8188, everything else on 8189) as soon as any other role held the base port.
            local_port=state.local_comfy_port,
        )
        tunnel_pid: int | None = None
        try:
            # Open the SSH tunnel BEFORE the (long) model bootstrap so 127.0.0.1:8188 exists
            # throughout the weight download and an interrupted MCP call leaves an *attachable*
            # pod (tunnel pid persisted) rather than an orphaned billable one with no tunnel.
            # factory_attach() can resume the session afterwards.
            tunnel_pid = tunnel.start_tunnel()
            state.tunnel_pid = tunnel_pid
            save_active_factory_state(state, self.settings)
            await tunnel.bootstrap_remote_host(
                self.settings.nairobiwood_root / "infra",
                bootstrap_models=bootstrap_models,
            )
            await tunnel.wait_for_comfyui()
        except Exception as exc:  # noqa: BLE001
            if tunnel_pid is not None:
                SSHTunnelManager.stop_tunnel(tunnel_pid)
            try:
                await cloud.terminate_pod(state.pod_id)
            except Exception as term_exc:  # noqa: BLE001
                raise CloudProviderError(
                    f"Post-provision setup failed for pod {state.pod_id} ({exc}) AND teardown failed "
                    f"({term_exc}); state preserved in .active_factory.json."
                ) from exc
            # Only the role that failed; see the note in the SSH-endpoint branch above.
            remove_fleet_role(state.role, self.settings)
            raise

        state.tunnel_pid = tunnel_pid
        save_active_factory_state(state, self.settings)
        return {**state.model_dump(), "bootstrap_models_started": bootstrap_models}

    async def factory_down(self, confirm: bool = False, role: str | None = None) -> dict[str, Any]:
        """TERMINATE tracked pod(s) (destructive). Requires ``confirm=True``.

        Pod lifecycle rule: never terminate without explicit user approval. Without ``confirm``
        this returns a refusal; use :meth:`factory_pause` to stop billing while keeping the pods.
        ``role`` limits the operation to one worker role; omitting it terminates every tracked pod.
        """
        targets = self._fleet_targets(role)
        if not targets:
            fleet = self._fleet()
            if role and fleet is not None and fleet.pods:
                return {
                    "status": "idle",
                    "message": f"No tracked pod for role '{role}'.",
                    "roles": fleet.roles(),
                }
            return {"status": "idle", "message": "No active factory pod."}
        if not confirm:
            return {
                "status": "confirmation_required",
                "message": (
                    f"factory_down TERMINATES {len(targets)} pod(s) and destroys their /workspace "
                    "state. Re-call with confirm=True to proceed, or use factory_pause to stop "
                    "billing while keeping them."
                ),
                "roles": sorted(targets),
                "pods": [
                    {
                        "role": target_role,
                        "pod_id": state.pod_id,
                        "provider": state.provider,
                        "paused": state.paused,
                    }
                    for target_role, state in targets.items()
                ],
            }
        terminated: list[dict[str, Any]] = []
        for target_role, state in targets.items():
            SSHTunnelManager.stop_tunnel(state.tunnel_pid)
            await self._terminate_pod(state)
            remove_fleet_role(target_role, self.settings)
            terminated.append(
                {"role": target_role, "pod_id": state.pod_id, "provider": state.provider}
            )
        payload: dict[str, Any] = {
            "status": "terminated",
            "count": len(terminated),
            "pods": terminated,
        }
        if len(terminated) == 1:  # single-pod callers read these directly
            payload["provider"] = terminated[0]["provider"]
            payload["pod_id"] = terminated[0]["pod_id"]
            payload["role"] = terminated[0]["role"]
        return payload

    async def factory_pause(self, role: str | None = None) -> dict[str, Any]:
        """Stop tracked pod(s) (RunPod podStop / Vast stopped): billing stops, pods + volume kept.

        ``role`` limits the operation to one worker role; omitting it pauses every tracked pod.
        """
        targets = self._fleet_targets(role)
        if not targets:
            return {"status": "idle", "message": "No active factory pod."}
        paused: list[dict[str, Any]] = []
        for target_role, state in targets.items():
            provider = self._get_provider(state.provider)
            await provider.pause_pod(state.pod_id)
            SSHTunnelManager.stop_tunnel(state.tunnel_pid)
            state.tunnel_pid = None
            state.paused = True
            save_active_factory_state(state, self.settings)
            paused.append(
                {"role": target_role, "pod_id": state.pod_id, "provider": state.provider}
            )
        payload: dict[str, Any] = {
            "status": "paused",
            "count": len(paused),
            "pods": paused,
            "message": "Pod(s) stopped; billing halted, pods + volume kept. Use factory_resume to continue.",
        }
        if len(paused) == 1:
            payload["provider"] = paused[0]["provider"]
            payload["pod_id"] = paused[0]["pod_id"]
            payload["role"] = paused[0]["role"]
        return payload

    async def factory_resume(self, role: str | None = None) -> dict[str, Any]:
        """Resume paused pod(s) and re-open their SSH tunnels (ports may change on resume).

        ``role`` limits the operation to one worker role; omitting it resumes every tracked pod.
        """
        targets = self._fleet_targets(role)
        if not targets:
            return {"status": "idle", "message": "No active factory pod."}
        resumed: list[dict[str, Any]] = []
        first_error: dict[str, Any] | None = None
        for target_role, state in targets.items():
            provider = self._get_provider(state.provider)
            await provider.resume_pod(state.pod_id)
            state.paused = False
            save_active_factory_state(state, self.settings)
            try:
                ssh_host, ssh_port = await provider.wait_for_ssh_endpoint(state.pod_id)
                state.ssh_host, state.ssh_port = ssh_host, ssh_port
                tunnel = SSHTunnelManager(
                    ssh_host,
                    ssh_port,
                    self.settings.resolved_ssh_key(),
                    local_port=state.local_comfy_port,
                )
                state.tunnel_pid = tunnel.start_tunnel()
                save_active_factory_state(state, self.settings)
                resumed.append(
                    {
                        "role": target_role,
                        "pod_id": state.pod_id,
                        "provider": state.provider,
                        "ssh_host": ssh_host,
                        "ssh_port": ssh_port,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                save_active_factory_state(state, self.settings)
                if first_error is None:
                    first_error = {
                        "role": target_role,
                        "pod_id": state.pod_id,
                        "error": str(exc),
                    }
        if first_error is not None:
            return {
                "status": "resumed_no_tunnel",
                **first_error,
                "message": "Pod resumed but the tunnel/SSH endpoint was not ready; call factory_attach.",
            }
        payload: dict[str, Any] = {"status": "resumed", "count": len(resumed), "pods": resumed}
        if len(resumed) == 1:
            payload["pod_id"] = resumed[0]["pod_id"]
            payload["ssh_host"] = resumed[0]["ssh_host"]
            payload["ssh_port"] = resumed[0]["ssh_port"]
            payload["role"] = resumed[0]["role"]
        return payload

    async def factory_attach(self, role: str | None = None) -> dict[str, Any]:
        """Re-attach to an already-provisioned pod: (re)open the SSH tunnel if needed and report
        ComfyUI reachability. Recovery path for an interrupted or timed-out ``factory_up``.

        ``role`` selects one worker role; omitting it attaches to the primary pod.
        """
        state = self._state_for_role(role)
        if state is None:
            return {"status": "idle", "message": "No active factory pod to attach to."}

        tunnel_alive = SSHTunnelManager.is_pid_alive(state.tunnel_pid)
        if not tunnel_alive:
            if not state.ssh_host:
                # Pod was persisted before its SSH endpoint was known (e.g. an interrupted
                # factory_up). Resolve it now instead of giving up.
                try:
                    provider = self._get_provider(state.provider)
                    ssh_host, ssh_port = await provider.wait_for_ssh_endpoint(state.pod_id)
                    state.ssh_host, state.ssh_port = ssh_host, ssh_port
                    save_active_factory_state(state, self.settings)
                except Exception as exc:  # noqa: BLE001
                    return {
                        "status": "unresolved",
                        "message": f"Active pod {state.pod_id} SSH endpoint not ready yet: {exc}",
                        **state.model_dump(),
                    }
            tunnel = SSHTunnelManager(
                state.ssh_host,
                state.ssh_port,
                self.settings.resolved_ssh_key(),
                local_port=state.local_comfy_port,
            )
            state.tunnel_pid = tunnel.start_tunnel()
            save_active_factory_state(state, self.settings)
            tunnel_alive = True

        comfy_reachable = False
        try:
            await self.comfy.system_stats()
            comfy_reachable = True
        except Exception:  # noqa: BLE001
            comfy_reachable = False

        return {
            "status": "attached",
            "tunnel_alive": tunnel_alive,
            "comfy_reachable": comfy_reachable,
            "comfy_url": f"http://127.0.0.1:{state.local_comfy_port}",
            **state.model_dump(),
        }

    async def list_local_assets(self) -> dict[str, Any]:
        datasets: list[dict[str, Any]] = []
        for d in sorted(self.settings.datasets_dir.iterdir()):
            if not d.is_dir():
                continue
            clips_sub = d / "clips"
            clip_files = [f for f in d.iterdir() if f.is_file() and f.suffix.lower() == ".mp4"]
            if clips_sub.exists() and clips_sub.is_dir():
                clip_files.extend(f for f in clips_sub.iterdir() if f.is_file() and f.suffix.lower() == ".mp4")
            img_files = [
                f for f in d.iterdir()
                if f.is_file() and f.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
            ]
            datasets.append(
                {
                    "name": d.name,
                    "image_count": len(img_files),
                    "clip_count": len(clip_files),
                }
            )
        loras = {
            d.name: [f.name for f in sorted(d.glob("*.safetensors"))]
            for d in sorted(self.settings.loras_dir.iterdir())
            if d.is_dir()
        }
        root_loras = [f.name for f in sorted(self.settings.loras_dir.glob("*.safetensors"))]
        if root_loras:
            loras["_root"] = root_loras
        lora_architectures: dict[str, str] = {}
        for folder, files in loras.items():
            for fname in files:
                fpath = (self.settings.loras_dir / fname) if folder == "_root" else (self.settings.loras_dir / folder / fname)
                arch = inspect_lora_architecture(fpath)
                rel_key = fname if folder == "_root" else f"{folder}/{fname}"
                lora_architectures[f"{folder}/{fname}"] = arch
                lora_architectures[rel_key] = arch
                lora_architectures[f"loras/{rel_key}"] = arch
        character_map: dict[str, dict[str, Any]] = {}
        for char_name, lora_files in loras.items():
            character_map[char_name] = {
                "name": char_name,
                "has_flux_lora": any(lora_architectures.get(f"{char_name}/{f}") == "flux" for f in lora_files),
                "has_wan22_lora": any(lora_architectures.get(f"{char_name}/{f}") == "wan22" for f in lora_files),
                "has_ltx23_lora": any(lora_architectures.get(f"{char_name}/{f}") == "ltx23" for f in lora_files),
                "lora_files": lora_files,
                "dataset_images": 0,
                "dataset_clips": 0,
            }
        for ds in datasets:
            cname = ds["name"]
            if cname in character_map:
                character_map[cname]["dataset_images"] = ds["image_count"]
                character_map[cname]["dataset_clips"] = ds["clip_count"]
            else:
                character_map[cname] = {
                    "name": cname,
                    "has_flux_lora": False,
                    "has_wan22_lora": False,
                    "has_ltx23_lora": False,
                    "lora_files": [],
                    "dataset_images": ds["image_count"],
                    "dataset_clips": ds["clip_count"],
                }
        characters = [character_map[k] for k in sorted(character_map)]
        workflows = [f.name for f in sorted(self.settings.resolved_workflows_dir().glob("*_pipeline.json"))]
        projects: list[dict[str, Any]] = []
        for pdir in sorted(self.settings.outputs_dir.iterdir()):
            if not pdir.is_dir():
                continue
            shots_root = pdir / "shots"
            shot_ids = [s.name for s in sorted(shots_root.iterdir()) if s.is_dir()] if shots_root.exists() else []
            has_bible = (pdir / "project.json").exists()
            projects.append({"project_name": pdir.name, "shots": shot_ids, "has_bible": has_bible})
        return {
            "data_dir": str(self.settings.resolved_data_dir()),
            "characters": characters,
            "datasets": datasets,
            "loras": loras,
            "lora_architectures": lora_architectures,
            "workflows": workflows,
            "projects": projects,
        }

    # --- Hugging Face character vault (references + LoRAs; storage only) ---

    async def push_character_vault(
        self,
        *,
        character: str,
        photos: str | None = None,
        videos: str | None = None,
        datasets: dict[str, str] | None = None,
        loras: dict[str, list[str]] | None = None,
        manifest: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Stage + push a character's references/datasets and LoRAs to their private HF repos."""
        from comfy_factory_mcp import hf_vault

        out: dict[str, Any] = {"character": character, "refs_repo": hf_vault.repo_ids(self.settings, character)[0]}
        if manifest:
            hf_vault.write_manifest(self.settings, character, manifest)
        if photos or videos or datasets:
            out["refs"] = hf_vault.push_refs(
                self.settings, character, photos=photos, videos=videos, datasets=datasets
            )
        for version, files in (loras or {}).items():
            out.setdefault("loras", []).append(
                hf_vault.push_lora(self.settings, character, version, files)
            )
        return out

    async def pull_character_vault(
        self, *, character: str, what: Literal["all", "refs", "lora"] = "all", dest: str | None = None
    ) -> dict[str, Any]:
        """Pull a character's references and/or LoRAs from HF into the local vault."""
        from comfy_factory_mcp import hf_vault

        out: dict[str, Any] = {"character": character}
        if what in ("all", "refs"):
            out["refs"] = hf_vault.pull_refs(self.settings, character, dest)
        if what in ("all", "lora"):
            out["lora"] = hf_vault.pull_lora(self.settings, character, dest)
        return out

    async def list_character_vault(self, *, character: str) -> dict[str, Any]:
        """List a character's HF vault repos (read token) + the local mirror summary."""
        from comfy_factory_mcp import hf_vault

        return hf_vault.list_vault(self.settings, character)

    async def start_lora_training(
        self,
        *,
        character_name: str,
        local_dataset_dir: str,
        trigger_word: str,
        train_flux: bool = True,
        train_wan22: bool = False,
        train_ltx23: bool = True,
        ltx23_steps: int = 1500,
    ) -> dict[str, Any]:
        touch_session_activity(self.settings)
        trainer = LoRATrainer(self.settings, tunnel=self._active_tunnel())
        record = await trainer.start_lora_training(
            character_name=character_name,
            local_dataset_dir=local_dataset_dir,
            trigger_word=trigger_word,
            train_flux=train_flux,
            train_wan22=train_wan22,
            train_ltx23=train_ltx23,
            ltx23_steps=ltx23_steps,
        )
        return record.model_dump()

    async def get_job_status(self, job_id: str, collect_if_complete: bool = False) -> dict[str, Any]:
        trainer = LoRATrainer(self.settings, tunnel=self._active_tunnel())
        record = await trainer.get_job_status(job_id)
        if collect_if_complete and record.status == "completed":
            record = await trainer.collect_job_artifacts(job_id)
        return record.model_dump()

    async def generate_shot_keyframes(self, **kwargs: Any) -> dict[str, Any]:
        touch_session_activity(self.settings)
        manifest = await self._director().generate_shot_keyframes(**kwargs)
        return {"status": "awaiting_keyframe_approval", "manifest": manifest.model_dump()}

    async def generate_scene_keyframes(self, **kwargs: Any) -> dict[str, Any]:
        manifests = await self._director().generate_scene_keyframes(**kwargs)
        return {
            "status": "scene_keyframes_ready",
            "count": len(manifests),
            "shot_ids": [m.shot_id for m in manifests],
        }

    async def generate_character_portrait(self, **kwargs: Any) -> dict[str, Any]:
        res = await self._director().generate_character_portrait(**kwargs)
        return {"status": "portrait_ready", **res}

    async def build_character_sheet(self, **kwargs: Any) -> dict[str, Any]:
        """Compile and (unless ``dry_run``) render a character's FLUX.3 reference sheet."""
        touch_session_activity(self.settings)
        return await self._director().build_character_sheet(**kwargs)

    async def import_or_init_story_bible(
        self,
        *,
        project_name: str,
        story_or_bible_path: str | None = None,
        raw_story_json: dict[str, Any] | str | None = None,
        title: str | None = None,
    ) -> dict[str, Any]:
        """Ingest a StudioMode project.json or raw Story JSON, resolve scene wardrobe/prop continuity, and stage the full storyboard."""
        source_dir: Path | None = None
        if story_or_bible_path:
            safe_src = resolve_safe_path(story_or_bible_path, self.settings, must_exist=True)
            source_dir = safe_src.parent
            payload = json.loads(safe_src.read_text(encoding="utf-8"))
        elif isinstance(raw_story_json, str):
            payload = json.loads(raw_story_json)
        elif isinstance(raw_story_json, dict):
            payload = raw_story_json
        else:
            # Re-sync existing project.json inside outputs/<project_name>/project.json
            existing_bible = self.settings.outputs_dir / project_name / "project.json"
            if not existing_bible.exists():
                raise ValueError(
                    "Provide story_or_bible_path or raw_story_json, or ensure outputs/<project>/project.json exists."
                )
            source_dir = existing_bible.parent
            payload = json.loads(existing_bible.read_text(encoding="utf-8"))

        if "scenes" in payload and "assets" in payload:
            bible = payload
            bible.setdefault("project", {})["id"] = project_name
            if title:
                bible["project"]["title"] = title
        else:
            bible = parse_raw_story_into_bible(payload, project_slug=project_name, title=title)

        staged = stage_bible_into_comfy_project(
            bible=bible,
            project_name=project_name,
            settings=self.settings,
            source_file_dir=source_dir,
        )
        return {"status": "bible_staged", **staged}

    async def regenerate_shot_keyframe(self, **kwargs: Any) -> dict[str, Any]:
        manifest = await self._director().regenerate_shot_keyframe(**kwargs)
        return {"status": "awaiting_keyframe_approval", "manifest": manifest.model_dump()}

    async def approve_and_render_video(self, **kwargs: Any) -> dict[str, Any]:
        touch_session_activity(self.settings)
        manifest = await self._director().approve_and_render_video(**kwargs)
        return {"status": "rendered", "manifest": manifest.model_dump()}

    async def render_shot(
        self,
        *,
        project_name: str,
        shot_id: str,
        character_name: str,
        start_prompt: str,
        end_prompt: str | None = None,
        negative_prompt: str = "blurry, deformed hands, extra fingers, plastic skin, watermark",
        duration_sec: float = 5.0,
        driving_video_path: str | None = None,
        audio_wav_path: str | None = None,
        lora_strength: float = 0.85,
        seed: int = 42,
        require_keyframe_approval: bool = True,
        use_fast_distill_lora: bool | None = None,
        last_frame_handoff_shot_id: str | None = None,
        engine: Literal["wan22", "ltx23", "ltx25"] | None = None,
        enable_flf2v_guides: bool | None = None,
        start_guide_strength: float = 1.0,
        end_guide_strength: float = 0.80,
        ic_lora_name: str | None = None,
        ic_lora_strength: float = 0.85,
    ) -> dict[str, Any]:
        touch_session_activity(self.settings)
        director = self._director()
        manifest = await director.generate_shot_keyframes(
            project_name=project_name,
            shot_id=shot_id,
            character_name=character_name,
            start_prompt=start_prompt,
            end_prompt=end_prompt,
            negative_prompt=negative_prompt,
            lora_strength=lora_strength,
            seed=seed,
            last_frame_handoff_shot_id=last_frame_handoff_shot_id,
        )
        if require_keyframe_approval:
            return {
                "status": "awaiting_keyframe_approval",
                "message": "Start/End keyframes ready for review in Director Studio before video render.",
                "manifest": manifest.model_dump(),
            }
        rendered = await director.approve_and_render_video(
            project_name=project_name,
            shot_id=shot_id,
            prompt=start_prompt,
            duration_sec=duration_sec,
            driving_video_path=driving_video_path,
            audio_wav_path=audio_wav_path,
            use_fast_distill_lora=use_fast_distill_lora,
            lora_strength=lora_strength,
            seed=seed,
            engine=engine,
            enable_flf2v_guides=enable_flf2v_guides,
            start_guide_strength=start_guide_strength,
            end_guide_strength=end_guide_strength,
            ic_lora_name=ic_lora_name,
            ic_lora_strength=ic_lora_strength,
        )
        return {"status": "rendered", "manifest": rendered.model_dump()}

    async def extract_and_repair_frame(self, **kwargs: Any) -> dict[str, Any]:
        touch_session_activity(self.settings)
        ckpt = await self._director().extract_and_repair_frame(**kwargs)
        return {"status": "frame_repaired", "checkpoint": ckpt.model_dump()}

    async def continue_from_repaired_frame(self, **kwargs: Any) -> dict[str, Any]:
        touch_session_activity(self.settings)
        branch = await self._director().continue_from_repaired_frame(**kwargs)
        return {"status": "branch_rendered", "branch": branch.model_dump()}

    async def export_or_compose_story(self, **kwargs: Any) -> dict[str, Any]:
        cut_path = await self._director().export_or_compose_story(**kwargs)
        return {"status": "exported", "master_cut_path": str(cut_path)}

    async def inspect_or_patch_node(
        self,
        workflow_name: str,
        node_id: str,
        input_key: str,
        new_value: Any,
        save_copy_name: str | None = None,
    ) -> dict[str, Any]:
        wf, _ = self.comfy.load_workflow_and_map(workflow_name)
        if node_id not in wf:
            raise KeyError(f"Node '{node_id}' not found in {workflow_name}")
        wf[node_id]["inputs"][input_key] = new_value
        saved_path: str | None = None
        if save_copy_name:
            target = resolve_safe_path(
                self.settings.resolved_workflows_dir() / f"{save_copy_name}.json",
                self.settings,
                allowed_roots=[self.settings.resolved_workflows_dir()],
            )
            target.write_text(json.dumps(wf, indent=2), encoding="utf-8")
            saved_path = str(target)
        return {"workflow_name": workflow_name, "node_id": node_id, "input_key": input_key, "saved_path": saved_path}

    async def pull_live_workflow(self, output_name: str) -> dict[str, Any]:
        safe_out = resolve_safe_path(
            self.settings.resolved_workflows_dir() / f"{output_name.removesuffix('.json')}.json",
            self.settings,
            allowed_roots=[self.settings.resolved_workflows_dir()],
        )
        written = await self.comfy.pull_live_workflow(safe_out)
        return {"saved_path": str(written)}

    # --- App-Only & Studio Helper Methods ---

    async def get_studio_state(
        self, project_name: str | None = None, shot_id: str | None = None
    ) -> dict[str, Any]:
        assets = await self.list_local_assets()
        status = await self.factory_status()
        projects = assets["projects"]
        active_project = project_name or (projects[0]["project_name"] if projects else None)
        active_shot: str | None = shot_id
        manifest_data: dict[str, Any] | None = None
        bible_summary: dict[str, Any] | None = None
        storyboard: list[dict[str, Any]] = []

        if active_project:
            pdir = self.settings.outputs_dir / active_project
            bible_path = pdir / "project.json"
            bible_shot_lookup: dict[str, dict[str, Any]] = {}
            if bible_path.exists():
                try:
                    raw_bible = json.loads(bible_path.read_text(encoding="utf-8"))
                    resolve_scene_continuity(raw_bible)
                    char_engine_by_id = {
                        c.get("id"): (c.get("casting", {}).get("nairobiwood", {}).get("video_engine") or None)
                        for c in raw_bible.get("assets", {}).get("characters", [])
                    }
                    for sc in raw_bible.get("scenes", []):
                        beats_list = sc.get("beats") or []
                        beats_by_id = {b.get("id"): b for b in beats_list if isinstance(b, dict) and b.get("id")}
                        for s_idx, sh in enumerate(sc.get("shots") or []):
                            sid = sh.get("id")
                            if not sid:
                                continue
                            vid = sh.get("video") or {}
                            spoken_parts: list[str] = []
                            for bid in sh.get("beat_ids") or []:
                                b = beats_by_id.get(bid)
                                if b and b.get("spoken_text"):
                                    spoken_parts.append(str(b["spoken_text"]).strip())
                            for cand in (sh.get("spoken_text"), sh.get("dialogue"), vid.get("spoken_text"), vid.get("dialogue")):
                                if cand and str(cand).strip() and str(cand).strip() not in spoken_parts:
                                    spoken_parts.append(str(cand).strip())
                            if not spoken_parts and not sh.get("beat_ids") and s_idx < len(beats_list):
                                fb_sp = beats_list[s_idx].get("spoken_text")
                                if fb_sp:
                                    spoken_parts.append(str(fb_sp).strip())
                            cue = str(vid.get("audio_cue") or sh.get("audio_cue") or "").strip()
                            bound_cids = (sh.get("bindings") or {}).get("character_ids") or sc.get("character_ids") or []
                            prim_engine = char_engine_by_id.get(bound_cids[0]) if bound_cids else None
                            bible_shot_lookup[sid] = {
                                "spoken_text": " / ".join(spoken_parts) if spoken_parts else None,
                                "audio_cue": cue,
                                "video_engine": prim_engine,
                            }
                    bible_summary = {
                        "title": raw_bible.get("project", {}).get("title") or active_project,
                        "logline": raw_bible.get("project", {}).get("logline") or "",
                        "workflow_stage": raw_bible.get("project", {}).get("workflow_stage") or "storyboarding",
                        "style_guide": raw_bible.get("style_guide", {}),
                        "characters": raw_bible.get("assets", {}).get("characters", []),
                        "props": raw_bible.get("assets", {}).get("props", []),
                        "scenes": [
                            {
                                "id": sc.get("id"),
                                "name": sc.get("name"),
                                "order": sc.get("order", idx),
                                "plot_summary": sc.get("plot_summary", ""),
                                "dop_direction": sc.get("dop_direction", {}),
                                "character_states": sc.get("character_states", []),
                                "shot_ids": [sh.get("id") for sh in sc.get("shots", [])],
                            }
                            for idx, sc in enumerate(raw_bible.get("scenes", []), start=1)
                        ],
                    }
                    # Merge bible characters into assets.characters so the UI dropdown always lists story characters
                    existing_cnames = {c["name"].lower() for c in assets["characters"]}
                    for bchar in bible_summary["characters"]:
                        cname = bchar.get("name") or bchar.get("id")
                        if cname and cname.lower() not in existing_cnames:
                            nw = bchar.get("casting", {}).get("nairobiwood", {})
                            assets["characters"].append(
                                {
                                    "name": cname,
                                    "char_id": bchar.get("id"),
                                    "mode": nw.get("mode", "kontext_portrait"),
                                    "master_portrait_path": bchar.get("casting", {}).get("master_portrait_path"),
                                    "has_flux_lora": False,
                                    "has_wan22_lora": False,
                                    "has_ltx23_lora": False,
                                    "lora_files": [],
                                    "dataset_images": len(bchar.get("casting", {}).get("user_reference_photos") or []),
                                }
                            )
                except Exception:  # noqa: BLE001
                    bible_summary = None

            matching = next((p for p in projects if p["project_name"] == active_project), None)
            shot_ids = matching["shots"] if matching else []
            # Order shot_ids according to story_manifest.json if available
            sm_path = pdir / "story_manifest.json"
            if sm_path.exists():
                try:
                    sm = json.loads(sm_path.read_text(encoding="utf-8"))
                    ordered = [s for s in sm.get("shot_order", []) if s in shot_ids]
                    remaining = [s for s in shot_ids if s not in ordered]
                    shot_ids = ordered + remaining
                except Exception:  # noqa: BLE001
                    pass

            def _backfill_from_bible(d: dict[str, Any]) -> dict[str, Any]:
                b_info = bible_shot_lookup.get(d.get("shot_id") or "")
                if not b_info:
                    return d
                if not d.get("spoken_text") and b_info.get("spoken_text"):
                    d["spoken_text"] = b_info["spoken_text"]
                if not d.get("audio_cue") and b_info.get("audio_cue"):
                    d["audio_cue"] = b_info["audio_cue"]
                if b_info.get("video_engine") in ("wan22", "ltx23", "ltx25"):
                    d["engine"] = b_info["video_engine"]
                return d

            for sid in shot_ids:
                mp = pdir / "shots" / sid / "shot.manifest.json"
                if mp.exists():
                    sm_obj = ShotManifest.model_validate_json(mp.read_text(encoding="utf-8"))
                    storyboard.append(_backfill_from_bible(sm_obj.model_dump()))

            if not active_shot and shot_ids:
                active_shot = shot_ids[0]
            if active_shot:
                m_path = pdir / "shots" / active_shot / "shot.manifest.json"
                if m_path.exists():
                    manifest_data = _backfill_from_bible(
                        ShotManifest.model_validate_json(m_path.read_text(encoding="utf-8")).model_dump()
                    )

        return {
            "factory": status,
            "active_session": load_active_session(self.settings),
            "studio_url": f"http://127.0.0.1:{self.settings.studio_http_port}",
            "assets": assets,
            "active_project": active_project,
            "active_shot": active_shot,
            "shot_manifest": manifest_data,
            "bible": bible_summary,
            "storyboard": storyboard,
        }

    def get_media_data_url(self, file_path: str, max_width: int = 1280) -> dict[str, Any]:
        safe = resolve_safe_path(file_path, self.settings, must_exist=True)
        mime, _ = mimetypes.guess_type(str(safe))
        if mime and mime.startswith("image/"):
            with Image.open(safe) as im:
                if im.width > max_width:
                    ratio = max_width / im.width
                    im = im.resize((max_width, max(1, round(im.height * ratio))))
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                encoded = base64.b64encode(buf.getvalue()).decode("ascii")
            return {"data_url": f"data:image/png;base64,{encoded}", "mime_type": "image/png", "path": str(safe)}
        raw = safe.read_bytes()
        encoded = base64.b64encode(raw).decode("ascii")
        resolved_mime = mime or "application/octet-stream"
        return {"data_url": f"data:{resolved_mime};base64,{encoded}", "mime_type": resolved_mime, "path": str(safe)}

    def extract_video_frame_data_url(self, video_path: str, frame_index: int) -> dict[str, Any]:
        safe_video = resolve_safe_path(video_path, self.settings, must_exist=True)
        info = probe_media_info(safe_video)
        total = int(info.get("frame_count") or 1)
        clamped = max(0, min(frame_index, total - 1))
        tmp_png = safe_video.parent / f".preview_f{clamped:04d}.png"
        extract_single_frame(safe_video, clamped, tmp_png)
        try:
            res = self.get_media_data_url(str(tmp_png))
        finally:
            tmp_png.unlink(missing_ok=True)
        res.update({"frame_index": clamped, "total_frames": total, "fps": info.get("fps", 24.0)})
        return res

    def save_painted_mask(
        self,
        *,
        project_name: str,
        shot_id: str,
        mask_data_url: str,
        label: str = "brush_mask",
    ) -> dict[str, str]:
        if "," not in mask_data_url:
            raise ValueError("Invalid data URL for mask PNG.")
        _, b64_part = mask_data_url.split(",", 1)
        raw_bytes = base64.b64decode(b64_part)
        sdir = self._director().shot_dir(project_name, shot_id)
        masks_dir = sdir / "masks"
        masks_dir.mkdir(parents=True, exist_ok=True)
        out_path = masks_dir / f"{label}_{uuid.uuid4().hex[:6]}.png"
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.convert("L").save(out_path, format="PNG")
        return {"mask_image_path": str(out_path)}
