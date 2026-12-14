"""Shot Director & Pause-and-Pivot Branch Manager (Start/End Keyframe Gate + 4k+1 Wan math)."""

from __future__ import annotations

import json
import math
import os
import shlex
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any, Literal

from comfy_factory_mcp.character_folder import scan_character_folder
from comfy_factory_mcp.character_sheet import plan_character_sheet
from comfy_factory_mcp.comfy_client import ComfyUIClient
from comfy_factory_mcp.config import FactorySettings, resolve_safe_path
from comfy_factory_mcp.image_normalize import normalize_character_folder

from comfy_factory_mcp.lora_compat import inspect_lora_architecture, validate_engine_lora_compatibility
from comfy_factory_mcp.models import (
    BranchCheckpoint,
    BranchRecord,
    KeyframeState,
    ShotManifest,
    StoryManifest,
    utc_now_iso,
)
from comfy_factory_mcp.prompt_expander import (
    ExpansionRequest,
    PromptEnhanceBackend,
    bible_context_fields,
    build_bible_context,
    expand_prompt,
)
from comfy_factory_mcp.qa_metrics import (
    FFMPEG_BIN,
    build_contact_strip,
    compute_seam_continuity_score,
    concat_prefix_and_tail,
    extract_single_frame,
    probe_media_info,
    slice_lossless_prefix,
    slice_lossless_tail,
)
from comfy_factory_mcp.ssh_tunnel import SSHTunnelManager
from comfy_factory_mcp.worker_roles import load_stages, resolve_workflow, role_for_stage, stage_by_id


def compute_wan_continuation_frames(remaining_frames: int) -> tuple[int, int]:
    """Compute Wan 2.2 4k+1 padded frame count and exact non-duplicate tail frames to keep.

    Example: remaining_frames=36 -> wan_frames=37 (4*9+1), after dropping duplicate index 0 we keep 36.
    """
    if remaining_frames <= 0:
        raise ValueError("remaining_frames must be >= 1")
    wan_frames = max(5, math.ceil(remaining_frames / 4) * 4 + 1)
    return wan_frames, remaining_frames


def compute_wan_shot_frames(duration_sec: float, fps: int = 24) -> int:
    """Compute a valid 4k+1 frame count for full-shot Wan 2.2 generation."""
    raw = max(5, round(duration_sec * fps))
    return max(5, math.ceil((raw - 1) / 4) * 4 + 1)


def compute_ltx_shot_frames(duration_sec: float, fps: int = 24) -> int:
    """Compute a valid 8k+1 frame count for LTX-2.3 joint AV generation."""
    raw = max(9, round(duration_sec * fps))
    return max(9, math.ceil((raw - 1) / 8) * 8 + 1)


MAX_SHOT_LENGTH_BUFFER_SEC = 30.0

# Which registry entry implements each keyframe implementation ("auto" = the registry default).
_KEYFRAME_STAGE_IDS = {"flux1": "keyframes", "flux3": "flux3-keyframes"}

# IC-LoRA union control: the control signal is an annotation IMAGE produced by a preprocessor, fed
# into LTXAddVideoICLoRAGuide (ComfyUI-LTXVideo, category Lightricks/IC-LoRA). Upstream renames these
# wrapper classes between releases, so the class is a parameter and is verified against the pod's
# /object_info (node_contract_status) before a render rather than trusted.
IC_LORA_PREPROCESSORS = {
    "depth": "DepthAnythingV2Preprocessor",
    "canny": "CannyEdgePreprocessor",
    "pose": "OpenposePreprocessor",
}


def resolve_render_duration(
    bible_duration_sec: float,
    buffer_sec: float,
    *,
    audio_duration_sec: float | None = None,
) -> float:
    """Return the duration to actually render: the bible length + the studio buffer.

    The bible duration is the length the shot is *cut* to; the render is deliberately longer so the
    editor can trim down to the beat instead of us re-rendering. A supplied voice track must fit
    inside the render, so it floors the result.
    """
    buffer = float(buffer_sec)
    if buffer < 0:
        raise ValueError(f"length_buffer_sec must be >= 0, got {buffer}.")
    if buffer > MAX_SHOT_LENGTH_BUFFER_SEC:
        raise ValueError(
            f"length_buffer_sec={buffer} is unreasonably large (max {MAX_SHOT_LENGTH_BUFFER_SEC} s)."
        )
    render = float(bible_duration_sec) + buffer
    if audio_duration_sec is not None and float(audio_duration_sec) > 0:
        render = max(render, float(audio_duration_sec))
    return render


# The short 3-step Stage-2 refine schedule is only valid with the distilled LoRA loaded.
STAGE2_SIGMAS_DISTILLED = "0.85, 0.7250, 0.4219, 0.0"


def compute_stage2_sigmas(steps: int, start_sigma: float = 0.85) -> str:
    """Build a Stage-2 refine sigma schedule (linear in sigma) for a full dev model.

    The template's 3-step Stage-2 schedule is only valid when the distilled LoRA makes a
    3-step denoise meaningful. On a full dev model the refine must run more steps from
    ``start_sigma``; this returns a comma-joined descending schedule ending in 0.0
    (e.g. steps=10, start=0.85 -> "0.8500, 0.7650, 0.6800, ... 0.0850, 0.0").
    """
    n = max(2, int(steps))
    sigmas = [round(start_sigma * (n - i) / n, 4) for i in range(n)]
    return ", ".join(f"{s:.4f}" for s in sigmas) + ", 0.0"


def resolve_stage2_schedule(
    mode: str = "distilled",
    steps: int | None = None,
    cfg: float | None = None,
    sigmas: str | None = None,
) -> tuple[str, float, bool]:
    """Resolve ``(sigmas_string, cfg, keep_stage2_distilled)`` for a Stage-2 refine mode.

    - ``distilled``  : node 42 (distilled LoRA) stays wired; 3-step schedule; CFG 1.0.
    - ``dev_refine`` : node 42 bypassed (full dev model); longer schedule from 0.85; CFG 2.0.
    - ``baseline``   : pre-fix behaviour (3-step schedule, dev model, CFG 1.0) for A/B.

    Explicit ``steps`` / ``cfg`` / ``sigmas`` override the per-mode defaults.
    """
    if mode == "dev_refine":
        return (sigmas or compute_stage2_sigmas(steps or 10, 0.85), (cfg if cfg is not None else 2.0), False)
    if mode == "baseline":
        return (sigmas or STAGE2_SIGMAS_DISTILLED, (cfg if cfg is not None else 1.0), False)
    return (sigmas or STAGE2_SIGMAS_DISTILLED, (cfg if cfg is not None else 1.0), True)


# Remote helper: download a character LoRA from a private HF repo INTO pod scratch.
HF_FETCH_LORA_SCRIPT = '''\
import os, shutil, sys
from huggingface_hub import hf_hub_download
repo, filename, dest = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(os.path.dirname(dest), exist_ok=True)
p = hf_hub_download(repo_id=repo, filename=filename, token=os.environ.get("HF_TOKEN") or None)
shutil.copyfile(p, dest)
print("OK", os.path.getsize(dest))
'''


class ShotDirector:
    """Orchestrates Start/End Keyframe review, Wan 2.2 MoE rendering, and Pause-and-Pivot."""
    def __init__(
        self,
        settings: FactorySettings,
        comfy: ComfyUIClient,
        tunnel: SSHTunnelManager | None = None,
        *,
        fleet: dict[str, tuple[ComfyUIClient, SSHTunnelManager | None]] | None = None,
    ) -> None:
        self.settings = settings
        self.comfy = comfy
        self.tunnel = tunnel
        # Optional multi-pod fleet: role -> (ComfyUI client, tunnel). Absent, the director is
        # single-pod and every stage routes to self.comfy/self.tunnel - exactly the pre-fleet
        # behaviour, so every existing caller is unchanged.
        self.fleet: dict[str, tuple[ComfyUIClient, SSHTunnelManager | None]] = dict(fleet or {})

    # --- Stage routing (registry -> workflow stem -> owning role -> that role's pod) ---------

    def stage_workflow(self, stage: str, engine: str | None = None, *, stage_id: str | None = None) -> str:
        """Resolve the workflow stem to run for a stage kind (+ optional engine).

        The registry (``workflows/_stages.json``) is the single source of truth for which
        pipeline implements a stage, so a rename or a role move never needs an edit here.
        ``stage_id`` selects a specific implementation by name (e.g. ``flux3-keyframes``) when a
        stage kind has more than one.
        """
        if stage_id is not None:
            return stage_by_id(stage_id).workflow
        return resolve_workflow(stage, engine)

    def role_for_workflow(self, workflow: str) -> str:
        """The worker role that owns a workflow stem."""
        for spec in load_stages().values():
            if spec.workflow == workflow:
                return spec.role
        raise KeyError(f"No stage registry entry owns workflow '{workflow}'.")

    def comfy_for_role(self, role: str) -> ComfyUIClient:
        """The ComfyUI client for a worker role (``self.comfy`` when single-pod)."""
        if not self.fleet:
            return self.comfy
        entry = self.fleet.get(role)
        if entry is None:
            raise RuntimeError(
                f"No pod for worker role '{role}'. Active roles: {sorted(self.fleet)}."
            )
        return entry[0]

    def tunnel_for_role(self, role: str) -> SSHTunnelManager:
        """The SSH tunnel for a worker role (``self.tunnel`` when single-pod)."""
        if not self.fleet:
            return self._ensure_cloud_ready()
        entry = self.fleet.get(role)
        if entry is None:
            raise RuntimeError(
                f"No pod for worker role '{role}'. Active roles: {sorted(self.fleet)}."
            )
        if entry[1] is None:
            raise RuntimeError(f"Worker role '{role}' has no tunnel; run factory_up for it.")
        return entry[1]

    def comfy_for(self, workflow: str) -> ComfyUIClient:
        """The ComfyUI client for the pod that owns ``workflow``."""
        return self.comfy_for_role(self.role_for_workflow(workflow))

    def tunnel_for(self, workflow: str) -> SSHTunnelManager:
        """The SSH tunnel for the pod that owns ``workflow``."""
        return self.tunnel_for_role(self.role_for_workflow(workflow))

    def role_for_lora_kind(self, kind: str, engine: str | None = None) -> str:
        """The worker role whose pod consumes a character LoRA of ``kind``.

        FLUX LoRAs are consumed by the keyframes role; Wan/LTX LoRAs by the video role for that
        engine. Uploading a LoRA to the wrong pod means the render silently proceeds without it.
        """
        if kind == "flux":
            return role_for_stage("keyframes")
        if kind == "wan22":
            return role_for_stage("video", "wan22")
        return role_for_stage("video", engine or "ltx25")

    def comfy_for_lora_kind(self, kind: str, engine: str | None = None) -> ComfyUIClient:
        """The ComfyUI client that should receive a character LoRA of ``kind``."""
        return self.comfy_for_role(self.role_for_lora_kind(kind, engine))

    # --- Optional structural control (IC-LoRA union control, node 301) ------------------------

    def resolve_ic_lora(self, engine: str | None = None) -> str | None:
        """Resolve the optional IC-LoRA (structural control) filename for an engine.

        Reads the active session's ``stage2_video_engine.optional_ic_lora``. Returns ``None`` when
        the session does not configure structural control for this engine - the default - in which
        case the workflow bypasses node 301 and the render is unchanged.
        """
        active_engine = engine or "ltx23"
        if active_engine not in ("ltx23", "ltx25"):
            return None
        from comfy_factory_mcp.studio_init import load_active_session

        session = load_active_session(self.settings) or {}
        cfg = (session.get("resolved_config") or {}).get("stage2_video_engine") or {}
        if str(cfg.get("engine") or active_engine) != active_engine:
            return None
        name = cfg.get("optional_ic_lora")
        return str(name).strip() if name and str(name).strip() else None

    def project_dir(self, project_name: str) -> Path:
        safe = resolve_safe_path(self.settings.outputs_dir / project_name, self.settings)
        safe.mkdir(parents=True, exist_ok=True)
        return safe

    def shot_dir(self, project_name: str, shot_id: str) -> Path:
        safe = self.project_dir(project_name) / "shots" / shot_id
        safe.mkdir(parents=True, exist_ok=True)
        return safe

    def load_shot_manifest(self, shot_dir: Path) -> ShotManifest:
        path = shot_dir / "shot.manifest.json"
        if not path.exists():
            raise FileNotFoundError(f"Shot manifest not found: {path}")
        return ShotManifest.model_validate_json(path.read_text(encoding="utf-8"))

    def save_shot_manifest(self, shot_dir: Path, manifest: ShotManifest) -> Path:
        manifest.updated_at = utc_now_iso()
        path = shot_dir / "shot.manifest.json"
        path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        return path

    def load_or_create_story_manifest(self, project_name: str) -> StoryManifest:
        pdir = self.project_dir(project_name)
        path = pdir / "story_manifest.json"
        if path.exists():
            return StoryManifest.model_validate_json(path.read_text(encoding="utf-8"))
        story = StoryManifest(project_name=project_name)
        path.write_text(story.model_dump_json(indent=2), encoding="utf-8")
        return story

    def save_story_manifest(self, story: StoryManifest) -> Path:
        story.updated_at = utc_now_iso()
        path = self.project_dir(story.project_name) / "story_manifest.json"
        path.write_text(story.model_dump_json(indent=2), encoding="utf-8")
        return path

    def _find_character_lora(self, character_name: str, kind: Literal["flux", "wan22", "ltx23"]) -> Path | None:
        char_dir = self.settings.loras_dir / character_name
        if not char_dir.exists():
            return None
        if kind == "flux":
            patterns = ["*flux*.safetensors"]
        elif kind == "ltx23":
            patterns = ["*ltx23*.safetensors", "*ltx*.safetensors"]
        else:
            patterns = ["*wan22*.safetensors", "*wan*.safetensors"]
        for pattern in patterns:
            matches = sorted(char_dir.glob(pattern))
            if matches:
                return matches[0]
        return None

    def _ensure_cloud_ready(self) -> SSHTunnelManager:
        if self.tunnel is None:
            raise RuntimeError("Cloud GPU factory is not active. Run factory_up first.")
        return self.tunnel

    def _hf_file_size(self, repo: str, filename: str) -> int | None:
        """Expected byte size of a file in an HF repo (cache verification); None if unknown."""
        try:
            from huggingface_hub import HfApi
        except ImportError:  # pragma: no cover
            return None
        try:
            info = HfApi(token=(self.settings.hf_token or "").strip() or None).repo_info(
                repo_id=repo, repo_type="model", files_metadata=True
            )
            for sib in info.siblings or []:
                if sib.rfilename == filename and sib.size is not None:
                    return int(sib.size)
        except Exception:  # noqa: BLE001
            return None
        return None

    async def _fetch_lora_from_hf(
        self,
        hf_ref: str,
        character_name: str,
        *,
        tunnel: SSHTunnelManager | None = None,
    ) -> str:
        """Download a character LoRA from a private HF repo ON THE POD and return its ComfyUI rel path.

        ``hf_ref`` is ``"<repo_id>|<filename>"``, e.g.
        ``"dfleston/nw-leinad-lora|loras/flux1-dev/D_Leston_flux.safetensors"``.
        The pod's read ``HF_TOKEN`` is staged to scratch for the download and removed afterwards.
        The download must land on the pod that will *consume* the LoRA, so ``tunnel`` is the
        consuming stage's tunnel; without one we fall back to the single-pod tunnel.
        """
        tunnel = tunnel or self._ensure_cloud_ready()
        if "|" not in hf_ref:
            raise ValueError(f"hf_lora must be '<repo_id>|<filename>', got {hf_ref!r}")
        repo, filename = (part.strip() for part in hf_ref.split("|", 1))
        name = filename.rsplit("/", 1)[-1]
        cache_subdir = f"session_cache/{character_name}"
        remote_file = f"/dev/shm/factory_scratch/active_loras/{cache_subdir}/{name}"
        expected = self._hf_file_size(repo, filename)
        probe = (
            await tunnel.run_remote(
                f"stat -c%s {shlex.quote(remote_file)} 2>/dev/null || echo 0"
            )
        ).strip()
        if expected is not None and probe == str(expected):
            return f"scratch/{cache_subdir}/{name}"
        if probe not in ("0", ""):
            # stale or truncated copy — drop it before re-downloading
            await tunnel.run_remote(f"rm -f {shlex.quote(remote_file)}")

        staging = "/dev/shm/factory_scratch/_hf_fetch"
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            (tdp / "hf_fetch_lora.py").write_text(HF_FETCH_LORA_SCRIPT, encoding="utf-8")
            token_file = tdp / ".hf_token"
            token_file.write_text((self.settings.hf_token or "").strip(), encoding="utf-8")
            os.chmod(token_file, 0o600)
            await tunnel.rsync_upload(tdp / "hf_fetch_lora.py", staging)
            await tunnel.rsync_upload(token_file, staging)
        cmd = (
            f"cd {shlex.quote(staging)} && export HF_TOKEN=$(cat .hf_token) && "
            "PY=/opt/venv/bin/python3; [ -x $PY ] || PY=python3; "
            f"$PY hf_fetch_lora.py {shlex.quote(repo)} {shlex.quote(filename)} {shlex.quote(remote_file)}; "
            "rc=$?; rm -f .hf_token; exit $rc"
        )
        out = await tunnel.run_remote(cmd)
        if "OK" not in out:
            raise RuntimeError(f"HF LoRA fetch failed for {hf_ref}: {out.strip()[:300]}")
        return f"scratch/{cache_subdir}/{name}"

    async def _upload_character_lora(
        self,
        character_name: str,
        kind: Literal["flux", "wan22", "ltx23"],
        scratch_tag: str,
        explicit_lora_path: str | None = None,
        hf_ref: str | None = None,
        tunnel: SSHTunnelManager | None = None,
    ) -> str:
        # The LoRA must land on the pod that will *consume* it. Callers pass that stage's tunnel;
        # without one we resolve it from the LoRA kind (flux -> keyframes, else the video role).
        pod = tunnel or self.tunnel_for_role(self.role_for_lora_kind(kind))
        if hf_ref:
            return await self._fetch_lora_from_hf(hf_ref, character_name, tunnel=pod)
        local_lora: Path | None = None
        if explicit_lora_path:
            cand = resolve_safe_path(explicit_lora_path, self.settings, must_exist=False)
            if cand.is_file():
                local_lora = cand
        if local_lora is None:
            local_lora = self._find_character_lora(character_name, kind)
        if local_lora is None:
            return f"scratch/{scratch_tag}/missing_{kind}.safetensors"
        if kind in ("wan22", "ltx23"):
            ok_compat, _arch, reason = validate_engine_lora_compatibility(kind, local_lora)
            if not ok_compat:
                raise ValueError(reason)
        elif kind == "flux":
            arch = inspect_lora_architecture(local_lora)
            if arch in ("ltx23", "wan22"):
                raise ValueError(
                    f"Incompatible FLUX keyframe LoRA '{local_lora.name}': detected '{arch}' weights."
                )
        cache_subdir = f"session_cache/{character_name}"
        remote_dir = f"/dev/shm/factory_scratch/active_loras/{cache_subdir}"
        remote_file = f"{remote_dir}/{local_lora.name}"
        if hasattr(pod, "run_remote"):
            expected_size = local_lora.stat().st_size
            check = await pod.run_remote(
                f"if [ \"$(stat -c%s '{remote_file}' 2>/dev/null || echo 0)\" = '{expected_size}' ]; then echo cached; fi"
            )
            if "cached" in check:
                return f"scratch/{cache_subdir}/{local_lora.name}"
        await pod.rsync_upload(local_lora, remote_dir)
        return f"scratch/{cache_subdir}/{local_lora.name}"

    async def _patch_flux3_keyframes(
        self,
        *,
        comfy: ComfyUIClient,
        workflow: dict[str, Any],
        node_map: dict[str, Any],
        anchor_local: Path | None,
        start_prompt: str,
        end_prompt: str | None,
        seed: int,
        width: int,
        height: int,
        scratch_tag: str,
        negative_prompt: str | None = None,
    ) -> dict[str, Any]:
        """Patch the FLUX.3 keyframe graph: reference, prompts, canvas, seeds.

        FLUX.3 takes identity from multi-reference input rather than a character LoRA, so the
        character reference is mandatory and the graph carries no LoRA node. The End Frame branch is
        dropped entirely when the shot has no End Frame; otherwise node 31 already references the
        generated Start Frame (node 20), which is the FLUX.3 equivalent of the FLUX.1 Kontext anchor.

        No layout boxes are set. `CreateBoundingBoxes` and `Flux3LayoutPrompt` are experimental,
        optional in every official template, and the box coordinate convention is still unconfirmed
        (flux3_ground_truth.md §5.1), so keyframes run on prose layout.
        """
        if anchor_local is None or not anchor_local.is_file():
            raise FileNotFoundError(
                "The FLUX.3 keyframe graph is reference-driven: a character reference image "
                "(master portrait or handoff frame) is required."
            )
        reference_rel = await comfy.upload_image(anchor_local, subfolder=f"scratch/{scratch_tag}")
        params: dict[str, Any] = {
            "character_ref_image": reference_rel,
            "start_prompt": start_prompt,
            "end_prompt": end_prompt or start_prompt,
            "width": width,
            "height": height,
            "steps": 16,
            "cfg": 1.0,
            "start_seed": seed,
            "end_seed": seed + 1,
            "start_prefix": f"scratch/{scratch_tag}/start_frame",
            "end_prefix": f"scratch/{scratch_tag}/end_frame",
        }
        if negative_prompt is not None:
            params["negative_prompt"] = negative_prompt
        patched = comfy.patch_workflow(
            workflow,
            node_map,
            params,
            # ModelSamplingFlux derives the timestep shift from the canvas and is a raw node rather
            # than a semantic param, so its size is set alongside node 17's.
            raw_overrides={("16", "width"): width, ("16", "height"): height},
        )
        if not end_prompt:
            for end_nid in ("30", "31", "32", "33", "34"):
                patched.pop(end_nid, None)
        return patched

    @staticmethod
    def _bypass_missing_flux_lora_keyframes(patched: dict[str, Any], lora_rel: str) -> None:
        """When a character has no FLUX LoRA, rewire CLIP/UNET directly and strip LoraLoader nodes 4 & 13."""
        if "missing_" not in lora_rel:
            return
        if "4" in patched:
            for nid in ("5", "7"):
                if nid in patched and patched[nid]["inputs"].get("clip") == ["4", 1]:
                    patched[nid]["inputs"]["clip"] = ["2", 0]
            if "9" in patched and patched["9"]["inputs"].get("model") == ["4", 0]:
                patched["9"]["inputs"]["model"] = ["1", 0]
            patched.pop("4", None)
        if "13" in patched:
            if "15" in patched and patched["15"]["inputs"].get("clip") == ["13", 1]:
                patched["15"]["inputs"]["clip"] = ["2", 0]
            if "18" in patched and patched["18"]["inputs"].get("model") == ["13", 0]:
                patched["18"]["inputs"]["model"] = ["12", 0]
            patched.pop("13", None)

    @staticmethod
    def _inject_kontext_start_anchor(
        patched: dict[str, Any], remote_anchor_rel: str, denoise: float = 0.72
    ) -> None:
        """Anchor full-frame rebuilds to an existing frame via LoadImage + VAEEncode (compatible with ComfyUI v0.3.26)."""
        patched["21"] = {
            "class_type": "LoadImage",
            "inputs": {"image": remote_anchor_rel},
        }
        patched["22"] = {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["21", 0], "vae": ["3", 0]},
        }
        if "9" in patched:
            patched["9"]["inputs"]["latent_image"] = ["22", 0]
            patched["9"]["inputs"]["denoise"] = denoise
        patched.pop("8", None)

    @staticmethod
    def _bypass_missing_flux_lora_repair(
        patched: dict[str, Any], lora_rel: str, repair_engine: Literal["kontext", "fill"]
    ) -> None:
        """When repairing a frame/keyframe for a non-LoRA character, bypass LoraLoader nodes 11 & 13."""
        if "missing_" not in lora_rel:
            return
        for nid in ("14", "15"):
            if nid in patched:
                patched[nid]["inputs"]["clip"] = ["8", 0]
        if "17" in patched:
            patched["17"]["inputs"]["model"] = ["12", 0] if repair_engine == "fill" else ["10", 0]
        patched.pop("11", None)
        patched.pop("13", None)

    @staticmethod
    def _bypass_lora_model_node(patched: dict[str, Any], node_id: str) -> None:
        """Bypass a LoraLoaderModelOnly node by rewiring downstream model inputs to its upstream model."""
        if node_id not in patched:
            return
        upstream_model = patched[node_id]["inputs"].get("model")
        if upstream_model is not None:
            for node in patched.values():
                inputs = node.get("inputs")
                if isinstance(inputs, dict):
                    for key, val in list(inputs.items()):
                        if val == [node_id, 0]:
                            inputs[key] = upstream_model
        patched.pop(node_id, None)

    @staticmethod
    def _summarize_workflow(patched: dict[str, Any]) -> dict[str, Any]:
        """Read the executed graph back into a compact, human-readable parameter map."""
        def inp(node_id: str, key: str) -> Any:
            return (patched.get(node_id, {}).get("inputs") or {}).get(key)

        classes = [n.get("class_type") for n in patched.values()]
        return {
            "node_count": len(patched),
            "unet": inp("1", "unet_name"),
            "clip": inp("4", "clip_name") or inp("4", "clip_name1"),
            "vae_video": inp("5", "vae_name"),
            "vae_audio": inp("6", "vae_name"),
            "frames": inp("14", "length"),
            "width_stage1": inp("14", "width"),
            "height_stage1": inp("14", "height"),
            "steps_stage1": inp("20", "steps"),
            "cfg_stage1": inp("21", "cfg"),
            "seed_stage1": inp("18", "noise_seed"),
            "distilled_lora": inp("2", "lora_name"),
            "character_lora": inp("3", "lora_name"),
            "ic_lora": inp("301", "lora_name"),
            "distilled_lora_stage2": inp("42", "lora_name"),
            "distilled_stage2_strength": inp("42", "strength_model"),
            "sigmas_stage2": inp("30", "sigmas"),
            "cfg_stage2": inp("31", "cfg"),
            "stage2_model": inp("31", "model"),
            "diagnostic_stage1": "52" in patched,
            "vram_unload_node": "950" in patched,
            "classes": sorted({c for c in classes if c}),
        }

    @staticmethod
    def _register_render(sdir: Path, params: dict[str, Any], graph: dict[str, Any]) -> None:
        """Test-phase: persist the exact parameters + executed graph next to the shot.

        Writes ``<shot>/workflow_executed.json`` (the graph) and appends a line to
        ``<shot>/render_log.jsonl`` (the parameters), so every run is inspectable.
        """
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "workflow_executed.json").write_text(
            json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        with (sdir / "render_log.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(params, ensure_ascii=False) + "\n")

    @staticmethod
    def _bypass_ltx_end_guides(patched: dict[str, Any]) -> None:
        """Remove Stage-1/Stage-2 End LTXVAddGuide nodes (40, 41) and End LoadImage (9) when single-frame."""
        remap = {"40": "17", "41": "26"}
        for node in patched.values():
            inputs = node.get("inputs")
            if isinstance(inputs, dict):
                for key, val in list(inputs.items()):
                    if isinstance(val, list) and len(val) == 2 and val[0] in remap:
                        inputs[key] = [remap[val[0]], val[1]]
        for nid in ("9", "40", "41"):
            patched.pop(nid, None)

    @staticmethod
    def _apply_ltx_ic_lora_guide(
        patched: dict[str, Any],
        *,
        control_rel: str,
        preprocessor_class: str,
        frame_idx: int = 0,
        strength: float = 1.0,
        latent_downscale_factor: float = 1.0,
    ) -> None:
        """Inject the IC-LoRA union-control branch into an LTX graph, in place.

        The branch is *injected*, never pre-wired: a pod that has no preprocessor pack must still run
        ordinary renders, so the three nodes exist only when a caller actually asks for structural
        control (the same failure mode that made the LatentSync subgraph a bug).

        Insertion point is between the last keyframe guide (node 40, the End-frame guide) and its
        consumers, because ``LTXAddVideoICLoRAGuide`` needs a 5D *video-only* latent and rewrites the
        conditioning it is handed:

            LoadImage(302) -> <preprocessor>(303) --.
            40.positive/negative/vae/latent --------+-> LTXAddVideoICLoRAGuide(304) -> consumers
        """
        patched["302"] = {
            "class_type": "LoadImage",
            "inputs": {"image": control_rel},
        }
        patched["303"] = {
            "class_type": preprocessor_class,
            "inputs": {"image": ["302", 0]},
        }
        patched["304"] = {
            "class_type": "LTXAddVideoICLoRAGuide",
            "inputs": {
                "positive": ["40", 0],
                "negative": ["40", 1],
                "vae": ["5", 0],
                "latent": ["40", 2],
                "image": ["303", 0],
                "frame_idx": frame_idx,
                "strength": strength,
                "latent_downscale_factor": latent_downscale_factor,
                "crop": "disabled",
                "use_tiled_encode": False,
                "tile_size": 256,
                "tile_frames": 64,
            },
        }
        # Rewire every consumer of node 40's conditioning/latent through the guide. The injected
        # nodes are skipped, or the guide would consume its own output.
        for nid, node in patched.items():
            if nid in ("302", "303", "304") or not isinstance(node, dict):
                continue
            inputs = node.get("inputs") or {}
            for key, value in list(inputs.items()):
                if isinstance(value, list) and len(value) == 2 and value[0] == "40":
                    slot = {0: 0, 1: 1, 2: 2}.get(value[1])
                    if slot is not None:
                        inputs[key] = ["304", slot]

    @staticmethod
    def _apply_ltx_lora_routing(
        patched: dict[str, Any],
        *,
        fast_distill: bool,
        has_ic_lora: bool,
        has_character_lora: bool,
        stage2_distilled: bool,
    ) -> None:
        """Wire the LTX LoRA graph for the chosen mode — the single source of truth.

        Node 2   = fast distill (Stage-1 8-step); bypassed whenever the run is not fast.
        Node 3   = character LoRA; bypassed when none is loaded.
        Node 301 = IC-LoRA; bypassed when none is supplied.
        Node 42  = Stage-2 refine distill; kept ONLY when ``stage2_distilled`` is on and the
                   run is not fast (fast already carries distilled through node 2 in the
                   shared chain, so keeping 42 there would double-apply).

        ``_bypass_lora_model_node`` rewires *every* consumer of a removed node (including
        node 42's own ``model`` input), so the traces hold: Hero -> Stage-1 ``301->3->1``,
        Stage-2 ``42->301->3->1``; Fast -> both stages ``2->1``.
        """
        if not has_ic_lora:
            ShotDirector._bypass_lora_model_node(patched, "301")
        if not has_character_lora:
            ShotDirector._bypass_lora_model_node(patched, "3")
        if not fast_distill:
            ShotDirector._bypass_lora_model_node(patched, "2")
        if fast_distill or not stage2_distilled:
            ShotDirector._bypass_lora_model_node(patched, "42")

    @staticmethod
    def _apply_diagnostic_nodes(patched: dict[str, Any], *, enabled: bool, scratch_tag: str) -> None:
        """Keep or remove the Stage-1 diagnostic decode branch (nodes 50/51/52).

        Node 52 is an *output* node, so it must be removed — not just 50/51 — when the
        diagnostic is off, or ComfyUI still executes the decode branch and writes a file.
        """
        if enabled:
            if "52" in patched:
                patched["52"]["inputs"]["filename_prefix"] = f"scratch/{scratch_tag}/stage1_preview"
            return
        for nid in ("50", "51", "52"):
            patched.pop(nid, None)

    @staticmethod
    def _append_render_log(sdir: Path, extra: dict[str, Any]) -> None:
        """Append an extra line to <shot>/render_log.jsonl (post-render diagnostics)."""
        with (sdir / "render_log.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(extra, ensure_ascii=False) + "\n")

    async def _capture_lora_warnings(self) -> list[str]:
        """Best-effort surface of ComfyUI's LoRA-load warnings after a render.

        On an int8/convrot transformer a bf16 LoRA can be silently ignored (the render
        proceeds with the LoRA doing nothing), which would make a LoRA A/B meaningless.
        We read ComfyUI's server log and keep any LoRA-related warning lines.
        """
        getter = getattr(self.comfy, "recent_log_text", None)
        if getter is None:
            return []
        try:
            text = await getter()
        except Exception:  # noqa: BLE001
            return []
        hits: list[str] = []
        for line in (text or "").splitlines():
            low = line.lower()
            if "lora" in low and any(
                tok in low
                for tok in ("not loaded", "not fully", "failed to load", "skipped", "ignored", "unexpected", "mismatch")
            ):
                hits.append(line.strip())
        return hits[:20]

    def _load_project_bible(self, project_name: str) -> dict[str, Any]:
        """Read the project bible (project.json) if present; {} when absent or unreadable."""
        path = self.project_dir(project_name) / "project.json"
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def _prompt_enhance_config(self) -> tuple[bool, PromptEnhanceBackend]:
        """Resolve (enabled, backend) from the active factory state, falling back to settings."""
        from comfy_factory_mcp.cloud_providers import load_active_factory_state

        state = load_active_factory_state(self.settings)
        if state is not None:
            return bool(state.prompt_enhance), state.prompt_enhance_backend
        return bool(self.settings.prompt_enhance), self.settings.prompt_enhance_backend

    async def _maybe_expand_prompt(
        self,
        *,
        manifest: ShotManifest,
        project: dict[str, Any],
        stage: Literal["keyframes", "video"],
        beat: str,
        target: str,
        mode: str,
        duration_sec: float | None = None,
        spoken_text: str | None = None,
        reference_images: list[str] | None = None,
    ) -> tuple[str, dict[str, Any] | None]:
        """Expand ``beat`` for one stage, returning ``(prompt, provenance)``.

        Enhancement is OFF by default: disabled, the beat is returned untouched with no provenance,
        so an unenhanced run is unchanged. Any backend failure degrades to the original beat (the
        expander never raises), with the reason kept in the provenance warnings.
        """
        enabled, backend = self._prompt_enhance_config()
        if not enabled:
            return beat, None
        request = ExpansionRequest(
            beat=beat,
            target=target,
            mode=mode,
            bible_context=build_bible_context(bible_context_fields(manifest, project)),
            duration_sec=duration_sec if duration_sec is not None else manifest.duration_sec,
            trigger_words=[c.trigger_word for c in (manifest.characters or []) if c.trigger_word],
            spoken_text=spoken_text,
            negative_prompt=manifest.negative_prompt,
            reference_images=list(reference_images or []),
            target_canvas=f"{manifest.keyframes.width}:{manifest.keyframes.height}",
        )
        result = await expand_prompt(
            request,
            enabled=True,
            backend=backend,
            settings=self.settings,
            comfy=self.comfy,
        )
        provenance = {
            "stage": stage,
            "source": result.source,
            "backend": result.backend,
            "template_id": result.template_id,
            "template_version": result.template_version,
            "model": result.model,
            "target": target,
            "mode": mode,
            "expanded_at": utc_now_iso(),
            "warnings": result.warnings,
        }
        return result.prompt, provenance


    async def generate_character_portrait(
        self,
        *,
        project_name: str,
        char_id: str,
        prompt: str | None = None,
        seed: int = 42,
        lora_strength: float = 0.85,
        width: int = 1280,
        height: int = 720,
    ) -> dict[str, Any]:
        """Generate or update a Master Character Portrait used to anchor character consistency across scenes."""
        pdir = self.project_dir(project_name)
        bible_path = pdir / "project.json"
        char_name = char_id.removeprefix("char_")
        appearance = ""
        wardrobe = ""
        if bible_path.exists():
            bible = json.loads(bible_path.read_text(encoding="utf-8"))
            for ch in bible.get("assets", {}).get("characters", []):
                if ch["id"] == char_id or ch.get("name", "").lower() == char_id.lower():
                    char_id = ch["id"]
                    char_name = ch.get("casting", {}).get("nairobiwood", {}).get("lora_name") or ch.get("name") or char_id
                    appearance = ch.get("appearance") or ""
                    wardrobe = ch.get("default_wardrobe") or appearance
                    break

        portrait_prompt = (
            prompt
            or f"Cinematic 35mm medium close-up master character portrait of {char_name}. {appearance}. Wardrobe: {wardrobe}. Neutral studio lighting, sharp focus on eyes and facial structure, Kodak Vision3 500T film grain."
        ).strip()

        cdir = pdir / "characters" / char_id
        cdir.mkdir(parents=True, exist_ok=True)
        master_local = cdir / "master_portrait.png"

        workflow_stem = self.stage_workflow("keyframes")
        comfy = self.comfy_for(workflow_stem)
        tunnel = self.tunnel_for(workflow_stem)
        scratch_tag = f"mp_{project_name}_{char_id}_{uuid.uuid4().hex[:6]}"
        remote_renders = f"/opt/ComfyUI/output/scratch/{scratch_tag}"

        try:
            lora_rel = await self._upload_character_lora(char_name, "flux", scratch_tag, tunnel=tunnel)
            workflow, node_map = comfy.load_workflow_and_map(workflow_stem)
            patched = comfy.patch_workflow(
                workflow,
                node_map,
                {
                    "character_flux_lora": lora_rel,
                    "character_flux_lora_end": lora_rel,
                    "lora_strength": lora_strength,
                    "lora_strength_clip": lora_strength,
                    "lora_strength_end": lora_strength,
                    "start_prompt": portrait_prompt,
                    "end_prompt": portrait_prompt,
                    "negative_prompt": "blurry, deformed hands, extra fingers, plastic skin, watermark",
                    "width": width,
                    "height": height,
                    "start_seed": seed,
                    "end_seed": seed + 1,
                    "start_prefix": f"scratch/{scratch_tag}/master_portrait",
                    "end_prefix": f"scratch/{scratch_tag}/unused_end",
                },
            )
            for end_nid in ("12", "13", "14", "15", "16", "17", "18", "19", "20", "901"):
                patched.pop(end_nid, None)
            self._bypass_missing_flux_lora_keyframes(patched, lora_rel)
            await comfy.queue_and_wait(patched)
            await comfy.free_vram()
            await tunnel.rsync_download(f"{remote_renders}/master_portrait*.png", master_local)
        finally:
            await tunnel.purge_remote(f"/dev/shm/factory_scratch/active_loras/{scratch_tag}")
            await tunnel.purge_remote(remote_renders)

        # Update project.json and all staged/existing shot manifests for this character
        if bible_path.exists():
            from comfy_factory_mcp.studio_bible import stage_bible_into_comfy_project

            bible = json.loads(bible_path.read_text(encoding="utf-8"))
            for ch in bible.get("assets", {}).get("characters", []):
                if ch["id"] == char_id:
                    ch.setdefault("casting", {})["master_portrait_path"] = str(master_local)
            stage_bible_into_comfy_project(bible, project_name, self.settings)

        return {
            "project_name": project_name,
            "char_id": char_id,
            "master_portrait_path": str(master_local),
            "prompt": portrait_prompt,
        }

    @staticmethod
    def _wire_sheet_references(patched: dict[str, Any], uploaded: list[str]) -> None:
        """Attach every uploaded reference to ``ReferenceMultiLatent``'s Autogrow.

        The template carries a single ``LoadImage`` (node 10) wired as ``images.image0``. References
        beyond the first are appended as new ``LoadImage`` nodes with the matching ``images.imageN``
        link, which is what an Autogrow expects. A fixed block in the template would mean dropping
        nodes *and* their links on every run, and a dangling link fails the whole prompt.

        The reference node is found by class rather than by id, so renumbering the graph cannot
        silently wire the references into the wrong node.
        """
        ref_node = next(
            (
                node_id
                for node_id, node in patched.items()
                if node.get("class_type") == "ReferenceMultiLatent"
            ),
            None,
        )
        if ref_node is None and uploaded:
            raise KeyError(
                "The character-sheet graph has no ReferenceMultiLatent node, so references cannot "
                "be attached. Re-check workflows/flux3_character_sheet_pipeline.json."
            )
        if not uploaded:
            # Text-only sheet: route the sampler straight at the CLIP encodes.
            ShotDirector._bypass_reference_block(patched, ref_node)
            return

        for index, name in enumerate(uploaded):
            node_id = str(10 + index)
            if index == 0:
                patched[node_id]["inputs"]["image"] = name
            else:
                patched[node_id] = {
                    "class_type": "LoadImage",
                    "inputs": {"image": name},
                    "_meta": {
                        "title": f"[{node_id}] Reference {index}",
                        "description": "Appended by ShotDirector for an extra reference image.",
                    },
                }
            patched[ref_node]["inputs"][f"images.image{index}"] = [node_id, 0]

    @staticmethod
    def _bypass_reference_block(patched: dict[str, Any], ref_node: str | None) -> None:
        """Feed the sampler straight from the CLIP encodes and drop the reference nodes.

        ``ReferenceMultiLatent`` appends reference latents to *both* conditionings, so a text-only
        sheet cannot just leave it without images - ComfyUI would reject the prompt. Repointing the
        sampler's positive/negative at the prompt nodes is what turns the same graph into a plain
        text-to-image render, keeping one graph for both cases.

        The consumer is found by its links rather than by id, and only the ``LoadImage`` nodes the
        reference block actually consumed are removed, so a graph that grows another image input keeps
        it.
        """
        if ref_node is None:
            return
        ref_inputs = patched.get(ref_node, {}).get("inputs") or {}
        positive = ref_inputs.get("positive")
        negative = ref_inputs.get("negative")
        if positive is None or negative is None:
            raise KeyError(
                "The reference node has no positive/negative conditioning to fall back to, so a "
                "text-only sheet cannot be built from this graph."
            )

        rewired = 0
        for node in patched.values():
            inputs = node.get("inputs") or {}
            if inputs.get("positive") == [ref_node, 0]:
                inputs["positive"] = positive
                rewired += 1
            if inputs.get("negative") == [ref_node, 1]:
                inputs["negative"] = negative
                rewired += 1
        if not rewired:
            raise KeyError(
                f"Nothing consumes node {ref_node}'s conditioning, so dropping the reference block "
                "would leave the sampler unwired. Re-check the character-sheet graph."
            )

        # Drop the references themselves: the node first, then the LoadImages only it consumed.
        consumed = [
            str(value[0])
            for key, value in ref_inputs.items()
            if key.startswith("images.image") and isinstance(value, list) and len(value) == 2
        ]
        del patched[ref_node]
        for node_id in consumed:
            if patched.get(node_id, {}).get("class_type") == "LoadImage":
                del patched[node_id]

    def _character_bible_text(self, project_name: str, char_id: str) -> dict[str, str]:
        """Read a character's display name, appearance and wardrobe from the project bible.

        Returns empty strings when there is no bible or no matching character, because a sheet built
        purely from a folder's images is legitimate.
        """
        bible_path = self.project_dir(project_name) / "project.json"
        if not bible_path.exists():
            return {}
        try:
            bible = json.loads(bible_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        for char in bible.get("assets", {}).get("characters", []):
            if char.get("id") == char_id or str(char.get("name", "")).lower() == char_id.lower():
                appearance = str(char.get("appearance") or "")
                return {
                    "char_id": str(char.get("id") or char_id),
                    "name": str(char.get("name") or ""),
                    "appearance": appearance,
                    "wardrobe": str(char.get("default_wardrobe") or appearance),
                }
        return {}

    async def build_character_sheet(
        self,
        *,
        project_name: str,
        char_id: str,
        layout: str = "standard",
        seed: int = 42,
        dry_run: bool = False,
        extra_notes: str = "",
        sheet_stage_id: str | None = None,
    ) -> dict[str, Any]:
        """Build (or preview) a character sheet with FLUX.3 Image Klein.

        The references come from ``characters/<char_id>/`` - either an explicit list in the folder's
        ``character.json`` sidecar or the ``face/``, ``body/`` and ``outfits/`` convention - and the
        identity text from the sidecar or the project bible. ``dry_run`` returns the compiled plan
        without touching a pod, which is the cheap way to check the prompt and the reference roles.
        """
        char_dir = self.project_dir(project_name) / "characters" / char_id
        # Handing over a reference folder is this workflow's job, so this is where an iPhone's HEIC
        # photos get normalized: the scanner only reads PNG/JPEG/WebP, and ComfyUI cannot decode HEIC
        # at all, so an unconverted folder would look empty and the sheet would come back text-only.
        converted = normalize_character_folder(char_dir)
        folder = scan_character_folder(char_dir, char_id=char_id)
        bible_text = self._character_bible_text(project_name, char_id)

        plan = plan_character_sheet(
            project_name=project_name,
            char_id=folder.char_id,
            character_name=folder.name or bible_text.get("name", "") or char_id,
            references=folder.references,
            appearance=folder.appearance or bible_text.get("appearance", ""),
            wardrobe=folder.wardrobe or bible_text.get("wardrobe", ""),
            extra_notes=extra_notes,
            layout=layout,
        )
        warnings = [*folder.warnings, *plan.warnings]

        if dry_run:
            return {
                "status": "character_sheet_planned",
                **plan.to_dict(),
                "converted_references": [str(path) for path in converted],
                "warnings": warnings,
            }

        if not plan.references:
            # A text-only sheet is legitimate - a generated cast has no photos yet - but it is a real
            # quality drop, so it is reported rather than silent. The compiler already wrote the
            # description-anchored variant of the prompt; the executor bypasses the reference block.
            warnings.append(
                f"No reference images for '{char_id}' under {char_dir}: the sheet is anchored by the "
                "written description alone and will drift more between panels. Add face/ and body/ "
                "images (or list them in character.json) to anchor it."
            )

        workflow_stem = self.stage_workflow("character_sheet", stage_id=sheet_stage_id)
        comfy = self.comfy_for(workflow_stem)
        tunnel = self.tunnel_for(workflow_stem)
        scratch_tag = f"cs_{project_name}_{char_id}_{uuid.uuid4().hex[:6]}"
        remote_renders = f"/opt/ComfyUI/output/scratch/{scratch_tag}"
        sheet_local = char_dir / "character_sheet.png"

        try:
            uploaded = [
                await comfy.upload_image(ref.path, subfolder=f"scratch/{scratch_tag}")
                for ref in plan.references
            ]
            workflow, node_map = comfy.load_workflow_and_map(workflow_stem)
            # `character_ref_image` targets the LoadImage the reference block consumes, so it is only
            # set when there is a reference: a text-only sheet bypasses that block entirely.
            patch_params: dict[str, Any] = {
                "sheet_prompt": plan.prompt,
                "negative_prompt": plan.negative_prompt,
                "width": plan.width,
                "height": plan.height,
                "seed": seed,
                "steps": 16,
                "cfg": 1.0,
                "output_prefix": f"scratch/{scratch_tag}/character_sheet",
            }
            if uploaded:
                patch_params["character_ref_image"] = uploaded[0]
            patched = comfy.patch_workflow(
                workflow,
                node_map,
                patch_params,
                # ModelSamplingFlux derives the timestep shift from the canvas and is a raw node
                # rather than a semantic param, so its size is set alongside node 26's.
                raw_overrides={("25", "width"): plan.width, ("25", "height"): plan.height},
            )
            self._wire_sheet_references(patched, uploaded)
            await comfy.queue_and_wait(patched)
            await comfy.free_vram()
            await tunnel.rsync_download(f"{remote_renders}/character_sheet*.png", sheet_local)
        finally:
            await tunnel.purge_remote(remote_renders)

        self._record_character_sheet(project_name, folder.char_id, sheet_local)

        return {
            "status": "character_sheet_ready",
            **plan.to_dict(),
            "seed": seed,
            "character_sheet_path": str(sheet_local),
            "converted_references": [str(path) for path in converted],
            "warnings": warnings,
        }

    def _record_character_sheet(self, project_name: str, char_id: str, sheet_local: Path) -> None:
        """Point the project bible at the new sheet, so the Studio and later stages can find it."""
        bible_path = self.project_dir(project_name) / "project.json"
        if not bible_path.exists():
            return
        try:
            bible = json.loads(bible_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        changed = False
        for char in bible.get("assets", {}).get("characters", []):
            if char.get("id") == char_id:
                char.setdefault("casting", {})["character_sheet_path"] = str(sheet_local)
                changed = True
        if not changed:
            return
        from comfy_factory_mcp.studio_bible import stage_bible_into_comfy_project

        stage_bible_into_comfy_project(bible, project_name, self.settings)

    async def generate_shot_keyframes(
        self,
        *,
        project_name: str,
        shot_id: str,
        character_name: str,
        start_prompt: str,
        end_prompt: str | None = None,
        negative_prompt: str = "blurry, deformed hands, extra fingers, plastic skin, watermark",
        lora_strength: float = 0.85,
        seed: int = 42,
        width: int = 1280,
        height: int = 720,
        last_frame_handoff_shot_id: str | None = None,
        keyframe_impl: Literal["auto", "flux1", "flux3"] = "auto",
    ) -> ShotManifest:
        """Generate Start Frame (and optional Kontext-anchored End Frame) for pre-render review.

        ``keyframe_impl`` selects which registered implementation runs: ``auto`` follows the
        registry's default for the keyframe stage (FLUX.1 today), ``flux1``/``flux3`` pin one
        explicitly. The FLUX.3 graph is reference-driven and needs a character reference image.
        """
        sdir = self.shot_dir(project_name, shot_id)
        kf_dir = sdir / "keyframes"
        kf_dir.mkdir(parents=True, exist_ok=True)
        start_local = kf_dir / "start_frame.png"
        end_local = kf_dir / "end_frame.png"

        existing_manifest: ShotManifest | None = None
        if (sdir / "shot.manifest.json").exists():
            existing_manifest = self.load_shot_manifest(sdir)

        anchor_local: Path | None = None
        if existing_manifest and existing_manifest.keyframes.reference_anchor_path:
            cand = Path(existing_manifest.keyframes.reference_anchor_path)
            if cand.exists():
                anchor_local = cand

        workflow_stem = self.stage_workflow("keyframes", stage_id=_KEYFRAME_STAGE_IDS.get(keyframe_impl))
        comfy = self.comfy_for(workflow_stem)
        tunnel = self.tunnel_for(workflow_stem)
        scratch_tag = f"kf_{project_name}_{shot_id}_{uuid.uuid4().hex[:6]}"
        remote_renders = f"/opt/ComfyUI/output/scratch/{scratch_tag}"

        try:
            if last_frame_handoff_shot_id:
                prev_dir = self.shot_dir(project_name, last_frame_handoff_shot_id)
                prev_manifest = self.load_shot_manifest(prev_dir)
                prev_master = Path(prev_manifest.master_video_path or prev_manifest.preview_video_path or "")
                info = probe_media_info(prev_master)
                last_idx = max(0, int(info["frame_count"]) - 1)
                extract_single_frame(prev_master, last_idx, start_local)

            hf_flux = (
                next((c.hf_flux_lora for c in existing_manifest.characters if c.hf_flux_lora), None)
                if existing_manifest is not None
                else None
            )
            lora_rel = await self._upload_character_lora(
                character_name, "flux", scratch_tag, hf_ref=hf_flux, tunnel=tunnel
            )
            # Optional prompt enhancement (OFF by default) for the keyframe stage: i2i when a
            # character/prop reference exists (the model sees it), otherwise t2i.
            bible_manifest = existing_manifest or ShotManifest(
                project_name=project_name,
                shot_id=shot_id,
                character_name=character_name,
                keyframes=KeyframeState(width=width, height=height, start_prompt=start_prompt),
            )
            project_bible = self._load_project_bible(project_name)
            kf_refs = [str(anchor_local)] if anchor_local and anchor_local.is_file() else None
            kf_mode = "i2i" if kf_refs else "t2i"
            start_prompt, keyframe_expansion = await self._maybe_expand_prompt(
                manifest=bible_manifest,
                project=project_bible,
                stage="keyframes",
                beat=start_prompt,
                target="flux",
                mode=kf_mode,
                reference_images=kf_refs,
            )
            if end_prompt:
                end_prompt, end_expansion = await self._maybe_expand_prompt(
                    manifest=bible_manifest,
                    project=project_bible,
                    stage="keyframes",
                    beat=end_prompt,
                    target="flux",
                    mode=kf_mode,
                    reference_images=kf_refs,
                )
                keyframe_expansion = keyframe_expansion or end_expansion
            workflow, node_map = comfy.load_workflow_and_map(workflow_stem)
            if workflow_stem == "flux3_keyframes":
                patched = await self._patch_flux3_keyframes(
                    comfy=comfy,
                    workflow=workflow,
                    node_map=node_map,
                    anchor_local=anchor_local,
                    start_prompt=start_prompt,
                    end_prompt=end_prompt,
                    seed=seed,
                    width=width,
                    height=height,
                    scratch_tag=scratch_tag,
                )
            else:
                patched = comfy.patch_workflow(
                    workflow,
                    node_map,
                    {
                        "character_flux_lora": lora_rel,
                        "character_flux_lora_end": lora_rel,
                        "lora_strength": lora_strength,
                        "lora_strength_clip": lora_strength,
                        "lora_strength_end": lora_strength,
                        "start_prompt": start_prompt,
                        "end_prompt": end_prompt or start_prompt,
                        "negative_prompt": negative_prompt,
                        "width": width,
                        "height": height,
                        "start_seed": seed,
                        "end_seed": seed + 1,
                        "start_prefix": f"scratch/{scratch_tag}/start_frame",
                        "end_prefix": f"scratch/{scratch_tag}/end_frame",
                    },
                )
                if not end_prompt:
                    for end_nid in ("12", "13", "14", "15", "16", "17", "18", "19", "20", "901"):
                        patched.pop(end_nid, None)
                self._bypass_missing_flux_lora_keyframes(patched, lora_rel)
                if (
                    "missing_" in lora_rel
                    and anchor_local is not None
                    and anchor_local.is_file()
                    and not last_frame_handoff_shot_id
                ):
                    anchor_rel = await comfy.upload_image(
                        anchor_local, subfolder=f"scratch/{scratch_tag}"
                    )
                    patched["1"]["inputs"]["unet_name"] = "flux1-kontext-dev-fp8.safetensors"
                    patched["1"]["inputs"]["weight_dtype"] = "default"
                    patched["21"] = {"class_type": "LoadImage", "inputs": {"image": anchor_rel}}
                    patched["22"] = {
                        "class_type": "VAEEncode",
                        "inputs": {"pixels": ["21", 0], "vae": ["3", 0]},
                    }
                    patched["23"] = {
                        "class_type": "ReferenceLatent",
                        "inputs": {"conditioning": ["5", 0], "latent": ["22", 0]},
                    }
                    if "6" in patched:
                        patched["6"]["inputs"]["conditioning"] = ["23", 0]
                        patched["6"]["inputs"]["guidance"] = 2.6
            await comfy.queue_and_wait(patched)
            await comfy.free_vram()

            if not last_frame_handoff_shot_id:
                await tunnel.rsync_download(f"{remote_renders}/start_frame*.png", start_local)
            if end_prompt:
                await tunnel.rsync_download(f"{remote_renders}/end_frame*.png", end_local)
            elif end_local.exists():
                end_local.unlink()
        finally:
            await tunnel.purge_remote(f"/dev/shm/factory_scratch/active_loras/{scratch_tag}")
            await tunnel.purge_remote(remote_renders)

        kf_state = KeyframeState(
            status="awaiting_approval",
            start_frame_path=str(start_local),
            end_frame_path=str(end_local) if end_prompt else None,
            has_end_frame=bool(end_prompt),
            approved=False,
            start_prompt=start_prompt,
            end_prompt=end_prompt,
            negative_prompt=negative_prompt,
            reference_anchor_path=str(anchor_local) if anchor_local else (existing_manifest.keyframes.reference_anchor_path if existing_manifest else None),
            seed=seed,
            lora_strength=lora_strength,
            width=width,
            height=height,
        )

        if existing_manifest is not None:
            manifest = existing_manifest
            manifest.character_name = character_name
            if not manifest.video_motion_prompt:
                manifest.prompt = start_prompt
            manifest.negative_prompt = negative_prompt
            manifest.keyframes = kf_state
        else:
            manifest = ShotManifest(
                project_name=project_name,
                shot_id=shot_id,
                character_name=character_name,
                prompt=start_prompt,
                negative_prompt=negative_prompt,
                keyframes=kf_state,
            )
        manifest.prompt_expansion = keyframe_expansion
        self.save_shot_manifest(sdir, manifest)

        story = self.load_or_create_story_manifest(project_name)
        if shot_id not in story.shot_order:
            story.shot_order.append(shot_id)
            self.save_story_manifest(story)
        return manifest

    async def regenerate_shot_keyframe(
        self,
        *,
        project_name: str,
        shot_id: str,
        which: Literal["start", "end"] = "start",
        prompt: str | None = None,
        edit_suggestion: str | None = None,
        mask_image_path: str | None = None,
        mask_target_text: str | None = None,
        repair_engine: Literal["kontext", "fill"] = "kontext",
        denoise: float = 0.65,
        seed: int | None = None,
    ) -> ShotManifest:
        """Re-roll, rebuild with editing suggestions (Kontext-anchored), or mask-inpaint a Start or End keyframe."""
        sdir = self.shot_dir(project_name, shot_id)
        manifest = self.load_shot_manifest(sdir)
        keyframes_stem = self.stage_workflow("keyframes")
        repair_stem = self.stage_workflow("repair")
        # Both stages are owned by the keyframes role today; each is resolved explicitly so a
        # future role move keeps the repair branch on the right pod.
        comfy = self.comfy_for(keyframes_stem)
        comfy_repair = self.comfy_for(repair_stem)
        tunnel = self.tunnel_for(keyframes_stem)
        scratch_tag = f"rkf_{project_name}_{shot_id}_{uuid.uuid4().hex[:6]}"
        remote_renders = f"/opt/ComfyUI/output/scratch/{scratch_tag}"

        target_path = Path(
            manifest.keyframes.start_frame_path if which == "start" else (manifest.keyframes.end_frame_path or sdir / "keyframes" / "end_frame.png")
        )
        new_seed = seed if seed is not None else manifest.keyframes.seed + (7 if which == "start" else 13)
        base_prompt = (
            manifest.keyframes.start_prompt if which == "start" else (manifest.keyframes.end_prompt or manifest.keyframes.start_prompt)
        )
        if edit_suggestion and edit_suggestion.strip():
            active_prompt = edit_suggestion.strip()
        elif prompt and prompt.strip():
            active_prompt = prompt.strip()
        else:
            active_prompt = base_prompt

        try:
            hf_flux = next((c.hf_flux_lora for c in manifest.characters if c.hf_flux_lora), None)
            lora_rel = await self._upload_character_lora(
                manifest.character_name, "flux", scratch_tag, hf_ref=hf_flux, tunnel=tunnel
            )
            if (mask_image_path or mask_target_text) and target_path.exists():
                await tunnel.rsync_upload(target_path, remote_renders)
                mask_rel = f"scratch/{scratch_tag}/unused_mask.png"
                if mask_image_path:
                    safe_mask = resolve_safe_path(mask_image_path, self.settings, must_exist=True)
                    await tunnel.rsync_upload(safe_mask, remote_renders)
                    mask_rel = f"scratch/{scratch_tag}/{safe_mask.name}"
                wf, nm = comfy_repair.load_workflow_and_map(repair_stem)
                capped_fill = min(0.50, manifest.keyframes.lora_strength)
                patched = comfy_repair.patch_workflow(
                    wf,
                    nm,
                    {
                        "frame_raw_image": f"scratch/{scratch_tag}/{target_path.name}",
                        "mask_override_image": mask_rel,
                        "mask_target_text": mask_target_text or "selected area",
                        "repair_prompt": active_prompt,
                        "character_flux_lora_kontext": lora_rel,
                        "character_flux_lora_fill": lora_rel,
                        "lora_strength_kontext": manifest.keyframes.lora_strength,
                        "lora_strength_fill": capped_fill,
                        "inpaint_denoise": denoise,
                        "seed": new_seed,
                        "output_prefix": f"scratch/{scratch_tag}/kf_{which}",
                    },
                )
                if repair_engine == "fill":
                    patched["14"]["inputs"]["clip"] = ["13", 1]
                    patched["15"]["inputs"]["clip"] = ["13", 1]
                    patched["16"]["inputs"]["positive"] = ["14", 0]
                    patched["17"]["inputs"]["model"] = ["13", 0]
                    for kontext_nid in ("10", "11"):
                        patched.pop(kontext_nid, None)
                else:
                    for fill_nid in ("12", "13"):
                        patched.pop(fill_nid, None)
                if mask_image_path:
                    # Use explicit brushed mask and skip Florence-2/SAM2 nodes
                    patched["7"]["inputs"]["mask"] = ["2", 0]
                    for auto_nid in ("3", "4", "5", "6"):
                        patched.pop(auto_nid, None)
                else:
                    patched.pop("2", None)
                self._bypass_missing_flux_lora_repair(patched, lora_rel, repair_engine)
                await comfy_repair.queue_and_wait(patched)
                await tunnel.rsync_download(f"{remote_renders}/kf_{which}*.png", target_path)
            else:
                wf, nm = comfy.load_workflow_and_map(keyframes_stem)
                patched = comfy.patch_workflow(
                    wf,
                    nm,
                    {
                        "character_flux_lora": lora_rel,
                        "character_flux_lora_end": lora_rel,
                        "lora_strength": manifest.keyframes.lora_strength,
                        "start_prompt": active_prompt if which == "start" else manifest.keyframes.start_prompt,
                        "end_prompt": active_prompt if which == "end" else (manifest.keyframes.end_prompt or active_prompt),
                        "negative_prompt": manifest.keyframes.negative_prompt,
                        "width": manifest.keyframes.width,
                        "height": manifest.keyframes.height,
                        "start_seed": new_seed if which == "start" else manifest.keyframes.seed,
                        "end_seed": new_seed if which == "end" else manifest.keyframes.seed + 1,
                        "start_prefix": f"scratch/{scratch_tag}/start_frame",
                        "end_prefix": f"scratch/{scratch_tag}/end_frame",
                    },
                )
                if which == "start" and not manifest.keyframes.has_end_frame:
                    for end_nid in ("12", "13", "14", "15", "16", "17", "18", "19", "20", "901"):
                        patched.pop(end_nid, None)

                # If editing suggestion is provided on an existing frame, anchor rebuild to the current frame via VAEEncode
                if edit_suggestion and target_path.exists() and which == "start":
                    await tunnel.rsync_upload(target_path, remote_renders)
                    self._inject_kontext_start_anchor(
                        patched, f"scratch/{scratch_tag}/{target_path.name}", denoise=denoise
                    )

                self._bypass_missing_flux_lora_keyframes(patched, lora_rel)
                await comfy.queue_and_wait(patched)
                file_glob = "start_frame*.png" if which == "start" else "end_frame*.png"
                await tunnel.rsync_download(f"{remote_renders}/{file_glob}", target_path)
        finally:
            await tunnel.purge_remote(f"/dev/shm/factory_scratch/active_loras/{scratch_tag}")
            await tunnel.purge_remote(remote_renders)

        if which == "start":
            if prompt and not edit_suggestion:
                manifest.keyframes.start_prompt = active_prompt
            manifest.keyframes.start_frame_path = str(target_path)
            manifest.keyframes.seed = new_seed
        else:
            if prompt and not edit_suggestion:
                manifest.keyframes.end_prompt = active_prompt
            manifest.keyframes.end_frame_path = str(target_path)
            manifest.keyframes.has_end_frame = True
        if edit_suggestion:
            manifest.keyframes.last_edit_suggestion = edit_suggestion
        manifest.keyframes.status = "awaiting_approval"
        manifest.keyframes.approved = False
        manifest.keyframes.updated_at = utc_now_iso()
        self.save_shot_manifest(sdir, manifest)
        return manifest

    async def generate_scene_keyframes(
        self,
        *,
        project_name: str,
        scene_id: str | None = None,
        shot_ids: list[str] | None = None,
        force: bool = False,
    ) -> list[ShotManifest]:
        """Generate first frames across a scene (or the whole storyboard), updating each shot manifest as it completes."""
        story = self.load_or_create_story_manifest(project_name)
        candidates = shot_ids or story.shot_order
        completed: list[ShotManifest] = []
        for sid in candidates:
            sdir = self.shot_dir(project_name, sid)
            if not (sdir / "shot.manifest.json").exists():
                continue
            manifest = self.load_shot_manifest(sdir)
            if scene_id and manifest.scene_id != scene_id:
                continue
            has_existing = bool(
                manifest.keyframes.start_frame_path and Path(manifest.keyframes.start_frame_path).exists()
            )
            if has_existing and not force:
                completed.append(manifest)
                continue
            updated = await self.generate_shot_keyframes(
                project_name=project_name,
                shot_id=sid,
                character_name=manifest.character_name,
                start_prompt=manifest.keyframes.start_prompt,
                end_prompt=manifest.keyframes.end_prompt if manifest.keyframes.has_end_frame else None,
                negative_prompt=manifest.keyframes.negative_prompt,
                lora_strength=manifest.keyframes.lora_strength,
                seed=manifest.keyframes.seed,
                width=manifest.keyframes.width,
                height=manifest.keyframes.height,
            )
            completed.append(updated)
        return completed

    async def approve_and_render_video(
        self,
        *,
        project_name: str,
        shot_id: str,
        prompt: str | None = None,
        spoken_text: str | None = None,
        audio_cue: str | None = None,
        duration_sec: float = 5.0,
        driving_video_path: str | None = None,
        audio_wav_path: str | None = None,
        use_fast_distill_lora: bool | None = None,
        lora_strength: float | None = None,
        seed: int | None = None,
        unload_models: bool = False,
        engine: Literal["wan22", "ltx23", "ltx25"] | None = None,
        enable_flf2v_guides: bool | None = None,
        start_guide_strength: float = 1.0,
        end_guide_strength: float = 0.80,
        ic_lora_name: str | None = None,
        ic_lora_strength: float = 0.85,
        ic_lora_control: Literal["depth", "canny", "pose"] = "depth",
        ic_lora_control_image: str | None = None,
        load_character_lora: bool = True,
        stage2_mode: Literal["distilled", "dev_refine", "baseline"] = "distilled",
        stage2_steps: int | None = None,
        stage2_cfg: float | None = None,
        stage2_sigmas: str | None = None,
        stage2_strength: float | None = None,
        diagnostic_stage1_decode: bool = False,
        length_buffer_sec: float | None = None,
    ) -> ShotManifest:
        """Approve Start/End keyframes, free temporary VRAM cache, and render Wan 2.2 or LTX-2.3 video.

        Set ``load_character_lora=False`` to render with no character LoRA (the character LoRA node is
        bypassed); used for zero-LoRA engine/container validation runs.

        LTX Stage-2 refine control (``stage2_mode``): ``distilled`` keeps the Stage-2 distilled LoRA
        wired (node 42) for the 3-step schedule; ``dev_refine`` bypasses it and lengthens the refine
        (~``stage2_steps`` from 0.85, CFG ~2); ``baseline`` reproduces the pre-fix behaviour for A/B.
        ``stage2_strength`` sweeps the Stage-2 distilled LoRA strength (default 0.6).
        ``diagnostic_stage1_decode`` keeps a default-off Stage-1 decode/preview branch (nodes 50/51/52)
        and downloads ``<shot>_stage1_preview.mp4`` beside the final.

        ``duration_sec`` is the BIBLE duration (the length the shot is cut to). The render is
        deliberately longer by ``length_buffer_sec`` (default ``settings.shot_length_buffer_sec``,
        +2 s) so the editor trims to the beat instead of a re-render; pass ``0`` for an exact-length
        render. A supplied ``audio_wav_path`` longer than the buffered duration wins.
        """
        sdir = self.shot_dir(project_name, shot_id)
        manifest = self.load_shot_manifest(sdir)
        active_engine: Literal["wan22", "ltx23", "ltx25"] = engine or manifest.engine or "ltx23"
        if not manifest.keyframes.start_frame_path or not Path(manifest.keyframes.start_frame_path).exists():
            raise FileNotFoundError("Start keyframe must exist before approving video render.")

        from comfy_factory_mcp.studio_init import load_active_session

        active_sess = load_active_session(self.settings)
        sess_s2 = (active_sess or {}).get("resolved_config", {}).get("stage2_video_engine", {})
        if use_fast_distill_lora is not None:
            resolved_fast_distill = use_fast_distill_lora
        elif "use_fast_distill_lora" in sess_s2 and active_engine == sess_s2.get("engine"):
            resolved_fast_distill = bool(sess_s2["use_fast_distill_lora"])
        else:
            # Hero 25-step dev (CFG=3.0) by default for LTX-2.3 / LTX-2.5; 4-step LightX2V fast mode for Wan 2.2
            resolved_fast_distill = False if active_engine in ("ltx23", "ltx25") else True

        workflow_stem = self.stage_workflow("video", active_engine)
        comfy = self.comfy_for(workflow_stem)
        tunnel = self.tunnel_for(workflow_stem)
        await comfy.free_vram(unload_models=unload_models, free_memory=True)

        # Optional structural control (node 301): an explicit ic_lora_name wins, otherwise the
        # active session's optional_ic_lora applies. None leaves the workflow's node 301 bypassed.
        active_ic_lora = ic_lora_name if ic_lora_name is not None else self.resolve_ic_lora(active_engine)
        if active_ic_lora:
            # Union control is only *real* control with a control video (depth/canny/pose) fed as an
            # IC-LoRA guide, which the workflow does not author yet. Record the caveat rather than
            # letting a LoRA-only run read as structural control.
            self._append_render_log(
                sdir,
                {
                    "structural_control": active_ic_lora,
                    "warning": (
                        "IC-LoRA applied without a control video: union control needs a "
                        "depth/canny/pose guide; expect a bias, not structural control."
                    ),
                },
            )

        # Bible intent vs render length. The shot is *cut* to the bible duration; the render is
        # deliberately longer by the studio buffer (+2 s by default) so the editor trims down to the
        # beat instead of us re-rendering. Applies to every shot, including FLF2V (the tail is
        # trimmed downstream). Pass length_buffer_sec=0 for an exact-length render.
        bible_duration = float(duration_sec)
        buffer_sec = (
            float(length_buffer_sec)
            if length_buffer_sec is not None
            else float(self.settings.shot_length_buffer_sec)
        )
        audio_duration: float | None = None
        if audio_wav_path:
            safe_wav = resolve_safe_path(audio_wav_path, self.settings, must_exist=True)
            wav_info = probe_media_info(safe_wav)
            audio_duration = float(wav_info["duration_sec"]) or None
        effective_duration = resolve_render_duration(
            bible_duration, buffer_sec, audio_duration_sec=audio_duration
        )

        wan_frames = compute_wan_shot_frames(effective_duration, fps=24)
        ltx_frames = compute_ltx_shot_frames(effective_duration, fps=24)
        active_seed = seed if seed is not None else manifest.keyframes.seed
        active_lora_strength = lora_strength if lora_strength is not None else manifest.keyframes.lora_strength
        motion_prompt = (
            prompt if prompt is not None else (manifest.video_motion_prompt or manifest.prompt or manifest.keyframes.start_prompt)
        ).strip()
        active_spoken = spoken_text.strip() if spoken_text is not None else (manifest.spoken_text or "").strip()
        active_cue = audio_cue.strip() if audio_cue is not None else (manifest.audio_cue or "").strip()
        active_prompt = motion_prompt
        trigger_word = next((c.trigger_word.strip() for c in manifest.characters if c.trigger_word.strip()), "")
        # Optional prompt enhancement (OFF by default). An expanded LTX caption already carries the
        # trigger word, the verbatim dialogue and the audio cue (the validator enforces it), so when
        # an expansion succeeds we must not append them again; a fallback keeps the original assembly.
        start_frame_local = manifest.keyframes.start_frame_path
        active_prompt, prompt_expansion = await self._maybe_expand_prompt(
            manifest=manifest,
            project=self._load_project_bible(project_name),
            stage="video",
            beat=motion_prompt,
            target=active_engine,
            mode="i2v",
            duration_sec=effective_duration,
            spoken_text=active_spoken or None,
            reference_images=(
                [start_frame_local]
                if start_frame_local and Path(start_frame_local).exists()
                else None
            ),
        )
        prompt_expanded = bool(prompt_expansion and prompt_expansion.get("source") == "expanded")
        if active_engine in ("ltx23", "ltx25") and not prompt_expanded:
            if trigger_word and trigger_word.lower() not in active_prompt.lower():
                active_prompt = f"{trigger_word}, {active_prompt}"
            if active_spoken and active_spoken.lower() not in active_prompt.lower():
                active_prompt = f'{active_prompt} Speaking clearly: "{active_spoken}"'
            if active_cue and active_cue.lower() not in active_prompt.lower():
                active_prompt = f"{active_prompt} ({active_cue})"

        # Stage-2 refine knobs (resolved here so they are always defined, LTX or not).
        stage2_sigmas_value, stage2_cfg_value, stage2_keep_distilled = resolve_stage2_schedule(
            stage2_mode, stage2_steps, stage2_cfg, stage2_sigmas
        )
        stage2_strength_value = stage2_strength if stage2_strength is not None else 0.6

        scratch_tag = f"vid_{project_name}_{shot_id}_{uuid.uuid4().hex[:6]}"
        remote_renders = f"/opt/ComfyUI/output/scratch/{scratch_tag}"

        master_local = sdir / f"{shot_id}_master.mkv"
        preview_local = sdir / f"{shot_id}_preview.mp4"
        strip_local = sdir / f"{shot_id}_contact_strip.png"
        last_frame_local = sdir / f"{shot_id}_last_frame.png"

        try:
            start_local = Path(manifest.keyframes.start_frame_path)
            start_rel = await comfy.upload_image(start_local, subfolder=f"scratch/{scratch_tag}")

            if active_engine in ("ltx23", "ltx25"):
                explicit_lora = next((c.ltx_lora_path for c in manifest.characters if c.ltx_lora_path), None)
                hf_ltx = next((c.hf_ltx_lora for c in manifest.characters if c.hf_ltx_lora), None)
                if load_character_lora:
                    lora_rel = await self._upload_character_lora(
                        manifest.character_name,
                        "ltx23",
                        scratch_tag,
                        explicit_lora_path=explicit_lora,
                        hf_ref=hf_ltx,
                        tunnel=tunnel,
                    )
                else:
                    lora_rel = f"scratch/{scratch_tag}/missing_ltx23.safetensors"
                has_end_frame = bool(
                    manifest.keyframes.end_frame_path and Path(manifest.keyframes.end_frame_path).exists()
                )
                use_flf2v = has_end_frame if enable_flf2v_guides is None else (enable_flf2v_guides and has_end_frame)
                end_rel = start_rel
                if use_flf2v and manifest.keyframes.end_frame_path:
                    end_rel = await comfy.upload_image(
                        Path(manifest.keyframes.end_frame_path),
                        subfolder=f"scratch/{scratch_tag}",
                    )

                steps_stage1 = 8 if resolved_fast_distill else 25
                cfg_stage1 = 1.0 if resolved_fast_distill else 3.0
                distilled_strength = 0.6 if resolved_fast_distill else 0.0
                wf, nm = comfy.load_workflow_and_map(workflow_stem)
                patched = comfy.patch_workflow(
                    wf,
                    nm,
                    {
                        "start_image": start_rel,
                        "end_image": end_rel,
                        "positive_prompt": active_prompt,
                        "negative_prompt": manifest.negative_prompt,
                        "character_ltx23_lora": lora_rel,
                        "lora_strength": active_lora_strength,
                        "ic_lora_name": active_ic_lora or "unused_ic.safetensors",
                        "ic_lora_strength": ic_lora_strength,
                        "distilled_lora_strength": distilled_strength,
                        "distilled_stage2_strength": stage2_strength_value,
                        "sigmas_stage2": stage2_sigmas_value,
                        "cfg_stage2": stage2_cfg_value,
                        "diag_stage1_preview_prefix": f"scratch/{scratch_tag}/stage1_preview",
                        "start_guide_strength_s1": start_guide_strength,
                        "start_guide_strength_s2": start_guide_strength,
                        "end_guide_strength_s1": end_guide_strength,
                        "end_guide_strength_s2": end_guide_strength,
                        "width_stage1": 640,
                        "height_stage1": 352,
                        "ltx_frames": ltx_frames,
                        "ltx_audio_frames": ltx_frames,
                        "steps_stage1": steps_stage1,
                        "cfg_stage1": cfg_stage1,
                        "seed_stage1": active_seed,
                        "seed_stage2": active_seed,
                        "width_out": manifest.keyframes.width,
                        "height_out": manifest.keyframes.height,
                        "lossless_prefix": f"scratch/{scratch_tag}/shot_master",
                        "preview_prefix": f"scratch/{scratch_tag}/shot_preview",
                    },
                )
                if not use_flf2v:
                    self._bypass_ltx_end_guides(patched)
                self._apply_ltx_lora_routing(
                    patched,
                    fast_distill=resolved_fast_distill,
                    has_ic_lora=bool(active_ic_lora),
                    has_character_lora=("missing_" not in lora_rel),
                    stage2_distilled=stage2_keep_distilled,
                )
                if active_ic_lora:
                    # The IC-LoRA needs a control *signal*, not just the LoRA weights: a depth/canny/
                    # pose annotation fed through LTXAddVideoICLoRAGuide. Injecting the branch here
                    # (rather than pre-wiring it) keeps the preprocessor class requirement off every
                    # ordinary render, which is the failure mode the LatentSync subgraph had.
                    control_source = ic_lora_control_image or manifest.keyframes.start_frame_path
                    if not control_source:
                        raise ValueError(
                            "IC-LoRA control needs a control source: pass ic_lora_control_image or "
                            "have a start keyframe."
                        )
                    control_local = resolve_safe_path(control_source, self.settings, must_exist=True)
                    control_rel = await comfy.upload_image(
                        control_local, subfolder=f"scratch/{scratch_tag}"
                    )
                    self._apply_ltx_ic_lora_guide(
                        patched,
                        control_rel=control_rel,
                        preprocessor_class=IC_LORA_PREPROCESSORS[ic_lora_control],
                        strength=ic_lora_strength,
                    )
                self._apply_diagnostic_nodes(
                    patched, enabled=diagnostic_stage1_decode, scratch_tag=scratch_tag
                )
            else:
                has_end_frame = bool(
                    manifest.keyframes.end_frame_path and Path(manifest.keyframes.end_frame_path).exists()
                )
                end_rel = start_rel
                if has_end_frame and manifest.keyframes.end_frame_path:
                    end_local = Path(manifest.keyframes.end_frame_path)
                    end_rel = await comfy.upload_image(end_local, subfolder=f"scratch/{scratch_tag}")

                driving_rel = f"scratch/{scratch_tag}/unused.mp4"
                fun_strength = 0.0
                if driving_video_path:
                    safe_drv = resolve_safe_path(driving_video_path, self.settings, must_exist=True)
                    await tunnel.rsync_upload(safe_drv, remote_renders)
                    driving_rel = f"scratch/{scratch_tag}/{safe_drv.name}"
                    fun_strength = 0.85

                explicit_wan_lora = next((c.ltx_lora_path for c in manifest.characters if c.ltx_lora_path), None)
                if load_character_lora:
                    lora_rel = await self._upload_character_lora(
                        manifest.character_name,
                        "wan22",
                        scratch_tag,
                        explicit_lora_path=explicit_wan_lora,
                        tunnel=tunnel,
                    )
                else:
                    lora_rel = f"scratch/{scratch_tag}/missing_wan22.safetensors"
                steps = 4 if resolved_fast_distill else 24
                handoff = 2 if resolved_fast_distill else 12
                lightx2v = 1.0 if resolved_fast_distill else 0.0
                cfg = 1.0 if resolved_fast_distill else 3.5

                wf, nm = comfy.load_workflow_and_map(workflow_stem)
                patched = comfy.patch_workflow(
                    wf,
                    nm,
                    {
                        "start_image": start_rel,
                        "end_image": end_rel,
                        "positive_prompt": active_prompt,
                        "negative_prompt": manifest.negative_prompt,
                        "character_wan22_lora": lora_rel,
                        "lora_strength": active_lora_strength,
                        "lightx2v_high_strength": lightx2v,
                        "lightx2v_low_strength": lightx2v,
                        "driving_video": driving_rel,
                        "fun_control_strength": fun_strength,
                        "width": manifest.keyframes.width,
                        "height": manifest.keyframes.height,
                        "wan_frames": wan_frames,
                        "seed_high": active_seed,
                        "seed_low": active_seed,
                        "steps_high": steps,
                        "steps_low": steps,
                        "handoff_step_high": handoff,
                        "handoff_step_low": handoff,
                        "cfg_high": cfg,
                        "cfg_low": cfg,
                        "lossless_prefix": f"scratch/{scratch_tag}/shot_master",
                        "preview_prefix": f"scratch/{scratch_tag}/shot_preview",
                    },
                )
                if "missing_" in lora_rel and "10" in patched and "11" in patched:
                    patched["11"]["inputs"]["model"] = patched["10"]["inputs"]["model"]
                    patched.pop("10", None)
                if not resolved_fast_distill:
                    if "9" in patched and "12" in patched:
                        patched["12"]["inputs"]["model"] = patched["9"]["inputs"]["model"]
                        patched.pop("9", None)
                    if "11" in patched and "13" in patched:
                        patched["13"]["inputs"]["model"] = patched["11"]["inputs"]["model"]
                        patched.pop("11", None)
                if not has_end_frame:
                    # Omit optional end_image when no End Frame exists so the clip evolves naturally forward
                    if "17" in patched:
                        patched["17"]["inputs"].pop("end_image", None)
                    patched.pop("2", None)
                if not driving_video_path:
                    if "19" in patched:
                        patched["19"]["inputs"]["positive"] = ["17", 0]
                        patched["19"]["inputs"]["negative"] = ["17", 1]
                    if "20" in patched:
                        patched["20"]["inputs"]["positive"] = ["17", 0]
                        patched["20"]["inputs"]["negative"] = ["17", 1]
                    for fun_nid in ("14", "15", "16", "18"):
                        patched.pop(fun_nid, None)

            # Test-phase registry: persist the exact workflow parameters + the executed graph
            # (also copied to the pod so it is inspectable from ComfyUI's Workflows list).
            render_params: dict[str, Any] = {
                "engine": active_engine,
                "render_run_id": scratch_tag,
                "submitted_at": utc_now_iso(),
                "project_name": project_name,
                "shot_id": shot_id,
                "duration_sec": effective_duration,
                "bible_duration_sec": bible_duration,
                "render_duration_sec": effective_duration,
                "shot_length_buffer_sec": buffer_sec,
                "fps": 24,
                "seed": active_seed,
                "lora_loaded": load_character_lora,
                "prompt": active_prompt,
                "prompt_expansion": prompt_expansion,
                "negative_prompt": manifest.negative_prompt,
                "spoken_text": active_spoken or None,
                "audio_cue": active_cue or None,
                "stage2_mode": stage2_mode if active_engine in ("ltx23", "ltx25") else None,
                "stage2_sigmas": stage2_sigmas_value if active_engine in ("ltx23", "ltx25") else None,
                "stage2_cfg": stage2_cfg_value if active_engine in ("ltx23", "ltx25") else None,
                "distilled_stage2_strength": (
                    stage2_strength_value if active_engine in ("ltx23", "ltx25") else None
                ),
                "stage2_distilled": stage2_keep_distilled if active_engine in ("ltx23", "ltx25") else None,
                "diagnostic_stage1_decode": diagnostic_stage1_decode,
                "ltx_frames": ltx_frames if active_engine in ("ltx23", "ltx25") else None,
                "structural_control": active_ic_lora or None,
                "graph": self._summarize_workflow(patched),
            }
            self._register_render(sdir, render_params, patched)
            manifest.render_params = render_params
            if hasattr(tunnel, "run_remote"):
                try:
                    import base64

                    remote_wf = f"/opt/ComfyUI/user/default/workflows/{scratch_tag}.json"
                    b64 = base64.b64encode(
                        json.dumps(patched, ensure_ascii=False).encode("utf-8")
                    ).decode("ascii")
                    await tunnel.run_remote(
                        f"mkdir -p /opt/ComfyUI/user/default/workflows && "
                        f"printf %s {b64} | base64 -d > {remote_wf}"
                    )
                except Exception:  # noqa: BLE001
                    pass
            await comfy.queue_and_wait(patched)
            if active_engine in ("ltx23", "ltx25") and hasattr(tunnel, "run_remote"):
                m_remote = (
                    await tunnel.run_remote(
                        f"f=$(ls -1 {remote_renders}/shot_master*-audio.mkv 2>/dev/null | head -n 1); "
                        f"[ -n \"$f\" ] && echo \"$f\" || ls -1 {remote_renders}/shot_master*.mkv | head -n 1"
                    )
                ).strip()
                p_remote = (
                    await tunnel.run_remote(
                        f"f=$(ls -1 {remote_renders}/shot_preview*-audio.mp4 2>/dev/null | head -n 1); "
                        f"[ -n \"$f\" ] && echo \"$f\" || ls -1 {remote_renders}/shot_preview*.mp4 | head -n 1"
                    )
                ).strip()
                await tunnel.rsync_download(m_remote or f"{remote_renders}/shot_master*.mkv", master_local)
                await tunnel.rsync_download(p_remote or f"{remote_renders}/shot_preview*.mp4", preview_local)
                if diagnostic_stage1_decode:
                    try:
                        await tunnel.rsync_download(
                            f"{remote_renders}/stage1_preview*.mp4",
                            sdir / f"{shot_id}_stage1_preview.mp4",
                        )
                    except Exception:  # noqa: BLE001
                        pass
            else:
                await tunnel.rsync_download(f"{remote_renders}/shot_master*.mkv", master_local)
                await tunnel.rsync_download(f"{remote_renders}/shot_preview*.mp4", preview_local)

            if active_engine in ("ltx23", "ltx25"):
                # A Stage-2 A/B is meaningless if a bf16 LoRA was silently ignored by the
                # int8/convrot transformer, so record any LoRA-load warning beside the shot.
                lora_warnings = await self._capture_lora_warnings()
                if lora_warnings:
                    self._append_render_log(
                        sdir,
                        {
                            "render_run_id": scratch_tag,
                            "stage": "lora_load_check",
                            "lora_warnings": lora_warnings,
                        },
                    )
        finally:
            await tunnel.purge_remote(f"/dev/shm/factory_scratch/active_loras/{scratch_tag}")
            await tunnel.purge_remote(remote_renders)

        # Register provenance FIRST (immediately after the render lands locally) so the engine,
        # run id and timestamp are recorded even if a later enrichment step is interrupted.
        manifest.keyframes.approved = True
        manifest.keyframes.status = "approved"
        manifest.engine = active_engine
        manifest.render_engine = active_engine
        manifest.render_run_id = scratch_tag
        manifest.rendered_at = utc_now_iso()
        manifest.prompt = active_prompt
        manifest.prompt_expansion = prompt_expansion
        manifest.video_motion_prompt = motion_prompt
        if spoken_text is not None:
            manifest.spoken_text = active_spoken or None
        if audio_cue is not None:
            manifest.audio_cue = active_cue
        manifest.master_video_path = str(master_local)
        manifest.preview_video_path = str(preview_local)
        # Bible intent is preserved; duration_sec is overwritten below with the probed master length.
        manifest.bible_duration_sec = bible_duration
        manifest.render_duration_sec = effective_duration
        manifest.duration_sec = effective_duration
        self.save_shot_manifest(sdir, manifest)

        # Then enrich with probed media info + contact strip + last frame, and persist again.
        info = probe_media_info(master_local)
        manifest.duration_sec = float(info["duration_sec"] or effective_duration)
        manifest.total_frames = int(
            info["frame_count"] or (ltx_frames if active_engine in ("ltx23", "ltx25") else wan_frames)
        )
        build_contact_strip(master_local, strip_local, num_samples=6)
        extract_single_frame(master_local, max(0, manifest.total_frames - 1), last_frame_local)
        manifest.contact_strip_path = str(strip_local)
        manifest.last_frame_path = str(last_frame_local)
        self.save_shot_manifest(sdir, manifest)
        return manifest

    async def extract_and_repair_frame(
        self,
        *,
        source_video_path: str,
        frame_index: int,
        character_name: str,
        repair_prompt: str,
        mask_target_text: str | None = None,
        mask_image_path: str | None = None,
        repair_engine: Literal["kontext", "fill"] = "kontext",
        inpaint_denoise: float = 0.65,
        project_name: str | None = None,
        shot_id: str | None = None,
    ) -> BranchCheckpoint:
        """Slice lossless prefix 0..K-1 locally, repair Frame K on RunPod, and compute seam score."""
        safe_video = resolve_safe_path(source_video_path, self.settings, must_exist=True)
        info = probe_media_info(safe_video)
        total_frames = int(info["frame_count"])
        fps = float(info["fps"] or 24.0)
        if not (0 < frame_index < total_frames):
            raise ValueError(f"frame_index={frame_index} must satisfy 0 < frame_index < {total_frames}.")

        ckpt_id = f"f{frame_index:04d}_checkpoint"
        if project_name and shot_id:
            ckpt_dir = self.shot_dir(project_name, shot_id) / "branches" / ckpt_id
        else:
            ckpt_dir = safe_video.parent / "branches" / ckpt_id
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        prefix_mkv = ckpt_dir / f"locked_prefix_0000_{frame_index - 1:04d}.mkv"
        seam_ref_png = ckpt_dir / f"frame_{frame_index - 1:04d}_seam_ref.png"
        raw_png = ckpt_dir / f"frame_{frame_index:04d}_raw.png"
        repaired_png = ckpt_dir / f"frame_{frame_index:04d}_repaired.png"

        slice_lossless_prefix(safe_video, frame_index, prefix_mkv)
        extract_single_frame(safe_video, frame_index - 1, seam_ref_png)
        extract_single_frame(safe_video, frame_index, raw_png)

        workflow_stem = self.stage_workflow("repair")
        comfy = self.comfy_for(workflow_stem)
        tunnel = self.tunnel_for(workflow_stem)
        scratch_tag = f"rep_{ckpt_id}_{uuid.uuid4().hex[:6]}"
        remote_renders = f"/opt/ComfyUI/output/scratch/{scratch_tag}"

        try:
            await tunnel.rsync_upload(raw_png, remote_renders)
            lora_rel = await self._upload_character_lora(character_name, "flux", scratch_tag, tunnel=tunnel)
            mask_rel = f"scratch/{scratch_tag}/unused_mask.png"
            if mask_image_path:
                safe_mask = resolve_safe_path(mask_image_path, self.settings, must_exist=True)
                await tunnel.rsync_upload(safe_mask, remote_renders)
                mask_rel = f"scratch/{scratch_tag}/{safe_mask.name}"

            wf, nm = comfy.load_workflow_and_map(workflow_stem)
            patched = comfy.patch_workflow(
                wf,
                nm,
                {
                    "frame_raw_image": f"scratch/{scratch_tag}/{raw_png.name}",
                    "mask_override_image": mask_rel,
                    "mask_target_text": mask_target_text or "subject face and hands",
                    "character_flux_lora_kontext": lora_rel,
                    "character_flux_lora_fill": lora_rel,
                    "lora_strength_kontext": 0.85,
                    "lora_strength_fill": 0.45,
                    "repair_prompt": repair_prompt,
                    "inpaint_denoise": inpaint_denoise,
                    "output_prefix": f"scratch/{scratch_tag}/frame_repaired",
                },
            )
            if mask_image_path:
                patched["7"]["inputs"]["mask"] = ["2", 0]
                for auto_nid in ("3", "4", "5", "6"):
                    patched.pop(auto_nid, None)
            else:
                patched.pop("2", None)
            if repair_engine == "fill":
                patched["14"]["inputs"]["clip"] = ["13", 1]
                patched["15"]["inputs"]["clip"] = ["13", 1]
                patched["17"]["inputs"]["model"] = ["13", 0]
                for kontext_nid in ("10", "11"):
                    patched.pop(kontext_nid, None)
            else:
                for fill_nid in ("12", "13"):
                    patched.pop(fill_nid, None)
            self._bypass_missing_flux_lora_repair(patched, lora_rel, repair_engine)
            await comfy.queue_and_wait(patched)
            await tunnel.rsync_download(f"{remote_renders}/frame_repaired*.png", repaired_png)
        finally:
            await tunnel.purge_remote(f"/dev/shm/factory_scratch/active_loras/{scratch_tag}")
            await tunnel.purge_remote(remote_renders)

        seam_score = compute_seam_continuity_score(seam_ref_png, repaired_png)
        checkpoint = BranchCheckpoint(
            checkpoint_id=ckpt_id,
            checkpoint_dir=str(ckpt_dir),
            source_video_path=str(safe_video),
            frame_index=frame_index,
            total_source_frames=total_frames,
            fps=fps,
            locked_prefix_path=str(prefix_mkv),
            seam_ref_frame_path=str(seam_ref_png),
            raw_frame_path=str(raw_png),
            repaired_frame_path=str(repaired_png),
            mask_path=mask_image_path,
            repair_engine=repair_engine,
            repair_prompt=repair_prompt,
            seam_continuity_score=seam_score,
        )
        (ckpt_dir / "checkpoint.json").write_text(checkpoint.model_dump_json(indent=2), encoding="utf-8")

        if project_name and shot_id:
            sdir = self.shot_dir(project_name, shot_id)
            if (sdir / "shot.manifest.json").exists():
                manifest = self.load_shot_manifest(sdir)
                manifest.checkpoints[ckpt_id] = checkpoint
                self.save_shot_manifest(sdir, manifest)

        return checkpoint

    def create_raw_frame_checkpoint(
        self,
        *,
        source_video_path: str,
        frame_index: int,
        project_name: str | None = None,
        shot_id: str | None = None,
    ) -> BranchCheckpoint:
        """Create a Pause-and-Pivot checkpoint directly at raw Frame K without running an inpaint repair."""
        safe_video = resolve_safe_path(source_video_path, self.settings, must_exist=True)
        info = probe_media_info(safe_video)
        total_frames = int(info["frame_count"])
        fps = float(info["fps"] or 24.0)
        if not (0 < frame_index < total_frames):
            raise ValueError(f"frame_index={frame_index} must satisfy 0 < frame_index < {total_frames}.")

        ckpt_id = f"f{frame_index:04d}_checkpoint"
        if project_name and shot_id:
            ckpt_dir = self.shot_dir(project_name, shot_id) / "branches" / ckpt_id
        else:
            ckpt_dir = safe_video.parent / "branches" / ckpt_id
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        prefix_mkv = ckpt_dir / f"locked_prefix_0000_{frame_index - 1:04d}.mkv"
        seam_ref_png = ckpt_dir / f"frame_{frame_index - 1:04d}_seam_ref.png"
        raw_png = ckpt_dir / f"frame_{frame_index:04d}_raw.png"

        slice_lossless_prefix(safe_video, frame_index, prefix_mkv)
        extract_single_frame(safe_video, frame_index - 1, seam_ref_png)
        extract_single_frame(safe_video, frame_index, raw_png)

        seam_score = compute_seam_continuity_score(seam_ref_png, raw_png)
        checkpoint = BranchCheckpoint(
            checkpoint_id=ckpt_id,
            checkpoint_dir=str(ckpt_dir),
            source_video_path=str(safe_video),
            frame_index=frame_index,
            total_source_frames=total_frames,
            fps=fps,
            locked_prefix_path=str(prefix_mkv),
            seam_ref_frame_path=str(seam_ref_png),
            raw_frame_path=str(raw_png),
            repaired_frame_path=str(raw_png),
            repair_engine="kontext",
            repair_prompt="Direct Frame K pivot (no inpaint)",
            seam_continuity_score=seam_score,
        )
        (ckpt_dir / "checkpoint.json").write_text(checkpoint.model_dump_json(indent=2), encoding="utf-8")

        if project_name and shot_id:
            sdir = self.shot_dir(project_name, shot_id)
            if (sdir / "shot.manifest.json").exists():
                manifest = self.load_shot_manifest(sdir)
                manifest.checkpoints[ckpt_id] = checkpoint
                self.save_shot_manifest(sdir, manifest)

        return checkpoint

    async def continue_from_repaired_frame(
        self,
        *,
        checkpoint_dir: str | None = None,
        character_name: str,
        mode: Literal["carry", "pivot"],
        continuation_prompt: str | None = None,
        audio_wav_path: str | None = None,
        end_keyframe_prompt: str | None = None,
        driving_video_path: str | None = None,
        target_total_frames: int | None = None,
        lora_strength: float = 0.85,
        seed: int = 42,
        project_name: str | None = None,
        shot_id: str | None = None,
        engine: Literal["wan22", "ltx23", "ltx25"] | None = None,
        frame_index: int | None = None,
        source_video_path: str | None = None,
        use_fast_distill_lora: bool = False,
    ) -> BranchRecord:
        """Continue forward from Frame K via Wan 2.2 (the continue stage) or LTX-2.3/2.5 (video).

        The LatentSync lip-sync bypass was removed (C2): it forced the Wan pod to carry a node pack
        it does not stage, and joint-audio engines now speak in the render itself. A supplied
        ``audio_wav_path`` is still honoured, as the audio track muxed onto the stitched branch.
        """
        shot_manifest: ShotManifest | None = None
        if project_name and shot_id:
            sdir = self.shot_dir(project_name, shot_id)
            if (sdir / "shot.manifest.json").exists():
                shot_manifest = self.load_shot_manifest(sdir)
        active_engine: Literal["wan22", "ltx23", "ltx25"] = engine or (shot_manifest.engine if shot_manifest else "ltx23")

        resolved_ckpt_dir = checkpoint_dir
        if frame_index is not None and (not resolved_ckpt_dir or f"f{frame_index:04d}_checkpoint" not in resolved_ckpt_dir):
            src_vid = source_video_path or (
                (shot_manifest.master_video_path or shot_manifest.preview_video_path) if shot_manifest else None
            )
            if not src_vid:
                raise ValueError("source_video_path or shot_manifest video is required for frame_index pivot.")
            created = self.create_raw_frame_checkpoint(
                source_video_path=src_vid,
                frame_index=frame_index,
                project_name=project_name,
                shot_id=shot_id,
            )
            resolved_ckpt_dir = created.checkpoint_dir

        if not resolved_ckpt_dir:
            raise ValueError("Either checkpoint_dir or frame_index must be provided.")
        ckpt_path = resolve_safe_path(resolved_ckpt_dir, self.settings, must_exist=True)
        ckpt_json = ckpt_path / "checkpoint.json"
        if not ckpt_json.exists():
            raise FileNotFoundError(f"checkpoint.json missing in {ckpt_path}")
        checkpoint = BranchCheckpoint.model_validate_json(ckpt_json.read_text(encoding="utf-8"))

        if mode == "pivot" and not continuation_prompt:
            raise ValueError("continuation_prompt is required when mode='pivot'.")

        continue_stem = self.stage_workflow("continue")
        ltx_stem = (
            self.stage_workflow("video", active_engine) if active_engine in ("ltx23", "ltx25") else None
        )
        # The Wan branches run the continue stage; the LTX branch runs the video stage on the
        # active engine. Resolve the continue pod as the default and rebind it in the LTX branch.
        comfy = self.comfy_for(continue_stem)
        tunnel = self.tunnel_for(continue_stem)
        await comfy.free_vram(unload_models=True, free_memory=True)

        desired_total = target_total_frames or checkpoint.total_source_frames
        remaining_frames = max(1, desired_total - checkpoint.frame_index)
        branch_id = f"{mode}_{uuid.uuid4().hex[:6]}"
        branch_master = ckpt_path / f"branch_{branch_id}_master.mkv"
        branch_preview = ckpt_path / f"branch_{branch_id}_preview.mp4"
        tail_local = ckpt_path / f".tail_{branch_id}.mkv"

        scratch_tag = f"cont_{branch_id}"
        remote_renders = f"/opt/ComfyUI/output/scratch/{scratch_tag}"
        wan_frames_req: int | None = None
        # A supplied voice track is muxed onto the stitched branch (no lip re-synthesis).
        safe_wav: Path | None = None
        if audio_wav_path:
            safe_wav = resolve_safe_path(audio_wav_path, self.settings, must_exist=True)

        try:
            if active_engine in ("ltx23", "ltx25"):
                comfy = self.comfy_for(ltx_stem)
                tunnel = self.tunnel_for(ltx_stem)
                ltx_frames_req = compute_ltx_shot_frames(remaining_frames / max(checkpoint.fps, 1.0), fps=int(checkpoint.fps or 24))
                wan_frames_req = ltx_frames_req
                repaired_local = Path(checkpoint.repaired_frame_path or checkpoint.raw_frame_path)
                start_rel = await comfy.upload_image(repaired_local, subfolder=f"scratch/{scratch_tag}")
                explicit_lora = (
                    next((c.ltx_lora_path for c in shot_manifest.characters if c.ltx_lora_path), None)
                    if shot_manifest
                    else None
                )
                lora_rel = await self._upload_character_lora(
                    character_name, "ltx23", scratch_tag, explicit_lora_path=explicit_lora, tunnel=tunnel
                )
                src_info = probe_media_info(Path(checkpoint.source_video_path))
                w_out = int(src_info.get("width") or 1280)
                h_out = int(src_info.get("height") or 720)
                pos_prompt = continuation_prompt or checkpoint.repair_prompt or "smooth natural motion"
                trigger_word = (
                    next((c.trigger_word.strip() for c in shot_manifest.characters if c.trigger_word.strip()), "")
                    if shot_manifest
                    else ""
                )
                if trigger_word and trigger_word.lower() not in pos_prompt.lower():
                    pos_prompt = f"{trigger_word}, {pos_prompt}"
                char_lora_strength = (
                    next((c.lora_strength for c in shot_manifest.characters), lora_strength)
                    if shot_manifest and shot_manifest.characters
                    else lora_strength
                )
                steps_stage1 = 8 if use_fast_distill_lora else 25
                cfg_stage1 = 1.0 if use_fast_distill_lora else 3.0
                distilled_strength = 0.6 if use_fast_distill_lora else 0.0
                wf, nm = comfy.load_workflow_and_map(ltx_stem)
                patched = comfy.patch_workflow(
                    wf,
                    nm,
                    {
                        "start_image": start_rel,
                        "end_image": start_rel,
                        "positive_prompt": pos_prompt,
                        "negative_prompt": shot_manifest.negative_prompt if shot_manifest else "blurry, artifacts, distorted",
                        "character_ltx23_lora": lora_rel,
                        "lora_strength": char_lora_strength,
                        "ic_lora_name": "unused_ic.safetensors",
                        "ic_lora_strength": 0.85,
                        "distilled_lora_strength": distilled_strength,
                        "start_guide_strength_s1": 1.0,
                        "start_guide_strength_s2": 1.0,
                        "end_guide_strength_s1": 0.8,
                        "end_guide_strength_s2": 0.8,
                        "width_stage1": 640,
                        "height_stage1": 352,
                        "ltx_frames": ltx_frames_req,
                        "ltx_audio_frames": ltx_frames_req,
                        "steps_stage1": steps_stage1,
                        "cfg_stage1": cfg_stage1,
                        "seed_stage1": seed,
                        "seed_stage2": seed,
                        "width_out": w_out,
                        "height_out": h_out,
                        "lossless_prefix": f"scratch/{scratch_tag}/branch_tail",
                        "preview_prefix": f"scratch/{scratch_tag}/branch_tail_prev",
                    },
                )
                self._bypass_ltx_end_guides(patched)
                self._apply_ltx_lora_routing(
                    patched,
                    fast_distill=use_fast_distill_lora,
                    has_ic_lora=False,
                    has_character_lora=("missing_" not in lora_rel),
                    stage2_distilled=True,
                )
                self._apply_diagnostic_nodes(patched, enabled=False, scratch_tag=scratch_tag)
                await comfy.queue_and_wait(patched)
                t_remote = ""
                if hasattr(tunnel, "run_remote"):
                    t_remote = (
                        await tunnel.run_remote(
                            f"f=$(ls -1 {remote_renders}/branch_tail*-audio.mkv 2>/dev/null | head -n 1); "
                            f"[ -n \"$f\" ] && echo \"$f\" || ls -1 {remote_renders}/branch_tail*.mkv | head -n 1"
                        )
                    ).strip()
                await tunnel.rsync_download(t_remote or f"{remote_renders}/branch_tail*.mkv", tail_local)
            else:
                wan_frames_req, keep_tail = compute_wan_continuation_frames(remaining_frames)
                repaired_local = Path(checkpoint.repaired_frame_path or checkpoint.raw_frame_path)
                await tunnel.rsync_upload(repaired_local, remote_renders)
                lora_rel = await self._upload_character_lora(character_name, "wan22", scratch_tag, tunnel=tunnel)
                wf, nm = comfy.load_workflow_and_map(continue_stem)
                patched = comfy.patch_workflow(
                    wf,
                    nm,
                    {
                        "repaired_start_image": f"scratch/{scratch_tag}/{repaired_local.name}",
                        "pivot_end_image": f"scratch/{scratch_tag}/{repaired_local.name}",
                        "continuation_prompt": continuation_prompt or checkpoint.repair_prompt or "smooth natural motion",
                        "character_wan22_lora": lora_rel,
                        "lora_strength": lora_strength,
                        "wan_frames": wan_frames_req,
                        "trim_remaining_frames": keep_tail,
                        "seed_high": seed,
                        "seed_low": seed,
                        "tail_lossless_prefix": f"scratch/{scratch_tag}/branch_tail",
                    },
                )
                if "missing_" in lora_rel and "9" in patched and "11" in patched:
                    patched["11"]["inputs"]["model"] = patched["9"]["inputs"]["model"]
                    patched.pop("9", None)
                await comfy.queue_and_wait(patched)
                await tunnel.rsync_download(f"{remote_renders}/branch_tail*.mkv", tail_local)
        finally:
            await tunnel.purge_remote(f"/dev/shm/factory_scratch/active_loras/{scratch_tag}")
            await tunnel.purge_remote(remote_renders)

        audio_offset = checkpoint.frame_index / max(checkpoint.fps, 1.0)
        concat_prefix_and_tail(
            Path(checkpoint.locked_prefix_path),
            tail_local,
            branch_master,
            branch_preview,
            audio_wav_path=safe_wav,
            audio_offset_sec=audio_offset,
        )
        tail_local.unlink(missing_ok=True)

        record = BranchRecord(
            branch_id=branch_id,
            mode=mode,
            continuation_prompt=continuation_prompt,
            end_keyframe_prompt=end_keyframe_prompt,
            audio_wav_path=audio_wav_path,
            driving_video_path=driving_video_path,
            branched_master_path=str(branch_master),
            branched_preview_path=str(branch_preview),
            wan_frames_requested=wan_frames_req,
            tail_frames_kept=remaining_frames,
            seed=seed,
        )
        checkpoint.branches.append(record)
        ckpt_json.write_text(checkpoint.model_dump_json(indent=2), encoding="utf-8")
        if project_name and shot_id:
            sdir = self.shot_dir(project_name, shot_id)
            if (sdir / "shot.manifest.json").exists():
                manifest = self.load_shot_manifest(sdir)
                manifest.checkpoints[checkpoint.checkpoint_id] = checkpoint
                self.save_shot_manifest(sdir, manifest)
        return record

    async def export_or_compose_story(
        self,
        *,
        project_name: str,
        shot_ids: list[str] | None = None,
        apply_rife: bool = True,
        target_fps: int = 48,
        add_mmaudio_prompt: str | None = None,
    ) -> Path:
        """Assemble project shots into a unified master cut, optionally applying RIFE + MMAudio."""
        story = self.load_or_create_story_manifest(project_name)
        chosen_ids = shot_ids or story.shot_order
        if not chosen_ids:
            raise ValueError(f"No shots found in project '{project_name}'.")

        inputs: list[Path] = []
        for sid in chosen_ids:
            manifest = self.load_shot_manifest(self.shot_dir(project_name, sid))
            candidate = Path(manifest.master_video_path or manifest.preview_video_path or "")
            if not candidate.exists():
                raise FileNotFoundError(f"Shot '{sid}' has no rendered video.")
            inputs.append(candidate)

        pdir = self.project_dir(project_name)
        concat_list = pdir / ".concat_shots.txt"
        raw_cut = pdir / f"{project_name}_raw_cut.mkv"
        final_cut = pdir / f"{project_name}_master_cut.mp4"

        concat_list.write_text(
            "\n".join(f"file '{p}'" for p in inputs) + "\n", encoding="utf-8"
        )
        from comfy_factory_mcp.qa_metrics import FFPROBE_BIN

        has_audio_all = all(
            bool(
                subprocess.run(
                    [FFPROBE_BIN, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(p)],
                    capture_output=True,
                    text=True,
                ).stdout.strip()
            )
            for p in inputs
        )
        try:
            cmd_concat = [FFMPEG_BIN, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c:v", "ffv1"]
            if has_audio_all:
                cmd_concat.extend(["-c:a", "pcm_s16le"])
            else:
                cmd_concat.append("-an")
            cmd_concat.append(str(raw_cut))
            subprocess.run(cmd_concat, check=True)
            post_stem = self.stage_workflow("post")
            has_post_pod = bool(self.fleet) or self.tunnel is not None
            if has_post_pod and (apply_rife or add_mmaudio_prompt):
                comfy_post = self.comfy_for(post_stem)
                tunnel_post = self.tunnel_for(post_stem)
                scratch_tag = f"exp_{project_name}_{uuid.uuid4().hex[:6]}"
                remote_renders = f"/opt/ComfyUI/output/scratch/{scratch_tag}"
                try:
                    info = probe_media_info(raw_cut)
                    await tunnel_post.rsync_upload(raw_cut, remote_renders)
                    wf, nm = comfy_post.load_workflow_and_map(post_stem)
                    patched = comfy_post.patch_workflow(
                        wf,
                        nm,
                        {
                            "master_video": f"scratch/{scratch_tag}/{raw_cut.name}",
                            "rife_multiplier": 2 if apply_rife else 1,
                            "mmaudio_duration": float(info["duration_sec"] or 5.0),
                            "mmaudio_prompt": add_mmaudio_prompt or "subtle cinematic room tone",
                            "export_fps": target_fps if apply_rife else int(info["fps"] or 24),
                            "export_prefix": f"scratch/{scratch_tag}/final_export",
                        },
                    )
                    await comfy_post.queue_and_wait(patched)
                    await tunnel_post.rsync_download(f"{remote_renders}/final_export*.mp4", final_cut)
                finally:
                    await tunnel_post.purge_remote(remote_renders)
            else:
                cmd_final = [FFMPEG_BIN, "-y", "-v", "error", "-i", str(raw_cut), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17"]
                if has_audio_all:
                    cmd_final.extend(["-c:a", "aac", "-b:a", "192k"])
                cmd_final.append(str(final_cut))
                subprocess.run(cmd_final, check=True)
        finally:
            concat_list.unlink(missing_ok=True)
            raw_cut.unlink(missing_ok=True)

        story.master_cut_path = str(final_cut)
        self.save_story_manifest(story)
        return final_cut
