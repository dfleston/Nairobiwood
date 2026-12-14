"""Deterministic Session Initialization Wizard (factory_init -> factory_up) and Pre-Flight Gates."""

from __future__ import annotations

import copy
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from comfy_factory_mcp.config import FactorySettings
from comfy_factory_mcp.lora_compat import inspect_lora_architecture, validate_engine_lora_compatibility
from comfy_factory_mcp.models import utc_now_iso
from comfy_factory_mcp.qa_metrics import probe_media_info
from comfy_factory_mcp.shot_director import compute_wan_shot_frames

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm"}

FORBIDDEN_FACIAL_DESCRIPTORS = (
    "sunglasses",
    "aviators",
    "eye color",
    "blue eyes",
    "brown eyes",
    "green eyes",
    "jawline",
    "cheekbones",
    "beard",
    "mustache",
    "freckles",
)

FALLBACK_SESSION_DEFAULTS: dict[str, Any] = {
    "version": "1.0.0",
    "studio_name": "Nairobiwood",
    "topologies": {
        "mixed_hybrid": {
            "label": "Mixed Hybrid (Mac Vault + 48GB Cloud GPU)",
            "local_vault_root": "~/ComfyFactory",
            "director_studio_url": "http://127.0.0.1:8190",
            "comfyui_url": "http://127.0.0.1:8188",
            "remote_scratch": "/dev/shm/factory_scratch",
            "remote_model_cache": "/workspace",
            "pull_and_purge": True,
            "min_vram_gb": 48,
            "recommended_gpus": ["NVIDIA L40S", "NVIDIA RTX 6000 Ada"],
        },
        "pure_cloud": {
            "label": "Pure Cloud (Remote Persistent Workspace)",
            "local_vault_root": "/workspace/ComfyFactory",
            "director_studio_url": "http://127.0.0.1:8190",
            "comfyui_url": "http://127.0.0.1:8188",
            "remote_scratch": "/workspace/scratch",
            "remote_model_cache": "/workspace",
            "pull_and_purge": False,
            "min_vram_gb": 48,
            "recommended_gpus": ["NVIDIA L40S", "NVIDIA RTX 6000 Ada"],
        },
        "offline_prep": {
            "label": "Offline / Zero-GPU Prep",
            "local_vault_root": "~/ComfyFactory",
            "director_studio_url": "http://127.0.0.1:8190",
            "comfyui_url": None,
            "remote_scratch": None,
            "remote_model_cache": None,
            "pull_and_purge": False,
            "min_vram_gb": 0,
            "recommended_gpus": [],
        },
    },
    "objectives": {
        "A1": {
            "mode": "inference",
            "name": "Hero Dialogue & Joint Audio-Video (Default)",
            "video_engine": "ltx23",
            "pipeline": "ltx23_video_from_keyframes",
            "keyframe_pipeline": "wan22_keyframes",
            "required_lora_stages": ["flux", "ltx23"],
            "use_fast_distill_lora": False,
            "steps": 25,
            "cfg": 3.0,
            "enable_flf2v_guides": False,
        },
        "A2_LTX": {
            "mode": "inference",
            "name": "Precision Blocking / Start+End Frame Lock (LTX-2.3 FLF2V)",
            "video_engine": "ltx23",
            "pipeline": "ltx23_video_from_keyframes",
            "keyframe_pipeline": "wan22_keyframes",
            "required_lora_stages": ["flux", "ltx23"],
            "use_fast_distill_lora": False,
            "steps": 25,
            "cfg": 3.0,
            "enable_flf2v_guides": True,
            "flf2v_start_strength": 1.0,
            "flf2v_end_strength": 0.8,
            "optional_ic_lora": "ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors",
        },
        "A1_LTX25": {
            "mode": "inference",
            "name": "Hero Dialogue & Joint Audio-Video (LTX-2.5)",
            "video_engine": "ltx25",
            "pipeline": "ltx25_video_from_keyframes",
            "keyframe_pipeline": "wan22_keyframes",
            "required_lora_stages": ["flux", "ltx23"],
            "use_fast_distill_lora": False,
            "steps": 25,
            "cfg": 3.0,
            "enable_flf2v_guides": False,
        },
        "A2_WAN": {
            "mode": "inference",
            "name": "Precision Blocking / Dual Keyframe & DWPose (Wan 2.2 MoE)",
            "video_engine": "wan22",
            "pipeline": "wan22_video_from_keyframes",
            "keyframe_pipeline": "wan22_keyframes",
            "required_lora_stages": ["flux", "wan22_low_noise"],
            "wan22_lora_pass_restriction": "low_noise_only_steps_12_to_24",
            "use_fast_distill_lora": False,
            "steps": 24,
            "cfg": 3.5,
            "enable_flf2v_guides": True,
        },
        "A3": {
            "mode": "inference",
            "name": "Fast Animatic / Camera Blocking (LTX-2.3 8-Step Distill)",
            "video_engine": "ltx23",
            "pipeline": "ltx23_video_from_keyframes",
            "keyframe_pipeline": "wan22_keyframes",
            "required_lora_stages": ["flux"],
            "use_fast_distill_lora": True,
            "steps": 8,
            "cfg": 1.0,
            "enable_flf2v_guides": False,
        },
        "A4": {
            "mode": "inference",
            "name": "Zero-LoRA Secondary Cast / Character Turnaround Board",
            "video_engine": "ltx23",
            "pipeline": "ltx23_character_board_pipeline",
            "keyframe_pipeline": "wan22_keyframes",
            "required_lora_stages": [],
            "solo_board_lora": "Best_FaceID_CharacterSheet_v1.0_LoRA.safetensors",
            "use_fast_distill_lora": False,
            "steps": 25,
            "cfg": 3.0,
            "enable_flf2v_guides": False,
        },
        "A5": {
            "mode": "inference",
            "name": "Pause-and-Pivot Frame Repair, Lip-Sync & Post-Export",
            "video_engine": "ltx23",
            "pipelines": ["wan22_frame_repair", "wan22_frame_continue", "wan22_post_export"],
            "required_lora_stages": ["flux"],
            "post_export_fps": 48,
            "rife_model": "RIFE 4.26",
            "foley_model": "MMAudio Large 44.1kHz v2",
        },
        "B1": {
            "mode": "training",
            "name": "Stage 1: Spatial Identity LoRA (FLUX.1-dev, Rank 16)",
            "base_model": "FLUX.1-dev",
            "trainer": "ai-toolkit",
            "rank": 16,
            "resolution_range": [512, 1024],
            "layer_offloading": True,
        },
        "B2": {
            "mode": "training",
            "name": "Stage 3: Joint Audio-Video LoRA (LTX-2.3 22B)",
            "base_model": "LTX-2.3-22B",
            "trainer": "ai-toolkit",
            "do_audio": True,
            "crop_resolution": [768, 1024],
            "layer_offloading": True,
        },
        "B3": {
            "mode": "training",
            "name": "Stage 2: Temporal Detail LoRA (Wan 2.2 Low-Noise Expert Only, Rank 32)",
            "base_model": "Wan-2.2-14B-I2V-LowNoise",
            "trainer": "ai-toolkit",
            "rank": 32,
            "expert_target": "low_noise_only",
            "layer_offloading": True,
        },
    },
    "guardrails": {
        "resolution": "1280x720",
        "fps": 24,
        "default_duration_sec": 5.0,
        "flux_lora_strength": 0.85,
        "kontext_repair_strength": 0.85,
        "fill_repair_lora_max_cap": 0.45,
        "ltx_vae_decode_dtype": "float32",
        "auto_free_vram_between_stages": True,
        "idle_shutdown_minutes": 30,
        "dataset_min_samples": 15,
        "dataset_max_samples": 30,
    },
}

_TOPOLOGY_ALIASES = {
    "1": "mixed_hybrid",
    "mixed_hybrid": "mixed_hybrid",
    "hybrid": "mixed_hybrid",
    "2": "pure_cloud",
    "pure_cloud": "pure_cloud",
    "cloud": "pure_cloud",
    "3": "offline_prep",
    "offline_prep": "offline_prep",
    "offline": "offline_prep",
}

_MODE_ALIASES = {
    "a": "inference",
    "inference": "inference",
    "b": "training",
    "training": "training",
    "train": "training",
    "c": "hybrid_train_test",
    "hybrid_train_test": "hybrid_train_test",
    "train+test": "hybrid_train_test",
    "train_test": "hybrid_train_test",
}

_OBJECTIVE_ALIASES = {
    "a1": "A1",
    "a2": "A2_LTX",
    "a2_ltx": "A2_LTX",
    "a2_wan": "A2_WAN",
    "a3": "A3",
    "a4": "A4",
    "a5": "A5",
    "b1": "B1",
    "b2": "B2",
    "b3": "B3",
}


def load_session_defaults(settings: FactorySettings) -> dict[str, Any]:
    """Load session_defaults.json from the Nairobiwood root, falling back to embedded defaults."""
    path = settings.session_defaults_path
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return copy.deepcopy(FALLBACK_SESSION_DEFAULTS)


def parse_session_shorthand(shorthand: str) -> dict[str, Any]:
    """Parse compact boot wizard shorthand (e.g. '1, A, A1, project=pilot, char=D_Leston, 5s')."""
    parsed: dict[str, Any] = {}
    if not shorthand or not shorthand.strip():
        return parsed

    tokens = [tok.strip() for tok in re.split(r"[,;]+", shorthand) if tok.strip()]
    for tok in tokens:
        if "=" in tok:
            raw_k, raw_v = tok.split("=", 1)
            k = raw_k.strip().lower()
            v = raw_v.strip().strip("\"'")
            if k in ("topology", "topo"):
                parsed["topology"] = _TOPOLOGY_ALIASES.get(v.lower(), v)
            elif k == "mode":
                parsed["mode"] = _MODE_ALIASES.get(v.lower(), v)
            elif k in ("objective", "obj"):
                parsed["objective"] = _OBJECTIVE_ALIASES.get(v.lower(), v.upper())
            elif k in ("project", "project_name", "proj"):
                parsed["project_name"] = v
            elif k in ("char", "character", "character_id"):
                parsed["character_id"] = v
            elif k in ("trigger", "trigger_word"):
                parsed["trigger_word"] = v
            elif k in ("res", "resolution"):
                parsed["resolution"] = v
            elif k in ("duration", "duration_sec", "dur"):
                parsed["duration_sec"] = float(v.lower().removesuffix("s"))
            elif k in ("idle", "idle_shutdown_minutes"):
                parsed["idle_shutdown_minutes"] = int(v)
            continue

        low = tok.lower()
        if low in _TOPOLOGY_ALIASES:
            parsed["topology"] = _TOPOLOGY_ALIASES[low]
        elif low in _MODE_ALIASES:
            parsed["mode"] = _MODE_ALIASES[low]
        elif low in _OBJECTIVE_ALIASES:
            parsed["objective"] = _OBJECTIVE_ALIASES[low]
        elif re.fullmatch(r"\d+(?:\.\d+)?s", low):
            parsed["duration_sec"] = float(low[:-1])
        elif re.fullmatch(r"\d+x\d+", low):
            parsed["resolution"] = low
    return parsed


def snap_ltx_frames(duration_sec: float, fps: int = 24) -> int:
    """Quantize duration to exact 8k + 1 frame count for LTX-2.3's 3D causal VAE."""
    raw_frames = max(9, round(duration_sec * fps))
    return 8 * max(1, round((raw_frames - 1) / 8)) + 1


def save_active_session(payload: dict[str, Any], settings: FactorySettings) -> Path:
    """Persist the active session config + idle activity timestamp (mode 0600)."""
    path = settings.active_session_path
    path.parent.mkdir(parents=True, exist_ok=True)
    record = copy.deepcopy(payload)
    now_epoch = time.time()
    record.setdefault("initialized_at", utc_now_iso())
    record["last_activity_at"] = utc_now_iso()
    record["last_activity_epoch"] = now_epoch
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    os.chmod(path, 0o600)
    return path


def load_active_session(settings: FactorySettings) -> dict[str, Any] | None:
    """Load persisted .active_session.json if present."""
    path = settings.active_session_path
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def touch_session_activity(settings: FactorySettings) -> None:
    """Update last_activity_epoch in .active_session.json when studio actions execute."""
    session = load_active_session(settings)
    if session is None:
        return
    session["last_activity_at"] = utc_now_iso()
    session["last_activity_epoch"] = time.time()
    path = settings.active_session_path
    path.write_text(json.dumps(session, indent=2), encoding="utf-8")
    os.chmod(path, 0o600)


def is_session_idle_expired(settings: FactorySettings, now_ts: float | None = None) -> bool:
    """Return True if an active cloud session has exceeded idle_shutdown_minutes."""
    session = load_active_session(settings)
    if session is None:
        return False
    cfg = session.get("resolved_config") or session
    sess_meta = cfg.get("session") or {}
    if sess_meta.get("topology") == "offline_prep":
        return False
    idle_mins = int(sess_meta.get("idle_shutdown_minutes") or 30)
    if idle_mins <= 0:
        return False
    last_epoch = float(session.get("last_activity_epoch") or 0.0)
    if last_epoch <= 0.0:
        return False
    current = time.time() if now_ts is None else now_ts
    return (current - last_epoch) >= idle_mins * 60.0


class SessionWizard:
    """Stateless-friendly 4-step Boot Wizard and Pre-Flight Validator backed by session_defaults.json."""

    def __init__(self, settings: FactorySettings) -> None:
        self.settings = settings
        self.defaults = load_session_defaults(settings)

    def _discover_local_choices(self) -> dict[str, Any]:
        projects: list[str] = []
        if self.settings.outputs_dir.exists():
            projects = [p.name for p in sorted(self.settings.outputs_dir.iterdir()) if p.is_dir()]
        chars: set[str] = set()
        if self.settings.datasets_dir.exists():
            chars.update(d.name for d in self.settings.datasets_dir.iterdir() if d.is_dir())
        if self.settings.loras_dir.exists():
            chars.update(d.name for d in self.settings.loras_dir.iterdir() if d.is_dir())
        return {"projects": projects, "characters": sorted(chars)}

    def _resolve_trigger_word(self, project_name: str | None, character_id: str | None) -> str:
        if character_id:
            manifest_path = self.settings.datasets_dir / character_id / "dataset_manifest.json"
            if manifest_path.exists():
                try:
                    data = json.loads(manifest_path.read_text(encoding="utf-8"))
                    tw = str(data.get("trigger_word") or "").strip()
                    if tw:
                        return tw
                except Exception:  # noqa: BLE001
                    pass
        if project_name:
            bible_path = self.settings.outputs_dir / project_name / "project.json"
            if bible_path.exists():
                try:
                    bible = json.loads(bible_path.read_text(encoding="utf-8"))
                    for ch in bible.get("assets", {}).get("characters", []):
                        cname = str(ch.get("name") or "")
                        cid = str(ch.get("id") or "")
                        nw = ch.get("casting", {}).get("nairobiwood", {})
                        lora_name = str(nw.get("lora_name") or "")
                        if character_id and character_id.lower() in (cname.lower(), cid.lower(), lora_name.lower()):
                            tw = str(nw.get("trigger_word") or "").strip()
                            if tw:
                                return tw
                except Exception:  # noqa: BLE001
                    pass
        return ""

    @staticmethod
    def _build_wizard_prompt_markdown(
        local_choices: dict[str, Any],
        duration_sec: float,
        quantized_frames: int,
    ) -> str:
        proj_hint = ", ".join(local_choices["projects"][:5]) or "pilot"
        char_hint = ", ".join(local_choices["characters"][:5]) or "D_Leston"
        return (
            "**Nairobiwood Studio Boot**\n"
            "1. **Topology:** `[1] Mixed Hybrid (Mac Vault + 48GB L40S)` | `[2] Pure Cloud` | `[3] Offline Prep`\n"
            "2. **Mode:** `[A] Inference` | `[B] Train LoRA` | `[C] Train + Test`\n"
            "3. **Objective:** `[A1] LTX-2.3 Hero Dialogue (25-step Dev)` | `[A1_LTX25] LTX-2.5 Hero Dialogue` | "
            "`[A2_LTX] LTX-2.3 Start+End Frame Lock` | "
            "`[A2_WAN] Wan 2.2 Start+End Frame Lock` | `[A3] LTX-2.3 Fast Blocking (8-step)` | "
            "`[A4] Zero-LoRA Cast` | `[A5] Repair / Post-Export` | `[B1] FLUX` | `[B2] LTX-2.3 AV` | `[B3] Wan 2.2 Low-Noise`\n"
            f"4. **Globals:** Project (`{proj_hint}`) | Character (`{char_hint}`) | "
            f"Duration = `{duration_sec:g}s ({quantized_frames}f)` | Defaults = `Locked (FLUX 0.85, Fill <=0.45, VAE float32)`\n\n"
            '*Reply in shorthand (e.g., `"1, A, A1, project=pilot, char=D_Leston, 5s"`) to validate & launch.*'
        )

    def _run_lora_compat_check(
        self,
        *,
        mode: str,
        objective_id: str,
        obj_spec: dict[str, Any],
        character_id: str | None,
        allow_zero_lora_fallback: bool,
        overrides: dict[str, Any],
    ) -> dict[str, Any]:
        explicit_lora = overrides.get("ltx_lora_path") or overrides.get("lora_path")
        video_engine = obj_spec.get("video_engine", "ltx23")
        if explicit_lora:
            cand = Path(os.path.expanduser(str(explicit_lora)))
            if not cand.is_absolute():
                cand = self.settings.resolved_data_dir() / cand
            if video_engine in ("ltx23", "ltx25", "wan22"):
                ok_compat, arch, reason = validate_engine_lora_compatibility(video_engine, cand)
                if not ok_compat:
                    return {
                        "id": "lora_compat",
                        "name": "Architecture <-> LoRA Cross-Check",
                        "passed": False,
                        "detail": reason,
                        "detected_arch": arch,
                    }

        if mode == "training":
            return {
                "id": "lora_compat",
                "name": "Architecture <-> LoRA Cross-Check",
                "passed": True,
                "detail": f"Training objective '{objective_id}' targets '{obj_spec.get('base_model')}'; no pre-trained video LoRA required.",
            }

        required_stages: list[str] = list(obj_spec.get("required_lora_stages") or [])
        if not required_stages or not character_id:
            return {
                "id": "lora_compat",
                "name": "Architecture <-> LoRA Cross-Check",
                "passed": True,
                "detail": f"Objective '{objective_id}' runs in zero-LoRA / utility mode.",
            }

        char_lora_dir = self.settings.loras_dir / character_id
        files = sorted(char_lora_dir.glob("*.safetensors")) if char_lora_dir.exists() else []
        by_arch: dict[str, list[Path]] = {"flux": [], "ltx23": [], "wan22": [], "unknown": []}
        for fpath in files:
            arch = inspect_lora_architecture(fpath)
            by_arch.setdefault(arch, []).append(fpath)

        missing_stages: list[str] = []
        for stage in required_stages:
            normalized_stage = "wan22" if stage.startswith("wan22") else stage
            if not by_arch.get(normalized_stage):
                missing_stages.append(stage)

        if missing_stages and not allow_zero_lora_fallback:
            # Surface explicit cross-engine mismatch message if a conflicting video LoRA is present
            if "ltx23" in missing_stages and by_arch.get("wan22"):
                ok_compat, _, reason = validate_engine_lora_compatibility("ltx23", by_arch["wan22"][0])
                if not ok_compat:
                    return {
                        "id": "lora_compat",
                        "name": "Architecture <-> LoRA Cross-Check",
                        "passed": False,
                        "detail": reason,
                    }
            if "wan22" in [s.split("_")[0] for s in missing_stages] and by_arch.get("ltx23"):
                ok_compat, _, reason = validate_engine_lora_compatibility("wan22", by_arch["ltx23"][0])
                if not ok_compat:
                    return {
                        "id": "lora_compat",
                        "name": "Architecture <-> LoRA Cross-Check",
                        "passed": False,
                        "detail": reason,
                    }
            return {
                "id": "lora_compat",
                "name": "Architecture <-> LoRA Cross-Check",
                "passed": False,
                "detail": (
                    f"Character '{character_id}' is missing required LoRA stage(s) {missing_stages} for '{objective_id}'. "
                    "Train them via B1/B2/B3, switch to Objective A4 (Zero-LoRA Cast), or pass allow_zero_lora_fallback=True."
                ),
            }

        found_summary = {k: [p.name for p in v] for k, v in by_arch.items() if v}
        return {
            "id": "lora_compat",
            "name": "Architecture <-> LoRA Cross-Check",
            "passed": True,
            "detail": f"Verified compatible LoRAs for '{character_id}' ({objective_id}): {found_summary or 'fallback mode'}.",
        }

    def _run_dataset_schema_check(
        self,
        *,
        mode: str,
        character_id: str | None,
        trigger_word: str,
        guardrails: dict[str, Any],
        overrides: dict[str, Any],
    ) -> dict[str, Any]:
        if mode == "inference":
            return {
                "id": "dataset_schema",
                "name": "Dataset & Disentangled Caption Gate",
                "passed": True,
                "detail": "Skipped (inference mode).",
            }

        if not character_id:
            return {
                "id": "dataset_schema",
                "name": "Dataset & Disentangled Caption Gate",
                "passed": False,
                "detail": "character_id is required to validate dataset directory.",
            }

        ds_dir = self.settings.datasets_dir / character_id
        if not ds_dir.exists() or not ds_dir.is_dir():
            return {
                "id": "dataset_schema",
                "name": "Dataset & Disentangled Caption Gate",
                "passed": False,
                "detail": f"Dataset directory not found: {ds_dir}",
            }

        images = [p for p in sorted(ds_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        clips_dir = ds_dir / "clips"
        clips: list[Path] = []
        if clips_dir.exists() and clips_dir.is_dir():
            clips.extend(p for p in sorted(clips_dir.iterdir()) if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
        clips.extend(p for p in sorted(ds_dir.iterdir()) if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)

        min_samples = int(overrides.get("dataset_min_samples", guardrails.get("dataset_min_samples", 15)))
        max_samples = int(overrides.get("dataset_max_samples", guardrails.get("dataset_max_samples", 30)))
        total_samples = len(images) + len(clips)
        if total_samples < min_samples:
            return {
                "id": "dataset_schema",
                "name": "Dataset & Disentangled Caption Gate",
                "passed": False,
                "detail": f"Found {total_samples} sample(s) in {ds_dir}; require at least {min_samples} clean crops/clips (recommended {min_samples}-{max_samples}).",
            }

        for clip in clips:
            try:
                info = probe_media_info(clip)
                fc = int(info.get("frame_count") or 0)
                if fc <= 0 or (fc - 1) % 8 != 0:
                    return {
                        "id": "dataset_schema",
                        "name": "Dataset & Disentangled Caption Gate",
                        "passed": False,
                        "detail": f"Video clip '{clip.name}' has {fc} frames, violating LTX-2.3's 8n + 1 rule. Run prepare_training_videos first.",
                    }
            except Exception as exc:  # noqa: BLE001
                return {
                    "id": "dataset_schema",
                    "name": "Dataset & Disentangled Caption Gate",
                    "passed": False,
                    "detail": f"Failed probing clip '{clip.name}': {exc}",
                }

        # Validate dataset_manifest.json (if filled/present) and any .txt captions
        manifest_file = ds_dir / "dataset_manifest.json"
        captions_checked = 0
        if manifest_file.exists():
            try:
                m_data = json.loads(manifest_file.read_text(encoding="utf-8"))
                samples = m_data.get("samples") or []
                for idx, item in enumerate(samples):
                    compiled = str(item.get("compiled_caption") or "").strip()
                    tags = item.get("disentangled_tags") or {}
                    if not compiled or not all(str(tags.get(k) or "").strip() for k in ("pose_and_gaze", "wardrobe", "lighting_and_env")):
                        return {
                            "id": "dataset_schema",
                            "name": "Dataset & Disentangled Caption Gate",
                            "passed": False,
                            "detail": f"dataset_manifest.json sample #{idx + 1} has empty disentangled_tags or compiled_caption.",
                        }
                    low_cap = compiled.lower()
                    if trigger_word and trigger_word.lower() not in low_cap:
                        return {
                            "id": "dataset_schema",
                            "name": "Dataset & Disentangled Caption Gate",
                            "passed": False,
                            "detail": f"dataset_manifest.json sample #{idx + 1} is missing trigger word '{trigger_word}'.",
                        }
                    for bad_term in FORBIDDEN_FACIAL_DESCRIPTORS:
                        if bad_term in low_cap:
                            return {
                                "id": "dataset_schema",
                                "name": "Dataset & Disentangled Caption Gate",
                                "passed": False,
                                "detail": f"Disentangled caption violation in sample #{idx + 1}: forbidden permanent/occluding term '{bad_term}'.",
                            }
                    captions_checked += 1
            except json.JSONDecodeError as exc:
                return {
                    "id": "dataset_schema",
                    "name": "Dataset & Disentangled Caption Gate",
                    "passed": False,
                    "detail": f"Invalid JSON in {manifest_file.name}: {exc}",
                }

        for txt_path in list(ds_dir.glob("*.txt")) + (list(clips_dir.glob("*.txt")) if clips_dir.exists() else []):
            txt_body = txt_path.read_text(encoding="utf-8").strip()
            if not txt_body:
                return {
                    "id": "dataset_schema",
                    "name": "Dataset & Disentangled Caption Gate",
                    "passed": False,
                    "detail": f"Empty caption file: {txt_path.name}",
                }
            low_txt = txt_body.lower()
            if trigger_word and trigger_word.lower() not in low_txt:
                return {
                    "id": "dataset_schema",
                    "name": "Dataset & Disentangled Caption Gate",
                    "passed": False,
                    "detail": f"Caption '{txt_path.name}' is missing trigger word '{trigger_word}'.",
                }
            for bad_term in FORBIDDEN_FACIAL_DESCRIPTORS:
                if bad_term in low_txt:
                    return {
                        "id": "dataset_schema",
                        "name": "Dataset & Disentangled Caption Gate",
                        "passed": False,
                        "detail": f"Disentangled caption violation in '{txt_path.name}': forbidden term '{bad_term}'.",
                    }
            captions_checked += 1

        return {
            "id": "dataset_schema",
            "name": "Dataset & Disentangled Caption Gate",
            "passed": True,
            "detail": f"Validated {total_samples} sample(s) ({len(images)} images, {len(clips)} 8n+1 clips, {captions_checked} caption(s)).",
        }

    def evaluate(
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
    ) -> dict[str, Any]:
        """Evaluate inputs against session_defaults.json and run all 4 pre-flight hooks."""
        sh_parsed = parse_session_shorthand(shorthand or "")
        ov = dict(overrides or {})

        raw_topology = topology or sh_parsed.get("topology") or "mixed_hybrid"
        resolved_topology = _TOPOLOGY_ALIASES.get(raw_topology.lower(), raw_topology)
        topologies = self.defaults.get("topologies", {})
        if resolved_topology not in topologies:
            raise ValueError(f"Unsupported topology '{raw_topology}'. Expected one of {list(topologies)}.")

        raw_objective = objective or sh_parsed.get("objective")
        raw_mode = mode or sh_parsed.get("mode")
        if raw_objective:
            resolved_objective = _OBJECTIVE_ALIASES.get(raw_objective.lower(), raw_objective.upper())
        else:
            inferred_mode = _MODE_ALIASES.get((raw_mode or "inference").lower(), raw_mode or "inference")
            resolved_objective = "B2" if inferred_mode == "training" else "A1"

        objectives = self.defaults.get("objectives", {})
        if resolved_objective not in objectives:
            raise ValueError(f"Unsupported objective '{resolved_objective}'. Expected one of {list(objectives)}.")
        obj_spec = dict(objectives[resolved_objective])

        if raw_mode:
            resolved_mode = _MODE_ALIASES.get(raw_mode.lower(), raw_mode)
        else:
            resolved_mode = str(obj_spec.get("mode") or "inference")

        # Normalize trailing '_pipeline' suffix (e.g. A4's 'ltx23_character_board_pipeline')
        if "pipeline" in obj_spec and isinstance(obj_spec["pipeline"], str):
            obj_spec["pipeline"] = obj_spec["pipeline"].removesuffix("_pipeline")

        guardrails = dict(self.defaults.get("guardrails", {}))
        resolved_project = (project_name or sh_parsed.get("project_name") or "").strip() or None
        resolved_character = (character_id or sh_parsed.get("character_id") or "").strip() or None
        resolved_trigger = (
            (trigger_word or sh_parsed.get("trigger_word") or "").strip()
            or self._resolve_trigger_word(resolved_project, resolved_character)
        )
        resolved_duration = float(
            duration_sec
            if duration_sec is not None
            else sh_parsed.get("duration_sec", guardrails.get("default_duration_sec", 5.0))
        )
        resolved_fps = int(ov.get("fps", guardrails.get("fps", 24)))
        resolved_resolution = str(resolution or sh_parsed.get("resolution") or ov.get("resolution") or guardrails.get("resolution", "1280x720"))
        resolved_idle = int(
            idle_shutdown_minutes
            if idle_shutdown_minutes is not None
            else sh_parsed.get("idle_shutdown_minutes", ov.get("idle_shutdown_minutes", guardrails.get("idle_shutdown_minutes", 30)))
        )

        video_engine = str(ov.get("engine") or obj_spec.get("video_engine") or "ltx23")
        # The render is buffered (+2 s by default) so the editor trims to the beat; report the frame
        # count that will actually render, not the bible's raw duration.
        shot_buffer_sec = max(0.0, float(guardrails.get("shot_length_buffer_sec", 0.0)))
        render_duration = resolved_duration + shot_buffer_sec
        quantized_frames = (
            compute_wan_shot_frames(render_duration, fps=resolved_fps)
            if video_engine == "wan22"
            else snap_ltx_frames(render_duration, fps=resolved_fps)
        )

        # Enforce locked studio guardrails
        flux_strength = float(ov.get("flux_lora_strength", guardrails.get("flux_lora_strength", 0.85)))
        kontext_strength = float(ov.get("kontext_repair_strength", guardrails.get("kontext_repair_strength", 0.85)))
        fill_cap = min(0.45, float(ov.get("fill_repair_lora_cap", guardrails.get("fill_repair_lora_max_cap", 0.45))))
        vae_dtype = "float32"  # Hard-locked per LTX-2.3 FFV1 overflow prevention guardrail

        topo_spec = dict(topologies[resolved_topology])
        resolved_config = {
            "session": {
                "topology": resolved_topology,
                "topology_label": topo_spec.get("label"),
                "mode": resolved_mode,
                "objective": resolved_objective,
                "objective_name": obj_spec.get("name"),
                "pipeline": obj_spec.get("pipeline"),
                "pipelines": obj_spec.get("pipelines"),
                "keyframe_pipeline": obj_spec.get("keyframe_pipeline"),
                "min_vram_gb": topo_spec.get("min_vram_gb", 48),
                "pull_and_purge": topo_spec.get("pull_and_purge", True),
                "auto_free_vram_between_stages": bool(guardrails.get("auto_free_vram_between_stages", True)),
                "idle_shutdown_minutes": resolved_idle,
            },
            "project_globals": {
                "project_name": resolved_project,
                "character_id": resolved_character,
                "trigger_word": resolved_trigger,
                "aspect_ratio": "16:9",
                "resolution": resolved_resolution,
                "fps": resolved_fps,
            },
            "stage1_flux_keyframes": {
                "flux_lora_strength": flux_strength,
                "kontext_repair_strength": kontext_strength,
                "fill_repair_lora_cap": fill_cap,
            },
            "stage2_video_engine": {
                "engine": video_engine,
                "target_duration_sec": resolved_duration,
                # The render is buffered so the editor trims to the beat: quantized_frames reflects
                # render_duration_sec, not the bible's target_duration_sec.
                "shot_length_buffer_sec": shot_buffer_sec,
                "render_duration_sec": render_duration,
                "quantized_frames": quantized_frames,
                "use_fast_distill_lora": bool(obj_spec.get("use_fast_distill_lora", False)),
                "quality_tier": "fast_block" if obj_spec.get("use_fast_distill_lora") else "hero_dev",
                "steps": obj_spec.get("steps", 25),
                "cfg": obj_spec.get("cfg", 3.0),
                "vae_decode_dtype": vae_dtype,
                "enable_flf2v_guides": bool(obj_spec.get("enable_flf2v_guides", False)),
                "flf2v_start_guide_strength": float(obj_spec.get("flf2v_start_strength", 1.0)),
                "flf2v_end_guide_strength": float(obj_spec.get("flf2v_end_strength", 0.80)),
                "optional_ic_lora": obj_spec.get("optional_ic_lora"),
            },
        }

        local_choices = self._discover_local_choices()
        wizard_md = self._build_wizard_prompt_markdown(local_choices, resolved_duration, quantized_frames)

        # Check required user slots before running pre-flight billing gates
        missing_fields: list[str] = []
        if resolved_mode == "inference":
            if not resolved_project:
                missing_fields.append("project_name")
            if resolved_objective not in ("A4", "A5") and not resolved_character:
                missing_fields.append("character_id")
        else:
            if not resolved_character:
                missing_fields.append("character_id")
            if not resolved_trigger:
                missing_fields.append("trigger_word")
            if resolved_mode == "hybrid_train_test" and not resolved_project:
                missing_fields.append("project_name")

        if missing_fields:
            return {
                "status": "needs_input",
                "missing_fields": missing_fields,
                "wizard_prompt_markdown": wizard_md,
                "choices": local_choices,
                "resolved_config": resolved_config,
                "preflight_checks": [],
                "blocking_errors": [],
            }

        # Run 4 Automated Pre-Flight Validation Hooks
        checks: list[dict[str, Any]] = []
        checks.append(
            self._run_lora_compat_check(
                mode=resolved_mode,
                objective_id=resolved_objective,
                obj_spec=obj_spec,
                character_id=resolved_character,
                allow_zero_lora_fallback=allow_zero_lora_fallback,
                overrides=ov,
            )
        )
        checks.append(
            self._run_dataset_schema_check(
                mode=resolved_mode,
                character_id=resolved_character,
                trigger_word=resolved_trigger,
                guardrails=guardrails,
                overrides=ov,
            )
        )

        # Check 3: Temporal & Spatial Quantization Snap
        res_match = re.fullmatch(r"(\d+)x(\d+)", resolved_resolution)
        if not res_match:
            checks.append(
                {
                    "id": "quantization_snap",
                    "name": "Temporal & Spatial Quantization Snap",
                    "passed": False,
                    "detail": f"Invalid resolution format '{resolved_resolution}'; expected 'WxH' such as '1280x720'.",
                }
            )
        else:
            w_val, h_val = int(res_match.group(1)), int(res_match.group(2))
            if w_val % 16 != 0 or h_val % 16 != 0:
                checks.append(
                    {
                        "id": "quantization_snap",
                        "name": "Temporal & Spatial Quantization Snap",
                        "passed": False,
                        "detail": f"Resolution {w_val}x{h_val} must be divisible by 16 (and 32 for custom latents).",
                    }
                )
            else:
                rule_label = "4k + 1" if video_engine == "wan22" else "8k + 1"
                checks.append(
                    {
                        "id": "quantization_snap",
                        "name": "Temporal & Spatial Quantization Snap",
                        "passed": True,
                        "detail": f"Snapped {resolved_duration:g}s @ {resolved_fps}fps -> {quantized_frames} frames ({rule_label}), {w_val}x{h_val}, VAE={vae_dtype}.",
                    }
                )

        # Check 4: Idle Billing Safeguard
        idle_ok = 1 <= resolved_idle <= 240
        checks.append(
            {
                "id": "idle_billing_safeguard",
                "name": "Idle Billing Safeguard",
                "passed": idle_ok,
                "detail": (
                    f"Auto-shutdown armed at {resolved_idle} min inactivity (topology={resolved_topology})."
                    if idle_ok
                    else f"idle_shutdown_minutes={resolved_idle} must be between 1 and 240."
                ),
            }
        )

        blocking_errors = [c["detail"] for c in checks if not c["passed"]]
        status = "blocked" if blocking_errors else "preflight_ready"
        return {
            "status": status,
            "missing_fields": [],
            "wizard_prompt_markdown": wizard_md,
            "choices": local_choices,
            "resolved_config": resolved_config,
            "preflight_checks": checks,
            "blocking_errors": blocking_errors,
        }
