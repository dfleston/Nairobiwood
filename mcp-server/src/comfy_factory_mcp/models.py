"""Pydantic models for RunPod state, keyframes, branches, shots, stories, and jobs."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


class ActiveFactoryState(BaseModel):
    """Persisted metadata for an active cloud GPU session (mode 0600)."""

    provider: Literal["runpod", "vastai"] = "runpod"
    engine: Literal["wan22", "ltx23", "ltx25"] = "ltx23"
    # Worker role this pod serves (e.g. "video-ltx25", "keyframes"). Empty on a legacy state file;
    # the fleet keys pods by role, falling back to the engine name when the role is unknown.
    role: str = ""
    pod_id: str
    gpu_name: str
    vram_gb: int
    hourly_rate_usd: float
    ssh_host: str
    ssh_port: int
    local_comfy_port: int = 8188
    tunnel_pid: int | None = None
    network_volume_id: str | None = None
    datacenter_id: str | None = None
    paused: bool = False
    started_at: str = Field(default_factory=utc_now_iso)
    # Prompt enhancement for this session (recorded at factory_up so every later render knows the
    # mode without re-specifying it). Default OFF: no enhancer, no external calls.
    prompt_enhance: bool = False
    prompt_enhance_backend: Literal["openrouter", "pod"] = "openrouter"


class ActiveFleet(BaseModel):
    """Persisted metadata for every pod of one session, keyed by worker role (mode 0600).

    Phase 2a of the multi-pod work. The fleet file is the single source of truth; the legacy
    single-pod helpers in ``cloud_providers`` become compatibility views over it.
    """

    pods: dict[str, ActiveFactoryState] = Field(default_factory=dict)
    updated_at: str = Field(default_factory=utc_now_iso)

    def roles(self) -> list[str]:
        """Roles with a tracked pod, in insertion order."""
        return list(self.pods)

    def get(self, role: str) -> ActiveFactoryState | None:
        return self.pods.get(role)

    def upsert(self, state: ActiveFactoryState) -> str:
        """Insert/replace a pod under its role key (the engine name when the role is unknown)."""
        role = state.role or state.engine
        state.role = role
        self.pods[role] = state
        self.updated_at = utc_now_iso()
        return role

    def primary_role(self) -> str | None:
        """The role the single-pod compatibility view reports.

        A video role wins (the render path is what legacy callers drive); otherwise the only pod.
        """
        if not self.pods:
            return None
        if len(self.pods) == 1:
            return next(iter(self.pods))
        for role in self.pods:
            if role.startswith("video"):
                return role
        return next(iter(self.pods))

    def primary(self) -> ActiveFactoryState | None:
        role = self.primary_role()
        return self.pods.get(role) if role else None


class CharacterSpec(BaseModel):
    """Character identity, Master Portrait, and optional LoRA references."""

    char_id: str = ""
    name: str
    mode: Literal["lora", "kontext_portrait", "description_only"] = "kontext_portrait"
    video_engine: Literal["wan22", "ltx23", "ltx25"] = "ltx23"
    ltx_lora_path: str | None = None
    trigger_word: str = ""
    flux_trigger_word: str = ""
    hf_flux_lora: str | None = None
    hf_ltx_lora: str | None = None
    lora_strength: float = 0.85
    appearance: str = ""
    default_wardrobe: str = ""
    default_prop_ids: list[str] = Field(default_factory=list)
    master_portrait_path: str | None = None
    mask_region: str | None = None


class KeyframeState(BaseModel):
    """Start/End keyframe generation, staging, and pre-render approval state."""

    status: Literal["staged", "generating", "awaiting_approval", "approved"] = "staged"
    start_frame_path: str | None = None
    end_frame_path: str | None = None
    has_end_frame: bool = False
    approved: bool = False
    start_prompt: str = ""
    end_prompt: str | None = None
    negative_prompt: str = "blurry, deformed hands, extra fingers, plastic skin, watermark"
    reference_anchor_path: str | None = None
    last_edit_suggestion: str | None = None
    seed: int = 42
    lora_strength: float = 0.85
    width: int = 1280
    height: int = 720
    updated_at: str = Field(default_factory=utc_now_iso)


class BranchRecord(BaseModel):
    """A single continuation branch created from a Frame K checkpoint."""

    branch_id: str
    # "lipsync" is legacy read-only: C2 removed the LatentSync bypass, but existing
    # checkpoint.json files may still record it.
    mode: Literal["carry", "pivot", "lipsync"]
    continuation_prompt: str | None = None
    end_keyframe_prompt: str | None = None
    audio_wav_path: str | None = None
    driving_video_path: str | None = None
    branched_master_path: str
    branched_preview_path: str
    wan_frames_requested: int | None = None
    tail_frames_kept: int
    seed: int = 42
    created_at: str = Field(default_factory=utc_now_iso)


class BranchCheckpoint(BaseModel):
    """Cached lossless prefix and raw/repaired frames at a specific Frame K."""

    checkpoint_id: str
    checkpoint_dir: str
    source_video_path: str
    frame_index: int
    total_source_frames: int
    fps: float = 24.0
    locked_prefix_path: str
    seam_ref_frame_path: str | None = None
    raw_frame_path: str
    repaired_frame_path: str | None = None
    mask_path: str | None = None
    repair_engine: Literal["kontext", "fill"] = "kontext"
    repair_prompt: str = ""
    seam_continuity_score: float | None = None
    branches: list[BranchRecord] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)


class ShotManifest(BaseModel):
    """Complete lineage and render metadata for a single shot."""

    project_name: str
    shot_id: str
    scene_id: str = "scene_01"
    scene_name: str = ""
    shot_order: int = 1
    character_name: str
    character_mode: Literal["lora", "kontext_portrait", "description_only"] = "kontext_portrait"
    characters: list[CharacterSpec] = Field(default_factory=list)
    prompt: str = ""
    video_motion_prompt: str = ""
    beat_summary: str = ""
    spoken_text: str | None = None
    audio_cue: str = ""
    inherited_wardrobe: str = ""
    inherited_props: list[str] = Field(default_factory=list)
    negative_prompt: str = (
        "morphing face, extra limbs, jitter, flicker, low quality, motion blur, smeared, ghosting, warped"
    )
    duration_sec: float = 5.0
    # Bible intent vs render: ``bible_duration_sec`` is the length the shot is *cut* to; the render
    # is deliberately longer by the studio buffer so the editor can trim. ``render_duration_sec`` is
    # that buffered target. ``duration_sec`` ends up as the probed length of the rendered master.
    bible_duration_sec: float | None = None
    render_duration_sec: float | None = None
    fps: float = 24.0
    total_frames: int = 0
    engine: Literal["wan22", "ltx23", "ltx25"] = "ltx23"
    keyframes: KeyframeState = Field(default_factory=KeyframeState)
    master_video_path: str | None = None
    preview_video_path: str | None = None
    contact_strip_path: str | None = None
    last_frame_path: str | None = None
    checkpoints: dict[str, BranchCheckpoint] = Field(default_factory=dict)
    # Render provenance — recorded on every approve_and_render_video so a rendered file's
    # origin (which engine, which run, when) is never ambiguous.
    rendered_at: str | None = None
    render_engine: Literal["wan22", "ltx23", "ltx25"] | None = None
    render_run_id: str | None = None
    # Exact parameters of the executed workflow (test-phase registry; also appended to
    # <shot>/render_log.jsonl and the graph saved to <shot>/workflow_executed.json).
    render_params: dict[str, Any] | None = None
    # Scene-continuity flag (C1), set at bible level during story production: "independent" renders
    # from this shot's own keyframe; "chain_from_previous_last_frame" starts from the previous shot's
    # extracted last frame instead (consumed via generate_shot_keyframes(last_frame_handoff_shot_id=...)).
    continuity_mode: Literal["independent", "chain_from_previous_last_frame"] = "independent"
    # Prompt-enhancement provenance for the most recent expansion applied to this shot.
    prompt_expansion: dict[str, Any] | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class StoryManifest(BaseModel):
    """Project-level continuity ledger tracking shot order, scene, wardrobe, and exports."""

    project_name: str
    scene_description: str = ""
    wardrobe_notes: str = ""
    lighting_notes: str = ""
    shot_order: list[str] = Field(default_factory=list)
    master_cut_path: str | None = None
    updated_at: str = Field(default_factory=utc_now_iso)


class AsyncJobRecord(BaseModel):
    """Local tracking record for detached remote jobs (e.g., LoRA training)."""

    job_id: str
    job_type: Literal["lora_training"] = "lora_training"
    character_name: str
    trigger_word: str
    train_flux: bool = True
    train_wan22: bool = False
    train_ltx23: bool = True
    remote_job_dir: str
    remote_dataset_dir: str
    tmux_session: str
    status: Literal["running", "completed", "failed", "collected"] = "running"
    stage: str = "queued"
    progress_pct: float = 0.0
    error: str | None = None
    local_artifacts: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
