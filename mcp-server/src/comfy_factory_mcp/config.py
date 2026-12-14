"""Configuration, directory setup, and path-traversal guards for Nairobiwood."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Iterable, Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]


class FactorySettings(BaseSettings):
    """Runtime settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=str(DEFAULT_REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    nairobiwood_root: Path = Field(default=DEFAULT_REPO_ROOT)
    factory_data_dir: Path = Field(default_factory=lambda: Path("~/ComfyFactory").expanduser())
    cloud_provider: Literal["runpod", "vastai"] = Field(default="runpod")
    runpod_api_key: str = Field(default="")
    runpod_network_volume_id: str = Field(default="")
    runpod_datacenter_id: str = Field(default="")
    runpod_registry_auth_id: str = Field(default="cmwxbl94d00nndc57dnkgk025")
    vast_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("vast_api_key", "VAST_API_KEY", "VAT_AI_API"),
    )
    ghcr_username: str = Field(default="dfleston")
    ghcr_token: str = Field(
        default="",
        validation_alias=AliasChoices("ghcr_token", "GHCR_TOKEN", "GPToken", "GITHUB_TOKEN"),
    )
    hf_token: str = Field(default="")
    hf_user: str = Field(default="")
    hf_token_write: str = Field(
        default="",
        validation_alias=AliasChoices("hf_token_write", "HF_TOKEN_WRITE"),
    )
    nw_hf_prefix: str = Field(default="nw-")
    ssh_key_path: Path = Field(
        default_factory=lambda: Path("~/.ssh/id_ed25519_factory").expanduser()
    )
    container_image: str = Field(default="runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04")
    ltx23_container_image: str = Field(default="ghcr.io/dfleston/nairobiwood-ltx23:latest")
    ltx25_container_image: str = Field(default="ghcr.io/dfleston/nairobiwood-ltx25:latest")
    keyframes_container_image: str = Field(default="ghcr.io/dfleston/nairobiwood-keyframes:latest")
    # The model-agnostic finishing role (RIFE + MMAudio). Without this field the role's
    # container_image_env lookup falls through to the engine fallback, which would provision a
    # video image for the post pod.
    post_container_image: str = Field(default="ghcr.io/dfleston/nairobiwood-post:latest")
    # FLUX.3 Image Klein keyframes + repair (Qwen3-VL-4B encoder). The successor to
    # keyframes_container_image; the FLUX.1 image stays as the frozen legacy implementation.
    flux3_container_image: str = Field(default="ghcr.io/dfleston/nairobiwood-flux3:latest")
    comfy_local_port: int = Field(default=8188)
    studio_http_port: int = Field(default=8190)
    # Render each shot this much longer than the duration the bible specifies, so the editor trims
    # down to the exact beat instead of re-rendering. Applied to the video render step only.
    shot_length_buffer_sec: float = Field(default=2.0)
    # Prompt enhancement (bible beat -> model-ready caption). OFF by default so a run without an
    # enhancer behaves exactly as before; enable per factory_up and choose where it runs.
    prompt_enhance: bool = Field(default=False)
    prompt_enhance_backend: Literal["openrouter", "pod"] = Field(default="openrouter")
    openrouter_api_key: str = Field(default="")
    openrouter_model: str = Field(default="google/gemini-flash-latest")
    director_app_html: Path | None = Field(default=None)

    def resolved_data_dir(self) -> Path:
        """Return the expanded, resolved local media/biometric directory."""
        return Path(os.path.expanduser(str(self.factory_data_dir))).resolve()

    def resolved_ssh_key(self) -> Path:
        """Return the expanded private SSH key path."""
        return Path(os.path.expanduser(str(self.ssh_key_path))).resolve()

    def resolved_vast_api_key(self) -> str:
        """Return the configured Vast.ai API key, falling back to ~/.config/vastai/vast_api_key or ~/.vast_api_key."""
        if self.vast_api_key.strip():
            return self.vast_api_key.strip()
        for candidate in (
            Path("~/.config/vastai/vast_api_key").expanduser(),
            Path("~/.vast_api_key").expanduser(),
        ):
            if candidate.exists():
                val = candidate.read_text(encoding="utf-8").strip()
                if val:
                    return val
        return ""

    def resolved_workflows_dir(self) -> Path:
        """Return the workflows directory inside Nairobiwood."""
        return (self.nairobiwood_root.resolve() / "workflows").resolve()

    def resolved_director_html(self) -> Path:
        """Return the single-file bundled Director Studio HTML path."""
        if self.director_app_html is not None:
            return Path(os.path.expanduser(str(self.director_app_html))).resolve()
        return (self.nairobiwood_root.resolve() / "mcp-app" / "dist" / "director.html").resolve()

    @property
    def active_factory_path(self) -> Path:
        return self.resolved_data_dir() / ".active_factory.json"

    @property
    def active_fleet_path(self) -> Path:
        """Return the path to the multi-pod fleet state (Phase 2a)."""
        return self.resolved_data_dir() / ".active_fleet.json"

    @property
    def session_defaults_path(self) -> Path:
        """Return the path to Nairobiwood's session_defaults.json."""
        return (self.nairobiwood_root.resolve() / "session_defaults.json").resolve()

    @property
    def active_session_path(self) -> Path:
        """Return the path to the persisted active session state (.active_session.json)."""
        return self.resolved_data_dir() / ".active_session.json"

    @property
    def datasets_dir(self) -> Path:
        return self.resolved_data_dir() / "datasets"

    @property
    def loras_dir(self) -> Path:
        return self.resolved_data_dir() / "loras"

    @property
    def voices_dir(self) -> Path:
        return self.resolved_data_dir() / "voices"

    @property
    def outputs_dir(self) -> Path:
        return self.resolved_data_dir() / "outputs"

    @property
    def jobs_dir(self) -> Path:
        return self.resolved_data_dir() / "jobs"


def ensure_data_dirs(settings: FactorySettings) -> None:
    """Create local ComfyFactory runtime directories with restrictive permissions."""
    data_dir = settings.resolved_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    for sub, mode in (
        (settings.datasets_dir, 0o700),
        (settings.loras_dir, 0o700),
        (settings.voices_dir, 0o755),
        (settings.outputs_dir, 0o700),
        (settings.jobs_dir, 0o700),
    ):
        sub.mkdir(parents=True, exist_ok=True)
        os.chmod(sub, mode)


def resolve_safe_path(
    path: str | Path,
    settings: FactorySettings,
    *,
    allowed_roots: Iterable[Path] | None = None,
    must_exist: bool = False,
) -> Path:
    """Resolve a user/agent-supplied path and ensure it stays inside allowed roots."""
    candidate_raw = os.path.expanduser(str(path))
    candidate = Path(candidate_raw)
    if not candidate.is_absolute():
        candidate = settings.resolved_data_dir() / candidate
    resolved = candidate.resolve()

    roots = (
        [r.resolve() for r in allowed_roots]
        if allowed_roots is not None
        else [
            settings.resolved_data_dir(),
            settings.resolved_workflows_dir(),
            settings.nairobiwood_root.resolve(),
            (settings.nairobiwood_root.resolve().parent / "StudioMode").resolve(),
        ]
    )
    if not any(resolved == root or resolved.is_relative_to(root) for root in roots):
        raise ValueError(
            f"Path '{path}' resolves to '{resolved}', which is outside allowed directories."
        )
    if must_exist and not resolved.exists():
        raise FileNotFoundError(f"Required path does not exist: {resolved}")
    return resolved


_BLOCKED_SYSTEM_ROOTS = (
    Path("/etc"),
    Path("/private/etc"),
    Path("/var/root"),
    Path("/root"),
    Path("/System"),
    Path("/usr"),
    Path("/bin"),
    Path("/sbin"),
)


def resolve_safe_user_media_dir(
    path: str | Path,
    settings: FactorySettings,
    *,
    must_exist: bool = False,
) -> Path:
    """Resolve a user-supplied local media folder under allowed workspace/home/temp roots."""
    candidate_raw = os.path.expanduser(str(path))
    candidate = Path(candidate_raw)
    if not candidate.is_absolute():
        candidate = settings.resolved_data_dir() / candidate
    resolved = candidate.resolve()

    for blocked in _BLOCKED_SYSTEM_ROOTS:
        b_res = blocked.resolve() if blocked.exists() else blocked
        if resolved == b_res or resolved.is_relative_to(b_res):
            raise ValueError(f"Path '{path}' resolves to blocked system directory '{resolved}'.")

    standard_roots = [
        settings.resolved_data_dir(),
        settings.resolved_workflows_dir(),
        settings.nairobiwood_root.resolve(),
        (settings.nairobiwood_root.resolve().parent / "StudioMode").resolve(),
    ]
    in_standard = any(resolved == root or resolved.is_relative_to(root) for root in standard_roots)

    temp_roots = [
        Path(tempfile.gettempdir()).resolve(),
        Path("/tmp").resolve(),
        Path("/private/tmp").resolve(),
        Path("/private/var/folders").resolve(),
    ]
    in_temp = any(resolved == root or resolved.is_relative_to(root) for root in temp_roots)

    home_root = Path.home().resolve()
    in_home = False
    if resolved == home_root or resolved.is_relative_to(home_root):
        rel_parts = resolved.relative_to(home_root).parts
        if any(part.startswith(".") for part in rel_parts):
            raise ValueError(
                f"Path '{path}' resolves to hidden dotfile path '{resolved}' under $HOME, which is blocked."
            )
        in_home = True

    if not (in_standard or in_temp or in_home):
        raise ValueError(
            f"Path '{path}' resolves to '{resolved}', which is outside allowed user media directories."
        )
    if must_exist and not resolved.exists():
        raise FileNotFoundError(f"Required path does not exist: {resolved}")
    return resolved
