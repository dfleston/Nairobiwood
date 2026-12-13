"""Hugging Face artifact vault — character references + LoRAs (STORAGE ONLY).

Adopts the ``LTX2.5_Trainer`` Hub scheme (private repos, a SHA256SUMS checksum gate, and a
read/write token split) for Nairobiwood's character vault. **No training lives here** — this
module only moves artifacts to/from the Hub.

Layout (per character ``<char>``):

  ``<HF_USER>/<prefix><char>-refs``   (dataset repo)
      references/photos/<name>.<ext>   (+ <name>.json  annotation, optional)
      references/videos/<name>.<ext>   (+ <name>.json)
      datasets/<name>/**               (optional processed train sets)
      manifest.json · SHA256SUMS

  ``<HF_USER>/<prefix><char>-lora``   (model repo)
      loras/<model_version>/<name>.safetensors   (+ <name>.optimizer.pt)
      manifest.json · SHA256SUMS

Local canonical mirror lives under ``<data_dir>/vault/<char>/`` so a character's references
and LoRAs travel together and the local vault is push/pull-able in one call.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Iterable

from comfy_factory_mcp.config import FactorySettings

REFS_SUFFIX = "-refs"
LORA_SUFFIX = "-lora"

# Canonical model-version folders inside the -lora repo.
MODEL_VERSIONS = ("flux1-dev", "wan22-i2v-low", "ltx-2.3", "ltx-2.5")

MEDIA_IMG = {".png", ".jpg", ".jpeg", ".webp"}
MEDIA_VID = {".mp4", ".mov", ".webm"}


class VaultError(RuntimeError):
    """Raised when a vault push/pull fails (e.g. a read-only token cannot push)."""


# --------------------------------------------------------------------------- paths

def vault_root(settings: FactorySettings, char: str) -> Path:
    """Local canonical vault dir for a character (``<data_dir>/vault/<char>``)."""
    return settings.resolved_data_dir() / "vault" / char


def repo_ids(settings: FactorySettings, char: str) -> tuple[str, str]:
    """Return ``(refs_repo, lora_repo)`` HF repo ids for a character."""
    user = settings.hf_user.strip()
    if not user:
        raise VaultError("HF_USER is not set; add it to .env (e.g. HF_USER=dfleston).")
    prefix = settings.nw_hf_prefix.strip() or "nw-"
    return f"{user}/{prefix}{char}{REFS_SUFFIX}", f"{user}/{prefix}{char}{LORA_SUFFIX}"


def _api(settings: FactorySettings, *, write: bool = False):
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise VaultError("huggingface_hub is not installed (pip install 'huggingface_hub>=0.26').") from exc
    token = (settings.hf_token_write if write else settings.hf_token).strip()
    if not token:
        which = "HF_TOKEN_WRITE" if write else "HF_TOKEN"
        raise VaultError(f"{which} is not set; add it to .env.")
    return HfApi(token=token)


def _ensure_repo(api: Any, repo: str, repo_type: str) -> None:
    try:
        api.create_repo(repo_id=repo, repo_type=repo_type, private=True, exist_ok=True)
    except Exception as exc:  # noqa: BLE001
        raise VaultError(
            f"Could not create/verify repo {repo} ({repo_type}): {exc}. "
            "A read-only HF_TOKEN cannot create repos — set HF_TOKEN_WRITE."
        ) from exc


# --------------------------------------------------------------------------- checksums

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sums(root: Path) -> int:
    """Write SHA256SUMS for every file under ``root`` (relative paths)."""
    lines = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        if path.name == "SHA256SUMS":
            continue
        lines.append(f"{_sha256(path)}  {path.relative_to(root).as_posix()}")
    (root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def verify_sums(root: Path) -> int:
    """Return the number of problems (missing/mismatched); 0 = clean or no SHA256SUMS."""
    sums = root / "SHA256SUMS"
    if not sums.is_file():
        return 0
    bad = 0
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        target = root / rel
        if not target.is_file() or _sha256(target) != digest:
            bad += 1
    return bad


def _sums_text(root: Path, includes: Iterable[str]) -> tuple[str, int]:
    """SHA256SUMS text over the given top-level subdirs of ``root`` (relative paths)."""
    lines: list[str] = []
    for inc in includes:
        base = root / inc
        if not base.exists():
            continue
        for path in sorted(p for p in base.rglob("*") if p.is_file()):
            if _is_junk(path):
                continue
            lines.append(f"{_sha256(path)}  {path.relative_to(root).as_posix()}")
    return "\n".join(lines) + ("\n" if lines else ""), len(lines)


# --------------------------------------------------------------------------- staging

_JUNK_DIRS = (".thumbs", "clips", "__pycache__")


def _is_junk(path: Path) -> bool:
    return path.name == ".DS_Store" or any(part in _JUNK_DIRS for part in path.parts)


def _copy_media(src: Path, dst: Path, exts: set[str]) -> int:
    if not src.exists():
        return 0
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(src.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts and not _is_junk(p):
            shutil.copy2(p, dst / p.name)
            for side in (p.with_suffix(".json"), p.with_suffix(".txt")):  # sidecar annotation
                if side.exists():
                    shutil.copy2(side, dst / side.name)
            n += 1
    return n


def stage_refs(
    settings: FactorySettings,
    char: str,
    *,
    photos: str | None = None,
    videos: str | None = None,
    datasets: dict[str, str] | None = None,
) -> dict[str, int]:
    """Mirror local sources into ``<vault>/<char>/references/{photos,videos}`` + ``datasets/``."""
    root = vault_root(settings, char)
    counts = {
        "photos": _copy_media(Path(photos).expanduser(), root / "references" / "photos", MEDIA_IMG) if photos else 0,
        "videos": _copy_media(Path(videos).expanduser(), root / "references" / "videos", MEDIA_VID) if videos else 0,
        "datasets": 0,
    }
    for name, src in (datasets or {}).items():
        dst = root / "datasets" / name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(
            Path(src).expanduser(), dst,
            ignore=shutil.ignore_patterns(*_JUNK_DIRS, ".DS_Store"),
        )
        counts["datasets"] += 1
    return counts


def write_manifest(settings: FactorySettings, char: str, manifest: dict[str, Any]) -> Path:
    root = vault_root(settings, char)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "manifest.json"
    path.write_text(json.dumps({"character": char, **manifest}, indent=2) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- refs repo

def push_refs(
    settings: FactorySettings,
    char: str,
    *,
    photos: str | None = None,
    videos: str | None = None,
    datasets: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Stage (optional) + push ``references/`` and ``datasets/`` to ``<char>-refs``."""
    staged = stage_refs(settings, char, photos=photos, videos=videos, datasets=datasets)
    root = vault_root(settings, char)
    root.mkdir(parents=True, exist_ok=True)
    sums, n = _sums_text(root, ["references", "datasets"])
    refs_repo, _ = repo_ids(settings, char)
    api = _api(settings, write=True)
    _ensure_repo(api, refs_repo, "dataset")
    api.upload_folder(
        repo_id=refs_repo,
        repo_type="dataset",
        folder_path=str(root),
        allow_patterns=["references/**", "datasets/**", "manifest.json"],
        commit_message=f"refs {char}",
        token=settings.hf_token_write.strip(),
    )
    api.upload_file(
        path_or_fileobj=sums.encode("utf-8"),
        path_in_repo="SHA256SUMS",
        repo_id=refs_repo,
        repo_type="dataset",
        commit_message=f"checksums {char}",
        token=settings.hf_token_write.strip(),
    )
    return {"repo": refs_repo, "staged": staged, "files": n}


def pull_refs(settings: FactorySettings, char: str, dest: str | None = None) -> dict[str, Any]:
    """Download ``<char>-refs`` into the local vault (or ``dest``) and verify checksums."""
    from huggingface_hub import snapshot_download

    refs_repo, _ = repo_ids(settings, char)
    target = Path(dest).expanduser() if dest else vault_root(settings, char)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=refs_repo, repo_type="dataset", local_dir=str(target),
        token=settings.hf_token.strip() or None,
    )
    return {"repo": refs_repo, "dest": str(target), "checksum_problems": verify_sums(target)}


# --------------------------------------------------------------------------- lora repo

def push_lora(
    settings: FactorySettings,
    char: str,
    model_version: str,
    files: Iterable[str],
) -> dict[str, Any]:
    """Copy LoRA files into ``<vault>/<char>/loras/<model_version>/`` and push to ``<char>-lora``."""
    if model_version not in MODEL_VERSIONS:
        raise VaultError(f"Unknown model_version '{model_version}'. Allowed: {', '.join(MODEL_VERSIONS)}")
    root = vault_root(settings, char)
    dst = root / "loras" / model_version
    dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    for f in files:
        p = Path(f).expanduser()
        if not p.is_file():
            raise VaultError(f"LoRA file not found: {p}")
        shutil.copy2(p, dst / p.name)
        copied += 1
    sums, n = _sums_text(root, ["loras"])
    _, lora_repo = repo_ids(settings, char)
    api = _api(settings, write=True)
    _ensure_repo(api, lora_repo, "model")
    api.upload_folder(
        repo_id=lora_repo,
        repo_type="model",
        folder_path=str(root),
        allow_patterns=["loras/**", "manifest.json"],
        commit_message=f"lora {char}/{model_version}",
        token=settings.hf_token_write.strip(),
    )
    api.upload_file(
        path_or_fileobj=sums.encode("utf-8"),
        path_in_repo="SHA256SUMS",
        repo_id=lora_repo,
        repo_type="model",
        commit_message=f"checksums {char}",
        token=settings.hf_token_write.strip(),
    )
    return {"repo": lora_repo, "model_version": model_version, "copied": copied, "files": n}


def pull_lora(settings: FactorySettings, char: str, dest: str | None = None) -> dict[str, Any]:
    """Download ``<char>-lora`` into the local vault (or ``dest``) and verify checksums."""
    from huggingface_hub import snapshot_download

    _, lora_repo = repo_ids(settings, char)
    target = Path(dest).expanduser() if dest else vault_root(settings, char)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=lora_repo, repo_type="model", local_dir=str(target),
        token=settings.hf_token.strip() or None,
    )
    return {"repo": lora_repo, "dest": str(target), "checksum_problems": verify_sums(target)}


# --------------------------------------------------------------------------- introspection

def list_vault(settings: FactorySettings, char: str) -> dict[str, Any]:
    """List files in both HF repos (read token) + the local mirror summary."""
    api = _api(settings)
    refs_repo, lora_repo = repo_ids(settings, char)
    out: dict[str, Any] = {"character": char, "refs_repo": refs_repo, "lora_repo": lora_repo, "repos": {}}
    for repo, kind in ((refs_repo, "dataset"), (lora_repo, "model")):
        try:
            files = api.list_repo_files(repo_id=repo, repo_type=kind, token=settings.hf_token.strip() or None)
            out["repos"][repo] = {"exists": True, "files": files}
        except Exception as exc:  # noqa: BLE001
            out["repos"][repo] = {"exists": False, "error": type(exc).__name__}
    root = vault_root(settings, char)
    out["local_root"] = str(root)
    out["local_exists"] = root.exists()
    return out
