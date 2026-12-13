"""Hugging Face character vault — offline unit tests (no network)."""

from __future__ import annotations

from pathlib import Path

import pytest

from comfy_factory_mcp import hf_vault
from comfy_factory_mcp.config import FactorySettings, ensure_data_dirs


def _settings(tmp_path: Path, **kw: object) -> FactorySettings:
    s = FactorySettings(factory_data_dir=tmp_path / "factory", **kw)
    ensure_data_dirs(s)
    return s


def test_repo_ids_use_prefix_and_suffixes() -> None:
    s = FactorySettings(hf_user="dfleston")
    assert hf_vault.repo_ids(s, "leinad") == ("dfleston/nw-leinad-refs", "dfleston/nw-leinad-lora")


def test_repo_ids_require_hf_user() -> None:
    s = FactorySettings(hf_user="")
    with pytest.raises(hf_vault.VaultError):
        hf_vault.repo_ids(s, "leinad")


def test_stage_refs_copies_media_and_sidecar_annotation(tmp_path: Path) -> None:
    s = _settings(tmp_path)
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.jpg").write_bytes(b"img")
    (src / "a.txt").write_text("leinad, caption", encoding="utf-8")
    (src / "b.mp4").write_bytes(b"vid")  # video is not copied into photos/

    counts = hf_vault.stage_refs(s, "leinad", photos=str(src))
    root = hf_vault.vault_root(s, "leinad")
    assert (root / "references" / "photos" / "a.jpg").is_file()
    assert (root / "references" / "photos" / "a.txt").is_file()  # sidecar carried
    assert not (root / "references" / "photos" / "b.mp4").exists()
    assert counts["photos"] == 1


def test_write_and_verify_sums_detects_tampering(tmp_path: Path) -> None:
    s = _settings(tmp_path)
    root = hf_vault.vault_root(s, "leinad")
    (root / "loras" / "ltx-2.3").mkdir(parents=True)
    target = root / "loras" / "ltx-2.3" / "x.safetensors"
    target.write_bytes(b"weights")
    assert hf_vault.write_sums(root) == 1
    assert hf_vault.verify_sums(root) == 0
    target.write_bytes(b"tampered")
    assert hf_vault.verify_sums(root) == 1


def test_push_lora_rejects_unknown_model_version(tmp_path: Path) -> None:
    s = _settings(tmp_path)
    with pytest.raises(hf_vault.VaultError):
        hf_vault.push_lora(s, "leinad", "bogus-1.0", [])


def test_push_refs_requires_write_token(tmp_path: Path) -> None:
    s = _settings(tmp_path, hf_user="dfleston", hf_token="read", hf_token_write="")
    with pytest.raises(hf_vault.VaultError, match="HF_TOKEN_WRITE"):
        hf_vault.push_refs(s, "leinad")
