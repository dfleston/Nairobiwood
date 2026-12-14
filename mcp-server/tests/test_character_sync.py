"""Character sync: cast folders + sidecars from the bible, and the optional folder sweep.

The sync is the step between "a story exists" and "the cast is ready to receive photos". It has two
passes because they answer different questions, and the sweep is opt-in because it *replaces* the
references list - so the tests care as much about what it does not touch as about what it writes.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from comfy_factory_mcp.character_folder import DEFAULT_ROLE_QUOTA, SIDECAR_NAME
from comfy_factory_mcp.character_sync import sync_characters
from comfy_factory_mcp.config import FactorySettings, ensure_data_dirs
from comfy_factory_mcp.image_normalize import available_decoder

PROJECT = "proj"
CAST = [
    {
        "id": "char_a",
        "name": "Amonu",
        "appearance": "Tall broad warrior, scarred forearms.",
        "default_wardrobe": "Leather and cloth war dress.",
    },
    {
        "id": "char_b",
        "name": "Selas",
        "appearance": "Lean elder, shaved head.",
        "default_wardrobe": "White cloth wrap.",
    },
]


def _settings(tmp_path: Path, cast: list[dict] | None = None) -> FactorySettings:
    settings = FactorySettings(_env_file=None, factory_data_dir=tmp_path / "factory")
    ensure_data_dirs(settings)
    outputs = settings.outputs_dir / PROJECT
    outputs.mkdir(parents=True, exist_ok=True)
    bible = {
        "schema_version": "1.2.0",
        "project": {"id": PROJECT},
        "assets": {"characters": CAST if cast is None else cast},
    }
    (outputs / "project.json").write_text(json.dumps(bible), encoding="utf-8")
    return settings


def _png(path: Path, size: int = 8) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (size, size), (10, 20, 30)).save(path)


def _char_dir(settings: FactorySettings, cid: str = "char_a") -> Path:
    return settings.outputs_dir / PROJECT / "characters" / cid


def _sidecar(settings: FactorySettings, cid: str = "char_a") -> dict:
    return json.loads((_char_dir(settings, cid) / SIDECAR_NAME).read_text(encoding="utf-8"))


def _write_sidecar(settings: FactorySettings, payload: dict, cid: str = "char_a") -> None:
    (_char_dir(settings, cid) / SIDECAR_NAME).write_text(json.dumps(payload), encoding="utf-8")


def test_creates_a_folder_and_sidecar_for_every_character(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    result = sync_characters(settings, PROJECT)

    assert result.scanned is False
    assert [char.char_id for char in result.characters] == ["char_a", "char_b"]
    for cid in ("char_a", "char_b"):
        char_dir = _char_dir(settings, cid)
        assert (char_dir / SIDECAR_NAME).is_file()
        # The four role directories are what make the convention discoverable by hand.
        for role in ("face", "body", "outfits", "props"):
            assert (char_dir / role).is_dir(), role


def test_sidecar_carries_the_identity_from_the_bible(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    sync_characters(settings, PROJECT)

    payload = _sidecar(settings)
    assert payload["char_id"] == "char_a"
    assert payload["name"] == "Amonu"
    assert payload["appearance"] == CAST[0]["appearance"]
    assert payload["wardrobe"] == CAST[0]["default_wardrobe"]
    assert payload["references"] == []
    assert "_how_to_tag" in payload


def test_missing_bible_says_what_to_do(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    (settings.outputs_dir / PROJECT / "project.json").unlink()

    with pytest.raises(FileNotFoundError) as excinfo:
        sync_characters(settings, PROJECT)
    message = str(excinfo.value)
    assert "No project bible" in message
    assert "import_or_init_story_bible" in message


def test_unknown_char_id_lists_the_cast(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    with pytest.raises(ValueError) as excinfo:
        sync_characters(settings, PROJECT, char_id="char_nope")
    message = str(excinfo.value)
    assert "char_nope" in message
    assert "char_a" in message and "char_b" in message


def test_char_id_limits_the_work_to_one_character(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    result = sync_characters(settings, PROJECT, char_id="char_b")

    assert [char.char_id for char in result.characters] == ["char_b"]
    assert (_char_dir(settings, "char_b") / SIDECAR_NAME).is_file()
    assert not _char_dir(settings, "char_a").exists()


def test_without_scan_existing_references_are_kept_untouched(tmp_path: Path) -> None:
    """The default pass must never rewrite somebody's tagging."""
    settings = _settings(tmp_path)
    sync_characters(settings, PROJECT)
    _png(_char_dir(settings) / "face" / "portrait.png")
    _write_sidecar(
        settings,
        {
            "char_id": "char_a",
            "references": [{"role": "face", "file": "face/portrait.png", "caption": "mine"}],
        },
    )

    sync_characters(settings, PROJECT)

    assert _sidecar(settings)["references"] == [
        {"role": "face", "file": "face/portrait.png", "caption": "mine"}
    ]


def test_scan_writes_the_folders_images_into_references(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    sync_characters(settings, PROJECT)
    _png(_char_dir(settings) / "face" / "a.png")
    _png(_char_dir(settings) / "body" / "b.png")
    _png(_char_dir(settings) / "outfits" / "c.png")

    sync_characters(settings, PROJECT, scan=True)

    references = _sidecar(settings)["references"]
    assert [(ref["role"], ref["file"]) for ref in references] == [
        ("face", "face/a.png"),
        ("body", "body/b.png"),
        ("outfit", "outfits/c.png"),
    ]


def test_scan_applies_the_same_role_quota_as_the_scanner(tmp_path: Path) -> None:
    """A folder holding more than the quota must record only what a sheet would actually use."""
    settings = _settings(tmp_path)
    sync_characters(settings, PROJECT)
    for index in range(DEFAULT_ROLE_QUOTA["face"] + 2):
        _png(_char_dir(settings) / "face" / f"f{index}.png")

    result = sync_characters(settings, PROJECT, scan=True)

    face_refs = [ref for ref in _sidecar(settings)["references"] if ref["role"] == "face"]
    assert len(face_refs) == DEFAULT_ROLE_QUOTA["face"]
    assert any("using the first" in warning for warning in result.warnings)


def test_scan_keeps_a_caption_it_can_match_back(tmp_path: Path) -> None:
    """Re-sweeping must not throw away hand-written captions for images still present."""
    settings = _settings(tmp_path)
    sync_characters(settings, PROJECT)
    _png(_char_dir(settings) / "face" / "a.png")
    _write_sidecar(
        settings,
        {
            "char_id": "char_a",
            "references": [{"role": "face", "file": "face/a.png", "caption": "front-lit studio"}],
        },
    )

    sync_characters(settings, PROJECT, scan=True)

    assert _sidecar(settings)["references"] == [
        {"role": "face", "file": "face/a.png", "caption": "front-lit studio"}
    ]


def test_scan_drops_a_reference_whose_file_is_gone(tmp_path: Path) -> None:
    """That is the point of re-sweeping: the JSON ends up describing what is on disk now."""
    settings = _settings(tmp_path)
    sync_characters(settings, PROJECT)
    _png(_char_dir(settings) / "face" / "here.png")
    _write_sidecar(
        settings,
        {
            "char_id": "char_a",
            "references": [{"role": "face", "file": "face/deleted.png", "caption": "gone"}],
        },
    )

    sync_characters(settings, PROJECT, scan=True)

    assert [ref["file"] for ref in _sidecar(settings)["references"]] == ["face/here.png"]


def test_second_run_creates_no_new_folders(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    first = sync_characters(settings, PROJECT)
    second = sync_characters(settings, PROJECT)

    assert first.characters[0].folders_created, "the first pass should report creating folders"
    assert second.characters[0].folders_created == (), "the second pass must be a no-op on folders"


def test_scan_converts_heic_before_sweeping(tmp_path: Path) -> None:
    """A folder of iPhone photos must not sweep as empty."""
    if available_decoder() is None:
        pytest.skip("no HEIC decoder on this host")
    from PIL import Image

    settings = _settings(tmp_path)
    sync_characters(settings, PROJECT)
    face_dir = _char_dir(settings) / "face"
    source = face_dir / "shot.png"
    _png(source, size=32)
    heic = face_dir / "shot.HEIC"
    made = subprocess.run(
        ["sips", "-s", "format", "heic", str(source), "--out", str(heic)],
        capture_output=True,
        text=True,
    )
    source.unlink()
    if made.returncode != 0 or not heic.is_file():
        pytest.skip("this host cannot write a HEIC fixture")
    # A PNG older than its HEIC is stale, so the sweep re-converts it.
    (face_dir / "shot.png").unlink(missing_ok=True)

    result = sync_characters(settings, PROJECT, scan=True)

    assert (face_dir / "shot.png").is_file()
    assert [path.name for path in result.converted] == ["shot.png"]
    assert [ref["file"] for ref in _sidecar(settings)["references"]] == ["face/shot.png"]


def test_scan_reports_the_photos_that_just_landed(tmp_path: Path) -> None:
    """"I added photos - did they land?" is the question `character-scan` exists to answer."""
    settings = _settings(tmp_path)
    sync_characters(settings, PROJECT)
    _png(_char_dir(settings) / "face" / "first.png")
    _write_sidecar(
        settings,
        {
            "char_id": "char_a",
            "references": [{"role": "face", "file": "face/first.png", "caption": "kept"}],
        },
    )
    _png(_char_dir(settings) / "face" / "second.png")

    char = sync_characters(settings, PROJECT, scan=True).characters[0]

    assert char.references_added == ("face/second.png",)
    assert char.references_removed == ()
    assert [ref["file"] for ref in char.references] == ["face/first.png", "face/second.png"]


def test_scan_reports_a_reference_whose_file_disappeared(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    sync_characters(settings, PROJECT)
    _png(_char_dir(settings) / "face" / "here.png")
    _write_sidecar(
        settings,
        {
            "char_id": "char_a",
            "references": [
                {"role": "face", "file": "face/here.png", "caption": ""},
                {"role": "body", "file": "body/gone.png", "caption": ""},
            ],
        },
    )

    char = sync_characters(settings, PROJECT, scan=True).characters[0]

    assert char.references_removed == ("body/gone.png",)
    assert char.references_added == ()