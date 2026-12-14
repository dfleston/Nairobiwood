"""HEIC/HEIF reference normalization.

The conversion is what makes an iPhone reference folder usable at all: the scanner reads only
PNG/JPEG/WebP and ComfyUI cannot decode HEIC, so without it a folder full of photos scans as empty
and the sheet silently comes back text-only.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from comfy_factory_mcp import image_normalize as imgn
from comfy_factory_mcp.image_normalize import (
    ImageConversionError,
    heic_files,
    normalize_character_folder,
)

has_decoder = imgn.available_decoder() is not None
needs_decoder = pytest.mark.skipif(not has_decoder, reason="no HEIC decoder on this host")


def _make_heic(path: Path, width: int = 64, height: int = 48) -> bool:
    """Write a real HEIC at ``path`` via the host decoder. False when the host cannot."""
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    png = path.with_suffix(".src.png")
    Image.new("RGB", (width, height), (120, 90, 60)).save(png)
    proc = subprocess.run(
        ["sips", "-s", "format", "heic", str(png), "--out", str(path)],
        capture_output=True,
        text=True,
    )
    png.unlink(missing_ok=True)
    return proc.returncode == 0 and path.is_file()


def test_heic_files_finds_both_suffixes_case_insensitively(tmp_path: Path) -> None:
    (tmp_path / "face").mkdir()
    (tmp_path / "body").mkdir()
    (tmp_path / "face" / "a.HEIC").write_bytes(b"x")
    (tmp_path / "face" / "b.heif").write_bytes(b"x")
    (tmp_path / "body" / "c.HeIc").write_bytes(b"x")
    (tmp_path / "face" / "already.png").write_bytes(b"x")
    (tmp_path / "face" / "notes.txt").write_bytes(b"x")

    found = {path.name for path in heic_files(tmp_path)}
    assert found == {"a.HEIC", "b.heif", "c.HeIc"}


def test_normalize_is_a_no_op_when_there_are_no_heic_files(tmp_path: Path) -> None:
    (tmp_path / "face").mkdir()
    (tmp_path / "face" / "portrait.png").write_bytes(b"x")
    assert normalize_character_folder(tmp_path) == []


def test_normalize_skips_a_png_that_is_at_least_as_new_as_its_heic(tmp_path: Path) -> None:
    """Idempotency: a re-run (or a dry run after a render) must not redo the work."""
    heic = tmp_path / "face" / "a.HEIC"
    heic.parent.mkdir(parents=True)
    heic.write_bytes(b"x")
    png = heic.with_suffix(".png")
    png.write_bytes(b"y")  # written after the HEIC, so it is up to date

    assert normalize_character_folder(tmp_path) == []


def test_normalize_raises_when_work_is_pending_and_no_decoder_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Silence here would surface as "no reference images", which names the wrong problem."""
    (tmp_path / "face").mkdir()
    (tmp_path / "face" / "a.HEIC").write_bytes(b"x")
    monkeypatch.setattr(imgn, "available_decoder", lambda: None)

    with pytest.raises(ImageConversionError) as excinfo:
        normalize_character_folder(tmp_path)

    message = str(excinfo.value)
    assert "a.HEIC" in message
    assert "pillow-heif" in message
    assert "sips" in message


@needs_decoder
def test_normalize_converts_in_place_at_full_resolution(tmp_path: Path) -> None:
    """The PNG lands beside its HEIC, at the source's dimensions.

    A ``converted/`` subdirectory would be invisible to the scanner, which reads the role
    directories' direct children; and a wrong size here is invisible until every sheet is worse.
    """
    heic = tmp_path / "face" / "IMG_0001.HEIC"
    if not _make_heic(heic, width=64, height=48):
        pytest.skip("this host cannot write a HEIC fixture")

    converted = normalize_character_folder(tmp_path)

    assert [path.name for path in converted] == ["IMG_0001.png"]
    png = heic.with_suffix(".png")
    assert png.is_file()
    assert png.parent == heic.parent, "the PNG must sit beside the HEIC, not in a subfolder"

    from PIL import Image

    with Image.open(png) as image:
        assert image.size == (64, 48)

    # The source is left alone, so a bad conversion can be compared against it.
    assert heic.is_file()


@needs_decoder
def test_normalize_is_idempotent_after_converting(tmp_path: Path) -> None:
    heic = tmp_path / "face" / "IMG_0002.HEIC"
    if not _make_heic(heic):
        pytest.skip("this host cannot write a HEIC fixture")

    assert len(normalize_character_folder(tmp_path)) == 1
    assert normalize_character_folder(tmp_path) == []


def test_convert_to_png_writes_beside_the_source_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A subfolder would be invisible to the scanner, which reads role dirs' direct children."""
    src = tmp_path / "body" / "shot.HEIC"
    src.parent.mkdir(parents=True)
    src.write_bytes(b"x")
    written: list[Path] = []

    def _fake_convert(source: Path, dest: Path) -> None:
        dest.write_bytes(b"png")
        written.append(dest)

    monkeypatch.setattr(imgn, "available_decoder", lambda: "sips")
    monkeypatch.setattr(imgn, "_convert_with_sips", _fake_convert)

    result = imgn.convert_to_png(src)

    assert result == tmp_path / "body" / "shot.png"
    assert result.parent == src.parent
    assert written == [result]


def test_convert_to_png_honours_an_explicit_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "body" / "shot.HEIC"
    src.parent.mkdir(parents=True)
    src.write_bytes(b"x")
    dest = tmp_path / "elsewhere" / "renamed.png"

    monkeypatch.setattr(imgn, "available_decoder", lambda: "sips")
    monkeypatch.setattr(
        imgn, "_convert_with_sips", lambda source, target: target.write_bytes(b"png")
    )

    result = imgn.convert_to_png(src, dest)

    assert result == dest
    assert dest.is_file()
