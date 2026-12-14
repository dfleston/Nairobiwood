"""Convert reference images the pipeline cannot read into PNG, in place.

ComfyUI decodes PNG/JPEG/WebP, and the reference scanner only looks at those suffixes, so an
iPhone's HEIC photos are invisible to a character sheet until they are converted. The PNG lands
*beside* the original (``IMG_1234.HEIC`` -> ``IMG_1234.png``) rather than in a subdirectory, because
the scanner reads the role directories' direct children - a ``converted/`` folder inside ``face/``
would never be found.

Why not ffmpeg, which is the obvious tool: it decodes a HEIC's HEVC tile grid wrongly and says
nothing. On a 3088x2316 iPhone photo it emits **512x512**, with or without an explicit ``-map 0:0``,
which would quietly turn every reference into a thumbnail. The decoders below are the ones that get
the dimensions right: macOS ``sips`` (the OS's own HEIC decoder) and ``pillow-heif``.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

# HEIF is the container; HEIC is Apple's flavour of it. Both need converting.
HEIC_SUFFIXES = (".heic", ".heif")

_SIPS_TIMEOUT_SEC = 120


class ImageConversionError(RuntimeError):
    """Raised when a reference image cannot be converted and silence would hide the cause."""


def available_decoder() -> str | None:
    """Name of the HEIC decoder to use, or ``None`` when the host has neither."""
    if shutil.which("sips"):
        return "sips"
    try:
        import pillow_heif  # noqa: F401
    except ImportError:
        return None
    return "pillow-heif"


def _convert_with_sips(src: Path, dest: Path) -> None:
    proc = subprocess.run(
        ["sips", "-s", "format", "png", str(src), "--out", str(dest)],
        capture_output=True,
        text=True,
        timeout=_SIPS_TIMEOUT_SEC,
    )
    if proc.returncode != 0 or not dest.is_file():
        raise ImageConversionError(
            f"sips failed on {src.name}: {(proc.stderr or proc.stdout).strip()[:300]}"
        )


def _convert_with_pillow_heif(src: Path, dest: Path) -> None:
    import pillow_heif
    from PIL import Image

    pillow_heif.register_heif_opener()
    with Image.open(src) as image:
        image.convert("RGB").save(dest, "PNG")


def convert_to_png(src: Path, dest: Path | None = None) -> Path:
    """Convert one HEIC/HEIF image to PNG and return the PNG path.

    The original is left in place: the conversion is additive, so a bad conversion can be compared
    against its source instead of having replaced it.
    """
    src = Path(src)
    dest = Path(dest) if dest is not None else src.with_suffix(".png")
    decoder = available_decoder()
    if decoder is None:
        raise ImageConversionError(
            f"Cannot convert {src.name}: no HEIC decoder on this host. Install pillow-heif "
            "(pip install pillow-heif) or run on macOS, which provides sips. ffmpeg is not used "
            "because it decodes HEIC tile grids incorrectly and silently."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    if decoder == "sips":
        _convert_with_sips(src, dest)
    else:
        _convert_with_pillow_heif(src, dest)
    return dest


def heic_files(char_dir: Path) -> list[Path]:
    """Every HEIC/HEIF image in the role directories, in a stable order."""
    found: list[Path] = []
    for path in sorted(Path(char_dir).rglob("*")):
        if path.is_file() and path.suffix.lower() in HEIC_SUFFIXES:
            found.append(path)
    return found


def normalize_character_folder(char_dir: Path) -> list[Path]:
    """Convert every HEIC/HEIF image under a character folder to PNG; return the PNGs written.

    Idempotent: a PNG that is at least as new as its HEIC is left alone, so re-running a dry run or
    a render does not redo the work. Raises :class:`ImageConversionError` when there is HEIC work to
    do and no decoder, because the alternative - converting nothing and letting the scan come back
    empty - reports "no reference images", which points at the wrong problem entirely.
    """
    char_dir = Path(char_dir)
    pending: list[tuple[Path, Path]] = []
    for src in heic_files(char_dir):
        dest = src.with_suffix(".png")
        if dest.is_file() and dest.stat().st_mtime >= src.stat().st_mtime:
            continue
        pending.append((src, dest))

    if not pending:
        return []
    if available_decoder() is None:
        names = ", ".join(src.name for src, _ in pending[:5])
        raise ImageConversionError(
            f"{len(pending)} HEIC reference image(s) need converting ({names}"
            f"{', ...' if len(pending) > 5 else ''}) but this host has no HEIC decoder. Install "
            "pillow-heif (pip install pillow-heif) or run on macOS, which provides sips."
        )

    converted: list[Path] = []
    for src, dest in pending:
        converted.append(convert_to_png(src, dest))
    return converted
