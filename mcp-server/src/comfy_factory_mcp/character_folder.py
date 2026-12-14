"""Character-folder scanner: the on-disk reference layout and its JSON sidecar.

The sheet needs to know *which* images of a character exist and what each one is for. That lives
beside the character, under ``outputs/<project>/characters/<char_id>/``:

    characters/<char_id>/
        character.json          optional sidecar (schema below)
        face/*.png              portraits: the identity anchor
        body/*.png              full-body shots: build and proportions
        outfits/*.png           wardrobe
        props/*.png             signature props (optional)
        master_portrait.png     the legacy FLUX.1 anchor, read as a face reference when face/ is empty

The sidecar is optional, because the folder convention alone is enough for the common case. When it
is present it can name the references explicitly and supply the identity text::

    {
      "schema_version": "1.0.0",
      "char_id": "char_elena",
      "name": "Elena Vance",
      "appearance": "Late 30s, sharp grey eyes, dark auburn hair worn short.",
      "wardrobe": "Charcoal tailored coat over a cream blouse.",
      "references": [
        {"role": "face", "file": "face/portrait_01.png", "caption": "front-lit studio"},
        {"role": "body", "file": "body/full_01.png"},
        {"role": "outfit", "file": "outfits/coat.png"}
      ]
    }

``references`` wins when present; otherwise the role directories are scanned by convention. Sidecar
paths are resolved *inside* the character folder - a ``../`` that escapes it is refused rather than
read, because the sidecar is data that may have been written by something else.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from comfy_factory_mcp.character_sheet import MAX_REFERENCES, SheetReference

SIDECAR_NAME = "character.json"

# Role -> the directory that holds that role's images.
ROLE_DIRS = {"face": "face", "body": "body", "outfit": "outfits", "prop": "props"}

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")

# The legacy FLUX.1 master portrait doubles as a face reference when face/ is empty.
LEGACY_FACE_FILE = "master_portrait.png"

# How many images to take from each role directory. Without a quota one role holding thirty stills
# would crowd out the others and blow the model's reference cap.
DEFAULT_ROLE_QUOTA = {"face": 3, "body": 2, "outfit": 3, "prop": 2}


@dataclass(frozen=True)
class CharacterFolder:
    """What the scanner found for one character."""

    char_id: str
    directory: Path
    references: tuple[SheetReference, ...]
    name: str = ""
    appearance: str = ""
    wardrobe: str = ""
    sidecar: dict[str, Any] | None = None
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "char_id": self.char_id,
            "directory": str(self.directory),
            "name": self.name,
            "appearance": self.appearance,
            "wardrobe": self.wardrobe,
            "reference_count": len(self.references),
            "references": [
                {"role": r.role, "path": str(r.path), "caption": r.caption}
                for r in self.references
            ],
            "warnings": list(self.warnings),
        }


def _resolve_within(base: Path, relative: str) -> Path | None:
    """Resolve a sidecar-declared relative path, refusing anything outside ``base``.

    The sidecar is untrusted data: a ``../../`` entry must not turn into a read of an arbitrary file.
    """
    try:
        candidate = (base / relative).resolve()
        candidate.relative_to(base.resolve())
    except (OSError, ValueError):
        return None
    return candidate


def load_sidecar(char_dir: Path) -> tuple[dict[str, Any] | None, list[str]]:
    """Read ``character.json`` if it exists, tolerating a malformed one with a warning."""
    path = char_dir / SIDECAR_NAME
    if not path.is_file():
        return None, []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, [f"{SIDECAR_NAME} could not be read ({exc}); falling back to the folder convention."]
    if not isinstance(payload, dict):
        return None, [f"{SIDECAR_NAME} must contain a JSON object; falling back to the folder convention."]
    return payload, []


def _images_in(directory: Path) -> list[Path]:
    """Every image file directly inside ``directory``, in a stable order."""
    if not directory.is_dir():
        return []
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def _references_from_sidecar(
    char_dir: Path, entries: Any
) -> tuple[list[SheetReference], list[str]]:
    """Read an explicit ``references`` list, refusing anything outside the character folder."""
    references: list[SheetReference] = []
    warnings: list[str] = []
    if not isinstance(entries, list):
        return [], [f"{SIDECAR_NAME} 'references' must be a list; falling back to the folder convention."]
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            warnings.append(f"references[{index}] is not an object; ignored.")
            continue
        role = str(entry.get("role") or "").strip()
        relative = str(entry.get("file") or entry.get("path") or "").strip()
        if not relative:
            warnings.append(f"references[{index}] has no 'file'; ignored.")
            continue
        resolved = _resolve_within(char_dir, relative)
        if resolved is None:
            warnings.append(
                f"references[{index}] path '{relative}' escapes the character folder; refused."
            )
            continue
        if not resolved.is_file():
            warnings.append(f"references[{index}] path '{relative}' does not exist; ignored.")
            continue
        if resolved.suffix.lower() not in IMAGE_SUFFIXES:
            warnings.append(f"references[{index}] path '{relative}' is not an image; ignored.")
            continue
        try:
            references.append(
                SheetReference(role=role, path=resolved, caption=str(entry.get("caption") or ""))
            )
        except ValueError as exc:
            warnings.append(f"references[{index}]: {exc}")
    return references, warnings


def references_by_convention(
    char_dir: Path, quota: dict[str, int] | None = None
) -> tuple[list[SheetReference], list[str]]:
    """Discover references from the role directories, capped per role.

    Public because the character sync writes this same list into the sidecar: the sweep and the
    scanner must agree on which images a folder offers, or a sheet would silently use a different
    set from the one the sidecar records.
    """
    quota = quota or DEFAULT_ROLE_QUOTA
    references: list[SheetReference] = []
    warnings: list[str] = []
    for role in ("face", "body", "outfit", "prop"):
        found = _images_in(char_dir / ROLE_DIRS[role])
        limit = quota.get(role, 0)
        taken = found[:limit]
        if len(found) > len(taken):
            warnings.append(
                f"{ROLE_DIRS[role]}/ holds {len(found)} image(s); using the first {len(taken)}."
            )
        references.extend(SheetReference(role=role, path=path) for path in taken)
    if not any(ref.role == "face" for ref in references):
        legacy = char_dir / LEGACY_FACE_FILE
        if legacy.is_file():
            references.insert(
                0, SheetReference(role="face", path=legacy, caption="master portrait")
            )
    return references, warnings


def scan_character_folder(
    char_dir: Path,
    *,
    char_id: str = "",
    quota: dict[str, int] | None = None,
    max_references: int = MAX_REFERENCES,
) -> CharacterFolder:
    """Find a character's references and identity text.

    A sidecar ``references`` list wins; otherwise the role directories are scanned by convention. The
    result is truncated to ``max_references`` (the model's cap) with a warning, so a well-stocked
    folder degrades predictably instead of failing at submit time.
    """
    resolved_id = char_id or char_dir.name
    if not char_dir.is_dir():
        return CharacterFolder(
            char_id=resolved_id,
            directory=char_dir,
            references=(),
            warnings=(
                f"No character folder at {char_dir}. Create it and add face/ and body/ images.",
            ),
        )

    sidecar, warnings = load_sidecar(char_dir)
    if sidecar is not None and sidecar.get("references"):
        references, ref_warnings = _references_from_sidecar(char_dir, sidecar["references"])
        warnings.extend(ref_warnings)
        if not references:
            warnings.append("No usable entry in the sidecar's 'references'; scanning directories instead.")
            references, conv_warnings = references_by_convention(
                char_dir, quota or DEFAULT_ROLE_QUOTA
            )
            warnings.extend(conv_warnings)
    else:
        references, conv_warnings = references_by_convention(char_dir, quota or DEFAULT_ROLE_QUOTA)
        warnings.extend(conv_warnings)

    if len(references) > max_references:
        warnings.append(
            f"{len(references)} reference(s) found; using the first {max_references} "
            "(FLUX.3 takes at most that many)."
        )
        references = references[:max_references]

    payload = sidecar or {}
    return CharacterFolder(
        char_id=str(payload.get("char_id") or resolved_id),
        directory=char_dir,
        references=tuple(references),
        name=str(payload.get("name") or ""),
        appearance=str(payload.get("appearance") or ""),
        wardrobe=str(payload.get("wardrobe") or ""),
        sidecar=sidecar,
        warnings=tuple(warnings),
    )
