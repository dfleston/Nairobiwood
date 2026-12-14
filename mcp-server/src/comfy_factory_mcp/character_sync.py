"""Create the cast's reference folders and sidecars from the project bible.

Two passes, exposed as two CLI commands, because they answer different questions:

1. ``character-sync`` - every character in ``project.json`` gets
   ``characters/<char_id>/{face,body,outfits,props}`` and a ``character.json`` carrying its identity
   text. Run it after staging a story and the whole cast is ready to receive photos.
2. ``character-scan`` - sweeps each folder for images and writes them into the sidecar's
   ``references``, reporting what was added and removed. Run it after dropping photos in, so the JSON
   says exactly which pictures the sheet will use, in which role. Without it the sheet still works -
   the scanner falls back to the folder convention - but the sidecar stays empty and you cannot see,
   pin or caption the set.

They are separate on purpose: the sweep *replaces* ``references``. Captions survive it (matched back
by role+file), but a reference to a file that is no longer there does not, which is the point of
re-scanning. Keeping that behind its own command means nobody loses a hand-made reference list by
re-running the setup step.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from comfy_factory_mcp.character_folder import (
    ROLE_DIRS,
    SIDECAR_NAME,
    references_by_convention,
)
from comfy_factory_mcp.config import FactorySettings
from comfy_factory_mcp.image_normalize import normalize_character_folder

SIDECAR_SCHEMA_VERSION = "1.0.0"

# Every character folder gets the same four role directories, so the convention is discoverable
# without reading any documentation.
ROLE_DIRECTORIES = tuple(ROLE_DIRS[role] for role in ("face", "body", "outfit", "prop"))

HOW_TO_TAG: dict[str, Any] = {
    "folder_convention": (
        "Drop images into face/, body/, outfits/, props/. The sheet compiler picks them up "
        "automatically, in that role order, capped at 3 face / 2 body / 3 outfit / 2 prop. "
        "A file named master_portrait.png here is read as a face reference when face/ is empty. "
        "HEIC photos are converted to PNG in place automatically."
    ),
    "explicit_list": (
        "To control order, roles or captions, list them in 'references' - it wins over the folder "
        'convention. Each entry: {"role": "face|body|outfit|prop", "file": "face/portrait_01.png", '
        '"caption": "front-lit studio"}. Paths are confined to this folder; a ../ that escapes it '
        "is refused."
    ),
    "roles": {
        "face": "the identity anchor - facial structure, age, skin tone",
        "body": "build and proportions",
        "outfit": "wardrobe",
        "prop": "signature props (optional)",
    },
    "identity_text": (
        "'name', 'appearance' and 'wardrobe' are filled from project.json (assets.characters) and "
        "OVERRIDE the bible for this character. Editing them here is how you give one character a "
        "different age or wardrobe; editing the bible and re-running the sync refreshes every "
        "sidecar at once."
    ),
    "max_references": 10,
}


@dataclass(frozen=True)
class SyncedCharacter:
    """What the sync did for one character."""

    char_id: str
    name: str
    folder: Path
    folders_created: tuple[str, ...]
    references: tuple[dict[str, str], ...]
    references_added: tuple[str, ...] = ()
    references_removed: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "char_id": self.char_id,
            "name": self.name,
            "folder": str(self.folder),
            "folders_created": list(self.folders_created),
            "reference_count": len(self.references),
            # What changed since the sidecar was last written - the answer to "did my new photos
            # land?" without diffing JSON by hand.
            "references_added": list(self.references_added),
            "references_removed": list(self.references_removed),
            "references": list(self.references),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class CharacterSyncResult:
    project_name: str
    bible_path: Path
    scanned: bool
    characters: tuple[SyncedCharacter, ...]
    converted: tuple[Path, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": "characters_synced",
            "project_name": self.project_name,
            "bible_path": str(self.bible_path),
            "scanned": self.scanned,
            "character_count": len(self.characters),
            "converted_references": [str(path) for path in self.converted],
            "characters": [char.to_dict() for char in self.characters],
            "warnings": list(self.warnings),
        }


def load_bible(settings: FactorySettings, project_name: str) -> tuple[Path, dict[str, Any]]:
    """Read a project's staged bible, saying what to do when it is missing or unusable."""
    bible_path = settings.outputs_dir / project_name / "project.json"
    if not bible_path.is_file():
        raise FileNotFoundError(
            f"No project bible at {bible_path}. Stage the story first "
            "(import_or_init_story_bible, or StudioMode's Production Bible step); the sync reads "
            "the cast from project.json -> assets.characters."
        )
    try:
        bible = json.loads(bible_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{bible_path} is not valid JSON: {exc}") from exc
    if not isinstance(bible, dict):
        raise ValueError(f"{bible_path} must contain a JSON object.")
    return bible_path, bible


def _existing_references(sidecar_path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """References already in the sidecar, as plain dicts; tolerate a malformed file."""
    if not sidecar_path.is_file():
        return [], []
    try:
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [], [f"{SIDECAR_NAME} could not be read ({exc}); rewriting it."]
    if not isinstance(payload, dict):
        return [], [f"{SIDECAR_NAME} was not a JSON object; rewriting it."]
    entries = payload.get("references")
    if not isinstance(entries, list):
        return [], []
    return [entry for entry in entries if isinstance(entry, dict) and entry.get("file")], []


def _caption_index(references: list[dict[str, Any]]) -> dict[tuple[str, str], str]:
    """Captions to carry across a re-sweep, keyed by role + normalised relative path."""
    index: dict[tuple[str, str], str] = {}
    for entry in references:
        caption = str(entry.get("caption") or "")
        if not caption:
            continue
        path = str(entry.get("file") or entry.get("path") or "").strip()
        if path:
            index[(str(entry.get("role") or ""), Path(path).as_posix())] = caption
    return index


def sync_characters(
    settings: FactorySettings,
    project_name: str,
    *,
    char_id: str | None = None,
    scan: bool = False,
) -> CharacterSyncResult:
    """Create the cast's folders and sidecars, optionally sweeping each folder for photos.

    ``char_id`` limits the work to one character. ``scan`` runs the second pass: HEIC photos are
    converted to PNG, and the folder's images are written into ``references`` - captions preserved,
    the set replaced by what is actually on disk.
    """
    bible_path, bible = load_bible(settings, project_name)
    cast = (bible.get("assets") or {}).get("characters") or []
    if not cast:
        raise ValueError(
            f"{bible_path} has no assets.characters; nothing to sync. "
            "Check the story was staged with its cast."
        )

    characters_dir = settings.outputs_dir / project_name / "characters"
    known = {str(char.get("id") or ""): char for char in cast if isinstance(char, dict) and char.get("id")}
    if char_id is not None:
        if char_id not in known:
            raise ValueError(
                f"Unknown character '{char_id}'. This project has: {sorted(known)}."
            )
        selected = [known[char_id]]
    else:
        selected = [known[key] for key in known]

    synced: list[SyncedCharacter] = []
    converted: list[Path] = []
    warnings: list[str] = []

    for char in selected:
        cid = str(char["id"])
        char_dir = characters_dir / cid
        char_dir.mkdir(parents=True, exist_ok=True)

        created: list[str] = []
        for role_dir in ROLE_DIRECTORIES:
            path = char_dir / role_dir
            if not path.is_dir():
                path.mkdir(parents=True, exist_ok=True)
                created.append(role_dir)

        sidecar_path = char_dir / SIDECAR_NAME
        existing, read_warnings = _existing_references(sidecar_path)
        char_warnings = [f"{cid}: {message}" for message in read_warnings]

        if scan:
            converted.extend(normalize_character_folder(char_dir))
            scanned, scan_warnings = references_by_convention(char_dir)
            char_warnings.extend(f"{cid}: {message}" for message in scan_warnings)
            captions = _caption_index(existing)
            references: list[dict[str, str]] = []
            for ref in scanned:
                relative = Path(ref.path).resolve().relative_to(char_dir.resolve()).as_posix()
                references.append(
                    {
                        "role": ref.role,
                        "file": relative,
                        "caption": captions.get((ref.role, relative), ref.caption),
                    }
                )
        else:
            # No sweep: keep whatever tagging is already there, untouched.
            references = [
                {
                    "role": str(entry.get("role") or ""),
                    "file": str(entry.get("file") or entry.get("path") or ""),
                    "caption": str(entry.get("caption") or ""),
                }
                for entry in existing
            ]

        # What changed since the sidecar was last written. For `character-scan` this is the whole
        # point: "I added photos, did they land?"
        previous_files = {
            (str(entry.get("role") or ""), str(entry.get("file") or entry.get("path") or ""))
            for entry in existing
        }
        current_files = {(ref["role"], ref["file"]) for ref in references}
        added = tuple(sorted(name for _, name in current_files - previous_files))
        removed = tuple(sorted(name for _, name in previous_files - current_files))

        payload = {
            "schema_version": SIDECAR_SCHEMA_VERSION,
            "char_id": cid,
            "name": str(char.get("name") or ""),
            "appearance": str(char.get("appearance") or "").strip(),
            "wardrobe": str(char.get("default_wardrobe") or "").strip(),
            "references": references,
            "_how_to_tag": HOW_TO_TAG,
        }
        sidecar_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        warnings.extend(char_warnings)
        synced.append(
            SyncedCharacter(
                char_id=cid,
                name=payload["name"],
                folder=char_dir,
                folders_created=tuple(created),
                references=tuple(references),
                references_added=added,
                references_removed=removed,
                warnings=tuple(char_warnings),
            )
        )

    return CharacterSyncResult(
        project_name=project_name,
        bible_path=bible_path,
        scanned=scan,
        characters=tuple(synced),
        converted=tuple(converted),
        warnings=tuple(warnings),
    )