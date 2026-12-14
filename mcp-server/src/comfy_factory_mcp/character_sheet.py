"""Character-sheet compiler: a character's description + references -> a FLUX.3 sheet prompt.

A character sheet is the canonical identity anchor: one image showing the same person from several
angles, which the keyframe stage is then held against. FLUX.3 makes it a *multi-reference*
generation (``ReferenceMultiLatent``), so the compiler's real job is not the panel geometry - it is
telling the model **what each reference image is for**, so it cannot blend a face from one reference
with proportions from another.

Two decisions are baked in here, both recorded in ``flux3_ground_truth.md``:

* **Layout is prose.** ``CreateBoundingBoxes``/``Flux3LayoutPrompt`` are ``is_experimental`` and the
  bbox coordinate units are unconfirmed (ComfyUI's own chain divides by 1000, BFL's README says 0-1 -
  a 1000x silent error), so the default path describes the panels in words.
  :func:`compile_sheet_boxes` emits a correctly-ordered payload for the opt-in path, but no node
  consumes it yet.
* **The layout is a parameter, not hard-coded geometry.** :func:`resolve_layout` selects a
  :class:`SheetLayout`, so the canvas and its panels are data.

Everything here is pure: no filesystem, no network, no pod. The scanner
(:mod:`comfy_factory_mcp.character_folder`) finds the references and ``ShotDirector`` does the
rendering, which is what makes ``dry_run`` a genuinely useful preview.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# The *model's* cap: FLUX.3 takes up to 10 references. The node itself is an Autogrow allowing 99, so
# this is the binding limit, not the graph's.
MAX_REFERENCES = 10

# Reference roles, in the order they anchor a sheet: the face comes first because it is what every
# other panel and every later keyframe is checked against.
REFERENCE_ROLES = ("face", "body", "outfit", "prop")

# What each reference is *for*, in the prompt. This is the per-reference role discipline: without it
# the model averages the references into one blurry face.
ROLE_INSTRUCTION = {
    "face": "is the identity anchor - copy its facial structure, age and skin tone exactly",
    "body": "defines build, height and body proportions",
    "outfit": "defines the wardrobe, fabrics and colours",
    "prop": "shows a signature prop or accessory that must stay consistent",
}

DEFAULT_NEGATIVE_PROMPT = (
    "mismatched identity between panels, different person per panel, text, labels, watermark, "
    "signature, cluttered background, cropped head, extra limbs, deformed hands"
)


@dataclass(frozen=True)
class SheetPanel:
    """One panel of a sheet: where it sits on the canvas, and what it shows."""

    name: str
    x: int
    y: int
    width: int
    height: int
    instruction: str

    def bbox(self, canvas_width: int, canvas_height: int) -> tuple[float, float, float, float]:
        """This panel as a normalised ``[y_min, x_min, y_max, x_max]`` box.

        That key order is BFL's, and it is deliberately *not* ``[x1, y1, x2, y2]`` - getting it wrong
        silently transposes every box (``flux3_ground_truth.md`` section 4).
        """
        if canvas_width <= 0 or canvas_height <= 0:
            raise ValueError("canvas dimensions must be positive")
        return (
            self.y / canvas_height,
            self.x / canvas_width,
            (self.y + self.height) / canvas_height,
            (self.x + self.width) / canvas_width,
        )


@dataclass(frozen=True)
class SheetLayout:
    """A canvas and the panels on it. Geometry is data so a new layout is a new instance."""

    name: str
    width: int
    height: int
    panels: tuple[SheetPanel, ...]
    prose: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "panels": [
                {
                    "name": p.name,
                    "x": p.x,
                    "y": p.y,
                    "width": p.width,
                    "height": p.height,
                    "instruction": p.instruction,
                }
                for p in self.panels
            ],
            "prose": self.prose,
        }

    def validate(self) -> None:
        """Panels must fit inside the canvas, and the canvas must be VAE-friendly."""
        for dim in (self.width, self.height):
            if dim <= 0 or dim % 32 != 0:
                raise ValueError(
                    f"layout '{self.name}': canvas {self.width}x{self.height} must have both "
                    "dimensions positive and divisible by 32"
                )
        for panel in self.panels:
            if panel.x < 0 or panel.y < 0:
                raise ValueError(f"layout '{self.name}': panel '{panel.name}' starts off-canvas")
            if panel.x + panel.width > self.width or panel.y + panel.height > self.height:
                raise ValueError(
                    f"layout '{self.name}': panel '{panel.name}' "
                    f"({panel.width}x{panel.height} at {panel.x},{panel.y}) overflows the canvas"
                )


# Three full-height 512-wide panels side by side, plus a head-and-shoulders inset in the upper right.
# 512 * 3 = 1536 exactly, so the panels tile the canvas with no gutter.
STANDARD_LAYOUT = SheetLayout(
    name="standard",
    width=1536,
    height=864,
    panels=(
        SheetPanel(
            "front",
            0,
            0,
            512,
            864,
            "full-body front view, standing straight, arms relaxed at the sides, facing the camera",
        ),
        SheetPanel(
            "three-quarter",
            512,
            0,
            512,
            864,
            "full-body three-quarter view, turned about 45 degrees to the character's right",
        ),
        SheetPanel(
            "profile",
            1024,
            0,
            512,
            864,
            "full-body profile view, seen from the character's left",
        ),
        SheetPanel(
            "head",
            1152,
            0,
            384,
            384,
            "head-and-shoulders close-up inset, neutral expression, eyes open, looking at the camera",
        ),
    ),
    prose=(
        "three full-height panels side by side, read left to right, with a head-and-shoulders "
        "close-up inset in the upper right corner"
    ),
)

# A single head-and-shoulders panel: the quick identity anchor, when only the face matters.
HEADSHOT_LAYOUT = SheetLayout(
    name="headshot",
    width=1024,
    height=1024,
    panels=(
        SheetPanel(
            "head",
            0,
            0,
            1024,
            1024,
            "head-and-shoulders portrait, neutral expression, eyes open, looking at the camera",
        ),
    ),
    prose="a single head-and-shoulders portrait filling the frame",
)

LAYOUTS: dict[str, SheetLayout] = {layout.name: layout for layout in (STANDARD_LAYOUT, HEADSHOT_LAYOUT)}


def resolve_layout(name: str = "standard") -> SheetLayout:
    """Return a named layout, validating its geometry before anything is rendered."""
    try:
        layout = LAYOUTS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown sheet layout '{name}'. Known: {sorted(LAYOUTS)}.") from exc
    layout.validate()
    return layout


@dataclass(frozen=True)
class SheetReference:
    """One reference image and the role it plays on the sheet."""

    role: str
    path: Path
    caption: str = ""

    def __post_init__(self) -> None:
        if self.role not in REFERENCE_ROLES:
            raise ValueError(
                f"Reference role '{self.role}' is not one of {list(REFERENCE_ROLES)}."
            )


@dataclass(frozen=True)
class SheetPlan:
    """Everything the sheet will be, before anything is uploaded or rendered.

    This is the ``dry_run`` artifact: it is also exactly what the render path consumes, so a dry run
    cannot drift from a real one.
    """

    project_name: str
    char_id: str
    layout: SheetLayout
    prompt: str
    negative_prompt: str
    references: tuple[SheetReference, ...]
    warnings: tuple[str, ...] = ()

    @property
    def width(self) -> int:
        return self.layout.width

    @property
    def height(self) -> int:
        return self.layout.height

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_name": self.project_name,
            "char_id": self.char_id,
            "layout": self.layout.to_dict(),
            "width": self.width,
            "height": self.height,
            "prompt": self.prompt,
            "negative_prompt": self.negative_prompt,
            "reference_count": len(self.references),
            "references": [
                {"role": r.role, "path": str(r.path), "caption": r.caption}
                for r in self.references
            ],
            "warnings": list(self.warnings),
        }


def _ordered_references(references: Sequence[SheetReference]) -> tuple[SheetReference, ...]:
    """Sort references into the anchoring order (face, body, outfit, prop).

    Stable within a role, so several face references keep the order the scanner found them. The first
    entry is always the identity anchor, which is what the graph's node 10 carries.
    """
    return tuple(sorted(references, key=lambda r: REFERENCE_ROLES.index(r.role)))


def compile_sheet_prompt(
    *,
    character_name: str,
    layout: SheetLayout,
    references: Sequence[SheetReference] = (),
    appearance: str = "",
    wardrobe: str = "",
    extra_notes: str = "",
) -> str:
    """Build the sheet caption: the panel layout, then one explicit role per reference image.

    The reference block is the load-bearing part. Without it a multi-reference model averages the
    inputs, so a face reference and a body reference produce a face that is neither.
    """
    name = character_name.strip() or "the character"
    lines: list[str] = [
        f"Character reference sheet for {name}: one person shown several times, {layout.prose}."
    ]

    if layout.panels:
        lines.append("")
        lines.append("Panels, left to right and top to bottom:")
        for index, panel in enumerate(layout.panels, start=1):
            lines.append(f"- Panel {index} ({panel.name}): {panel.instruction}.")

    ordered = _ordered_references(references)
    lines.append("")
    if ordered:
        lines.append("Reference images, in the order they are supplied:")
        for index, ref in enumerate(ordered, start=1):
            caption = f" ({ref.caption})" if ref.caption else ""
            lines.append(f"- Reference {index} ({ref.role}){caption} {ROLE_INSTRUCTION[ref.role]}.")
    else:
        lines.append(
            "No reference images are supplied, so take the identity entirely from the description "
            "below and keep it identical in every panel."
        )

    if appearance.strip():
        lines.append("")
        lines.append(f"Identity: {appearance.strip()}")
    if wardrobe.strip():
        lines.append(f"Wardrobe: {wardrobe.strip()}")

    lines.append("")
    lines.append(
        "Every panel shows the same person: identical face, hair, age, build and wardrobe in every "
        "view. Plain neutral grey studio background, even frontal lighting, sharp focus throughout. "
        "No text, labels or captions anywhere in the image."
    )
    if extra_notes.strip():
        lines.append("")
        lines.append(extra_notes.strip())
    return "\n".join(lines)


def compile_sheet_boxes(layout: SheetLayout) -> list[dict[str, Any]]:
    """The opt-in box payload for ``CreateBoundingBoxes`` - one entry per panel.

    Nothing consumes this yet: the graph runs on prose layout because the box coordinate units are
    unconfirmed (``flux3_ground_truth.md`` section 7). It exists so the ordering - ``id``/``desc``/
    ``bbox`` with ``bbox`` as ``[y_min, x_min, y_max, x_max]`` - is written down and tested before a
    node depends on it.
    """
    return [
        {
            "id": f"obj_{index}",
            "desc": f"{panel.name} view: {panel.instruction}",
            "bbox": list(panel.bbox(layout.width, layout.height)),
        }
        for index, panel in enumerate(layout.panels, start=1)
    ]


def plan_character_sheet(
    *,
    project_name: str,
    char_id: str,
    character_name: str = "",
    references: Sequence[SheetReference] = (),
    appearance: str = "",
    wardrobe: str = "",
    extra_notes: str = "",
    layout: str | SheetLayout = "standard",
    negative_prompt: str | None = None,
) -> SheetPlan:
    """Compile a :class:`SheetPlan`. Pure - it reads no files and touches no pod.

    Raises on a bad role, an unknown layout or more than :data:`MAX_REFERENCES` references. Records
    the soft problems (no references at all, no *face* reference to anchor on) as warnings rather than
    errors, because a text-only sheet is legitimate but is not a good identity anchor.
    """
    resolved = resolve_layout(layout) if isinstance(layout, str) else layout
    resolved.validate()

    ordered = _ordered_references(references)
    if len(ordered) > MAX_REFERENCES:
        raise ValueError(
            f"{len(ordered)} references supplied but FLUX.3 takes at most {MAX_REFERENCES}. "
            "Drop the weakest, or split the character across two sheets."
        )

    warnings: list[str] = []
    if not ordered:
        warnings.append(
            "No reference images: the sheet is text-only, so it anchors identity from the written "
            "description alone and will drift more than a reference-backed sheet."
        )
    elif not any(r.role == "face" for r in ordered):
        warnings.append(
            "No 'face' reference: the sheet has no explicit identity anchor, so likeness will be "
            "weaker. Add one portrait under face/."
        )

    prompt = compile_sheet_prompt(
        character_name=character_name or char_id,
        layout=resolved,
        references=ordered,
        appearance=appearance,
        wardrobe=wardrobe,
        extra_notes=extra_notes,
    )
    return SheetPlan(
        project_name=project_name,
        char_id=char_id,
        layout=resolved,
        prompt=prompt,
        negative_prompt=negative_prompt or DEFAULT_NEGATIVE_PROMPT,
        references=ordered,
        warnings=tuple(warnings),
    )
