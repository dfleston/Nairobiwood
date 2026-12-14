"""Optional prompt enhancement: turn a bible beat into a model-ready caption.

Disabled by default (``prompt_enhance=False``) so a run without an enhancer behaves exactly as it
did before this module existed. When enabled, the expansion runs either

- ``openrouter`` : on the control plane, via an external LLM (multimodal for image-aware modes), or
- ``pod``        : on the role pod's own ComfyUI, via a local upsampler workflow.

Both paths are best-effort: any failure (no key, no network, a contract violation, a missing pod
workflow) returns the caller's original prompt with a warning, and never fails a render.

The system prompts live in ``prompt_templates.json`` (line arrays, so they stay readable and can be
edited without touching code). See ``_comment`` there for provenance: the vendor bases are the
FLUX.3 Klein ``system_prompts.json`` (Black Forest Labs) and the LTX-2.5
``LTX2_5_{T2V,I2V}_DEFAULT_SYSTEM_PROMPT`` (Lightricks).
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

PromptEnhanceBackend = Literal["off", "openrouter", "pod"]

TEMPLATES_PATH = Path(__file__).with_name("prompt_templates.json")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_OPENROUTER_MODEL = "google/gemini-flash-latest"
# Modes whose vendor template shows the model a reference image, so the backend must be
# image-aware (multimodal model on OpenRouter, or the pod's own upsampler).
IMAGE_AWARE_MODES = frozenset({"i2i", "i2i_bbox", "i2v"})
MAX_COMPLETION_TOKENS = 700  # ~350-word ceiling plus headroom


class PromptExpansionError(RuntimeError):
    """Raised when an expansion backend cannot produce a caption."""


@dataclass(frozen=True)
class PromptTemplate:
    """A validated prompt-enhancement system template."""

    template_id: str
    version: str
    target: str
    mode: str
    label: str
    word_min: int
    word_max: int
    system: str

    @property
    def needs_image(self) -> bool:
        return self.mode in IMAGE_AWARE_MODES


def load_templates(path: Path | None = None) -> dict[str, PromptTemplate]:
    """Load every template from ``prompt_templates.json``."""
    raw = json.loads((path or TEMPLATES_PATH).read_text(encoding="utf-8"))
    templates: dict[str, PromptTemplate] = {}
    for key, item in raw.get("templates", {}).items():
        templates[key] = PromptTemplate(
            template_id=str(item["template_id"]),
            version=str(item["version"]),
            target=str(item["target"]),
            mode=str(item["mode"]),
            label=str(item["label"]),
            word_min=int(item["word_min"]),
            word_max=int(item["word_max"]),
            system="\n".join(str(line) for line in item["system_lines"]),
        )
    if not templates:
        raise PromptExpansionError(f"No prompt templates found in {path or TEMPLATES_PATH}.")
    return templates


# The keyframe caption discipline is shared between the FLUX.3 role and the frozen legacy FLUX role,
# and LTX-2.3 shares LTX-2.5's caption discipline, so both resolve to the current templates.
TARGET_ALIASES = {"flux": "flux3", "ltx23": "ltx25"}


def resolve_template_id(target: str, mode: str) -> str:
    """Map a target ('flux3'/'flux'/'ltx25') + mode ('t2i'/'i2i'/'t2v'/'i2v'/...) to a template id."""
    return f"{TARGET_ALIASES.get(target, target)}/{mode}"


# Field order of the BIBLE CONTEXT block. Only labels with a value are emitted.
_BIBLE_ORDER = (
    "PROJECT",
    "MEDIUM",
    "WORLD & ERA",
    "LIGHTING PHILOSOPHY",
    "COLOUR SCRIPT",
    "OPTICS",
    "AUDIO MODE",
    "SCENE",
    "DOP DIRECTION",
    "SHOT",
    "BEAT INTENT",
    "SUBJECTS",
    "DIALOGUE",
    "AUDIO CUE",
    "CONTINUITY",
    "NEGATIVE",
)


def build_bible_context(fields: dict[str, str]) -> str:
    """Render the authoritative BIBLE CONTEXT block from bible / shot fields.

    The caller supplies only the fields it has; empty ones are omitted so the block stays compact.
    This is the mechanism that makes an expansion reflect bible intent rather than the model's
    imagination.
    """
    lines = ["=== BIBLE CONTEXT - authoritative; never contradict, never invent beyond it ==="]
    for label in _BIBLE_ORDER:
        value = str(fields.get(label) or "").strip()
        if not value:
            continue
        if "\n" in value:
            lines.append(f"{label}:")
            lines.extend(f"  {line}" for line in value.splitlines())
        else:
            lines.append(f"{label}: {value}")
    lines.append("=== END BIBLE CONTEXT ===")
    return "\n".join(lines)


def render_system_prompt(template: PromptTemplate, *, duration_sec: float | None = None) -> str:
    """Return the template's system prompt with ``<duration_sec>`` substituted."""
    if "<duration_sec>" not in template.system:
        return template.system
    rendered = f"{duration_sec:.2f}" if duration_sec else "the shot's"
    return template.system.replace("<duration_sec>", rendered)


def bible_context_fields(manifest: Any, project: dict[str, Any] | None = None) -> dict[str, str]:
    """Map a ``ShotManifest`` (+ the project bible) to BIBLE CONTEXT fields.

    Only fields the caller actually has are returned; ``build_bible_context`` drops the rest. This is
    what makes an expansion reflect the bible rather than the model's imagination.
    """
    project = project or {}
    style = project.get("style_guide") or {}
    specs = (project.get("project") or {}).get("technical_specs") or {}
    optics = style.get("cinema_studio_optics") or {}
    color = style.get("color_script") or {}
    title = (project.get("project") or {}).get("title") or ""

    scene_id = str(getattr(manifest, "scene_id", "") or "")
    scene = next((s for s in (project.get("scenes") or []) if s.get("id") == scene_id), {})
    dop = scene.get("dop_direction") or {}

    focal = optics.get("focal_lengths_mm") or []
    optics_line = ", ".join(
        str(part)
        for part in (
            optics.get("camera_body"),
            optics.get("lens_package"),
            "/".join(str(f) for f in focal) + "mm" if focal else None,
            optics.get("default_aperture"),
            optics.get("texture_and_grain"),
        )
        if part
    )

    subjects = []
    for char in getattr(manifest, "characters", None) or []:
        bits = [f"- {getattr(char, 'name', '')}"]
        trigger = (getattr(char, "trigger_word", "") or "").strip()
        if trigger:
            bits.append(f"[trigger: {trigger}]")
        appearance = (getattr(char, "appearance", "") or "").strip()
        if appearance:
            bits.append(f"| appearance: {appearance}")
        wardrobe = (getattr(char, "default_wardrobe", "") or "").strip()
        if wardrobe:
            bits.append(f"| wardrobe: {wardrobe}")
        subjects.append(" ".join(bits))

    kf = getattr(manifest, "keyframes", None)
    width = getattr(kf, "width", None) if kf else None
    height = getattr(kf, "height", None) if kf else None
    fps = getattr(manifest, "fps", None) or specs.get("fps") or 24
    duration = getattr(manifest, "duration_sec", None)
    spoken = (getattr(manifest, "spoken_text", None) or "").strip()
    audio_mode = (
        "native synchronized dialogue in its original language + foley ambience"
        if spoken
        else "no dialogue; ambience only"
    )
    continuity = (getattr(manifest, "inherited_wardrobe", "") or "").strip()
    continuity_mode = getattr(manifest, "continuity_mode", "independent")
    if continuity_mode and continuity_mode != "independent":
        continuity = f"{continuity} | continuity: {continuity_mode}".strip(" |")

    return {
        "PROJECT": " - ".join(p for p in (title, style.get("genre_and_tone")) if p),
        "MEDIUM": str(style.get("visual_medium") or ""),
        "WORLD & ERA": str(style.get("world_and_era") or ""),
        "LIGHTING PHILOSOPHY": str(style.get("lighting_philosophy") or ""),
        "COLOUR SCRIPT": " | ".join(
            p for p in (str(color.get("global_palette") or ""), f"this scene: {dop.get('color_override')}" if dop.get("color_override") else "") if p
        ),
        "OPTICS": optics_line,
        "AUDIO MODE": audio_mode,
        "SCENE": " ".join(
            p for p in (f'{scene_id} "{getattr(manifest, "scene_name", "")}"'.strip(), str(scene.get("plot_summary") or "")) if p
        ),
        "DOP DIRECTION": ", ".join(
            f"{label}={value}"
            for label, value in (
                ("time", dop.get("time_of_day")),
                ("light", dop.get("lighting_setup")),
                ("lens", dop.get("lens_strategy")),
                ("energy", dop.get("camera_energy")),
            )
            if value
        ),
        "SHOT": " ".join(
            p for p in (
                f"{getattr(manifest, 'shot_id', '')} (#{getattr(manifest, 'shot_order', 1)} in scene)",
                f"- {duration:.2f}s @ {fps}fps" if duration else "",
                f"{width}x{height}" if width and height else str(specs.get("aspect_ratio") or ""),
            ) if p
        ),
        "BEAT INTENT": str(getattr(manifest, "beat_summary", "") or ""),
        "SUBJECTS": "\n".join(subjects),
        "DIALOGUE": f'"{spoken}"' if spoken else "none",
        "AUDIO CUE": str(getattr(manifest, "audio_cue", "") or ""),
        "CONTINUITY": continuity,
        "NEGATIVE": str(getattr(manifest, "negative_prompt", "") or ""),
    }


@dataclass
class ExpansionRequest:
    """One prompt-expansion request (bible beat -> model-ready caption)."""

    beat: str
    target: str
    mode: str
    bible_context: str = ""
    duration_sec: float | None = None
    trigger_words: list[str] = field(default_factory=list)
    spoken_text: str | None = None
    negative_prompt: str = ""
    reference_images: list[str] = field(default_factory=list)
    target_canvas: str | None = None
    reference_roles: list[str] = field(default_factory=list)


@dataclass
class ExpansionResult:
    """The outcome of an expansion attempt.

    ``source`` is ``bible`` (enhancement off / no change), ``expanded`` (a validated expansion), or
    ``fallback`` (the backend failed or the output violated the contract, so the original beat is
    returned). Warnings explain any fallback.
    """

    prompt: str
    source: Literal["bible", "expanded", "fallback"]
    backend: str = "off"
    template_id: str | None = None
    template_version: str | None = None
    model: str | None = None
    warnings: list[str] = field(default_factory=list)


def validate_expansion(
    text: str,
    template: PromptTemplate,
    *,
    trigger_words: list[str] | None = None,
    spoken_text: str | None = None,
) -> list[str]:
    """Return the contract violations of an expansion (empty list == acceptable)."""
    problems: list[str] = []
    body = (text or "").strip()
    if not body:
        return ["empty caption"]
    words = len(body.split())
    if not (template.word_min <= words <= template.word_max):
        problems.append(f"word count {words} outside {template.word_min}-{template.word_max}")
    if "\n\n" in body:
        problems.append("more than one paragraph")
    if re.search(r"(?m)^\s*(#{1,6}\s|\*\*|[-*]\s)", body):
        problems.append("markdown or list markers present")
    if (body.startswith('"') and body.endswith('"')) or (body.startswith("'") and body.endswith("'")):
        problems.append("whole caption wrapped in quotes")
    for trigger in trigger_words or []:
        if trigger and trigger.lower() not in body.lower():
            problems.append(f"trigger word '{trigger}' missing")
    spoken = (spoken_text or "").strip()
    if spoken and spoken.lower() not in body.lower():
        problems.append("spoken dialogue missing verbatim")
    return problems


def build_user_payload(request: ExpansionRequest) -> str:
    """Render the vendor-shaped user payload for a request.

    FLUX t2i puts ``TARGET CANVAS: W:H`` on the first line; FLUX i2i lists the reference images,
    then ``User request: ...``, then ``Output the caption.``; LTX takes the request with the bible
    block as context.
    """
    parts: list[str] = []
    if request.bible_context:
        parts.append(request.bible_context)
    if request.mode in ("t2i", "t2i_bbox") and request.target_canvas:
        parts.append(f"TARGET CANVAS: {request.target_canvas}")
    if request.mode in ("i2i", "i2i_bbox"):
        roles = request.reference_roles or [
            f"reference {idx}" for idx in range(1, len(request.reference_images) + 1)
        ]
        for idx, role in enumerate(roles, start=1):
            parts.append(f"Reference image {idx}: {role}")
        parts.append(f"User request: {request.beat}")
        parts.append("Output the caption.")
    else:
        parts.append(f"User request: {request.beat}")
    return "\n".join(parts)


def _image_data_url(path: str) -> str:
    """Return a data: URL for a local image (so the control plane can send it to the LLM)."""
    suffix = Path(path).suffix.lower().lstrip(".") or "png"
    mime = "image/jpeg" if suffix in ("jpg", "jpeg") else f"image/{suffix}"
    encoded = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _openrouter_chat(
    *,
    api_key: str,
    model: str,
    system: str,
    user_text: str,
    image_paths: list[str] | None = None,
    timeout_sec: float = 90.0,
) -> str:
    """Blocking OpenRouter chat call; run it via ``asyncio.to_thread``."""
    content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    for path in image_paths or []:
        content.append({"type": "image_url", "image_url": {"url": _image_data_url(path)}})
    body = json.dumps(
        {
            "model": model,
            "temperature": 0.6,
            "max_tokens": MAX_COMPLETION_TOKENS,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        OPENROUTER_URL,
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:  # noqa: S310
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:  # pragma: no cover - network path
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise PromptExpansionError(f"OpenRouter HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:  # pragma: no cover - network path
        raise PromptExpansionError(f"OpenRouter unreachable: {exc.reason}") from exc
    choices = payload.get("choices") or []
    if not choices:
        raise PromptExpansionError("OpenRouter returned no choices")
    text = ((choices[0].get("message") or {}).get("content") or "").strip()
    if not text:
        raise PromptExpansionError("OpenRouter returned an empty caption")
    return text


async def _expand_via_openrouter(
    request: ExpansionRequest, system: str, *, api_key: str, model: str, timeout_sec: float = 90.0
) -> str:
    """Expand on the control plane via OpenRouter (images attached for image-aware modes)."""
    images = list(request.reference_images) if request.mode in IMAGE_AWARE_MODES else []
    return await asyncio.to_thread(
        _openrouter_chat,
        api_key=api_key,
        model=model,
        system=system,
        user_text=build_user_payload(request),
        image_paths=images,
        timeout_sec=timeout_sec,
    )


async def _expand_via_pod(
    request: ExpansionRequest, system: str, *, comfy: Any | None
) -> str:
    """Run the role pod's own upsampler workflow.

    The pod backend needs a ``<target>_prompt_upsample`` workflow installed on the role's ComfyUI
    plus its local upsampler weights (which the role downloads only when the enhancer is enabled).
    Until that workflow ships this fails cleanly, so the caller falls back to the bible prompt.
    """
    if comfy is None:
        raise PromptExpansionError("pod prompt-enhance requires an active ComfyUI connection")
    workflow_stem = f"{request.target}_prompt_upsample"
    try:
        wf, node_map = comfy.load_workflow_and_map(workflow_stem)
    except Exception as exc:  # noqa: BLE001
        raise PromptExpansionError(
            f"pod prompt-enhance workflow '{workflow_stem}' is not installed on this role: {exc}"
        ) from exc
    patched = comfy.patch_workflow(
        wf,
        node_map,
        {"system_prompt": system, "user_prompt": build_user_payload(request)},
    )
    result = await comfy.queue_and_wait(patched)
    text = (result or {}).get("caption") if isinstance(result, dict) else None
    if not text:
        raise PromptExpansionError("pod prompt-enhance produced no caption")
    return str(text).strip()


async def expand_prompt(
    request: ExpansionRequest,
    *,
    enabled: bool = False,
    backend: PromptEnhanceBackend = "openrouter",
    settings: Any | None = None,
    comfy: Any | None = None,
    templates: dict[str, PromptTemplate] | None = None,
) -> ExpansionResult:
    """Expand ``request.beat`` into a model-ready caption, or return it unchanged.

    Enhancement is off unless ``enabled`` is true; every failure degrades to the original beat with
    a warning rather than failing the caller's render.
    """
    if not enabled or backend == "off":
        return ExpansionResult(prompt=request.beat, source="bible", backend="off")

    try:
        template = (templates or load_templates())[resolve_template_id(request.target, request.mode)]
    except (KeyError, PromptExpansionError) as exc:
        return ExpansionResult(
            prompt=request.beat,
            source="fallback",
            backend=backend,
            warnings=[f"no template for {request.target}/{request.mode}: {exc}"],
        )

    system = render_system_prompt(template, duration_sec=request.duration_sec)
    model = getattr(settings, "openrouter_model", None) or DEFAULT_OPENROUTER_MODEL
    try:
        if backend == "pod":
            text = await _expand_via_pod(request, system, comfy=comfy)
            model = "pod-local-upsampler"
        else:
            api_key = (getattr(settings, "openrouter_api_key", "") or "").strip()
            if not api_key:
                raise PromptExpansionError("openrouter_api_key is not configured")
            text = await _expand_via_openrouter(request, system, api_key=api_key, model=model)
    except Exception as exc:  # noqa: BLE001
        return ExpansionResult(
            prompt=request.beat,
            source="fallback",
            backend=backend,
            template_id=template.template_id,
            template_version=template.version,
            model=model,
            warnings=[f"{type(exc).__name__}: {exc}"],
        )

    problems = validate_expansion(
        text,
        template,
        trigger_words=request.trigger_words,
        spoken_text=request.spoken_text,
    )
    if problems:
        return ExpansionResult(
            prompt=request.beat,
            source="fallback",
            backend=backend,
            template_id=template.template_id,
            template_version=template.version,
            model=model,
            warnings=problems,
        )
    return ExpansionResult(
        prompt=text.strip(),
        source="expanded",
        backend=backend,
        template_id=template.template_id,
        template_version=template.version,
        model=model,
    )

