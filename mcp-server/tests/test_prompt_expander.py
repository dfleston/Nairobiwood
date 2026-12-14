"""Prompt-enhancer contract tests: templates, payload shapes, validation, and the OFF default."""

from __future__ import annotations

import pytest

from comfy_factory_mcp.config import FactorySettings
from comfy_factory_mcp.prompt_expander import (
    ExpansionRequest,
    bible_context_fields,
    build_bible_context,
    build_user_payload,
    expand_prompt,
    load_templates,
    render_system_prompt,
    resolve_template_id,
    validate_expansion,
)

EXPECTED_TEMPLATES = {
    "flux3/t2i": (100, 350),
    "flux3/t2i_bbox": (100, 350),
    "flux3/i2i": (50, 150),
    "flux3/i2i_bbox": (50, 150),
    "ltx25/t2v": (150, 220),
    "ltx25/i2v": (150, 220),
}


def test_templates_load_with_expected_word_bands() -> None:
    templates = load_templates()
    assert set(templates) == set(EXPECTED_TEMPLATES)
    for key, (word_min, word_max) in EXPECTED_TEMPLATES.items():
        assert (templates[key].word_min, templates[key].word_max) == (word_min, word_max)
        # Every template keeps a vendor opening line and the bible-authority clause.
        assert templates[key].system.startswith("You ")
        assert "BIBLE CONTEXT" in templates[key].system


def test_template_resolution_and_image_awareness() -> None:
    assert resolve_template_id("ltx25", "i2v") == "ltx25/i2v"
    templates = load_templates()
    assert templates["ltx25/i2v"].needs_image is True
    assert templates["flux3/i2i"].needs_image is True
    assert templates["flux3/t2i"].needs_image is False
    assert templates["ltx25/t2v"].needs_image is False


def test_bible_context_emits_only_populated_fields() -> None:
    block = build_bible_context(
        {
            "PROJECT": "Metro - grounded urban drama",
            "MEDIUM": "Photorealistic 35mm",
            "BEAT INTENT": "Doors hiss open; he steps onto the platform.",
            "DIALOGUE": '"...Leinad. Era yo mismo."',
            "OPTICS": "",  # omitted
        }
    )
    assert block.startswith("=== BIBLE CONTEXT")
    assert block.endswith("=== END BIBLE CONTEXT ===")
    assert "MEDIUM: Photorealistic 35mm" in block
    assert "BEAT INTENT:" in block
    assert "OPTICS" not in block


def test_render_system_prompt_substitutes_duration() -> None:
    template = load_templates()["ltx25/i2v"]
    rendered = render_system_prompt(template, duration_sec=5.5)
    assert "5.50 seconds" in rendered
    assert "<duration_sec>" not in rendered


def test_user_payload_shapes_per_vendor() -> None:
    t2i = ExpansionRequest(
        beat="a packed metro car", target="flux3", mode="t2i", target_canvas="1280:720"
    )
    payload = build_user_payload(t2i)
    assert payload.splitlines()[0] == "TARGET CANVAS: 1280:720"
    assert payload.rstrip().endswith("User request: a packed metro car")

    i2i = ExpansionRequest(
        beat="warm the tunnel light",
        target="flux3",
        mode="i2i",
        reference_images=["a.png", "b.png"],
    )
    payload = build_user_payload(i2i)
    assert "Reference image 1: reference 1" in payload
    assert "Reference image 2: reference 2" in payload
    assert "User request: warm the tunnel light" in payload
    assert payload.rstrip().endswith("Output the caption.")


def _caption(words: int, *, trigger: str = "", spoken: str = "") -> str:
    body = " ".join(f"word{i}" for i in range(words))
    if trigger:
        body += f" {trigger}"
    if spoken:
        body += f' he says "{spoken}"'
    return body


def test_validate_expansion_accepts_and_rejects() -> None:
    template = load_templates()["ltx25/i2v"]
    ok = _caption(180, trigger="Leinad", spoken="Tranquilo.")
    assert validate_expansion(ok, template, trigger_words=["Leinad"], spoken_text="Tranquilo.") == []

    # Too short for the 150-220 band.
    assert validate_expansion(_caption(20), template)
    # Markdown markers are not allowed.
    assert any("markdown" in p for p in validate_expansion("## Title\n" + _caption(180), template))
    # Whole caption wrapped in quotes.
    assert any("quotes" in p for p in validate_expansion('"' + _caption(180) + '"', template))
    # Missing trigger word / dialogue.
    problems = validate_expansion(
        _caption(180), template, trigger_words=["Leinad"], spoken_text="Tranquilo."
    )
    assert any("trigger word" in p for p in problems)
    assert any("dialogue" in p for p in problems)


def test_enhancement_is_off_by_default() -> None:
    assert FactorySettings().prompt_enhance is False
    assert FactorySettings().prompt_enhance_backend == "openrouter"


def test_bible_context_fields_from_manifest() -> None:
    from comfy_factory_mcp.models import CharacterSpec, KeyframeState, ShotManifest

    manifest = ShotManifest(
        project_name="p",
        shot_id="s01_sh02",
        scene_id="scene_01",
        scene_name="Hora Punta",
        shot_order=2,
        character_name="D_Leston",
        characters=[
            CharacterSpec(
                name="Leinad",
                trigger_word="Leinad",
                appearance="geometric cornrow braids",
                default_wardrobe="cream linen suit",
            )
        ],
        beat_summary="Doors hiss open; he steps onto the platform.",
        spoken_text="Tranquilo.",
        audio_cue="Ambience only.",
        negative_prompt="jitter",
        duration_sec=3.5,
        keyframes=KeyframeState(width=1280, height=720),
    )
    project = {
        "project": {"title": "Metro", "technical_specs": {"aspect_ratio": "16:9", "fps": 24}},
        "style_guide": {
            "visual_medium": "Photorealistic 35mm",
            "genre_and_tone": "grounded urban drama",
            "world_and_era": "present-day metro",
            "lighting_philosophy": "motivated fluorescent",
            "color_script": {"global_palette": "steel cyan"},
            "cinema_studio_optics": {
                "camera_body": "ARRI Alexa 35",
                "lens_package": "Zeiss Supreme",
                "focal_lengths_mm": [25, 50],
                "default_aperture": "f/2.8",
                "texture_and_grain": "fine grain",
            },
        },
        "scenes": [
            {
                "id": "scene_01",
                "plot_summary": "Rush hour.",
                "dop_direction": {"time_of_day": "mid-morning", "camera_energy": "handheld"},
            }
        ],
    }
    fields = bible_context_fields(manifest, project)
    assert fields["MEDIUM"] == "Photorealistic 35mm"
    assert "ARRI Alexa 35" in fields["OPTICS"]
    assert "25/50mm" in fields["OPTICS"]
    assert fields["BEAT INTENT"] == "Doors hiss open; he steps onto the platform."
    assert fields["DIALOGUE"] == '"Tranquilo."'
    assert "Leinad" in fields["SUBJECTS"] and "cream linen suit" in fields["SUBJECTS"]
    assert "scene_01" in fields["SCENE"]
    assert "handheld" in fields["DOP DIRECTION"]
    assert "3.50s" in fields["SHOT"]

    block = build_bible_context(fields)
    assert "OPTICS: ARRI Alexa 35" in block
    assert block.endswith("=== END BIBLE CONTEXT ===")


async def test_expand_prompt_disabled_returns_bible_text() -> None:
    res = await expand_prompt(
        ExpansionRequest(beat="a beat", target="ltx25", mode="i2v"), enabled=False
    )
    assert res.prompt == "a beat"
    assert res.source == "bible"
    assert res.backend == "off"


async def test_expand_prompt_without_api_key_falls_back() -> None:
    res = await expand_prompt(
        ExpansionRequest(beat="a beat", target="ltx25", mode="i2v"),
        enabled=True,
        backend="openrouter",
        settings=FactorySettings(openrouter_api_key=""),
    )
    assert res.prompt == "a beat"
    assert res.source == "fallback"
    assert any("openrouter_api_key" in w for w in res.warnings)


async def test_expand_prompt_pod_without_connection_falls_back() -> None:
    res = await expand_prompt(
        ExpansionRequest(beat="a beat", target="flux3", mode="t2i"),
        enabled=True,
        backend="pod",
        comfy=None,
    )
    assert res.source == "fallback"
    assert any("ComfyUI connection" in w for w in res.warnings)


async def test_expand_prompt_returns_validated_expansion(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _fake(request, system, *, api_key, model, timeout_sec=90.0):  # noqa: ANN001
        assert "BIBLE CONTEXT" in system
        return _caption(180, trigger="Leinad", spoken="Tranquilo.")

    monkeypatch.setattr("comfy_factory_mcp.prompt_expander._expand_via_openrouter", _fake)
    res = await expand_prompt(
        ExpansionRequest(
            beat="a beat",
            target="ltx25",
            mode="i2v",
            trigger_words=["Leinad"],
            spoken_text="Tranquilo.",
        ),
        enabled=True,
        backend="openrouter",
        settings=FactorySettings(openrouter_api_key="test-key"),
    )
    assert res.source == "expanded"
    assert res.template_id == "ltx25/i2v"
    assert res.template_version == "1.0.0"


async def test_expand_prompt_rejects_contract_violation(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _too_short(request, system, *, api_key, model, timeout_sec=90.0):  # noqa: ANN001
        return "too short"

    monkeypatch.setattr("comfy_factory_mcp.prompt_expander._expand_via_openrouter", _too_short)
    res = await expand_prompt(
        ExpansionRequest(beat="a beat", target="ltx25", mode="i2v"),
        enabled=True,
        backend="openrouter",
        settings=FactorySettings(openrouter_api_key="test-key"),
    )
    assert res.source == "fallback"
    assert res.prompt == "a beat"
    assert any("word count" in w for w in res.warnings)
