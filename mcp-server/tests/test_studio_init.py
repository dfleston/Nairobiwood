"""Tests for deterministic SessionWizard (factory_init), shorthand parsing, and pre-flight gates."""

from __future__ import annotations

import json
import os
import stat
import struct
from pathlib import Path

from PIL import Image

from comfy_factory_mcp.config import FactorySettings, ensure_data_dirs
from comfy_factory_mcp.service import FactoryService
from comfy_factory_mcp.studio_init import (
    SessionWizard,
    is_session_idle_expired,
    load_active_session,
    parse_session_shorthand,
    save_active_session,
)


def _write_fake_safetensors(path: Path, keys: list[str], metadata: dict[str, str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = metadata
    for k in keys:
        header[k] = {"dtype": "BF16", "shape": [4, 4], "data_offsets": [0, 32]}
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + (b"\x00" * 32))


def test_parse_session_shorthand() -> None:
    p1 = parse_session_shorthand("1, A, A1, project=pilot, char=D_Leston, 5s")
    assert p1 == {
        "topology": "mixed_hybrid",
        "mode": "inference",
        "objective": "A1",
        "project_name": "pilot",
        "character_id": "D_Leston",
        "duration_sec": 5.0,
    }

    p2 = parse_session_shorthand("3, B, B2, char=Elena, trigger=elena")
    assert p2 == {
        "topology": "offline_prep",
        "mode": "training",
        "objective": "B2",
        "character_id": "Elena",
        "trigger_word": "elena",
    }

    p3 = parse_session_shorthand("1, A, A2, project=pilot, char=D_Leston")
    assert p3["objective"] == "A2_LTX"


def test_wizard_needs_input_and_quantization_snap(tmp_path: Path) -> None:
    settings = FactorySettings(factory_data_dir=tmp_path / "factory")
    ensure_data_dirs(settings)
    wizard = SessionWizard(settings)

    res = wizard.evaluate(topology="1", mode="A", objective="A1")
    assert res["status"] == "needs_input"
    assert set(res["missing_fields"]) == {"project_name", "character_id"}
    assert "Nairobiwood Studio Boot" in res["wizard_prompt_markdown"]
    stage2 = res["resolved_config"]["stage2_video_engine"]
    # 5.0 s bible + the +2 s studio buffer = 7.0 s -> 8k+1 = 169 frames.
    assert stage2["target_duration_sec"] == 5.0
    assert stage2["shot_length_buffer_sec"] == 2.0
    assert stage2["render_duration_sec"] == 7.0
    assert stage2["quantized_frames"] == 169
    assert res["resolved_config"]["stage2_video_engine"]["vae_decode_dtype"] == "float32"
    assert res["resolved_config"]["stage1_flux_keyframes"]["fill_repair_lora_cap"] == 0.45

    # Verify A4 pipeline suffix normalization
    a4 = wizard.evaluate(topology="3", objective="A4", project_name="pilot")
    assert a4["status"] == "preflight_ready"
    assert a4["resolved_config"]["session"]["pipeline"] == "ltx23_character_board"


def test_preflight_lora_compat_blocks_and_passes(tmp_path: Path) -> None:
    settings = FactorySettings(factory_data_dir=tmp_path / "factory")
    ensure_data_dirs(settings)
    wizard = SessionWizard(settings)

    # Mismatched Wan 2.2 LoRA on A1 (LTX-2.3) must block
    _write_fake_safetensors(
        settings.loras_dir / "D_Leston" / "D_Leston_flux.safetensors",
        ["double_blocks.0.img_attn.qkv.lora_A.weight"],
    )
    _write_fake_safetensors(
        settings.loras_dir / "D_Leston" / "D_Leston_wan.safetensors",
        ["blocks.0.self_attn.q.lora_A.weight", "blocks.0.cross_attn.k.lora_A.weight"],
    )
    blocked = wizard.evaluate(shorthand="1, A, A1, project=pilot, char=D_Leston, 5s")
    assert blocked["status"] == "blocked"
    assert any("Wan 2.2" in err for err in blocked["blocking_errors"])

    # Adding valid LTX-2.3 LoRA passes preflight
    _write_fake_safetensors(
        settings.loras_dir / "D_Leston" / "D_Leston_ltx23.safetensors",
        ["transformer_blocks.0.attn1.to_q.lora_A.weight", "audio_attn.to_q.lora_A.weight"],
    )
    ready = wizard.evaluate(shorthand="1, A, A1, project=pilot, char=D_Leston, 5s")
    assert ready["status"] == "preflight_ready"
    assert all(c["passed"] for c in ready["preflight_checks"])


def test_preflight_dataset_schema_gate_blocks_sunglasses_and_unfilled(tmp_path: Path) -> None:
    settings = FactorySettings(factory_data_dir=tmp_path / "factory")
    ensure_data_dirs(settings)
    ds_dir = settings.datasets_dir / "Elena"
    ds_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(15):
        img = ds_dir / f"crop_{idx:02d}.png"
        Image.new("RGB", (768, 768), (120, 130, 140)).save(img)
        (ds_dir / f"crop_{idx:02d}.txt").write_text("elena, wearing sunglasses outdoors", encoding="utf-8")

    wizard = SessionWizard(settings)
    bad = wizard.evaluate(shorthand="1, B, B2, char=Elena, trigger=elena")
    assert bad["status"] == "blocked"
    assert any("sunglasses" in err for err in bad["blocking_errors"])

    # Clean disentangled captions pass
    for idx in range(15):
        (ds_dir / f"crop_{idx:02d}.txt").write_text(
            "elena, looking left, dark blazer, warm window sunlight", encoding="utf-8"
        )
    good = wizard.evaluate(shorthand="1, B, B2, char=Elena, trigger=elena")
    assert good["status"] == "preflight_ready"


async def test_offline_launch_persists_0600_session_and_idle_watchdog(tmp_path: Path) -> None:
    settings = FactorySettings(factory_data_dir=tmp_path / "factory")
    svc = FactoryService(settings=settings)
    res = await svc.factory_init(
        shorthand="3, A, A4, project=pilot, 5s",
        confirm=True,
    )
    assert res["status"] == "launched_offline"
    assert res["factory"]["active"] is False

    sess_path = settings.active_session_path
    assert sess_path.exists()
    mode = stat.S_IMODE(os.stat(sess_path).st_mode)
    assert mode == 0o600
    loaded = load_active_session(settings)
    assert loaded is not None
    assert loaded["resolved_config"]["session"]["topology"] == "offline_prep"
    # Offline sessions never idle-expire
    assert is_session_idle_expired(settings, now_ts=loaded["last_activity_epoch"] + 99999) is False

    # Cloud sessions expire after idle_shutdown_minutes
    cloud_payload = {
        "resolved_config": {"session": {"topology": "mixed_hybrid", "idle_shutdown_minutes": 30}},
    }
    save_active_session(cloud_payload, settings)
    loaded_cloud = load_active_session(settings)
    assert loaded_cloud is not None
    assert is_session_idle_expired(settings, now_ts=loaded_cloud["last_activity_epoch"] + 1805) is True
