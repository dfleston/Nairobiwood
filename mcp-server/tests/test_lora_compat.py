import json
import struct
from pathlib import Path

from starlette.testclient import TestClient

from comfy_factory_mcp.config import FactorySettings, ensure_data_dirs
from comfy_factory_mcp.lora_compat import inspect_lora_architecture, validate_engine_lora_compatibility
from comfy_factory_mcp.service import FactoryService
from comfy_factory_mcp.studio_bible import CANONICAL_BIBLE_TEMPLATE, stage_bible_into_comfy_project
from comfy_factory_mcp.web_studio import create_web_studio_app


def _write_fake_safetensors(path: Path, keys: list[str], metadata: dict[str, str] | None = None) -> None:
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = metadata
    for idx, k in enumerate(keys):
        header[k] = {"dtype": "BF16", "shape": [4, 4], "data_offsets": [idx * 32, (idx + 1) * 32]}
    raw = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x00" * (len(keys) * 32))


def test_inspect_lora_architecture_by_keys(tmp_path: Path) -> None:
    ltx = tmp_path / "custom_a.safetensors"
    wan = tmp_path / "custom_b.safetensors"
    flux = tmp_path / "custom_c.safetensors"

    _write_fake_safetensors(
        ltx,
        [
            "diffusion_model.transformer_blocks.0.attn1.to_k.lora_A.weight",
            "diffusion_model.transformer_blocks.0.audio_attn1.to_q.lora_B.weight",
        ],
    )
    _write_fake_safetensors(
        wan,
        [
            "lora_unet_blocks_0_self_attn_q.lora_down.weight",
            "blocks.0.self_attn.q.lora_A.weight",
            "blocks.0.cross_attn.k.lora_B.weight",
        ],
    )
    _write_fake_safetensors(
        flux,
        [
            "lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight",
            "single_blocks.0.linear1.lora_A.weight",
        ],
    )

    assert inspect_lora_architecture(ltx) == "ltx23"
    assert inspect_lora_architecture(wan) == "wan22"
    assert inspect_lora_architecture(flux) == "flux"


def test_validate_engine_lora_compatibility(tmp_path: Path) -> None:
    ltx = tmp_path / "actor_ltx23.safetensors"
    wan = tmp_path / "actor_wan22.safetensors"
    flux = tmp_path / "actor_flux.safetensors"
    _write_fake_safetensors(ltx, ["transformer_blocks.0.audio_attn1.to_q.lora_A.weight"])
    _write_fake_safetensors(wan, ["blocks.0.self_attn.q.lora_A.weight", "blocks.0.cross_attn.k.lora_B.weight"])
    _write_fake_safetensors(flux, ["double_blocks.0.img_attn.qkv.lora_A.weight"])

    assert validate_engine_lora_compatibility("ltx23", ltx)[0] is True
    assert validate_engine_lora_compatibility("wan22", wan)[0] is True
    assert validate_engine_lora_compatibility("ltx23", None)[0] is True

    ok_wan_on_ltx, arch1, msg1 = validate_engine_lora_compatibility("ltx23", wan)
    assert not ok_wan_on_ltx and arch1 == "wan22" and "wan 2.2" in msg1.lower()

    ok_ltx_on_wan, arch2, msg2 = validate_engine_lora_compatibility("wan22", ltx)
    assert not ok_ltx_on_wan and arch2 == "ltx23" and "ltx" in msg2.lower()

    ok_flux, arch3, msg3 = validate_engine_lora_compatibility("ltx23", flux)
    assert not ok_flux and arch3 == "flux" and "flux" in msg3.lower()

    # LTX-2.5 shares the LTX LoRA architecture: 2.3 LoRAs are accepted, Wan 2.2 is not.
    assert validate_engine_lora_compatibility("ltx25", ltx)[0] is True
    assert validate_engine_lora_compatibility("ltx25", wan)[0] is False
    assert validate_engine_lora_compatibility("ltx25", flux)[0] is False


def test_cast_config_blocks_incompatible_lora_and_allows_compatible(tmp_path: Path) -> None:
    cfg = FactorySettings(data_dir=tmp_path)
    ensure_data_dirs(cfg)

    ltx_lora = cfg.loras_dir / "leinad" / "leinad_ltx.safetensors"
    wan_lora = cfg.loras_dir / "leinad" / "leinad_wan.safetensors"
    _write_fake_safetensors(ltx_lora, ["transformer_blocks.0.audio_attn1.to_q.lora_A.weight"])
    _write_fake_safetensors(wan_lora, ["blocks.0.self_attn.q.lora_A.weight", "blocks.0.cross_attn.k.lora_B.weight"])

    bible = json.loads(json.dumps(CANONICAL_BIBLE_TEMPLATE))
    bible["project"]["id"] = "compat_proj"
    bible["assets"]["characters"] = [
        {
            "id": "char_leinad",
            "name": "Leinad",
            "entity_type": "human",
            "casting": {"nairobiwood": {"mode": "kontext_portrait", "video_engine": "ltx23"}},
        }
    ]
    bible["scenes"] = [
        {
            "id": "scene_01",
            "order": 1,
            "name": "Studio",
            "character_ids": ["char_leinad"],
            "shots": [
                {
                    "id": "s01_sh01",
                    "order": 1,
                    "bindings": {"character_ids": ["char_leinad"]},
                    "start_frame": {"prompt": "test frame"},
                    "video": {"motion_prompt": "nods", "audio_cue": "room tone"},
                }
            ],
        }
    ]
    stage_bible_into_comfy_project(bible, "compat_proj", cfg)

    app = create_web_studio_app(service=FactoryService(settings=cfg), settings=cfg)
    client = TestClient(app)

    bad = client.post(
        "/api/cast_config",
        json={
            "project_name": "compat_proj",
            "character": "Leinad",
            "video_engine": "ltx23",
            "ltx_lora": "loras/leinad/leinad_wan.safetensors",
        },
    )
    assert bad.status_code == 400
    assert bad.json()["detected_arch"] == "wan22"

    good = client.post(
        "/api/cast_config",
        json={
            "project_name": "compat_proj",
            "character": "Leinad",
            "video_engine": "ltx23",
            "ltx_lora": "loras/leinad/leinad_ltx.safetensors",
        },
    )
    assert good.status_code == 200
