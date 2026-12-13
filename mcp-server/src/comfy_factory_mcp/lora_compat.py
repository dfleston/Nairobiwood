"""Lightweight .safetensors header inspector and Engine <-> LoRA compatibility guard."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Literal

LoRAArch = Literal["ltx23", "wan22", "flux", "unknown"]

_MAX_HEADER_BYTES = 32 * 1024 * 1024


def inspect_lora_architecture(lora_path: Path) -> LoRAArch:
    """Inspect a .safetensors file header (without loading weights) to determine base architecture."""
    name_l = lora_path.name.lower()
    parent_l = lora_path.parent.name.lower()

    if lora_path.is_file() and lora_path.suffix.lower() == ".safetensors":
        try:
            with lora_path.open("rb") as fh:
                raw_len = fh.read(8)
                if len(raw_len) == 8:
                    (header_len,) = struct.unpack("<Q", raw_len)
                    if 2 <= header_len <= _MAX_HEADER_BYTES:
                        header_bytes = fh.read(header_len)
                        if len(header_bytes) == header_len:
                            header = json.loads(header_bytes.decode("utf-8", errors="ignore"))
                            meta_str = json.dumps(header.get("__metadata__") or {}).lower()
                            if "ltx" in meta_str:
                                return "ltx23"
                            if "flux" in meta_str:
                                return "flux"
                            if "wan" in meta_str:
                                return "wan22"

                            tensor_keys = [k for k in header.keys() if k != "__metadata__"]
                            joined = "\n".join(tensor_keys[:250]).lower()
                            if (
                                "double_blocks." in joined
                                or "single_blocks." in joined
                                or "lora_unet_double_blocks" in joined
                                or "single_transformer_blocks" in joined
                            ):
                                return "flux"
                            if (
                                "audio_attn" in joined
                                or "av_cross_attn" in joined
                                or "audio_ff" in joined
                                or "video_to_audio" in joined
                                or (
                                    "transformer_blocks." in joined
                                    and ("attn1" in joined or "attn2" in joined)
                                )
                            ):
                                return "ltx23"
                            if (
                                "blocks.0.self_attn" in joined
                                or "blocks.0.cross_attn" in joined
                                or (
                                    "blocks." in joined
                                    and "self_attn" in joined
                                    and "cross_attn" in joined
                                )
                            ):
                                return "wan22"
        except Exception:  # noqa: BLE001
            pass

    hint = f"{parent_l}/{name_l}"
    if "ltx" in hint:
        return "ltx23"
    if "flux" in hint:
        return "flux"
    if "wan" in hint:
        return "wan22"
    return "unknown"


def validate_engine_lora_compatibility(
    video_engine: Literal["wan22", "ltx23", "ltx25"],
    lora_path: Path | None,
) -> tuple[bool, LoRAArch | Literal["none"], str]:
    """Validate whether a character LoRA is compatible with the selected video generation engine."""
    if lora_path is None:
        return True, "none", ""
    name_l = lora_path.name.lower()
    if "missing_" in name_l:
        return True, "none", ""

    arch = inspect_lora_architecture(lora_path)
    if arch == "flux":
        return (
            False,
            "flux",
            f"Incompatible LoRA '{lora_path.name}': detected FLUX image LoRA, which is used for Keyframes/Repair only and cannot run on the '{video_engine}' video engine.",
        )
    # LTX-2.3 and LTX-2.5 share the LTX LoRA architecture (most 2.3 LoRAs run on 2.5 unchanged),
    # so the LTX engines are treated as one family here.
    if video_engine in ("ltx23", "ltx25") and arch == "wan22":
        return (
            False,
            "wan22",
            f"Incompatible LoRA '{lora_path.name}': detected Wan 2.2 weights, which cannot run on the '{video_engine}' engine. Switch Engine to Wan 2.2 MoE or select an LTX LoRA.",
        )
    if video_engine == "wan22" and arch in ("ltx23", "ltx25"):
        return (
            False,
            "ltx23",
            f"Incompatible LoRA '{lora_path.name}': detected LTX weights, which cannot run on the 'wan22' engine. Switch Engine to an LTX engine or select a Wan 2.2 LoRA.",
        )
    return True, arch, ""
