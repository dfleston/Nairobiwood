#!/usr/bin/env python3
"""Dual-mode character routing (Reference Folder / Standardized 1536x1024 Board / LoRA) for LTX-2.3."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image

PHASE0_DIR = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
BOARD_SIZE = (1536, 1024)
# Panel 1 (face close-up) gets 480px width; Panels 2-4 (front/side/back full body) get 352px each -> 1536px total.
PANEL_WIDTHS = (480, 352, 352, 352)


@dataclass
class CharacterRouting:
    mode: Literal["character_board", "portrait", "lora", "hybrid", "i2v_lora"]
    ref_dir: Path | None
    board_path: Path | None
    source_photo_path: Path | None
    lora_path: Path | None


def pick_best_source_photo(ref_dir: Path) -> Path | None:
    """Select the cleanest portrait photo inside a character reference folder."""
    if not ref_dir.exists() or not ref_dir.is_dir():
        return None
    for preferred in ("master_portrait.png", "master_portrait.jpg", "portrait.png", "portrait.jpg"):
        cand = ref_dir / preferred
        if cand.is_file():
            return cand
    candidates = [
        p
        for p in sorted(ref_dir.iterdir())
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
        and p.name.lower() != "character_board.jpg"
        and not p.name.startswith(".")
    ]
    if not candidates:
        return None
    # Prefer high-res frontal/portrait images by filename hint then pixel area.
    def score(p: Path) -> tuple[int, int]:
        name_l = p.name.lower()
        hint = 1 if any(k in name_l for k in ("portrait", "front", "head", "master")) else 0
        try:
            with Image.open(p) as im:
                area = im.width * im.height
        except Exception:
            area = 0
        return (hint, area)

    return max(candidates, key=score)


def resolve_character_inputs(
    ref_dir: str | Path | None = None,
    lora_path: str | Path | None = None,
) -> CharacterRouting:
    """Resolve user-supplied reference photo/folder and/or LTX-2.3 LoRA into workflow routing."""
    resolved_ref = Path(ref_dir).expanduser().resolve() if ref_dir else None
    resolved_lora: Path | None = None
    if lora_path:
        cand = Path(lora_path).expanduser().resolve()
        if cand.is_dir():
            matches = sorted(cand.glob("*ltx*.safetensors")) or sorted(cand.glob("*.safetensors"))
            if not matches:
                raise FileNotFoundError(f"No .safetensors LoRA found in directory: {cand}")
            resolved_lora = matches[0]
        elif cand.is_file():
            resolved_lora = cand
        else:
            raise FileNotFoundError(f"Character LoRA path not found: {cand}")

    board_path: Path | None = None
    source_photo: Path | None = None
    if resolved_ref is not None:
        if resolved_ref.is_file():
            source_photo = resolved_ref
            if resolved_ref.name.lower() == "character_board.jpg":
                board_path = resolved_ref
        elif resolved_ref.is_dir():
            cand_board = resolved_ref / "character_board.jpg"
            if cand_board.is_file():
                board_path = cand_board
            source_photo = pick_best_source_photo(resolved_ref)
            if board_path is None and source_photo is None:
                raise FileNotFoundError(
                    f"Reference folder '{resolved_ref}' contains no character_board.jpg or reference images."
                )
        else:
            raise FileNotFoundError(f"Reference path not found: {resolved_ref}")

    if resolved_lora is not None and (board_path is not None or (resolved_ref is not None and resolved_ref.is_dir())):
        mode: Literal["character_board", "portrait", "lora", "hybrid"] = "hybrid"
    elif resolved_lora is not None and resolved_ref is None:
        mode = "lora"
    elif resolved_ref is not None and resolved_ref.is_file() and resolved_ref.name.lower() != "character_board.jpg":
        mode = "portrait"
    else:
        mode = "character_board"

    return CharacterRouting(
        mode=mode,
        ref_dir=resolved_ref if (resolved_ref and resolved_ref.is_dir()) else (resolved_ref.parent if resolved_ref else None),
        board_path=board_path,
        source_photo_path=source_photo,
        lora_path=resolved_lora,
    )


def _fit_panel_to_slot(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Fit a white-studio turnaround panel cleanly onto a pure white slot without clipping head/feet."""
    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8).copy()
    # Gently snap bright near-white studio cyclorama margins (min RGB >= 240) to crisp white
    near_white = arr.min(axis=2) >= 240
    arr[near_white] = 255

    # Auto-trim excess white side/top/bottom margins so subjects fill the slot cleanly
    fg_mask = arr.min(axis=2) < 236
    ys, xs = np.where(fg_mask)
    if len(xs) > 0 and len(ys) > 0:
        margin_x = max(12, int(0.03 * rgb.width))
        margin_y = max(16, int(0.03 * rgb.height))
        x0 = max(0, int(xs.min()) - margin_x)
        x1 = min(rgb.width, int(xs.max()) + margin_x + 1)
        y0 = max(0, int(ys.min()) - margin_y)
        y1 = min(rgb.height, int(ys.max()) + margin_y + 1)
        arr = arr[y0:y1, x0:x1]

    cleaned = Image.fromarray(arr, mode="RGB")
    pad_x = 10
    pad_y = 28 if target_w < 400 else 10
    usable_w = target_w - 2 * pad_x
    usable_h = target_h - 2 * pad_y
    scale = min(usable_w / cleaned.width, usable_h / cleaned.height)
    new_w = max(1, int(round(cleaned.width * scale)))
    new_h = max(1, int(round(cleaned.height * scale)))
    resized = cleaned.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (target_w, target_h), (255, 255, 255))
    offset_x = (target_w - new_w) // 2
    offset_y = target_h - new_h if target_w >= 400 else (target_h - new_h) // 2
    canvas.paste(resized, (offset_x, offset_y))
    return canvas


def composite_character_board(panel_paths: list[Path], out_path: Path) -> Path:
    """Composite 4 turnaround panels (Face, Front, Side, Back) into a 1536x1024 studio JPEG."""
    if len(panel_paths) != 4:
        raise ValueError(f"Expected 4 turnaround panel images, got {len(panel_paths)}.")

    board = Image.new("RGB", BOARD_SIZE, (255, 255, 255))
    x_cursor = 0
    for idx, (panel_path, slot_w) in enumerate(zip(panel_paths, PANEL_WIDTHS)):
        with Image.open(panel_path) as im:
            slot_img = _fit_panel_to_slot(im, slot_w, BOARD_SIZE[1])
            board.paste(slot_img, (x_cursor, 0))
            if idx < 3:
                # Feather an 8px strip across the vertical gutter with pure white so seams disappear.
                arr = np.asarray(board, dtype=np.uint8).copy()
                seam = x_cursor + slot_w
                arr[:, max(0, seam - 3) : min(BOARD_SIZE[0], seam + 3)] = 255
                board = Image.fromarray(arr, mode="RGB")
        x_cursor += slot_w

    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(out_path, format="JPEG", quality=95, subsampling=0)
    with Image.open(out_path) as verify_im:
        if verify_im.size != BOARD_SIZE:
            raise RuntimeError(f"Expected board size {BOARD_SIZE}, got {verify_im.size}")
    return out_path


def build_flux_panel_workflow(
    template: dict[str, Any],
    *,
    ref_image: str,
    prompt: str,
    prefix: str,
    seed: int,
    flux_lora_rel: str | None = None,
    lora_strength: float = 0.70,
    width: int = 512,
    height: int = 1024,
    guidance: float = 2.6,
) -> dict[str, Any]:
    """Patch FLUX.1-Kontext panel workflow and bypass LoraLoader when no FLUX LoRA exists."""
    wf = copy.deepcopy(template)
    wf["5"]["inputs"]["image"] = ref_image
    wf["7"]["inputs"]["text"] = prompt
    wf["9"]["inputs"]["guidance"] = guidance
    wf["11"]["inputs"]["width"] = width
    wf["11"]["inputs"]["height"] = height
    wf["12"]["inputs"]["seed"] = seed
    wf["14"]["inputs"]["filename_prefix"] = prefix

    if flux_lora_rel:
        wf["4"]["inputs"]["lora_name"] = flux_lora_rel
        wf["4"]["inputs"]["strength_model"] = lora_strength
        wf["4"]["inputs"]["strength_clip"] = lora_strength
    else:
        wf["7"]["inputs"]["clip"] = ["2", 0]
        wf["10"]["inputs"]["clip"] = ["2", 0]
        wf["12"]["inputs"]["model"] = ["1", 0]
        wf.pop("4", None)
    _assert_valid_links(wf)
    return wf


def build_dual_ltx23_workflow(
    template: dict[str, Any],
    *,
    mode: Literal["character_board", "portrait", "lora", "hybrid", "i2v_lora"],
    prompt: str,
    prefix: str,
    ref_image: str | None = None,
    character_lora_rel: str | None = None,
    lora_strength: float = 0.85,
    seed_stage1: int = 1042,
    seed_stage2: int = 42,
    trim_frames: int = 1,
    width_stage1: int = 640,
    height_stage1: int = 352,
    length: int = 121,
    dev_25step: bool = False,
) -> dict[str, Any]:
    """Patch LTX-2.3 2-Stage graph cleanly for Character Board, Single Portrait, LoRA, or Hybrid mode."""
    wf = copy.deepcopy(template)
    wf["11"]["inputs"]["text"] = prompt
    wf["14"]["inputs"]["width"] = width_stage1
    wf["14"]["inputs"]["height"] = height_stage1
    wf["14"]["inputs"]["length"] = length
    wf["15"]["inputs"]["frames_number"] = length
    wf["18"]["inputs"]["noise_seed"] = seed_stage1
    wf["28"]["inputs"]["noise_seed"] = seed_stage2
    wf["38"]["inputs"]["filename_prefix"] = prefix
    wf["39"]["inputs"]["batch_index"] = max(0, trim_frames)
    wf["39"]["inputs"]["length"] = max(1, length - max(0, trim_frames))

    if mode == "character_board":
        if not ref_image:
            raise ValueError("character_board mode requires ref_image.")
        wf["8"]["inputs"]["image"] = ref_image
        wf["17"]["inputs"]["ref_resize_mode"] = "native_resolution"
        wf["26"]["inputs"]["ref_resize_mode"] = "native_resolution"
    elif mode == "portrait":
        if not ref_image:
            raise ValueError("portrait mode requires ref_image.")
        wf["8"]["inputs"]["image"] = ref_image
        wf["3"]["inputs"]["lora_name"] = "Best_FaceID_v1.0_LoRA.safetensors"
        wf["3"]["inputs"]["strength_model"] = 1.0
        wf["17"]["inputs"]["ref_resize_mode"] = "match_target"
        wf["26"]["inputs"]["ref_resize_mode"] = "match_target"
    elif mode == "lora":
        if not character_lora_rel:
            raise ValueError("lora mode requires character_lora_rel.")
        wf["3"]["inputs"]["lora_name"] = character_lora_rel
        wf["3"]["inputs"]["strength_model"] = lora_strength
        wf["21"]["inputs"]["model"] = ["3", 0]
        wf["21"]["inputs"]["positive"] = ["13", 0]
        wf["21"]["inputs"]["negative"] = ["13", 1]
        wf["22"]["inputs"]["latent_image"] = ["16", 0]
        wf["25"]["inputs"]["samples"] = ["23", 0]
        wf["27"]["inputs"]["video_latent"] = ["25", 0]
        wf["27"]["inputs"]["audio_latent"] = ["23", 1]
        wf["31"]["inputs"]["model"] = ["3", 0]
        wf["31"]["inputs"]["positive"] = ["13", 0]
        wf["31"]["inputs"]["negative"] = ["13", 1]
        wf["35"]["inputs"]["latents"] = ["33", 0]
        wf["37"]["inputs"]["image"] = ["35", 0]
        for unused in ("8", "17", "24", "26", "34", "39"):
            wf.pop(unused, None)
    elif mode == "hybrid":
        if not ref_image or not character_lora_rel:
            raise ValueError("hybrid mode requires both ref_image and character_lora_rel.")
        wf["3c"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["2", 0],
                "lora_name": character_lora_rel,
                "strength_model": lora_strength,
            },
        }
        wf["3"]["inputs"]["model"] = ["3c", 0]
        wf["3"]["inputs"]["strength_model"] = 0.75
        wf["8"]["inputs"]["image"] = ref_image
        wf["17"]["inputs"]["ref_resize_mode"] = "native_resolution"
        wf["26"]["inputs"]["ref_resize_mode"] = "native_resolution"
    elif mode == "i2v_lora":
        if not ref_image or not character_lora_rel:
            raise ValueError("i2v_lora mode requires both ref_image and character_lora_rel.")
        wf["3"]["inputs"]["lora_name"] = character_lora_rel
        wf["3"]["inputs"]["strength_model"] = lora_strength
        wf["8"]["inputs"]["image"] = ref_image
        wf["17"] = {
            "class_type": "LTXVImgToVideoConditionOnly",
            "inputs": {
                "vae": ["5", 0],
                "image": ["8", 0],
                "latent": ["14", 0],
                "strength": 0.95,
                "bypass": False,
            },
        }
        wf["16"]["inputs"]["video_latent"] = ["17", 0]
        wf["21"]["inputs"]["model"] = ["3", 0]
        wf["21"]["inputs"]["positive"] = ["13", 0]
        wf["21"]["inputs"]["negative"] = ["13", 1]
        wf["22"]["inputs"]["latent_image"] = ["16", 0]
        wf["25"]["inputs"]["samples"] = ["23", 0]
        wf["26"] = {
            "class_type": "LTXVImgToVideoConditionOnly",
            "inputs": {
                "vae": ["5", 0],
                "image": ["8", 0],
                "latent": ["25", 0],
                "strength": 0.85,
                "bypass": False,
            },
        }
        wf["27"]["inputs"]["video_latent"] = ["26", 0]
        wf["27"]["inputs"]["audio_latent"] = ["23", 1]
        wf["31"]["inputs"]["model"] = ["3", 0]
        wf["31"]["inputs"]["positive"] = ["13", 0]
        wf["31"]["inputs"]["negative"] = ["13", 1]
        wf["35"]["inputs"]["latents"] = ["33", 0]
        wf["37"]["inputs"]["image"] = ["35", 0]
        for unused in ("24", "34", "39"):
            wf.pop(unused, None)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    if dev_25step:
        if "2" in wf:
            upstream = wf["2"]["inputs"]["model"]
            for node in wf.values():
                if isinstance(node.get("inputs"), dict) and node["inputs"].get("model") == ["2", 0]:
                    node["inputs"]["model"] = upstream
            wf.pop("2", None)
        wf["19"]["inputs"]["sampler_name"] = "euler"
        wf["20"] = {
            "class_type": "LTXVScheduler",
            "inputs": {
                "steps": 25,
                "max_shift": 2.05,
                "base_shift": 0.95,
                "stretch": True,
                "terminal": 0.1,
                "latent": wf["22"]["inputs"]["latent_image"],
            },
        }
        wf["21"]["inputs"]["cfg"] = 3.0

    _assert_valid_links(wf)
    return wf


def _assert_valid_links(wf: dict[str, Any]) -> None:
    for nid, node in wf.items():
        for k, v in (node.get("inputs") or {}).items():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                if v[0] not in wf:
                    raise AssertionError(f"Node '{nid}' input '{k}' references missing node '{v[0]}'.")


def run_self_test() -> None:
    wf_panel = json.loads((PHASE0_DIR / "workflows" / "flux_kontext_panel_api.json").read_text())
    wf_dual = json.loads((PHASE0_DIR / "workflows" / "ltx23_dual_character_2stage_api.json").read_text())

    # Test FLUX panel patcher with and without LoRA
    p1 = build_flux_panel_workflow(wf_panel, ref_image="scratch/p.png", prompt="test", prefix="scratch/t", seed=1, flux_lora_rel="scratch/char.safetensors")
    p2 = build_flux_panel_workflow(wf_panel, ref_image="scratch/p.png", prompt="test", prefix="scratch/t", seed=2, flux_lora_rel=None)
    assert "4" in p1 and "4" not in p2

    # Test LTX-2.3 dual workflow across all 5 modes
    m1 = build_dual_ltx23_workflow(wf_dual, mode="character_board", prompt="ref_t2v: p", prefix="scratch/cb", ref_image="scratch/b.jpg")
    m2 = build_dual_ltx23_workflow(wf_dual, mode="portrait", prompt="ref_t2v: p", prefix="scratch/po", ref_image="scratch/face.png")
    m3 = build_dual_ltx23_workflow(wf_dual, mode="lora", prompt="p", prefix="scratch/lo", character_lora_rel="scratch/d_ltx23.safetensors", dev_25step=True)
    m4 = build_dual_ltx23_workflow(wf_dual, mode="hybrid", prompt="ref_t2v: p", prefix="scratch/hy", ref_image="scratch/b.jpg", character_lora_rel="scratch/d_ltx23.safetensors")
    m5 = build_dual_ltx23_workflow(wf_dual, mode="i2v_lora", prompt="p", prefix="scratch/i2v", ref_image="scratch/kf.png", character_lora_rel="scratch/d_ltx23.safetensors", dev_25step=True)
    assert m1["17"]["inputs"]["ref_resize_mode"] == "native_resolution"
    assert m2["17"]["inputs"]["ref_resize_mode"] == "match_target" and m2["3"]["inputs"]["lora_name"] == "Best_FaceID_v1.0_LoRA.safetensors"
    assert "17" not in m3 and "39" not in m3 and "2" not in m3 and m3["19"]["inputs"]["sampler_name"] == "euler" and m3["20"]["inputs"]["steps"] == 25 and m3["21"]["inputs"]["cfg"] == 3.0 and m3["3"]["inputs"]["lora_name"] == "scratch/d_ltx23.safetensors"
    assert "3c" in m4 and m4["3"]["inputs"]["model"] == ["3c", 0]
    assert m5["17"]["class_type"] == "LTXVImgToVideoConditionOnly" and m5["26"]["class_type"] == "LTXVImgToVideoConditionOnly" and m5["19"]["inputs"]["sampler_name"] == "euler" and "24" not in m5 and "39" not in m5 and "2" not in m5

    # Test 1536x1024 compositor
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        panels = []
        for idx, color in enumerate([(200, 120, 120), (120, 200, 120), (120, 120, 200), (180, 180, 120)]):
            img = Image.new("RGB", (512, 1024), (255, 255, 255))
            patch = Image.new("RGB", (300, 800), color)
            img.paste(patch, (106, 112))
            fp = tmp / f"panel_{idx}.png"
            img.save(fp)
            panels.append(fp)
        out_jpg = tmp / "character_board.jpg"
        composite_character_board(panels, out_jpg)
        with Image.open(out_jpg) as res:
            assert res.size == (1536, 1024), res.size

    print("character_board.py --self-test PASSED (all 5 dual-mode patchers, FLUX panel patchers, and 1536x1024 compositor)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Character board & dual-mode LTX-2.3 helpers.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
