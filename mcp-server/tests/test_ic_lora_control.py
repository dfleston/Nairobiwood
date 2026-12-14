"""C1: the optional LTX IC-LoRA (structural control, node 301) resolves from the session.

The IC-LoRA is an opt-in: absent a session that configures it, the workflow's node 301 stays
bypassed and the render is unchanged. These tests lock in that default-off behaviour, the
session-driven opt-in, and the engine guard that stops an LTX-2.3 IC-LoRA reaching an LTX-2.5 run.
"""

from __future__ import annotations

from pathlib import Path

from comfy_factory_mcp.comfy_client import ComfyUIClient
from comfy_factory_mcp.config import FactorySettings, ensure_data_dirs
from comfy_factory_mcp.shot_director import ShotDirector
from comfy_factory_mcp.studio_init import save_active_session

IC_LORA = "ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors"


def _director(tmp_path: Path) -> ShotDirector:
    workflows_dir = Path(__file__).resolve().parents[2] / "workflows"
    settings = FactorySettings(factory_data_dir=tmp_path / "factory")
    ensure_data_dirs(settings)
    return ShotDirector(settings, ComfyUIClient(workflows_dir))


def _save_session(director: ShotDirector, *, engine: str, ic_lora: str | None) -> None:
    save_active_session(
        {
            "resolved_config": {
                "stage2_video_engine": {"engine": engine, "optional_ic_lora": ic_lora},
            }
        },
        director.settings,
    )


def test_ic_lora_is_off_without_a_session(tmp_path: Path) -> None:
    """Default: no session means no structural control, so node 301 stays bypassed."""
    director = _director(tmp_path)
    assert director.resolve_ic_lora("ltx23") is None
    assert director.resolve_ic_lora("ltx25") is None


def test_ic_lora_resolves_from_the_session_for_its_engine(tmp_path: Path) -> None:
    director = _director(tmp_path)
    _save_session(director, engine="ltx23", ic_lora=IC_LORA)
    assert director.resolve_ic_lora("ltx23") == IC_LORA
    # The session's engine is LTX-2.3, so an LTX-2.5 render must not inherit its IC-LoRA.
    assert director.resolve_ic_lora("ltx25") is None


def test_ic_lora_ignores_an_empty_session_value(tmp_path: Path) -> None:
    director = _director(tmp_path)
    _save_session(director, engine="ltx23", ic_lora=None)
    assert director.resolve_ic_lora("ltx23") is None


def test_ic_lora_is_never_resolved_for_wan(tmp_path: Path) -> None:
    """Wan has no IC-LoRA slot, so the resolver must not hand one to the Wan branch."""
    director = _director(tmp_path)
    _save_session(director, engine="ltx23", ic_lora=IC_LORA)
    assert director.resolve_ic_lora("wan22") is None
