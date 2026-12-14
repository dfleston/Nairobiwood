"""Node-class contract: a workflow must only name classes its pod actually registers.

The FLUX.3 Klein graph and the LTX IC-LoRA union-control branch both depend on custom-node class
names upstream renames between releases, and a wrong name fails the whole /prompt rather than the
one node. These tests cover the derivation, the probe, and the check against the real pipelines.
"""

from __future__ import annotations

import json
from pathlib import Path

from comfy_factory_mcp.cloud_providers import save_active_fleet
from comfy_factory_mcp.config import FactorySettings, ensure_data_dirs
from comfy_factory_mcp.models import ActiveFactoryState, ActiveFleet
from comfy_factory_mcp.node_contract import (
    available_node_classes,
    check_workflow_node_contract,
    missing_node_classes,
    required_node_classes,
)
from comfy_factory_mcp.service import FactoryService

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO_ROOT / "workflows"


def test_required_node_classes_skips_virtual_ui_nodes() -> None:
    graph = {
        "1": {"class_type": "KSampler", "inputs": {}},
        "2": {"class_type": "Note", "inputs": {}},
        "3": {"class_type": "MarkdownNote", "inputs": {}},
        "4": {"class_type": "VAEDecode", "inputs": {}},
        "5": {"inputs": {}},  # malformed: no class_type
    }
    assert required_node_classes(graph) == {"KSampler", "VAEDecode"}


def test_missing_node_classes_is_exactly_the_difference() -> None:
    graph = {"1": {"class_type": "A", "inputs": {}}, "2": {"class_type": "B", "inputs": {}}}
    assert missing_node_classes(graph, {"A": {}, "B": {}, "C": {}}) == []
    assert missing_node_classes(graph, {"A": {}}) == ["B"]
    assert available_node_classes({"A": {}, "B": {}}) == {"A", "B"}


def test_every_pipeline_graph_has_a_class_type_on_every_node() -> None:
    """A node without a class_type would silently drop out of the contract check."""
    for path in sorted(WORKFLOWS.glob("*_pipeline.json")):
        graph = json.loads(path.read_text(encoding="utf-8"))
        for node_id, node in graph.items():
            assert isinstance(node, dict), f"{path.name}: node {node_id} is not an object"
            assert node.get("class_type"), f"{path.name}: node {node_id} has no class_type"


def test_contract_check_agrees_with_the_graph_itself() -> None:
    """A pod that registers exactly what the workflow uses reports nothing missing."""
    for path in sorted(WORKFLOWS.glob("*_pipeline.json")):
        graph = json.loads(path.read_text(encoding="utf-8"))
        classes = required_node_classes(graph)
        assert check_workflow_node_contract(path, {c: {} for c in classes}) == []

        # Drop one real class: exactly that one is reported.
        victim = sorted(classes)[0]
        reduced = {c: {} for c in classes if c != victim}
        assert check_workflow_node_contract(path, reduced) == [victim]


# --- the fleet-wide probe --------------------------------------------------------------------


class _FakeObjectInfoClient:
    def __init__(self, classes: set[str]) -> None:
        self._classes = classes

    async def object_info(self) -> dict[str, object]:
        return {name: {} for name in self._classes}


def _classes_for_role(role: str) -> set[str]:
    """Every node class the registry workflows owned by ``role`` need (a fully-equipped pod)."""
    from comfy_factory_mcp.worker_roles import load_stages

    classes: set[str] = set()
    for spec in load_stages().values():
        if spec.role != role:
            continue
        path = WORKFLOWS / f"{spec.workflow}_pipeline.json"
        if path.exists():
            classes |= required_node_classes(json.loads(path.read_text(encoding="utf-8")))
    return classes


def _settings(tmp_path: Path) -> FactorySettings:
    settings = FactorySettings(factory_data_dir=tmp_path / "factory")
    ensure_data_dirs(settings)
    return settings


def _pod(role: str, engine: str = "ltx23") -> ActiveFactoryState:
    return ActiveFactoryState(
        provider="runpod",
        engine=engine,  # type: ignore[arg-type]
        role=role,
        pod_id=f"pod_{role}",
        gpu_name="A40",
        vram_gb=48,
        hourly_rate_usd=0.59,
        ssh_host="198.51.100.7",
        ssh_port=22022,
    )


async def test_node_contract_status_is_inactive_without_a_fleet(tmp_path: Path) -> None:
    svc = FactoryService(settings=_settings(tmp_path))
    status = await svc.node_contract_status()
    assert status["active"] is False
    assert status["checked"] == 0
    assert status["ok"] is False
    # Every registry workflow is still listed, so the panel can show what would be checked.
    assert {row["workflow"] for row in status["workflows"]} >= {"flux_keyframes", "post_export"}


async def test_node_contract_status_passes_when_the_pod_registers_everything(
    tmp_path: Path, monkeypatch
) -> None:
    settings = _settings(tmp_path)
    fleet = ActiveFleet()
    fleet.upsert(_pod("keyframes"))
    save_active_fleet(fleet, settings)

    graph = json.loads((WORKFLOWS / "flux_keyframes_pipeline.json").read_text(encoding="utf-8"))
    classes = _classes_for_role("keyframes")
    assert required_node_classes(graph) <= classes

    svc = FactoryService(settings=settings)
    monkeypatch.setattr(svc, "_comfy_for_role", lambda role=None: _FakeObjectInfoClient(classes))
    status = await svc.node_contract_status()
    assert status["ok"] is True
    assert status["missing_any"] is False
    row = next(r for r in status["workflows"] if r["workflow"] == "flux_keyframes")
    assert row["pod_active"] is True and row["checked"] is True and row["missing"] == []


async def test_node_contract_status_reports_a_renamed_custom_node(
    tmp_path: Path, monkeypatch
) -> None:
    """A pod missing one class reports it by name - the case a renamed node produces."""
    settings = _settings(tmp_path)
    fleet = ActiveFleet()
    fleet.upsert(_pod("keyframes"))
    save_active_fleet(fleet, settings)

    graph = json.loads((WORKFLOWS / "flux_keyframes_pipeline.json").read_text(encoding="utf-8"))
    classes = _classes_for_role("keyframes")
    victim = sorted(required_node_classes(graph))[0]
    partial = classes - {victim}

    svc = FactoryService(settings=settings)
    monkeypatch.setattr(svc, "_comfy_for_role", lambda role=None: _FakeObjectInfoClient(partial))
    status = await svc.node_contract_status()
    row = next(r for r in status["workflows"] if r["workflow"] == "flux_keyframes")
    assert row["missing"] == [victim]
    assert status["missing_any"] is True
    assert status["ok"] is False
