"""Node-class contract: does a pod's ComfyUI actually have the classes a workflow needs?

Both the FLUX.3 Klein graph and the LTX IC-LoRA union-control branch depend on custom-node class
names that BFL and Lightricks rename between ComfyUI releases (the architecture brief's own note:
"verify exact custom node class names ... against /object_info on each booted pod"). A wrong class
name does not fail at load - ComfyUI rejects the whole ``/prompt`` with "node does not exist", which
looks like a mystery render failure.

So the contract is checked explicitly: every ``class_type`` a pipeline names must exist in the pod's
``/object_info``. The check is derived from the graph, never hand-listed, so it cannot drift.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Frontend-only annotation nodes: present in the saved graph, never sent to /prompt.
VIRTUAL_UI_NODE_TYPES = frozenset({"Note", "MarkdownNote"})


def required_node_classes(graph: dict[str, Any]) -> set[str]:
    """Every node class a graph executes, excluding frontend-only annotation nodes."""
    return {
        str(node["class_type"])
        for node in graph.values()
        if isinstance(node, dict)
        and node.get("class_type")
        and str(node["class_type"]) not in VIRTUAL_UI_NODE_TYPES
    }


def available_node_classes(object_info: dict[str, Any]) -> set[str]:
    """The node classes a ComfyUI instance reports at ``/object_info``."""
    return set(object_info)


def missing_node_classes(
    graph: dict[str, Any], object_info: dict[str, Any]
) -> list[str]:
    """Classes the graph needs that the pod does not provide, sorted (empty means runnable)."""
    return sorted(required_node_classes(graph) - available_node_classes(object_info))


def check_workflow_node_contract(
    workflow_path: Path, object_info: dict[str, Any]
) -> list[str]:
    """``missing_node_classes`` for a ``*_pipeline.json`` on disk."""
    graph = json.loads(workflow_path.read_text(encoding="utf-8"))
    return missing_node_classes(graph, object_info)
