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


def _schema_inputs(entry: dict[str, Any]) -> set[str]:
    """The input names a class declares, from an ``/object_info`` entry."""
    inputs = (entry or {}).get("input") or {}
    names: set[str] = set()
    for group in ("required", "optional"):
        section = inputs.get(group) or {}
        if isinstance(section, dict):
            names |= set(section)
    return names


def required_node_inputs(graph: dict[str, Any]) -> dict[str, set[str]]:
    """``class_type -> the input keys the graph supplies`` for nodes of that class.

    A missing *class* fails the whole ``/prompt``; a wrong *input name* on an existing class fails
    just as hard but is far easier to write by accident (an invented ``ref_image_0`` on a node that
    takes ``images.image0``). This is what catches that before a render.
    """
    out: dict[str, set[str]] = {}
    for node in graph.values():
        if not isinstance(node, dict):
            continue
        cls = node.get("class_type")
        if not cls or str(cls) in VIRTUAL_UI_NODE_TYPES:
            continue
        keys = {str(k) for k in (node.get("inputs") or {}) if not str(k).startswith("_")}
        out.setdefault(str(cls), set()).update(keys)
    return out


def missing_node_inputs(graph: dict[str, Any], object_info: dict[str, Any]) -> list[str]:
    """``Class.input`` pairs the graph supplies that the pod's schema does not declare."""
    missing: list[str] = []
    for cls, keys in sorted(required_node_inputs(graph).items()):
        entry = object_info.get(cls)
        if not isinstance(entry, dict):
            continue  # a missing class is already reported by missing_node_classes
        for key in sorted(keys - _schema_inputs(entry)):
            missing.append(f"{cls}.{key}")
    return missing


def node_schema(object_info: dict[str, Any], class_name: str) -> dict[str, Any]:
    """The full declared schema of one class: required/optional inputs and outputs.

    This is the dump that ends guesswork about a node's input names - run it against a booted pod
    rather than inferring names from a template.
    """
    entry = object_info.get(class_name)
    if not isinstance(entry, dict):
        return {"class_type": class_name, "present": False, "known": sorted(object_info)[:200]}
    inputs = entry.get("input") or {}
    return {
        "class_type": class_name,
        "present": True,
        "display_name": entry.get("display_name"),
        "category": entry.get("category"),
        "description": entry.get("description"),
        "required": sorted((inputs.get("required") or {})),
        "optional": sorted((inputs.get("optional") or {})),
        "outputs": entry.get("output") or entry.get("output_name") or [],
        "output_node": entry.get("output_node"),
        "experimental": entry.get("api_node") is not None,
    }


def check_workflow_node_contract(
    workflow_path: Path, object_info: dict[str, Any]
) -> list[str]:
    """``missing_node_classes`` for a ``*_pipeline.json`` on disk."""
    graph = json.loads(workflow_path.read_text(encoding="utf-8"))
    return missing_node_classes(graph, object_info)
