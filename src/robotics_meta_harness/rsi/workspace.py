# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Editable layer workspace for SearchEvo-style harness evolution."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path

from robotics_meta_harness.target_agent.retrieval_qa.active_version import BASELINE_VERSION
from robotics_meta_harness.target_agent.retrieval_qa.active_version import load_active_instructions

from ..meta_harness.contracts import WorkbenchError

LAYER_ORDER = ("L1", "L2", "L3", "L4")
LAYER_NAMES = {
    "L1": "research_planning",
    "L2": "loop_control",
    "L3": "evidence_memory",
    "L4": "retrieval_tools",
}
LAYER_FILES = {layer: f"{layer}_{LAYER_NAMES[layer]}.md" for layer in LAYER_ORDER}
LOCKED_LAYERS = ("sandbox", "zero_cache_gateway", "judge")
MAX_INSTRUCTIONS_CHARS = 4000

SEED_LAYERS = {
    "L1": (
        "# L1 Research Planning\n"
        "Plan a focused search for the user's question, then answer from the evidence returned by the retrieval tools."
    ),
    "L2": (
        "# L2 Loop Control\n"
        "Use the available tool and model budgets. Stop when the evidence is sufficient or the budget is reached."
    ),
    "L3": (
        "# L3 Evidence Memory\n"
        "Track the text and table chunk IDs returned during this invocation. "
        "Cite only the single most relevant returned chunk ID."
    ),
    "L4": (
        "# L4 Retrieval Tools\n"
        "Use the registered retrieval tools as needed. Treat section lists as navigation only and "
        "text and table chunks as evidence."
    ),
}


def _ensure_private_directory(path: Path) -> None:
    if any(parent.is_symlink() for parent in (path, *path.parents)):
        raise WorkbenchError("RSI workspace path cannot contain symlinks")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not path.is_dir():
        raise WorkbenchError("RSI workspace path must be a directory")


def _write_exclusive(path: Path, content: str) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.write(content)


def seed_layers() -> dict[str, str]:
    return dict(SEED_LAYERS)


def layer_instructions(layers: Mapping[str, str]) -> str:
    sections = []
    for layer in LAYER_ORDER:
        content = str(layers.get(layer, "")).strip()
        if content:
            sections.append(f"## {layer} {LAYER_NAMES[layer]}\n\n{content}")
    instructions = "\n\n".join(sections)
    if not instructions:
        raise WorkbenchError("RSI workspace has no layer instructions")
    if len(instructions) > MAX_INSTRUCTIONS_CHARS:
        raise WorkbenchError("RSI layer instructions exceed the configured limit")
    return instructions


def read_layers(workspace: Path) -> dict[str, str]:
    if any(parent.is_symlink() for parent in (workspace, *workspace.parents)):
        raise WorkbenchError("RSI workspace cannot contain symlinks")
    if not workspace.is_dir():
        raise WorkbenchError("RSI workspace is missing")
    layers: dict[str, str] = {}
    for layer, filename in LAYER_FILES.items():
        path = workspace / filename
        if path.is_symlink() or not path.is_file():
            raise WorkbenchError(f"RSI layer file is missing: {layer}")
        try:
            content = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise WorkbenchError(f"RSI layer file cannot be read: {layer}") from exc
        if not content:
            raise WorkbenchError(f"RSI layer file is empty: {layer}")
        layers[layer] = content
    layer_instructions(layers)
    return layers


def initialize_workspace(workspace: Path, layers: Mapping[str, str]) -> None:
    """Create a fresh round workspace from the active immutable layers."""
    if any(parent.is_symlink() for parent in (workspace, *workspace.parents)):
        raise WorkbenchError("RSI workspace path cannot contain symlinks")
    _ensure_private_directory(workspace.parent)
    workspace.mkdir(mode=0o700, exist_ok=False)
    for layer, filename in LAYER_FILES.items():
        _write_exclusive(workspace / filename, str(layers[layer]).strip() + "\n")


def changed_layers(active: Mapping[str, str], candidate: Mapping[str, str]) -> list[str]:
    return [
        layer for layer in LAYER_ORDER if str(active.get(layer, "")).strip() != str(candidate.get(layer, "")).strip()
    ]


def layer_hashes(layers: Mapping[str, str]) -> dict[str, str]:
    return {
        layer: hashlib.sha256(str(layers.get(layer, "")).strip().encode("utf-8")).hexdigest() for layer in LAYER_ORDER
    }


def load_active_layers(evolution_root: Path) -> tuple[str, dict[str, str]]:
    """Load the host-selected active layers, or the minimal seed harness."""
    pointer = evolution_root / "active" / "current.json"
    if any(parent.is_symlink() for parent in (pointer, *pointer.parents)):
        raise WorkbenchError("RSI active version location cannot contain symlinks")
    if not pointer.exists():
        return BASELINE_VERSION, seed_layers()
    version, instructions = load_active_instructions(evolution_root)
    if version == BASELINE_VERSION:
        return version, seed_layers()
    candidates = evolution_root / "candidates"
    if candidates.is_symlink():
        raise WorkbenchError("RSI candidate directory cannot be a symlink")
    matches = []
    for manifest_path in candidates.glob("*/manifest.json"):
        if manifest_path.parent.is_symlink() or manifest_path.is_symlink() or not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise WorkbenchError("RSI snapshot manifest cannot be read") from exc
        if manifest.get("version_id") == version:
            matches.append((manifest_path.parent, manifest))
    if len(matches) != 1:
        raise WorkbenchError("RSI active snapshot was not found uniquely")
    directory, manifest = matches[0]
    recorded = manifest.get("rsi_layer_sha256")
    if not isinstance(recorded, dict):
        # Compatibility with a pre-RSI decision-instructions snapshot.
        layers = seed_layers()
        layers["L1"] = instructions
        return version, layers
    layers: dict[str, str] = {}
    for layer, filename in LAYER_FILES.items():
        path = directory / "workspace" / filename
        if path.is_symlink() or not path.is_file():
            raise WorkbenchError(f"RSI active layer file is missing: {layer}")
        content = path.read_text(encoding="utf-8").strip()
        if hashlib.sha256(content.encode("utf-8")).hexdigest() != recorded.get(layer):
            raise WorkbenchError(f"RSI active layer hash mismatch: {layer}")
        layers[layer] = content
    if layer_instructions(layers) != instructions:
        raise WorkbenchError("RSI active layers do not match the active instruction snapshot")
    return version, layers


__all__ = [
    "LAYER_FILES",
    "LAYER_NAMES",
    "LAYER_ORDER",
    "LOCKED_LAYERS",
    "MAX_INSTRUCTIONS_CHARS",
    "changed_layers",
    "initialize_workspace",
    "layer_hashes",
    "layer_instructions",
    "load_active_layers",
    "read_layers",
    "seed_layers",
]
