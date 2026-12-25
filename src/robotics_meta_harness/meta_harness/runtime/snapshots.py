# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only helpers for file based candidate snapshots."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..contracts import WorkbenchError


def _root(root: Path) -> Path:
    if root.is_symlink():
        raise WorkbenchError("snapshot root cannot be a symlink")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return root


def _snapshot_dir(root: Path, version_id: str) -> Path:
    if not version_id or "/" in version_id or "\\" in version_id or version_id in {".", ".."}:
        raise WorkbenchError("invalid snapshot version id")
    candidates = _root(root) / "candidates"
    matches = [path for path in candidates.glob("*/manifest.json") if path.is_file() and not path.is_symlink()]
    for manifest_path in matches:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise WorkbenchError("snapshot manifest cannot be read") from exc
        if manifest.get("version_id") == version_id:
            return manifest_path.parent
    raise WorkbenchError("snapshot version was not found")


def read_snapshot(root: Path, version_id: str) -> dict[str, Any]:
    directory = _snapshot_dir(root, version_id)
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        plan = json.loads((directory / "candidate_plan.json").read_text(encoding="utf-8"))
        instructions = (directory / "decision_instructions.txt").read_text(encoding="utf-8").rstrip("\n")
    except (OSError, ValueError) as exc:
        raise WorkbenchError("snapshot files are invalid") from exc
    if manifest.get("version_kind") != "file_snapshot":
        raise WorkbenchError("unsupported snapshot version kind")
    if hashlib.sha256(instructions.encode()).hexdigest() != manifest.get("decision_instructions_sha256"):
        raise WorkbenchError("snapshot instructions hash mismatch")
    plan_json = json.dumps(plan, indent=2, ensure_ascii=False) + "\n"
    if hashlib.sha256(plan_json.encode()).hexdigest() != manifest.get("candidate_plan_sha256"):
        raise WorkbenchError("snapshot plan hash mismatch")
    return {"manifest": manifest, "candidate_plan": plan, "decision_instructions": instructions}


def list_snapshots(root: Path) -> list[dict[str, Any]]:
    candidates = _root(root) / "candidates"
    result = []
    for manifest_path in sorted(candidates.glob("*/manifest.json")):
        if manifest_path.is_symlink() or not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise WorkbenchError("snapshot manifest cannot be read") from exc
        result.append(
            {
                "version_id": manifest.get("version_id"),
                "parent_version": manifest.get("parent_version"),
                "status": manifest.get("status"),
                "component": manifest.get("component"),
                "snapshot_sha256": manifest.get("snapshot_sha256"),
            }
        )
    return result


def compare_snapshots(root: Path, left_version: str, right_version: str) -> dict[str, Any]:
    left = read_snapshot(root, left_version)
    right = read_snapshot(root, right_version)
    return {
        "left_version": left["manifest"]["version_id"],
        "right_version": right["manifest"]["version_id"],
        "same_component": left["manifest"].get("component") == right["manifest"].get("component"),
        "instructions_changed": left["manifest"].get("decision_instructions_sha256")
        != right["manifest"].get("decision_instructions_sha256"),
        "left_parent": left["manifest"].get("parent_version"),
        "right_parent": right["manifest"].get("parent_version"),
    }
