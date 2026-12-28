# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only loader for an explicitly promoted Retrieval QA snapshot."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("active version artifact must be a regular file")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("active version artifact is invalid") from exc
    if not isinstance(payload, dict):
        raise ValueError("active version artifact must contain an object")
    return payload


def load_promoted_instructions(
    snapshot_root: str | Path,
    version_id: str,
    promotion_record_path: str | Path,
) -> str:
    """Load instructions only when the host supplied a promoted decision for this snapshot."""
    if not version_id or "/" in version_id or "\\" in version_id:
        raise ValueError("active version id is invalid")
    root = Path(snapshot_root).expanduser().resolve(strict=True)
    if root.is_symlink():
        raise ValueError("active snapshot root cannot be a symlink")
    candidates = root / "candidates"
    manifests = []
    for manifest_path in candidates.glob("*/manifest.json"):
        if manifest_path.is_symlink() or not manifest_path.is_file():
            continue
        manifest = _read_json(manifest_path)
        if manifest.get("version_id") == version_id:
            manifests.append((manifest_path.parent, manifest))
    if len(manifests) != 1:
        raise ValueError("active snapshot version was not found uniquely")
    directory, manifest = manifests[0]
    if manifest.get("version_kind") != "file_snapshot":
        raise ValueError("active snapshot kind is unsupported")
    plan_path = directory / "candidate_plan.json"
    instructions_path = directory / "decision_instructions.txt"
    plan = _read_json(plan_path)
    try:
        instructions = instructions_path.read_text(encoding="utf-8").rstrip("\n")
        plan_json = json.dumps(plan, indent=2, ensure_ascii=False) + "\n"
    except OSError as exc:
        raise ValueError("active snapshot files cannot be read") from exc
    if hashlib.sha256(instructions.encode()).hexdigest() != manifest.get("decision_instructions_sha256"):
        raise ValueError("active snapshot instructions hash mismatch")
    if hashlib.sha256(plan_json.encode()).hexdigest() != manifest.get("candidate_plan_sha256"):
        raise ValueError("active snapshot plan hash mismatch")
    promotion_path = Path(promotion_record_path).expanduser()
    if promotion_path.is_symlink():
        raise ValueError("promotion record cannot be a symlink")
    promotion = _read_json(promotion_path.resolve(strict=True))
    if promotion.get("status") != "promoted":
        raise ValueError("active snapshot is not marked promoted")
    if promotion.get("candidate_version_id") != version_id:
        raise ValueError("promotion record does not match active snapshot")
    if promotion.get("parent_version") != manifest.get("parent_version"):
        raise ValueError("promotion lineage does not match active snapshot")
    return instructions
