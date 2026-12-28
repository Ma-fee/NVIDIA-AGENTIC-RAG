# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only loader for an explicitly promoted Retrieval QA snapshot."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from robotics_meta_harness.harness.contracts import EVOLUTION_PLACEHOLDER

BASELINE_VERSION = "placeholder-0"


def load_active_instructions(root: Path) -> tuple[str, str]:
    """Read the host pointer anew; a missing pointer selects the initial baseline."""
    active = root / "active"
    pointer = active / "current.json"
    if root.is_symlink() or active.is_symlink() or pointer.is_symlink():
        raise ValueError("active version location cannot be a symlink")
    if not pointer.exists():
        return BASELINE_VERSION, EVOLUTION_PLACEHOLDER
    version = _read_json(pointer).get("version_id")
    if version == BASELINE_VERSION:
        return version, EVOLUTION_PLACEHOLDER
    if not isinstance(version, str) or not re.fullmatch(r"snapshot-[0-9a-f]{16}", version):
        raise ValueError("active version id is invalid")
    return version, load_promoted_instructions(root, version, active / "promotions" / f"{version}.json")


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
    root = Path(snapshot_root).expanduser()
    if root.is_symlink():
        raise ValueError("active snapshot root cannot be a symlink")
    candidates = root / "candidates"
    if candidates.is_symlink():
        raise ValueError("snapshot directory cannot be a symlink")
    manifests = []
    for manifest_path in candidates.glob("*/manifest.json"):
        if manifest_path.parent.is_symlink() or manifest_path.is_symlink() or not manifest_path.is_file():
            continue
        manifest = _read_json(manifest_path)
        if manifest.get("version_id") == version_id:
            manifests.append((manifest_path.parent, manifest))
    if len(manifests) != 1:
        raise ValueError("active snapshot version was not found uniquely")
    directory, manifest = manifests[0]
    if (
        manifest.get("version_kind") != "file_snapshot"
        or manifest.get("component") != "retrieval_qa.decision_instructions"
        or manifest.get("status") != "pending_review"
    ):
        raise ValueError("active snapshot kind is unsupported")
    plan_path = directory / "candidate_plan.json"
    instructions_path = directory / "decision_instructions.txt"
    if instructions_path.is_symlink() or not instructions_path.is_file():
        raise ValueError("snapshot instructions must be a regular file")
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
    digest = hashlib.sha256(
        f"{manifest['decision_instructions_sha256']}:{manifest['candidate_plan_sha256']}".encode()
    ).hexdigest()
    if digest != manifest.get("snapshot_sha256") or version_id != f"snapshot-{digest[:16]}":
        raise ValueError("snapshot version hash mismatch")
    if plan.get("parent_version") != manifest.get("parent_version"):
        raise ValueError("snapshot plan lineage mismatch")
    promotion_path = Path(promotion_record_path).expanduser()
    if promotion_path.is_symlink() or promotion_path.parent.is_symlink():
        raise ValueError("promotion record cannot be a symlink")
    promotion = _read_json(promotion_path.resolve(strict=True))
    if promotion.get("status") != "promoted":
        raise ValueError("active snapshot is not marked promoted")
    if promotion.get("candidate_version_id") != version_id:
        raise ValueError("promotion record does not match active snapshot")
    if promotion.get("parent_version") != manifest.get("parent_version"):
        raise ValueError("promotion lineage does not match active snapshot")
    return instructions
