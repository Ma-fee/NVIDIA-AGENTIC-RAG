# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Snapshots capability tools for the Meta Controller."""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.tools import tool

from ...contracts import WorkbenchError
from ...runtime.snapshots import compare_snapshots
from ...runtime.snapshots import list_snapshots
from ...runtime.snapshots import read_snapshot


def snapshot_tools(evolution_root: Path):
    @tool("list_candidate_snapshots")
    async def list_candidate_snapshots() -> str:
        """List immutable candidate file snapshots and their lineage metadata."""
        try:
            return json.dumps(list_snapshots(evolution_root), ensure_ascii=False)
        except WorkbenchError as exc:
            return f"Snapshot listing failed ({type(exc).__name__})."

    @tool("read_candidate_snapshot")
    async def read_candidate_snapshot(version_id: str) -> str:
        """Read and verify one immutable candidate snapshot."""
        try:
            snapshot = read_snapshot(evolution_root, version_id)
            return json.dumps(snapshot, ensure_ascii=False)
        except WorkbenchError as exc:
            return f"Snapshot read failed ({type(exc).__name__})."

    @tool("compare_candidate_snapshots")
    async def compare_candidate_snapshots(left_version: str, right_version: str) -> str:
        """Compare two verified candidate snapshots by component and content hashes."""
        try:
            return json.dumps(compare_snapshots(evolution_root, left_version, right_version), ensure_ascii=False)
        except WorkbenchError as exc:
            return f"Snapshot comparison failed ({type(exc).__name__})."

    return [
        list_candidate_snapshots,
        read_candidate_snapshot,
        compare_candidate_snapshots,
    ]
