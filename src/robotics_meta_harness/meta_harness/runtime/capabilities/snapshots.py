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


def snapshot_tools(evolution_root: Path, *, case_id: str):
    def read_case_snapshot(version_id: str):
        snapshot = read_snapshot(evolution_root, version_id)
        if snapshot["candidate_plan"].get("case_id") != case_id:
            raise WorkbenchError("snapshot does not belong to this case")
        return snapshot

    @tool("list_candidate_snapshots")
    async def list_candidate_snapshots() -> str:
        """List immutable candidate file snapshots and their lineage metadata."""
        try:
            return json.dumps(list_snapshots(evolution_root, case_id=case_id), ensure_ascii=False)
        except WorkbenchError as exc:
            return f"Snapshot listing failed ({type(exc).__name__})."

    @tool("read_candidate_snapshot")
    async def read_candidate_snapshot(version_id: str) -> str:
        """Read and verify one immutable candidate snapshot."""
        try:
            snapshot = read_case_snapshot(version_id)
            return json.dumps(snapshot, ensure_ascii=False)
        except WorkbenchError as exc:
            return f"Snapshot read failed ({type(exc).__name__})."

    @tool("compare_candidate_snapshots")
    async def compare_candidate_snapshots(left_version: str, right_version: str) -> str:
        """Compare two verified candidate snapshots by component and content hashes."""
        try:
            read_case_snapshot(left_version)
            read_case_snapshot(right_version)
            return json.dumps(compare_snapshots(evolution_root, left_version, right_version), ensure_ascii=False)
        except WorkbenchError as exc:
            return f"Snapshot comparison failed ({type(exc).__name__})."

    return [
        list_candidate_snapshots,
        read_candidate_snapshot,
        compare_candidate_snapshots,
    ]
