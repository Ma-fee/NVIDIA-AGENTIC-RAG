# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Memory capability tools for the Meta Controller."""

from __future__ import annotations

import json

from langchain_core.tools import tool

from ...contracts import WorkbenchError
from ...memory.case_store import StateStore


def memory_tools(state_store: StateStore):
    @tool("memory_read")
    async def memory_read() -> str:
        """Read the current minimized evolution snapshot, including hypotheses, outcomes and remaining budgets."""
        return json.dumps(state_store.controller_view(), ensure_ascii=False, indent=2)

    @tool("memory_record")
    async def memory_record(event_type: str, summary: str, artifact_id: str, payload_json: str) -> str:
        """Append a minimized JSON event to the case memory; raw traces and manual text must not be stored."""
        if event_type not in {"diagnosis_recorded", "research_recorded", "candidate_recorded", "decision_recorded"}:
            return "Event type is not allowed."
        try:
            payload = json.loads(payload_json)
            if not isinstance(payload, dict) or len(payload_json) > 100_000:
                return "Memory event payload is invalid or too large."
            state_store.append(event_type, event_type, artifact_id, summary[:1200], payload)
        except (ValueError, WorkbenchError) as exc:
            return f"Memory event rejected ({type(exc).__name__})."
        return "Memory event recorded."

    return [
        memory_read,
        memory_record,
    ]
