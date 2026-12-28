# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Controller memory capabilities with schema checked append-only writes."""

from __future__ import annotations

import json

from langchain_core.tools import tool

from ...contracts import CandidatePlan
from ...contracts import DiagnosticReport
from ...contracts import FailureEvidence
from ...contracts import MetaDecision
from ...contracts import ResearchBrief
from ...contracts import WorkbenchError
from ...memory.case_store import StateStore

_ALLOWED = {
    "diagnosis_recorded": (DiagnosticReport, "record_diagnosis"),
    "research_recorded": (ResearchBrief, "record_research"),
    "candidate_recorded": (CandidatePlan, "record_candidate"),
    "decision_recorded": (MetaDecision, "record_decision"),
    "failure_recorded": (FailureEvidence, "record_failure"),
}


def memory_tools(state_store: StateStore):
    @tool("memory_read")
    async def memory_read() -> str:
        """Read the current minimized evolution snapshot, excluding release-only decisions."""
        return json.dumps(state_store.controller_view(), ensure_ascii=False, indent=2)

    @tool("memory_record")
    async def memory_record(event_type: str, summary: str, artifact_id: str, payload_json: str) -> str:
        """Append one schema-checked artifact event; arbitrary event payloads are rejected."""
        spec = _ALLOWED.get(event_type)
        if spec is None:
            return "Event type is not allowed for generic memory_record."
        model, method_name = spec
        try:
            payload = json.loads(payload_json)
            if len(payload_json) > 100_000 or not isinstance(payload, dict):
                return "Memory event payload is invalid or too large."
            data = payload.get("candidate_plan", payload) if event_type == "candidate_recorded" else payload
            artifact = model.model_validate(data)
            if getattr(artifact, "case_id", state_store.case_id) != state_store.case_id:
                return "Memory event case_id does not match the session."
            method = getattr(state_store, method_name)
            method(payload if event_type == "candidate_recorded" else artifact, artifact_id=artifact_id)
        except (TypeError, ValueError, WorkbenchError) as exc:
            return f"Memory event rejected ({type(exc).__name__})."
        return "Memory event recorded."

    return [memory_read, memory_record]
