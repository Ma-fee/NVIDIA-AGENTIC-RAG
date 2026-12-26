# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Planning capability tools for the Meta Controller."""

from __future__ import annotations

import json

from langchain_core.tools import tool

from ...agents.builder import build_plan
from ...contracts import ResearchBrief
from ...contracts import ResearchTicket
from ...contracts import WorkbenchError
from ...runtime.governance import require_approval
from ...targets.workspace import TargetExcerpt


def planning_tools(target_context, llm, approvals, state_store):
    @tool("read_approved_target_context")
    async def read_approved_target_context() -> str:
        """Read allowlisted target code excerpts after the caller explicitly approved code sharing."""
        try:
            require_approval(approvals.get("share_code", False), "target code access")
            excerpts = target_context()
            return json.dumps([item.model_dump() for item in excerpts], ensure_ascii=False)
        except WorkbenchError as exc:
            return f"Target context denied: {exc}"

    @tool("build_candidate_plan")
    async def build_candidate_plan(ticket_json: str, brief_json: str, excerpts_json: str) -> str:
        """Build one bounded plan from a public ticket, verified ResearchBrief, and approved target excerpts."""

        try:
            require_approval(approvals.get("share_code", False), "candidate planning")
            ticket = ResearchTicket.model_validate_json(ticket_json)
            brief = ResearchBrief.model_validate_json(brief_json)
            excerpts = [TargetExcerpt.model_validate(item) for item in json.loads(excerpts_json)]
            plan = await build_plan(ticket, brief, excerpts, llm)
            state_store.record_candidate(plan.model_dump(mode="json"))
            return plan.model_dump_json(indent=2)
        except (ValueError, WorkbenchError) as exc:
            return f"Candidate plan rejected ({type(exc).__name__})."

    return [
        read_approved_target_context,
        build_candidate_plan,
    ]
