# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Planning capability tools for the Meta Controller."""

from __future__ import annotations

import json

from langchain_core.tools import tool

from robotics_meta_harness.target_agent.retrieval_qa.active_version import load_active_instructions

from ...agents.builder import build_candidate_from_hypothesis
from ...contracts import EvolutionHypothesis
from ...contracts import WorkbenchError
from ...runtime.candidate_snapshots import save_candidate_snapshot
from ...runtime.governance import require_approval
from ...targets.workspace import TargetExcerpt


def planning_tools(target_context, llm, approvals, state_store, evolution_root):
    @tool("read_approved_target_context")
    async def read_approved_target_context() -> str:
        """Read allowlisted target code excerpts after the caller explicitly approved code sharing."""
        try:
            require_approval(approvals.get("share_code", False), "target code access")
            excerpts = target_context()
            return json.dumps([item.model_dump() for item in excerpts], ensure_ascii=False)
        except WorkbenchError as exc:
            return f"Target context denied: {exc}"

    @tool("build_candidate_from_hypothesis")
    async def build_candidate_from_hypothesis_tool(hypothesis_json: str, excerpts_json: str) -> str:
        """Build one V1 decision-instructions candidate from an eligible EvolutionHypothesis."""

        try:
            require_approval(approvals.get("share_code", False), "candidate planning")
            hypothesis = EvolutionHypothesis.model_validate_json(hypothesis_json)
            excerpts = [TargetExcerpt.model_validate(item) for item in json.loads(excerpts_json)]
            recorded = state_store.snapshot().evolution_hypotheses
            if hypothesis not in recorded:
                raise WorkbenchError("candidate hypothesis is not recorded for this case")
            if hypothesis.session_id not in {None, state_store.case_id}:
                raise WorkbenchError("candidate hypothesis session does not match this case")
            if excerpts != target_context():
                raise WorkbenchError("target excerpts do not match the approved workspace")
            parent, instructions = load_active_instructions(evolution_root)
            hypothesis = next(item for item in recorded if item.hypothesis_id == hypothesis.hypothesis_id)
            plan = await build_candidate_from_hypothesis(
                hypothesis, excerpts, llm, parent_version=parent, baseline_instructions=instructions
            )
            if plan.source_failure_event_id == "unbound" or plan.primary_metric == "unbound":
                raise WorkbenchError("candidate must bind a failure event and primary metric")
            relative_snapshot = save_candidate_snapshot(plan, evolution_root)
            state_store.record_candidate(
                {"candidate_plan": plan.model_dump(mode="json"), "snapshot_path": relative_snapshot}
            )
            return json.dumps(
                {"candidate_plan": plan.model_dump(mode="json"), "snapshot_path": relative_snapshot},
                ensure_ascii=False,
                indent=2,
            )
        except (OSError, ValueError, WorkbenchError) as exc:
            return f"Candidate plan rejected ({type(exc).__name__})."

    return [
        read_approved_target_context,
        build_candidate_from_hypothesis_tool,
    ]
