# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Trial capability tools for the Meta Controller."""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.tools import tool

from robotics_meta_harness.harness.contracts import EVOLUTION_PLACEHOLDER

from ...contracts import CandidatePlan
from ...contracts import WorkbenchError
from ...memory.case_store import StateStore
from ...runtime.evaluator import ReviewedQACase
from ...runtime.evaluator import build_instruction_runners
from ...runtime.evaluator import run_candidate_trial
from ...runtime.governance import require_approval
from ...runtime.snapshots import read_snapshot


def trial_tools(state_store: StateStore, evolution_root: Path, builder, llm, tool_group, approvals):
    @tool("run_approved_candidate_trial")
    async def run_approved_candidate_trial(candidate_version_id: str, reviewed_cases_json: str) -> str:
        """Compare one materialized candidate snapshot with baseline on an approved reviewed QA case set."""
        try:
            require_approval(approvals.get("candidate_trial", False), "candidate trial")
            materialized = read_snapshot(evolution_root, candidate_version_id)
            plan = CandidatePlan.model_validate(materialized["candidate_plan"])
            cases_data = json.loads(reviewed_cases_json)
            cases = [ReviewedQACase.model_validate(item) for item in cases_data]
            instructions = materialized["decision_instructions"]
            if not instructions or EVOLUTION_PLACEHOLDER in instructions:
                return "Candidate snapshot must replace the <EVOLVE> decision_instructions placeholder."
            if plan.proposal is None or plan.proposal.decision_instructions != instructions:
                return "Candidate snapshot plan and instructions do not match."
            baseline, candidate = await build_instruction_runners(builder, llm, tool_group, instructions)
            report = await run_candidate_trial(
                plan.case_id,
                plan,
                cases,
                baseline,
                candidate,
                parent_version=materialized["manifest"]["parent_version"],
                candidate_version_id=candidate_version_id,
            )
            state_store.record_experiment(report)
            return report.model_dump_json(indent=2)
        except (ValueError, WorkbenchError) as exc:
            return f"Candidate trial rejected ({type(exc).__name__})."

    return [
        run_approved_candidate_trial,
    ]
