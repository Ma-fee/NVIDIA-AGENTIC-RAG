# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Trial capability tools for the Meta Controller."""

from __future__ import annotations

import hashlib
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
from ...runtime.snapshots import list_snapshots
from ...runtime.snapshots import read_snapshot


def trial_tools(state_store: StateStore, evolution_root: Path, builder, llm, tool_group, approvals):
    @tool("run_approved_candidate_trial")
    async def run_approved_candidate_trial(plan_json: str, reviewed_cases_json: str) -> str:
        """Compare baseline and candidate decision instructions on an operator-approved reviewed QA case set."""
        try:
            require_approval(approvals.get("candidate_trial", False), "candidate trial")
            plan = CandidatePlan.model_validate_json(plan_json)
            cases_data = json.loads(reviewed_cases_json)
            cases = [ReviewedQACase.model_validate(item) for item in cases_data]
            instructions = plan.proposal.decision_instructions if plan.proposal else None
            if not instructions or EVOLUTION_PLACEHOLDER in instructions:
                return "Candidate plan must replace the <EVOLVE> decision_instructions placeholder."
            baseline, candidate = await build_instruction_runners(builder, llm, tool_group, instructions)
            version_id = "unmaterialized"
            instruction_hash = hashlib.sha256(instructions.encode()).hexdigest()
            for snapshot in list_snapshots(evolution_root):
                if snapshot.get("version_id") and snapshot.get("snapshot_sha256"):
                    try:
                        materialized = read_snapshot(evolution_root, snapshot["version_id"])
                    except WorkbenchError:
                        continue
                    if materialized["manifest"].get("decision_instructions_sha256") == instruction_hash:
                        version_id = snapshot["version_id"]
                        break
            report = await run_candidate_trial(
                plan.case_id, plan, cases, baseline, candidate, candidate_version_id=version_id
            )
            state_store.record_experiment(report)
            return report.model_dump_json(indent=2)
        except (ValueError, WorkbenchError) as exc:
            return f"Candidate trial rejected ({type(exc).__name__})."

    return [
        run_approved_candidate_trial,
    ]
