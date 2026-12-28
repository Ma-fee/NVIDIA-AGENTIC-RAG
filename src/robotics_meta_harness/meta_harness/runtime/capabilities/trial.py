# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Trial capability tools for the Meta Controller."""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from pathlib import Path

from langchain_core.tools import tool

from robotics_meta_harness.harness.contracts import EVOLUTION_PLACEHOLDER
from robotics_meta_harness.target_agent.retrieval_qa.active_version import load_active_instructions

from ...contracts import CandidatePlan
from ...contracts import WorkbenchError
from ...memory.case_store import StateStore
from ...runtime.candidate_snapshots import _write_exclusive
from ...runtime.evaluator import build_instruction_runners
from ...runtime.evaluator import load_reviewed_dataset
from ...runtime.evaluator import run_candidate_trial
from ...runtime.governance import require_approval
from ...runtime.snapshots import read_snapshot


def trial_tools(
    state_store: StateStore,
    evolution_root: Path,
    builder,
    llm,
    tool_group,
    reviewed_datasets: dict[str, str],
    approvals,
    *,
    approved_versions: dict[str, str],
):
    started = False

    @tool("run_approved_candidate_trial")
    async def run_approved_candidate_trial(candidate_version_id: str, experiment_id: str) -> str:
        """Run a host registered experiment; dataset and split assignments stay outside Controller input."""
        nonlocal started
        try:
            require_approval(approvals.get("candidate_trial", False), "candidate trial")
            if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", experiment_id):
                raise WorkbenchError("invalid experiment id")
            if started or approved_versions.get(experiment_id) != candidate_version_id:
                raise WorkbenchError("trial requires host approval for this exact experiment and snapshot")
            materialized = read_snapshot(evolution_root, candidate_version_id)
            plan = CandidatePlan.model_validate(materialized["candidate_plan"])
            dataset_path = reviewed_datasets.get(experiment_id)
            if dataset_path is None:
                return "Candidate trial rejected (unknown experiment_id)."
            cases, dataset_id = load_reviewed_dataset(dataset_path)
            if plan.qa_case_id is not None and plan.qa_case_id not in {item.case_id for item in cases}:
                raise WorkbenchError("candidate QA case is not in the host reviewed dataset")
            instructions = materialized["decision_instructions"]
            parent_version, baseline_instructions = load_active_instructions(evolution_root)
            if (
                plan.case_id != state_store.case_id
                or plan.parent_version != parent_version
                or (materialized["manifest"]["parent_version"] != parent_version)
            ):
                raise WorkbenchError("candidate is not based on the active version for this trial")
            signal = plan.source_failure_signal
            source_event = plan.source_failure_event_id
            if signal not in {"reference_not_cited", "answer_contract_error"} or source_event == "unbound":
                raise WorkbenchError("trial requires a candidate-bound eligible failure event")
            failure = state_store.read_failure_evidence(source_event)
            if failure.signal != signal:
                raise WorkbenchError("candidate failure signal does not match its failure event")
            if not instructions or EVOLUTION_PLACEHOLDER in instructions:
                return "Candidate snapshot must replace the <EVOLVE> decision_instructions placeholder."
            if plan.proposal is None or plan.proposal.decision_instructions != instructions:
                return "Candidate snapshot plan and instructions do not match."
            started = True
            baseline, candidate = await build_instruction_runners(
                builder, llm, tool_group, instructions, baseline_instructions=baseline_instructions
            )
            trial_id = f"trial-{uuid.uuid4().hex}"

            def save_for_host_review(rows):
                content = json.dumps(rows, ensure_ascii=False, sort_keys=True)
                _write_exclusive(state_store.root / f"{trial_id}.review.json", content)
                return hashlib.sha256(content.encode()).hexdigest()

            report = await run_candidate_trial(
                plan.case_id,
                plan,
                cases,
                baseline,
                candidate,
                parent_version=parent_version,
                candidate_version_id=candidate_version_id,
                experiment_id=experiment_id,
                dataset_id=dataset_id,
                failure_signal=signal,
                source_failure_event_id=source_event,
                review_sink=save_for_host_review,
            )
            state_store.record_experiment(report, artifact_id=trial_id)
            return json.dumps({"trial_id": trial_id, "status": "recorded"})
        except (OSError, ValueError, WorkbenchError) as exc:
            return f"Candidate trial rejected ({type(exc).__name__})."

    return [
        run_approved_candidate_trial,
    ]
