# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small application service for one V1 evolution cycle."""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

from ..agents.diagnostician import diagnose
from ..contracts import CandidatePlan
from ..contracts import CandidateTrialReport
from ..contracts import DiagnosticReport
from ..contracts import FailureCase
from ..contracts import FailureEvidence
from ..contracts import PromotionDecision
from ..memory.case_store import StateStore
from .candidate_snapshots import _write_exclusive
from .candidate_snapshots import save_candidate_snapshot
from .evaluator import ReviewedQACase
from .evaluator import run_candidate_trial
from .evidence import build_failure_evidence
from .promotion import evaluate_promotion


class EvolutionCycleRunner:
    """Run the deterministic evidence and diagnosis portion of one evolution cycle.

    Candidate generation and trial execution remain explicit approved capabilities;
    this service provides the stable application boundary that feeds them.
    """

    def __init__(self, state_store: StateStore, *, agent_version: str = "unknown"):
        self.state_store = state_store
        self.agent_version = agent_version

    async def diagnose_failure(self, case: FailureCase, *, model: Any | None = None) -> DiagnosticReport:
        if case.case_id != self.state_store.case_id:
            raise ValueError("failure case does not match the evolution session")
        evidence = build_failure_evidence(case, agent_version=self.agent_version)
        failure_event_id = self.state_store.record_failure(evidence)
        report = await diagnose(case, model=model)
        primary_metric = (
            "reference_citation_rate"
            if case.signal == "reference_not_cited"
            else "answer_contract_rate"
            if case.signal == "answer_contract_error"
            else "diagnostic evidence sufficiency"
        )
        for hypothesis in report.evolution_hypotheses:
            hypothesis.failure_event_id = failure_event_id
            hypothesis.session_id = case.session_id or case.case_id
            hypothesis.primary_metric = primary_metric
            hypothesis.required_cases = [case.qa_case_id or case.case_id]
        self.state_store.record_diagnosis(report)
        return report

    def evidence(self, case: FailureCase) -> FailureEvidence:
        if case.case_id != self.state_store.case_id:
            raise ValueError("failure case does not match the evolution session")
        return build_failure_evidence(case, agent_version=self.agent_version)

    async def run_candidate_cycle(
        self,
        plan: CandidatePlan,
        cases: list[ReviewedQACase],
        baseline_runner: Any,
        candidate_runner: Any,
        *,
        evolution_root: Path,
    ) -> tuple[CandidateTrialReport, PromotionDecision, str]:
        """Materialize, trial, and evaluate one candidate without approving or publishing it."""
        if plan.case_id != self.state_store.case_id:
            raise ValueError("candidate plan does not match the evolution session")
        snapshot_path = save_candidate_snapshot(plan, evolution_root)
        manifest_path = evolution_root / snapshot_path / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        snapshot_version = manifest["version_id"]
        if plan.source_failure_event_id == "unbound" or plan.source_failure_signal not in {
            "reference_not_cited",
            "answer_contract_error",
        }:
            raise ValueError("candidate plan must bind an eligible failure event")
        trial_id = f"trial-{uuid.uuid4().hex}"

        def save_for_host_review(rows):
            content = json.dumps(rows, ensure_ascii=False, sort_keys=True)
            _write_exclusive(self.state_store.root / f"{trial_id}.review.json", content)
            return hashlib.sha256(content.encode()).hexdigest()

        report = await run_candidate_trial(
            plan.case_id,
            plan,
            cases,
            baseline_runner,
            candidate_runner,
            parent_version=plan.parent_version,
            candidate_version_id=snapshot_version,
            failure_signal=plan.source_failure_signal,
            source_failure_event_id=plan.source_failure_event_id,
            review_sink=save_for_host_review,
        )
        self.state_store.record_experiment(report, artifact_id=trial_id)
        decision = evaluate_promotion(report)
        self.state_store.record_promotion(decision)
        return report, decision, snapshot_path
