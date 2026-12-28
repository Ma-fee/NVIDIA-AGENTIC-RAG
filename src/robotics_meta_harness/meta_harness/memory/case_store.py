# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Append-only evolution memory for minimized Harness artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import UTC
from datetime import datetime
from pathlib import Path
from typing import Any

from ..contracts import Budget
from ..contracts import CandidatePlan
from ..contracts import CandidateTrialReport
from ..contracts import DiagnosticReport
from ..contracts import EvolutionState
from ..contracts import ExperimentReport
from ..contracts import FailureEvidence
from ..contracts import MetaDecision
from ..contracts import PromotionDecision
from ..contracts import ResearchBrief
from ..contracts import StateEvent
from ..contracts import WorkbenchError


class StateStore:
    """Persist state as immutable JSON events; raw traces and source text never enter the store."""

    def __init__(self, root: Path, case_id: str, *, budget: Budget | None = None):
        self.root = root
        self.case_id = case_id
        self.budget = budget or Budget(model_calls=8, web_calls=2, retrieval_calls=8)
        if root.is_symlink():
            raise WorkbenchError("evolution state directory cannot be a symlink")
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if root.is_symlink():
            raise WorkbenchError("evolution state directory cannot be a symlink")
        self.events_path = root / "events.jsonl"
        if not self.events_path.exists():
            try:
                descriptor = os.open(self.events_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                pass
            else:
                os.close(descriptor)

    def _events(self) -> list[StateEvent]:
        try:
            lines = self.events_path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise WorkbenchError("evolution state cannot be read") from exc
        events = []
        for line in lines:
            if line.strip():
                try:
                    event = StateEvent.model_validate_json(line)
                except (TypeError, ValueError) as exc:
                    raise WorkbenchError("evolution state contains an invalid event") from exc
                if event.case_id != self.case_id:
                    raise WorkbenchError("evolution state belongs to a different case")
                payload = json.dumps(event.payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                if hashlib.sha256(payload.encode()).hexdigest() != event.payload_sha256:
                    raise WorkbenchError("evolution state event integrity check failed")
                events.append(event)
        return events

    def snapshot(self) -> EvolutionState:
        state = EvolutionState(case_id=self.case_id, remaining_budget=self.budget)
        for event in self._events():
            payload = event.payload
            if event.event_type == "failure_recorded":
                state.failure_evidence.append(FailureEvidence.model_validate(payload))
                state.artifacts["failure_evidence"] = event.artifact_id
            elif event.event_type == "diagnosis_recorded":
                report = DiagnosticReport.model_validate(payload)
                state.known_hypotheses.extend(report.hypotheses)
                state.evolution_hypotheses.extend(report.evolution_hypotheses)
                state.artifacts["diagnosis"] = event.artifact_id
            elif event.event_type == "decision_recorded":
                state.decisions.append(MetaDecision.model_validate(payload))
                state.iteration += 1
                state.next_step = state.decisions[-1].action
            elif event.event_type == "research_recorded":
                brief = ResearchBrief.model_validate(payload)
                state.remaining_budget = state.remaining_budget.model_copy(
                    update={"web_calls": max(0, state.remaining_budget.web_calls - brief.tool_calls)}
                )
                state.artifacts["research"] = event.artifact_id
            elif event.event_type == "candidate_recorded":
                state.artifacts["candidate"] = event.artifact_id
            elif event.event_type == "experiment_recorded":
                if payload.get("surface") == "retrieval-qa":
                    report = CandidateTrialReport.model_validate(payload)
                    state.last_experiment_outcome = report.outcome
                    state.remaining_budget = Budget(
                        model_calls=max(
                            0,
                            state.remaining_budget.model_calls
                            - report.baseline_model_calls
                            - report.candidate_model_calls,
                        ),
                        web_calls=state.remaining_budget.web_calls,
                        retrieval_calls=max(
                            0,
                            state.remaining_budget.retrieval_calls
                            - report.baseline_tool_calls
                            - report.candidate_tool_calls,
                        ),
                        target_code_changes=state.remaining_budget.target_code_changes,
                    )
                else:
                    report = ExperimentReport.model_validate(payload)
                    state.last_experiment_outcome = report.outcome
                    state.remaining_budget = state.remaining_budget.model_copy(
                        update={"retrieval_calls": max(0, state.remaining_budget.retrieval_calls - len(report.results))}
                    )
                state.artifacts["experiment"] = event.artifact_id
            elif event.event_type == "promotion_recorded":
                decision = PromotionDecision.model_validate(payload)
                state.promotion_decisions.append(decision)
                state.artifacts["promotion"] = event.artifact_id
                if decision.status in {"promotable", "approved"}:
                    state.status = "awaiting_approval"
            elif event.event_type == "approval_requested":
                state.status = "awaiting_approval"
            elif event.event_type == "case_consolidated":
                state.status = "consolidated"
        return state

    def controller_view(self) -> dict[str, Any]:
        """Exclude private release review metrics from model-facing state."""
        return self.snapshot().model_dump(mode="json", exclude={"promotion_decisions"})

    def append(
        self, event_type: str, artifact_type: str, artifact_id: str, summary: str, payload: dict[str, Any]
    ) -> str:
        if event_type not in {
            "failure_recorded",
            "diagnosis_recorded",
            "research_recorded",
            "candidate_recorded",
            "experiment_recorded",
            "promotion_recorded",
            "decision_recorded",
            "approval_requested",
            "case_consolidated",
        }:
            raise WorkbenchError("event type is not allowed")
        if event_type == "case_consolidated" and self.snapshot().status == "consolidated":
            raise WorkbenchError("case is already consolidated")
        payload_case = payload.get("case_id")
        if payload_case is not None and payload_case != self.case_id:
            raise WorkbenchError("event payload case_id does not match the session")
        serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        event = StateEvent(
            event_id=f"event-{uuid.uuid4().hex}",
            case_id=self.case_id,
            event_type=event_type,
            artifact_type=artifact_type,
            artifact_id=artifact_id,
            summary=summary,
            payload_sha256=hashlib.sha256(serialized.encode()).hexdigest(),
            created_at=datetime.now(UTC).isoformat(),
            payload=payload,
        )
        line = event.model_dump_json() + "\n"
        try:
            descriptor = os.open(self.events_path, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW, 0o600)
            with os.fdopen(descriptor, "a", encoding="utf-8") as stream:
                stream.write(line)
        except OSError as exc:
            raise WorkbenchError("evolution state event could not be appended") from exc
        return event.event_id

    def record_failure(self, evidence: FailureEvidence, artifact_id: str | None = None) -> str:
        return self.append(
            "failure_recorded",
            "FailureEvidence",
            artifact_id or f"failure-{uuid.uuid4().hex}",
            evidence.safe_summary,
            evidence.model_dump(mode="json"),
        )

    def record_diagnosis(self, report: DiagnosticReport, artifact_id: str = "diagnostic_report") -> str:
        return self.append(
            "diagnosis_recorded",
            "DiagnosticReport",
            artifact_id,
            report.summary,
            report.model_dump(mode="json"),
        )

    def record_decision(self, decision: MetaDecision, artifact_id: str = "meta_decision") -> str:
        return self.append(
            "decision_recorded",
            "MetaDecision",
            artifact_id,
            decision.rationale,
            decision.model_dump(mode="json"),
        )

    def record_research(self, report: ResearchBrief, artifact_id: str = "research_brief") -> str:
        return self.append(
            "research_recorded",
            "ResearchBrief",
            artifact_id,
            f"Recorded {len(report.findings)} researched findings.",
            report.model_dump(mode="json"),
        )

    def record_candidate(self, candidate: dict[str, Any], artifact_id: str = "candidate_plan") -> str:
        plan_payload = candidate.get("candidate_plan", candidate)
        try:
            plan = CandidatePlan.model_validate(plan_payload)
        except (TypeError, ValueError) as exc:
            raise WorkbenchError("candidate record does not match CandidatePlan") from exc
        if plan.case_id != self.case_id:
            raise WorkbenchError("candidate record case_id does not match the session")
        return self.append(
            "candidate_recorded",
            "CandidatePlan",
            artifact_id,
            "Recorded a candidate artifact for later approval and trial.",
            candidate,
        )

    def record_experiment(
        self, report: ExperimentReport | CandidateTrialReport, artifact_id: str = "experiment_report"
    ) -> str:
        summary = (
            report.interpretation if isinstance(report, ExperimentReport) else f"Candidate trial: {report.outcome}."
        )
        return self.append(
            "experiment_recorded",
            type(report).__name__,
            artifact_id,
            summary,
            report.model_dump(mode="json"),
        )

    def read_failure_evidence(self, event_id: str) -> FailureEvidence:
        matches = [
            event for event in self._events() if event.event_id == event_id and event.event_type == "failure_recorded"
        ]
        if len(matches) != 1:
            raise WorkbenchError("failure event was not found uniquely")
        return FailureEvidence.model_validate(matches[0].payload)

    def read_candidate_trial(self, trial_id: str) -> CandidateTrialReport:
        reports = [
            event
            for event in self._events()
            if event.event_type == "experiment_recorded"
            and event.artifact_type == "CandidateTrialReport"
            and event.artifact_id == trial_id
        ]
        if len(reports) != 1:
            raise WorkbenchError("candidate trial record was not found uniquely")
        report = CandidateTrialReport.model_validate(reports[0].payload)
        if report.case_id != self.case_id or report.dataset_id == "unregistered":
            raise WorkbenchError("candidate trial is not registered for this case")
        return report

    def record_promotion(self, decision: PromotionDecision, artifact_id: str = "promotion_decision") -> str:
        return self.append(
            "promotion_recorded",
            "PromotionDecision",
            artifact_id,
            f"Candidate promotion decision: {decision.status}.",
            decision.model_dump(mode="json"),
        )

    def request_approval(self, summary: str) -> None:
        self.append(
            "approval_requested",
            "Governance",
            f"approval-{uuid.uuid4().hex}",
            summary,
            {"status": "awaiting_approval"},
        )

    def consolidate(self, summary: str, *, next_step: str) -> None:
        self.append(
            "case_consolidated",
            "EvolutionState",
            f"state-{uuid.uuid4().hex}",
            summary,
            {"next_step": next_step},
        )
