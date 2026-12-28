# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate Retrieval QA decision-instruction candidates on a reviewed fixed case set."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any
from typing import Literal

from pydantic import Field

from nat.builder.builder import Builder
from nat.data_models.component_ref import FunctionGroupRef
from nat.data_models.component_ref import LLMRef
from robotics_meta_harness.harness.contracts import EVOLUTION_PLACEHOLDER
from robotics_meta_harness.target_agent.retrieval_qa.register import RetrievalQAConfig
from robotics_meta_harness.target_agent.retrieval_qa.register import build_qa_runner_factory
from robotics_meta_harness.target_agent.retrieval_qa.runner import Answer
from robotics_meta_harness.target_agent.retrieval_qa.runner import RetrievalQARunner

from ..contracts import Artifact
from ..contracts import CandidatePlan
from ..contracts import CandidateTrialReport
from ..contracts import WorkbenchError


class ReviewedQACase(Artifact):
    case_id: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=1, max_length=10000)
    reference_chunk_ids: list[str] = Field(min_length=1, max_length=50)
    split: str = Field(default="optimization", pattern=r"^(optimization|validation|holdout)$")
    group: str = Field(default="default", min_length=1, max_length=80)


class QAMetrics(Artifact):
    answer_success_rate: float = Field(ge=0, le=1)
    reference_coverage: float = Field(ge=0, le=1)
    reference_citation_rate: float = Field(ge=0, le=1)
    answer_contract_rate: float = Field(ge=0, le=1)
    citation_validity: float = Field(ge=0, le=1)
    tool_calls_mean: float = Field(ge=0)
    model_calls_mean: float = Field(ge=0)


def load_reviewed_dataset(path: str | Path) -> tuple[list[ReviewedQACase], str]:
    """Load a host reviewed dataset; callers cannot alter its cases or split assignments."""
    dataset_path = Path(path).expanduser()
    if dataset_path.is_symlink() or not dataset_path.is_file():
        raise WorkbenchError("reviewed dataset must be a regular file")
    try:
        with dataset_path.open("rb") as stream:
            raw = stream.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise ValueError("reviewed dataset exceeds size limit")
        payload = json.loads(raw)
    except (OSError, ValueError) as exc:
        raise WorkbenchError("reviewed dataset is invalid") from exc
    if not isinstance(payload, list):
        raise WorkbenchError("reviewed dataset must contain a case list")
    try:
        cases = [ReviewedQACase.model_validate(item) for item in payload]
    except (TypeError, ValueError) as exc:
        raise WorkbenchError("reviewed dataset contains an invalid case") from exc
    if not cases or len(cases) > 20 or len({case.case_id for case in cases}) != len(cases):
        raise WorkbenchError("reviewed dataset must contain one to twenty unique cases")
    if not any(case.split == "optimization" for case in cases):
        raise WorkbenchError("reviewed dataset requires an optimization case")
    if not any(case.split == "holdout" for case in cases):
        raise WorkbenchError("reviewed dataset requires a holdout case")
    return cases, hashlib.sha256(raw).hexdigest()


def _metrics(results: dict[str, dict[str, Any]], cases: list[ReviewedQACase]) -> QAMetrics:
    if not cases:
        return QAMetrics(
            answer_success_rate=0,
            reference_coverage=0,
            reference_citation_rate=0,
            answer_contract_rate=0,
            citation_validity=0,
            tool_calls_mean=0,
            model_calls_mean=0,
        )
    successes = []
    coverage = []
    reference_citations = []
    contract_successes = []
    valid_citations = []
    tool_calls = []
    model_calls = []
    for case in cases:
        result = results[case.case_id]
        cited = set(result.get("citations", []))
        observed = _observed(result)
        contract_passed = _contract_passed(result)
        contract_successes.append(contract_passed)
        successes.append(
            contract_passed
            and result.get("status") == "answered"
            and bool(cited.intersection(case.reference_chunk_ids))
        )
        coverage.append(len(observed.intersection(case.reference_chunk_ids)) / len(case.reference_chunk_ids))
        observed_references = observed.intersection(case.reference_chunk_ids)
        reference_citations.append(
            bool(contract_passed and result.get("status") == "answered" and cited & observed_references)
        )
        valid_citations.append(bool(cited) and cited <= observed)
        tool_calls.append(float(result.get("tool_calls", 0)))
        model_calls.append(float(result.get("model_calls", 0)))
    return QAMetrics(
        answer_success_rate=sum(successes) / len(cases),
        reference_coverage=sum(coverage) / len(cases),
        reference_citation_rate=sum(reference_citations) / len(cases),
        answer_contract_rate=sum(contract_successes) / len(cases),
        citation_validity=sum(valid_citations) / len(cases),
        tool_calls_mean=sum(tool_calls) / len(cases),
        model_calls_mean=sum(model_calls) / len(cases),
    )


def _observed(result: dict[str, Any]) -> set[str]:
    return set(result.get("observed_chunk_ids", result.get("observed_chunks", [])))


def _contract_passed(result: dict[str, Any]) -> bool:
    if result.get("termination_reason") != "submitted":
        return False
    try:
        answer = Answer.model_validate({key: result.get(key) for key in ("status", "answer", "citations")})
    except ValueError:
        return False
    return set(answer.citations) <= _observed(result)


async def build_instruction_runners(
    builder: Builder,
    llm: LLMRef,
    tool_group: FunctionGroupRef,
    candidate_instructions: str,
    *,
    baseline_instructions: str = EVOLUTION_PLACEHOLDER,
    max_tool_calls: int = 5,
    max_model_calls: int = 8,
    timeout_seconds: float = 120,
) -> tuple[RetrievalQARunner, RetrievalQARunner]:
    """Build isolated baseline and candidate QA runners with identical models and tools."""
    factory = await build_qa_runner_factory(
        RetrievalQAConfig(
            llm=llm,
            tool_group=tool_group,
            max_tool_calls=max_tool_calls,
            max_model_calls=max_model_calls,
            timeout_seconds=timeout_seconds,
        ),
        builder,
    )
    return factory(baseline_instructions), factory(candidate_instructions)


async def _score(runner: Any, cases: list[ReviewedQACase]) -> dict[str, dict[str, Any]]:
    results = {}
    for case in cases:
        results[case.case_id] = await runner.run(case.question)
    return results


async def run_candidate_trial(
    case_id: str,
    plan: CandidatePlan,
    cases: list[ReviewedQACase],
    baseline_runner: Any,
    candidate_runner: Any,
    *,
    parent_version: str = "placeholder-0",
    candidate_version_id: str = "unmaterialized",
    experiment_id: str = "unregistered",
    dataset_id: str = "unregistered",
    failure_signal: Literal["reference_not_cited", "answer_contract_error"] = "reference_not_cited",
    source_failure_event_id: str = "unbound",
    review_sink: Callable[[list[dict[str, Any]]], str] | None = None,
) -> CandidateTrialReport:
    """Compare baseline and candidate instructions on identical reviewed cases and fixed constraints."""
    if plan.case_id != case_id or plan.decision != "propose" or plan.proposal is None:
        raise WorkbenchError("candidate trial requires a proposal for the current case")
    instructions = plan.proposal.decision_instructions
    if not instructions or EVOLUTION_PLACEHOLDER in instructions:
        raise WorkbenchError("candidate trial requires decision_instructions that replaces <EVOLVE>")
    if not cases or len(cases) > 20:
        raise WorkbenchError("candidate trial requires between one and twenty reviewed QA cases")
    if len({item.case_id for item in cases}) != len(cases):
        raise WorkbenchError("reviewed QA case identifiers must be unique")
    optimization_cases = [item for item in cases if item.split == "optimization"]
    if not optimization_cases:
        raise WorkbenchError("candidate trial requires at least one optimization case")
    if not set(plan.expected_fixes) <= {item.case_id for item in optimization_cases}:
        raise WorkbenchError("expected fixes must name optimization cases")
    if plan.source_failure_event_id != source_failure_event_id:
        raise WorkbenchError("candidate and trial failure event IDs do not match")
    expected_metric = "reference_citation_rate" if failure_signal == "reference_not_cited" else "answer_contract_rate"
    if plan.primary_metric != expected_metric:
        raise WorkbenchError("candidate and trial primary metrics do not match")
    try:
        async with asyncio.timeout(3600):
            baseline_by_case = await _score(baseline_runner, cases)
            candidate_by_case = await _score(candidate_runner, cases)
    except TimeoutError:
        raise WorkbenchError("candidate QA trial timed out") from None
    except Exception as exc:
        raise WorkbenchError(f"candidate QA trial failed ({type(exc).__name__})") from None
    review_packet_sha256 = "unregistered"
    if review_sink is not None:
        review_packet_sha256 = review_sink(
            [
                {
                    "case_id": key,
                    "status": value.get("status"),
                    "answer": value.get("answer", ""),
                    "citations": value.get("citations", []),
                }
                for key, value in candidate_by_case.items()
            ]
        )
    splits = {item.split for item in cases}
    baseline_metrics = {}
    candidate_metrics = {}
    for split in ("optimization", "validation", "holdout"):
        split_cases = [item for item in cases if item.split == split]
        if split_cases:
            baseline_metrics[split] = _metrics(baseline_by_case, split_cases).model_dump(mode="json")
            candidate_metrics[split] = _metrics(candidate_by_case, split_cases).model_dump(mode="json")
    constraints_satisfied = all(
        candidate_metrics.get(split, {}).get(metric, 0) >= baseline_metrics.get(split, {}).get(metric, 0)
        for split in splits
        for metric in ("citation_validity", "reference_coverage", "answer_contract_rate", "reference_citation_rate")
        if split != "optimization"
    )
    primary_metric = "answer_contract_rate" if failure_signal == "answer_contract_error" else "reference_citation_rate"
    references = {item.case_id: set(item.reference_chunk_ids) for item in cases}
    shared = {
        key: refs & _observed(baseline_by_case[key]) & _observed(candidate_by_case[key])
        for key, refs in references.items()
    }

    def success(key: str, result: dict[str, Any]) -> bool:
        if not _contract_passed(result):
            return False
        if failure_signal == "answer_contract_error":
            return True
        return result["status"] == "answered" and bool(set(result["citations"]) & shared[key])

    baseline_success = {key: success(key, result) for key, result in baseline_by_case.items()}
    candidate_success = {key: success(key, result) for key, result in candidate_by_case.items()}
    expected_fixes = set(plan.expected_fixes)
    expected_regressions = set(plan.expected_regressions)
    actual_fixes = {
        case_id for case_id in baseline_success if not baseline_success[case_id] and candidate_success[case_id]
    }
    actual_regressions = {
        case_id for case_id in baseline_success if baseline_success[case_id] and not candidate_success[case_id]
    }
    prediction_hits = sorted((expected_fixes & actual_fixes) | (expected_regressions & actual_regressions))
    prediction_misses = [
        *[f"expected fix did not occur: {case_id}" for case_id in sorted(expected_fixes - actual_fixes)],
        *[
            f"expected regression did not occur: {case_id}"
            for case_id in sorted(expected_regressions - actual_regressions)
        ],
    ]
    # A shared-evidence denominator must not hide a lost reference on an otherwise successful case.
    evidence_regressions = {
        key
        for key, refs in references.items()
        if _contract_passed(baseline_by_case[key])
        and baseline_by_case[key]["status"] == "answered"
        and set(baseline_by_case[key]["citations"]) & refs
        and not (
            _contract_passed(candidate_by_case[key])
            and candidate_by_case[key]["status"] == "answered"
            and set(candidate_by_case[key]["citations"]) & refs
        )
    }
    unexpected_regressions = sorted((actual_regressions | evidence_regressions) - expected_regressions)
    scored = [
        case.case_id for case in optimization_cases if failure_signal == "answer_contract_error" or shared[case.case_id]
    ]
    baseline_value = sum(baseline_success[key] for key in scored) / len(scored) if scored else 0.0
    candidate_value = sum(candidate_success[key] for key in scored) / len(scored) if scored else 0.0
    improved = candidate_value > baseline_value
    optimization_contract_regressions = {
        key
        for key in (case.case_id for case in optimization_cases)
        if _contract_passed(baseline_by_case[key]) and not _contract_passed(candidate_by_case[key])
    }
    optimization_execution_failures = {
        key
        for key in (case.case_id for case in optimization_cases)
        if candidate_by_case[key].get("termination_reason")
        in {"tool_budget_exceeded", "model_budget_exceeded", "tool_error"}
    }
    unexpected_regressions = sorted(
        set(unexpected_regressions) | optimization_contract_regressions | optimization_execution_failures
    )
    constraints_satisfied = constraints_satisfied and not unexpected_regressions
    outcome = "no_improvement" if scored else "inconclusive"
    if improved and constraints_satisfied:
        outcome = "improved"
    checks = [
        "citation_validity, reference_coverage, and answer_contract_rate must not regress "
        "on validation or holdout cases",
        f"candidate must improve {primary_metric} on optimization cases",
        "reference_citation_rate is conditional on observed reference evidence and is not inferred from answer text",
    ]
    return CandidateTrialReport(
        case_id=case_id,
        experiment_id=experiment_id,
        source_failure_event_id=source_failure_event_id,
        dataset_id=dataset_id,
        candidate_id=f"candidate-{hashlib.sha256(instructions.encode()).hexdigest()[:12]}",
        review_packet_sha256=review_packet_sha256,
        candidate_version_id=candidate_version_id,
        parent_version=parent_version,
        primary_metric=f"{primary_metric} on optimization cases",
        baseline_value=baseline_value,
        candidate_value=candidate_value,
        optimization_case_count=len(optimization_cases),
        scored_case_count=len(scored),
        baseline_metrics=baseline_metrics,
        candidate_metrics=candidate_metrics,
        validation_metrics=candidate_metrics.get("validation", {}),
        holdout_metrics=candidate_metrics.get("holdout", {}),
        regression_checks=checks,
        prediction_hits=prediction_hits,
        prediction_misses=prediction_misses,
        unexpected_regressions=unexpected_regressions,
        constraints_satisfied=constraints_satisfied,
        outcome=outcome,
        decision_instructions_sha256=hashlib.sha256(instructions.encode()).hexdigest(),
        baseline_tool_calls=sum(
            int(result.get("retrieval_calls", result.get("tool_calls", 0))) for result in baseline_by_case.values()
        ),
        candidate_tool_calls=sum(
            int(result.get("retrieval_calls", result.get("tool_calls", 0))) for result in candidate_by_case.values()
        ),
        baseline_model_calls=sum(int(result.get("model_calls", 0)) for result in baseline_by_case.values()),
        candidate_model_calls=sum(int(result.get("model_calls", 0)) for result in candidate_by_case.values()),
        scope_limits=[
            f"Compared {len(cases)} fixed reviewed cases across splits={sorted(splits)} "
            "with identical runner tools and model configuration.",
            "A cited reference membership check is a proxy metric and does not establish semantic answer correctness.",
            "No target source, evaluation criteria, case labels, or release version were changed.",
        ],
    )
