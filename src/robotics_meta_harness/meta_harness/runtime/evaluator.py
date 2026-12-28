# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate Retrieval QA decision-instruction candidates on a reviewed fixed case set."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Any

from pydantic import Field

from nat.builder.builder import Builder
from nat.builder.framework_enum import LLMFrameworkEnum
from nat.data_models.component_ref import FunctionGroupRef
from nat.data_models.component_ref import LLMRef
from robotics_meta_harness.common import load_prompt
from robotics_meta_harness.common import render_prompt_template
from robotics_meta_harness.harness.contracts import EVOLUTION_PLACEHOLDER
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
    citation_validity: float = Field(ge=0, le=1)
    tool_calls_mean: float = Field(ge=0)
    model_calls_mean: float = Field(ge=0)


def _metrics(results: dict[str, dict[str, Any]], cases: list[ReviewedQACase]) -> QAMetrics:
    if not cases:
        return QAMetrics(
            answer_success_rate=0,
            reference_coverage=0,
            citation_validity=0,
            tool_calls_mean=0,
            model_calls_mean=0,
        )
    successes = []
    coverage = []
    valid_citations = []
    tool_calls = []
    model_calls = []
    for case in cases:
        result = results[case.case_id]
        cited = set(result.get("citations", []))
        observed = set(result.get("observed_chunk_ids", result.get("observed_chunks", [])))
        successes.append(result.get("status") == "answered" and bool(cited.intersection(case.reference_chunk_ids)))
        coverage.append(len(observed.intersection(case.reference_chunk_ids)) / len(case.reference_chunk_ids))
        valid_citations.append(bool(cited) and cited <= observed)
        tool_calls.append(float(result.get("tool_calls", 0)))
        model_calls.append(float(result.get("model_calls", 0)))
    return QAMetrics(
        answer_success_rate=sum(successes) / len(cases),
        reference_coverage=sum(coverage) / len(cases),
        citation_validity=sum(valid_citations) / len(cases),
        tool_calls_mean=sum(tool_calls) / len(cases),
        model_calls_mean=sum(model_calls) / len(cases),
    )


async def build_instruction_runners(
    builder: Builder,
    llm: LLMRef,
    tool_group: FunctionGroupRef,
    candidate_instructions: str,
    *,
    max_tool_calls: int = 5,
    max_model_calls: int = 8,
    timeout_seconds: float = 120,
) -> tuple[RetrievalQARunner, RetrievalQARunner]:
    """Build isolated baseline and candidate QA runners with identical models and tools."""
    model = await builder.get_llm(llm, wrapper_type=LLMFrameworkEnum.LANGCHAIN)
    all_tools = await builder.get_tools(tool_names=[tool_group], wrapper_type=LLMFrameworkEnum.LANGCHAIN)
    group = str(tool_group)
    names = {f"{group}__{suffix}" for suffix in ("search_chunks_hybrid", "list_sections", "read_section_chunks")}
    tools = [item for item in all_tools if item.name in names]
    if {item.name for item in tools} != names:
        raise WorkbenchError("candidate trial requires the configured QA retrieval tool group")
    evidence_tools = {f"{group}__search_chunks_hybrid", f"{group}__read_section_chunks"}
    prompt_path = Path(__file__).parents[2] / "target_agent" / "retrieval_qa" / "prompts"
    template = load_prompt(prompt_path, "agent")
    baseline_prompt = render_prompt_template(template, decision_instructions=EVOLUTION_PLACEHOLDER)
    candidate_prompt = render_prompt_template(template, decision_instructions=candidate_instructions)
    common = {
        "model": model,
        "tools": tools,
        "evidence_tools": evidence_tools,
        "max_tool_calls": max_tool_calls,
        "max_model_calls": max_model_calls,
        "timeout_seconds": timeout_seconds,
    }
    return (
        RetrievalQARunner(prompt=baseline_prompt, **common),
        RetrievalQARunner(prompt=candidate_prompt, **common),
    )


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
    try:
        async with asyncio.timeout(3600):
            baseline_by_case = await _score(baseline_runner, cases)
            candidate_by_case = await _score(candidate_runner, cases)
    except TimeoutError:
        raise WorkbenchError("candidate QA trial timed out") from None
    except Exception as exc:
        raise WorkbenchError(f"candidate QA trial failed ({type(exc).__name__})") from None
    splits = {item.split for item in cases}
    baseline_metrics = {}
    candidate_metrics = {}
    for split in ("optimization", "validation", "holdout"):
        split_cases = [item for item in cases if item.split == split]
        if split_cases:
            baseline_metrics[split] = _metrics(baseline_by_case, split_cases).model_dump(mode="json")
            candidate_metrics[split] = _metrics(candidate_by_case, split_cases).model_dump(mode="json")
    optimization_cases = [item for item in cases if item.split == "optimization"]
    if not optimization_cases:
        raise WorkbenchError("candidate trial requires at least one optimization case")
    baseline_optimization = _metrics(baseline_by_case, optimization_cases)
    candidate_optimization = _metrics(candidate_by_case, optimization_cases)
    constraints_satisfied = all(
        candidate_metrics.get(split, {}).get(metric, 0) >= baseline_metrics.get(split, {}).get(metric, 0)
        for split in splits
        for metric in ("citation_validity", "reference_coverage")
        if split != "optimization"
    )
    references = {item.case_id: set(item.reference_chunk_ids) for item in cases}
    baseline_success = {
        case_id: result.get("status") == "answered"
        and bool(set(result.get("citations", [])).intersection(references[case_id]))
        for case_id, result in baseline_by_case.items()
    }
    candidate_success = {
        case_id: result.get("status") == "answered"
        and bool(set(result.get("citations", [])).intersection(references[case_id]))
        for case_id, result in candidate_by_case.items()
    }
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
    unexpected_regressions = sorted(actual_regressions - expected_regressions)
    improved = candidate_optimization.reference_coverage > baseline_optimization.reference_coverage
    constraints_satisfied = constraints_satisfied and not unexpected_regressions
    outcome = "improved" if improved and constraints_satisfied else "no_improvement"
    checks = [
        "citation_validity and reference_coverage must not regress on validation or holdout cases",
        "candidate must improve reference_coverage on optimization cases",
    ]
    return CandidateTrialReport(
        case_id=case_id,
        candidate_id=f"candidate-{hashlib.sha256(instructions.encode()).hexdigest()[:12]}",
        candidate_version_id=candidate_version_id,
        parent_version=parent_version,
        primary_metric="reference coverage on optimization cases",
        baseline_value=baseline_optimization.reference_coverage,
        candidate_value=candidate_optimization.reference_coverage,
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
        scope_limits=[
            f"Compared {len(cases)} fixed reviewed cases across splits={sorted(splits)} "
            "with identical runner tools and model configuration.",
            "A cited reference membership check is a proxy metric and does not establish semantic answer correctness.",
            "No target source, evaluation criteria, case labels, or release version were changed.",
        ],
    )
