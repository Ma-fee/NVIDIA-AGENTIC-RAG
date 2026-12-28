# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local failure attribution before optional public research."""

from __future__ import annotations

import asyncio
import json

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.messages import SystemMessage
from pydantic import ValidationError

from ..contracts import DiagnosticHypothesis
from ..contracts import DiagnosticReport
from ..contracts import EvolutionHypothesis
from ..contracts import FailureCase
from ..contracts import ResearchTicket
from ..contracts import WorkbenchError
from ..runtime.evidence import build_failure_evidence

SYSTEM = """You are a diagnostician for a bounded document retrieval QA harness. Analyze only the structural case
summary and public ticket supplied in the user message. Separate data, index, retrieval, ranking, tool policy,
planning, context, generation, evaluation, and unknown causes. Produce multiple falsifiable hypotheses when the
evidence allows it. Do not invent query text, document content, qrels, or semantic answer quality. A hypothesis must
name evidence that would distinguish it from the others. Return only JSON matching the supplied schema."""


def _hypothesis(
    hypothesis_id: str,
    attribution: str,
    statement: str,
    evidence: list[str],
    probe: list[str],
    confidence: float,
):
    return DiagnosticHypothesis(
        hypothesis_id=hypothesis_id,
        attribution=attribution,
        statement=statement,
        evidence=evidence,
        discriminating_evidence=probe,
        confidence=confidence,
    )


def local_diagnosis(case: FailureCase) -> DiagnosticReport:
    """Create a structural diagnosis without reading private trace text or calling the Web."""
    hypotheses: list[DiagnosticHypothesis] = []
    if case.signal == "reference_not_observed":
        hypotheses.extend(
            [
                _hypothesis(
                    "candidate-generation",
                    "retrieval",
                    "The reference is absent from returned evidence, so retrieval recall is a primary hypothesis.",
                    [f"observed={case.observed_chunks}; expected_observed={case.expected_observed}"],
                    ["Compare candidate sets for the same query before ranking."],
                    0.72,
                ),
                _hypothesis(
                    "index-representation",
                    "index",
                    "The indexed representation may not preserve a query form needed to retrieve the reference.",
                    [f"ranking={case.ranking or 'unknown'}", f"surface={case.surface}"],
                    ["Compare token and embedding behavior for canonical and normalized query forms."],
                    0.46,
                ),
            ]
        )
    elif case.signal == "reference_not_cited":
        hypotheses.extend(
            [
                _hypothesis(
                    "evidence-selection",
                    "planning",
                    "The reference was observed but the agent did not select it for the final answer.",
                    [f"observed {case.expected_observed} expected references and cited {case.expected_cited}"],
                    ["Compare the observed evidence set with the citation decision and inspect tool sequencing."],
                    0.68,
                ),
                _hypothesis(
                    "generation-contract",
                    "generation",
                    "The final response or citation contract may have caused a valid observed reference to be omitted.",
                    [f"status={case.status}", f"citations={case.citations}"],
                    ["Replay with the same evidence and a fixed answer contract, then compare citation membership."],
                    0.42,
                ),
            ]
        )
    elif case.signal == "tool_request_rejected":
        hypotheses.append(
            _hypothesis(
                "tool-policy",
                "tool_policy",
                "The model requested a tool call that violated the runner policy or budget.",
                [f"status={case.status}", f"tool_calls={case.tool_calls}"],
                ["Inspect the rejected call shape and compare it with the configured tool names and remaining budget."],
                0.82,
            )
        )
    elif case.signal == "answer_contract_error":
        hypotheses.extend(
            [
                _hypothesis(
                    "answer-contract",
                    "generation",
                    "The final answer did not satisfy the bounded answer or citation contract.",
                    [f"status={case.status}", f"citations={case.citations}"],
                    ["Replay with the same evidence and validate the final JSON before changing retrieval behavior."],
                    0.76,
                ),
                _hypothesis(
                    "evidence-membership",
                    "evaluation",
                    "The answer may cite an item that was not observed in the same invocation.",
                    [f"expected_observed={case.expected_observed}", f"expected_cited={case.expected_cited}"],
                    ["Compare every cited identifier with the observed evidence membership set."],
                    0.55,
                ),
            ]
        )
    elif case.signal == "execution_error":
        hypotheses.append(
            _hypothesis(
                "runtime-boundary",
                "tool_policy",
                "The failure occurred at an execution boundary before answer quality could be judged.",
                [f"status={case.status}", f"model_calls={case.model_calls}", f"tool_calls={case.tool_calls}"],
                ["Classify the redacted termination boundary before changing prompts or retrieval."],
                0.54,
            )
        )
    else:
        hypotheses.append(
            _hypothesis(
                "insufficient-observation",
                "unknown",
                "The available structural observation does not establish a single failure attribution.",
                [f"signal={case.signal}", f"surface={case.surface}"],
                ["Collect a redacted trace or a bounded retrieval result with reviewed reference identifiers."],
                0.2,
            )
        )
    requires_runtime_probe = any(
        item.attribution in {"retrieval", "index", "ranking", "tool_policy"} for item in hypotheses
    )
    requires_external = (
        any(item.attribution in {"index", "retrieval", "planning", "generation"} for item in hypotheses)
        and case.surface != "chunk-search"
    )
    return DiagnosticReport(
        case_id=case.case_id,
        primary_attribution=hypotheses[0].attribution,
        summary=f"Local structural diagnosis produced {len(hypotheses)} competing hypothesis(es) for {case.signal}.",
        hypotheses=hypotheses,
        evidence_sufficient=case.signal != "not_determined",
        requires_external_research=requires_external,
        requires_runtime_probe=requires_runtime_probe,
    )


def _evolution_hypotheses(case: FailureCase, report: DiagnosticReport) -> list[EvolutionHypothesis]:
    """Map structural diagnosis to the V1 editable surface without inventing a fix."""
    evidence = build_failure_evidence(case)
    result = []
    primary = (
        "reference_citation_rate"
        if case.signal == "reference_not_cited"
        else "answer_contract_rate"
        if case.signal == "answer_contract_error"
        else "diagnostic evidence sufficiency"
    )
    for hypothesis in report.hypotheses:
        eligible = case.signal in {"reference_not_cited", "answer_contract_error"} and hypothesis.attribution in {
            "planning",
            "context",
            "generation",
            "evaluation",
        }
        if eligible:
            statement = (
                f"Test whether decision instructions can address {evidence.failure_type} without changing retrieval "
                f"tools or evaluation rules: {hypothesis.statement}"
            )
            metrics = [primary, "reference coverage (diagnostic only)", "citation validity"]
            risks = [
                "The agent may become overly conservative and abstain when evidence is sufficient.",
                "Additional verification guidance may increase model or tool calls.",
            ]
            requirements = [
                "Compare baseline and candidate on the same reviewed cases.",
                "Require cited identifiers to belong to evidence observed in the same run.",
                "Check latency and tool/model budgets for regression.",
            ]
        else:
            statement = (
                f"The current evidence does not qualify a decision-instructions change for {evidence.failure_type}; "
                f"validate the runtime or data boundary first: {hypothesis.statement}"
            )
            metrics = ["diagnostic evidence sufficiency"]
            risks = ["A prompt change could mask a retrieval, tool, or runtime defect without fixing its cause."]
            requirements = [
                "Run the smallest discriminating structural or runtime probe before proposing a Prompt change.",
            ]
        result.append(
            EvolutionHypothesis(
                hypothesis_id=f"evolve-{hypothesis.hypothesis_id}",
                case_id=case.case_id,
                session_id=case.session_id or case.case_id,
                failure_event_id="unbound",
                primary_metric=primary,
                target_component="retrieval_qa.decision_instructions" if eligible else "deferred",
                statement=statement,
                source_hypothesis_id=hypothesis.hypothesis_id,
                expected_metrics=metrics,
                regression_risks=risks,
                required_cases=[case.case_id],
                validation_requirements=requirements,
                eligible_for_candidate=eligible,
            )
        )
    return result


async def diagnose(
    case: FailureCase,
    ticket: ResearchTicket | None = None,
    model: BaseChatModel | None = None,
    *,
    role_prompt: str | None = None,
) -> DiagnosticReport:
    """Prefer local evidence; use an LLM only to refine attribution, never to invent observations."""
    local = local_diagnosis(case)
    if model is None:
        local.evolution_hypotheses = _evolution_hypotheses(case, local)
        return local
    safe_input = {
        "case": case.model_dump(),
        "ticket": ticket.model_dump(exclude={"case_id"}) if ticket else None,
        "local_diagnosis": local.model_dump(exclude={"case_id"}),
        "schema": DiagnosticReport.model_json_schema(),
    }
    try:
        async with asyncio.timeout(60):
            response = await model.bind(response_format={"type": "json_object"}).ainvoke(
                [
                    SystemMessage(f"{role_prompt or ''}\n{SYSTEM}"),
                    HumanMessage(json.dumps(safe_input, ensure_ascii=False)),
                ]
            )
        report = DiagnosticReport.model_validate_json(response.content)
    except TimeoutError:
        raise WorkbenchError("diagnosis timed out") from None
    except (ValidationError, TypeError, ValueError):
        raise WorkbenchError("diagnosis did not match the artifact contract") from None
    except Exception as exc:
        raise WorkbenchError(f"diagnosis provider call failed ({type(exc).__name__})") from None
    if report.case_id != case.case_id:
        raise WorkbenchError("diagnosis returned a different case")
    known = {item.hypothesis_id for item in local.hypotheses}
    if not set(item.hypothesis_id for item in report.hypotheses) & known:
        raise WorkbenchError("diagnosis introduced hypotheses without local structural support")
    report.evolution_hypotheses = _evolution_hypotheses(case, report)
    return report
