# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only adapter for the robotics retrieval QA baseline and source tree."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field

from ..contracts import FailureCase
from ..contracts import Origin
from ..contracts import Ranking
from ..contracts import ResearchTicket
from ..contracts import Signal
from ..contracts import TargetAnchor
from ..contracts import WorkbenchError

REPO_ROOT = Path(__file__).resolve().parents[4]

# The operator can review exactly which code the Builder can receive. This is an
# input allowlist, not a list of allowed solution mechanisms or candidate changes.
TARGET_SYMBOLS = {
    "src/robotics_meta_harness/target_agent/retrieval_qa/runner.py": ("RetrievalQARunner.run",),
    "src/robotics_meta_harness/target_agent/retrieval_qa/register.py": ("retrieval_qa_agent",),
    "src/robotics_meta_harness/harness/contracts.py": ("HarnessComponents",),
    "src/robotics_meta_harness/harness/assembly.py": ("compile_tool_agent", "tool_agent_components"),
    "src/robotics_meta_harness/target_agent/retrieval_qa/runtime.py": ("LangGraphRuntime", "DeepAgentsRuntime"),
    "src/robotics_meta_harness/target_agent/retrieval_qa/skills.py": ("load_builtin_skills",),
    "sources/robotics_knowledge_search/src/agent_tools.py": ("RoboticsChunkToolsClient.search",),
    "services/robotics_knowledge/application/retrieval/service.py": (
        "RetrievalService.search",
        "RetrievalService.chunk_search",
    ),
    "services/robotics_knowledge/infrastructure/local_index.py": ("SqliteIndexCatalog.lexical_search",),
    "services/robotics_knowledge/domain/text.py": ("tokenize",),
    "pipelines/robotics/retrieval/evaluate_retrieval.py": ("evaluate_case",),
}

PUBLIC_SIGNALS: dict[Signal, str] = {
    "tool_request_rejected": "The runner rejected a tool request before execution.",
    "execution_error": "The runner terminated with an execution error, not an evidence-based abstention.",
    "answer_contract_error": "The runner rejected an invalid answer or a citation to unobserved evidence.",
    "reference_not_observed": "None of the reference chunks appeared in the evidence returned.",
    "reference_not_cited": "A reference chunk was observed, but none of the reference chunks was cited.",
    "not_determined": "No structural failure was established by this check. Semantic quality was not judged.",
}


class _TraceEvent(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    type: Literal["model", "tool", "model_error"]
    name: str = ""
    status: str = ""


class _TraceResult(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    status: Literal["answered", "insufficient_evidence", "error"]
    termination_reason: str | None
    model_calls: int = Field(ge=0)
    tool_calls: int = Field(ge=0)
    trace: list[_TraceEvent] = Field(max_length=160)
    observed_chunk_ids: list[str]
    citations: list[str]


class _ChunkIdentity(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    id: str = Field(min_length=1)


class _ChunkResult(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    ranking: Ranking
    chunks: list[_ChunkIdentity] = Field(max_length=50)
    document_id: str | None = Field(default=None, min_length=1, max_length=128)
    query: str | None = Field(default=None, min_length=1, max_length=10000)
    reference_section: str | None = Field(default=None, min_length=1, max_length=200)


class TargetExcerpt(TargetAnchor):
    code: str


def inspect_trace(payload: bytes, *, case_id: str, origin: Origin, expected_ids: set[str]) -> FailureCase:
    """Keep structural observations only; never retain questions, tool args, or evidence text."""
    trace = _TraceResult.model_validate_json(payload)
    expected_observed = expected_ids.intersection(trace.observed_chunk_ids)
    expected_cited = expected_ids.intersection(trace.citations)
    signal: Signal = "not_determined"
    if trace.status == "error":
        if trace.termination_reason in {"tool_budget_exceeded", "invalid_tool_call"}:
            signal = "tool_request_rejected"
        elif trace.termination_reason in {"invalid_answer", "unobserved_citation"}:
            signal = "answer_contract_error"
        else:
            signal = "execution_error"
    elif expected_ids and not expected_observed:
        signal = "reference_not_observed"
    elif expected_observed and not expected_cited:
        signal = "reference_not_cited"
    return FailureCase(
        case_id=case_id,
        origin=origin,
        signal=signal,
        status=trace.status,
        model_calls=trace.model_calls,
        tool_calls=trace.tool_calls,
        evidence_returns=sum(
            event.type == "tool"
            and event.status == "returned"
            and event.name.endswith(("__search_chunks_hybrid", "__read_section_chunks"))
            for event in trace.trace
        ),
        observed_chunks=len(set(trace.observed_chunk_ids)),
        citations=len(set(trace.citations)),
        expected_chunks=len(expected_ids),
        expected_observed=len(expected_observed),
        expected_cited=len(expected_cited),
    )


def inspect_chunk_result(payload: bytes, *, case_id: str, origin: Origin, expected_ids: set[str]) -> FailureCase:
    """Observe an actual chunk search without inventing model decisions or citations."""
    if not expected_ids:
        raise WorkbenchError("chunk search inspection requires at least one reference --expected-chunk-id")
    result = _ChunkResult.model_validate_json(payload)
    observed = {chunk.id for chunk in result.chunks}
    hits = observed.intersection(expected_ids)
    return FailureCase(
        case_id=case_id,
        origin=origin,
        signal="not_determined" if hits else "reference_not_observed",
        status="chunk_result",
        surface="chunk-search",
        ranking=result.ranking,
        document_id=result.document_id,
        query=result.query,
        reference_section=result.reference_section,
        reference_chunk_ids=sorted(expected_ids),
        first_reference_rank=next((rank for rank, chunk in enumerate(result.chunks, 1) if chunk.id in hits), None),
        model_calls=0,
        tool_calls=0,
        evidence_returns=1,
        observed_chunks=len(observed),
        citations=0,
        expected_chunks=len(expected_ids),
        expected_observed=len(hits),
        expected_cited=0,
    )


def draft_ticket(case: FailureCase) -> ResearchTicket:
    """Seed a ticket with stock descriptions; no free text from the input can reach it."""
    if case.surface == "chunk-search":
        context = [
            f"This is an isolated chunk search using {case.ranking} ranking, not an end-to-end QA run.",
            "Results are text or table chunks with stable identifiers.",
        ]
    else:
        context = [
            "The target is a bounded document QA agent with hybrid chunk search and a separate section reader.",
            "Final citations must refer to a text or table chunk returned during the same invocation.",
        ]
    return ResearchTicket(
        case_id=case.case_id,
        public_symptom=PUBLIC_SIGNALS[case.signal],
        public_context=context,
        research_question=(
            "What published mechanisms could diagnose or address the symptom? Compare how they work, what they "
            "require, and where they fail. Find primary references and, where available, a concrete implementation."
        ),
    )


def target_context() -> list[TargetExcerpt]:
    """Extract allowlisted Python symbols without importing or executing the target."""
    excerpts = []
    for relative, symbols in TARGET_SYMBOLS.items():
        path = REPO_ROOT / relative
        if path.resolve() != path or not path.is_file():
            raise WorkbenchError("an allowlisted target file is missing or is a symlink")
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        for symbol in symbols:
            node = tree
            for segment in symbol.split("."):
                match = next(
                    (child for child in ast.iter_child_nodes(node) if getattr(child, "name", None) == segment), None
                )
                if match is None:
                    raise WorkbenchError("an allowlisted target symbol was not found")
                node = match
            code = ast.get_source_segment(source, node)
            if not code or len(code) > 14000:
                raise WorkbenchError("an allowlisted target excerpt is missing or too large")
            excerpts.append(
                TargetExcerpt(path=relative, symbol=symbol, sha256=hashlib.sha256(code.encode()).hexdigest(), code=code)
            )
    return excerpts
