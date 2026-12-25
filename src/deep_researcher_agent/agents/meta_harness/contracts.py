# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Artifact contracts for the offline robotics evolution workbench."""

from __future__ import annotations

from typing import Annotated
from typing import Generic
from typing import Literal
from typing import TypeVar

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import StringConstraints
from pydantic import model_validator

CaseId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")]
SourceId = Annotated[str, StringConstraints(pattern=r"^s[1-9][0-9]{0,3}$")]
Text = Annotated[str, StringConstraints(min_length=1, max_length=1600)]
Origin = Literal["observed", "synthetic"]
Surface = Literal["chunk-search", "retrieval-qa"]
Ranking = Literal["bm25", "dense", "hybrid"]
WebProvider = Literal["you", "tavily"]
Signal = Literal[
    "tool_request_rejected",
    "execution_error",
    "answer_contract_error",
    "reference_not_observed",
    "reference_not_cited",
    "not_determined",
]


class WorkbenchError(Exception):
    """An operator-facing error with a message that does not include payloads."""


class Artifact(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class FailureCase(Artifact):
    case_id: CaseId
    origin: Origin
    signal: Signal
    status: Literal["answered", "insufficient_evidence", "error", "chunk_result"]
    surface: Surface = "retrieval-qa"
    ranking: Ranking | None = None
    first_reference_rank: int | None = Field(default=None, ge=1)
    model_calls: int = Field(ge=0)
    tool_calls: int = Field(ge=0)
    evidence_returns: int = Field(ge=0)
    observed_chunks: int = Field(ge=0)
    citations: int = Field(ge=0)
    expected_chunks: int = Field(ge=0)
    expected_observed: int = Field(ge=0)
    expected_cited: int = Field(ge=0)


class ResearchTicket(Artifact):
    """Only operator-reviewed public text, never a raw trace or case notes."""

    case_id: CaseId
    public_symptom: Text
    public_context: list[Text] = Field(max_length=6)
    research_question: Text


class SourceReceipt(Artifact):
    source_id: SourceId
    url: Annotated[str, StringConstraints(min_length=1, max_length=2048)]
    title: Annotated[str, StringConstraints(max_length=300)]


class EvidenceAnchor(Artifact):
    source_id: SourceId
    excerpt: Annotated[str, StringConstraints(min_length=1, max_length=320)]


class PassageRef(Artifact):
    source_id: SourceId
    passage: int = Field(ge=1)


AnchorT = TypeVar("AnchorT", EvidenceAnchor, PassageRef)


class Finding(Artifact, Generic[AnchorT]):
    mechanism: Text
    prerequisites: Text
    limitations: Text
    evidence: list[AnchorT] = Field(min_length=1, max_length=3)


class ResearchFindings(Artifact, Generic[AnchorT]):
    status: Literal["options_found", "no_supported_option"]
    findings: list[Finding[AnchorT]] = Field(max_length=4)
    gaps: list[Text] = Field(max_length=6)

    @model_validator(mode="after")
    def check_status(self):
        if self.status == "options_found" and not self.findings:
            raise ValueError("options_found requires a finding")
        if self.status == "no_supported_option" and (self.findings or not self.gaps):
            raise ValueError("no_supported_option requires gaps and no findings")
        return self


class ResearchDraft(ResearchFindings[PassageRef]):
    """The model selects passages rather than transcribing their text."""


class ResearchBrief(ResearchFindings[EvidenceAnchor]):
    case_id: CaseId
    web_provider: WebProvider | None = None
    sources: list[SourceReceipt] = Field(max_length=8)
    search_queries: list[Text] = Field(min_length=1, max_length=8)
    tool_calls: int = Field(ge=1, le=8)

    @model_validator(mode="after")
    def check_sources(self):
        known = {source.source_id for source in self.sources}
        if len(known) != len(self.sources):
            raise ValueError("source IDs must be unique")
        if any(anchor.source_id not in known for finding in self.findings for anchor in finding.evidence):
            raise ValueError("findings must cite a source receipt")
        return self


class CandidateReview(Artifact):
    case_id: CaseId
    proposal: str = Field(default="candidate_plan.json", min_length=1, max_length=200)
    decision: Literal["reject_as_written", "retain_for_trial"]
    rejected_surface: Literal["bm25-lexical-candidate-generation", "other"]
    reason: Text


class EvolutionAgenda(Artifact):
    case_id: CaseId
    decision: Literal["run_diagnostic_experiment", "research_more", "defer"]
    objective: Text
    basis: Text
    experiment_id: Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")]
    search_api_call_budget: int = Field(ge=0, le=20)
    hybrid_embedding_budget: int = Field(ge=0, le=4)
    web_call_budget: int = Field(ge=0, le=8)
    target_code_change_budget: int = Field(ge=0, le=1)
    comparisons: list[Text] = Field(min_length=1, max_length=6)
    stop_conditions: list[Text] = Field(min_length=1, max_length=8)
    unresolved: list[Text] = Field(min_length=1, max_length=8)


class ExperimentCaseResult(Artifact):
    query_label: Literal["canonical", "insert_one_space_after_two_characters"]
    ranking: Ranking
    result_count: int = Field(ge=0, le=50)
    first_reference_rank: int | None = Field(default=None, ge=1, le=50)


class ExperimentReport(Artifact):
    case_id: CaseId
    experiment_id: str
    surface: Literal["chunk-search"] = "chunk-search"
    document_id: str
    reference_selection: Text
    top_k: int = Field(ge=1, le=10)
    embedding_requests: int = Field(ge=0, le=2)
    results: list[ExperimentCaseResult] = Field(min_length=2, max_length=4)
    outcome: Literal["hybrid_recovers_miss", "hybrid_still_misses", "inconclusive"]
    interpretation: Text
    next_step: Literal["source_negative_pairs", "expand_reviewed_cases", "stop_and_review"]
    scope_limits: list[Text] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def check_outcome(self):
        by_key = {(result.query_label, result.ranking): result for result in self.results}
        required = {
            ("canonical", "bm25"),
            ("canonical", "hybrid"),
            ("insert_one_space_after_two_characters", "bm25"),
            ("insert_one_space_after_two_characters", "hybrid"),
        }
        if set(by_key) != required:
            raise ValueError("the report must contain each of the four planned comparisons once")
        canonical = by_key[("canonical", "bm25")].first_reference_rank
        bm25 = by_key[("insert_one_space_after_two_characters", "bm25")].first_reference_rank
        hybrid = by_key[("insert_one_space_after_two_characters", "hybrid")].first_reference_rank
        if canonical is None:
            if self.outcome != "inconclusive":
                raise ValueError("missing canonical control must make the result inconclusive")
        elif bm25 is not None:
            if self.outcome != "inconclusive":
                raise ValueError("the reproduction control no longer misses; the result is inconclusive")
        elif hybrid is not None:
            if self.outcome != "hybrid_recovers_miss":
                raise ValueError("a hybrid hit must be reported as recovered")
        elif self.outcome != "hybrid_still_misses":
            raise ValueError("two reproducible misses must be reported as such")
        return self


class TrialSpec(Artifact):
    surface: Surface
    comparison: Text
    metric: Text
    reject_if: Text


class Proposal(Artifact):
    finding_number: int = Field(ge=1)
    target_symbols: list[Text] = Field(min_length=1, max_length=6)
    change: Text
    hypothesis: Text
    trial: TrialSpec


class PlanDraft(Artifact):
    decision: Literal["propose", "no_viable_change"]
    rationale: Text
    proposal: Proposal | None = None

    @model_validator(mode="after")
    def check_decision(self):
        if (self.decision == "propose") != (self.proposal is not None):
            raise ValueError("a proposal is required only for decision=propose")
        return self


class TargetAnchor(Artifact):
    path: Text
    symbol: Text
    sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class CandidatePlan(PlanDraft):
    case_id: CaseId
    target_context: list[TargetAnchor] = Field(max_length=12)
