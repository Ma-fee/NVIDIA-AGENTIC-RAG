# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select an evidence investment from diagnosis and review state."""

from __future__ import annotations

from .contracts import CandidatePlan
from .contracts import CandidateReview
from .contracts import DiagnosticReport
from .contracts import EvolutionAgenda
from .contracts import FailureCase
from .contracts import WorkbenchError


def create_agenda(
    case: FailureCase,
    review: CandidateReview | None = None,
    *,
    diagnosis: DiagnosticReport | None = None,
    plan: CandidatePlan | None = None,
) -> EvolutionAgenda:
    """Select a registered experiment without editing the target or changing evaluation rules."""
    if diagnosis is None:
        if review is None:
            raise WorkbenchError("strategy requires a diagnostic report or candidate review")
        if case.case_id != review.case_id:
            raise WorkbenchError("candidate review and failure case refer to different cases")
        if case.origin != "observed" or case.surface != "chunk-search" or case.ranking != "bm25":
            raise WorkbenchError("legacy strategy requires an observed BM25 chunk-search miss")
        if review.decision != "reject_as_written" or not review.reason:
            raise WorkbenchError("legacy strategy requires a review that records why the candidate was rejected")
        if review.rejected_surface != "bm25-lexical-candidate-generation":
            raise WorkbenchError("the candidate review does not identify a BM25 candidate-generation failure")
        return EvolutionAgenda(
            case_id=case.case_id,
            decision="run_diagnostic_experiment",
            objective="Test whether the reviewed query variant is recovered by hybrid retrieval.",
            basis=(
                "The candidate only boosts already retrieved rows, while the observed miss is absent from lexical "
                "candidates. Run the registered identifier spacing probe before considering an index change."
            ),
            experiment_id="identifier-spacing-v1",
            experiment_kind="diagnostic",
            experiment_parameters={"top_k": 5, "query_variant": "insert_one_space_after_two_characters"},
            search_api_call_budget=5,
            hybrid_embedding_budget=2,
            web_call_budget=0,
            target_code_change_budget=0,
            comparisons=[
                "Run the reviewed query and its one-space variant against the same document with BM25 and hybrid.",
                "Check only the operator supplied reference chunk IDs in every result.",
            ],
            stop_conditions=[
                "Stop before embedding requests unless the service reports embeddings configured.",
                "Stop if ingestion is active or the reviewed canonical control does not retrieve its references.",
                "Do not patch the target from one identifier pair; collect reviewed negative pairs first.",
            ],
            unresolved=[
                "The reviewed case supplies reference IDs but does not establish semantic answer quality.",
                "No labeled separator collision negatives are included in this probe.",
                f"Review finding: {review.reason}",
            ],
        )

    if case.case_id != diagnosis.case_id:
        raise WorkbenchError("diagnosis and failure case refer to different cases")
    if not diagnosis.hypotheses:
        raise WorkbenchError("diagnosis has no hypotheses to test")
    primary = diagnosis.hypotheses[0]
    if plan is not None and plan.case_id != case.case_id:
        raise WorkbenchError("candidate plan and failure case refer to different cases")
    if plan is not None and plan.decision == "propose":
        return EvolutionAgenda(
            case_id=case.case_id,
            decision="run_candidate_trial",
            objective="Evaluate the proposed harness change on the reviewed QA cases under fixed constraints.",
            basis=primary.statement,
            experiment_id="decision-instructions-v1",
            experiment_kind="candidate",
            experiment_parameters={"max_cases": 20},
            search_api_call_budget=0,
            hybrid_embedding_budget=0,
            web_call_budget=0,
            target_code_change_budget=0,
            comparisons=["Compare baseline and candidate decision instructions on identical reviewed QA cases."],
            stop_conditions=["Stop on missing reviewed cases or invalid candidate instructions."],
            unresolved=diagnosis.hypotheses[1].discriminating_evidence
            if len(diagnosis.hypotheses) > 1
            else ["Candidate constraints require independent evaluation."],
        )
    if primary.attribution in {"retrieval", "index", "ranking"}:
        return EvolutionAgenda(
            case_id=case.case_id,
            decision="run_diagnostic_experiment",
            objective="Run the registered retrieval probe that discriminates the leading local hypothesis.",
            basis=primary.statement,
            experiment_id="identifier-spacing-v1" if case.document_id and case.query else "retrieval-recall-v1",
            experiment_kind="diagnostic",
            experiment_parameters={"top_k": 5, "query_variant": "insert_one_space_after_two_characters"},
            search_api_call_budget=4,
            hybrid_embedding_budget=2,
            web_call_budget=0,
            target_code_change_budget=0,
            comparisons=[
                "Keep reviewed document, references, and top_k fixed; vary only the registered query condition."
            ],
            stop_conditions=["Stop when the reviewed reference set or service readiness check is unavailable."],
            unresolved=[item for hypothesis in diagnosis.hypotheses for item in hypothesis.discriminating_evidence[:1]][
                :4
            ],
        )
    return EvolutionAgenda(
        case_id=case.case_id,
        decision="defer",
        objective="Collect the missing evidence before selecting a runtime experiment.",
        basis=primary.statement,
        experiment_id="decision-instructions-v1",
        experiment_kind="candidate",
        experiment_parameters={},
        search_api_call_budget=0,
        hybrid_embedding_budget=0,
        web_call_budget=0,
        target_code_change_budget=0,
        comparisons=["No experiment is authorized until the missing evidence is reviewed."],
        stop_conditions=["Do not infer semantic quality from structural signals alone."],
        unresolved=primary.discriminating_evidence,
    )
