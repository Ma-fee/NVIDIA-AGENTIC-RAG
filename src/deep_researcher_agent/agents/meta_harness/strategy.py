# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Turn a reviewed outcome into the next bounded Evolution Agenda."""

from __future__ import annotations

from .contracts import CandidateReview
from .contracts import EvolutionAgenda
from .contracts import FailureCase
from .contracts import WorkbenchError


def create_agenda(case: FailureCase, review: CandidateReview) -> EvolutionAgenda:
    """Select a low-cost discriminating experiment; this stage cannot edit the target."""
    if case.case_id != review.case_id:
        raise WorkbenchError("candidate review and failure case refer to different cases")
    if case.origin != "observed" or case.surface != "chunk-search" or case.ranking != "bm25":
        raise WorkbenchError("this strategy requires an observed BM25 chunk-search miss")
    if review.decision != "reject_as_written" or not review.reason:
        raise WorkbenchError("this strategy requires a review that records why the candidate was rejected")
    if review.rejected_surface != "bm25-lexical-candidate-generation":
        raise WorkbenchError("the candidate review does not identify a BM25 candidate-generation failure")
    return EvolutionAgenda(
        case_id=case.case_id,
        decision="run_diagnostic_experiment",
        objective=(
            "Find out whether hybrid retrieval recovers the identifier variant before considering an index change."
        ),
        basis=(
            "The candidate only boosts already retrieved rows, while the observed BM25 miss is absent from lexical "
            "candidates. The hybrid path has not yet been checked on this case."
        ),
        experiment_id="bm25-hybrid-identifier-contrast-v1",
        search_api_call_budget=5,
        hybrid_embedding_budget=2,
        web_call_budget=0,
        target_code_change_budget=0,
        comparisons=[
            "Run the canonical and one-space identifier forms against the same indexed manual with BM25 and hybrid.",
            "Keep top_k fixed and check the identical stable reference chunk IDs in every result.",
        ],
        stop_conditions=[
            "Stop before any embedding request unless the service reports embeddings configured.",
            "Stop if ingestion is active, the target is not ready, or the canonical control has no fixture reference.",
            "Do not patch the target from a single identifier pair; source more exact and near-neighbor cases first.",
        ],
        unresolved=[
            (
                "The reference chunk is selected by fixture constraints on the canonical BM25 control; "
                "the fixture does not provide reviewed chunk qrels."
            ),
            (
                "No labeled identifier near-neighbor negatives exist yet, so separator-collision rate is not "
                "measurable in this run."
            ),
            (
                "This experiment covers chunk search only, not final answers, citations, other documents, "
                "or ranking robustness."
            ),
            f"Review finding: {review.reason}",
        ],
    )
