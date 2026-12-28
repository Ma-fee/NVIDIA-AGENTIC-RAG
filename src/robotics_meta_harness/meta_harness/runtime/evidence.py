# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic failure evidence extraction for the evolution flywheel."""

from __future__ import annotations

from ..contracts import FailureCase
from ..contracts import FailureEvidence
from ..contracts import FailureType

_SIGNAL_TO_FAILURE: dict[str, FailureType] = {
    "reference_not_observed": "retrieval_miss",
    "reference_not_cited": "retrieval_unused",
    "tool_request_rejected": "tool_policy",
    "execution_error": "execution_boundary",
    "answer_contract_error": "answer_contract",
    "not_determined": "undetermined",
}


def _symptoms(case: FailureCase) -> list[str]:
    symptoms = [f"signal={case.signal}", f"surface={case.surface}"]
    if case.reference_chunk_ids:
        symptoms.append(f"references_reviewed={len(case.reference_chunk_ids)}")
    if case.expected_observed:
        symptoms.append(f"references_observed={case.expected_observed}")
    if case.expected_cited:
        symptoms.append(f"references_cited={case.expected_cited}")
    if case.tool_calls:
        symptoms.append(f"tool_calls={case.tool_calls}")
    if case.model_calls:
        symptoms.append(f"model_calls={case.model_calls}")
    return symptoms


def build_failure_evidence(case: FailureCase, *, agent_version: str = "unknown") -> FailureEvidence:
    """Convert a structural case into safe evidence without copying raw input text."""
    failure_type = _SIGNAL_TO_FAILURE[case.signal]
    if case.signal == "reference_not_observed":
        summary = "Reviewed reference chunks were absent from the returned evidence."
    elif case.signal == "reference_not_cited":
        summary = "At least one reviewed reference was observed, but the answer did not cite a reviewed reference."
    elif case.signal == "tool_request_rejected":
        summary = "The run was rejected at the tool policy or budget boundary."
    elif case.signal == "answer_contract_error":
        summary = "The run produced an answer or citation contract failure."
    elif case.signal == "execution_error":
        summary = "The run ended at an execution boundary before semantic quality was established."
    else:
        summary = "The structural check did not establish a failure mechanism."
    return FailureEvidence(
        case_id=case.case_id,
        failure_type=failure_type,
        signal=case.signal,
        surface=case.surface,
        symptoms=_symptoms(case),
        reference_chunk_ids=sorted(set(case.reference_chunk_ids)),
        agent_version=agent_version,
        tool_path=[case.surface],
        safe_summary=summary,
    )
