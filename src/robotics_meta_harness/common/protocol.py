# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared Target output protocol for candidate and trusted host validation."""

from typing import Final
from typing import Literal
from typing import get_args

TargetStatus = Literal["answered", "insufficient_evidence"]
TARGET_STATUSES: Final = frozenset(get_args(TargetStatus))
MAX_CITATIONS: Final = 20
MAX_CITATION_ID_LENGTH: Final = 256
MAX_ANSWER_LENGTH: Final = 30000
MAX_DIAGNOSTIC_EVENTS: Final = 64
MAX_DIAGNOSTIC_EVENT_BYTES: Final = 1024
MAX_DIAGNOSTIC_VALUE_LENGTH: Final = 256
MAX_TERMINATION_REASON_LENGTH: Final = 128


def validate_answer_payload(payload: object) -> dict:
    """Validate one decoded answer payload and return its normalized copy.

    Candidate-side parsing and trusted host validation both call this function. It is a
    content contract only: it does not verify corpus membership or tool observation.
    """
    if not isinstance(payload, dict):
        raise ValueError("expected an answer object")
    status = payload.get("status")
    if not isinstance(status, str) or status not in TARGET_STATUSES:
        raise ValueError("unknown answer status")
    answer = payload.get("answer")
    if not isinstance(answer, str) or not 0 < len(answer.strip()) <= MAX_ANSWER_LENGTH:
        raise ValueError("invalid answer text")
    citations = payload.get("citations")
    if not isinstance(citations, list) or len(citations) > MAX_CITATIONS:
        raise ValueError("invalid citation list")
    if any(not isinstance(item, str) or not item.strip() or len(item) > MAX_CITATION_ID_LENGTH for item in citations):
        raise ValueError("citations must be bounded nonempty strings")
    if len(citations) != len(set(citations)):
        raise ValueError("citations must be unique")
    if status == "answered" and not citations:
        raise ValueError("answered requires at least one citation")
    if "citation_evidence" in payload and not isinstance(payload["citation_evidence"], dict):
        raise ValueError("invalid citation evidence mapping")
    return {**payload, "status": status, "answer": answer.strip(), "citations": list(citations)}
