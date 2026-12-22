# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure validation helpers. No external evidence or persistence is checked here."""

from datetime import UTC
from datetime import datetime
from uuid import UUID

from .enums import DatasetStatus
from .enums import DispatchStatus
from .enums import EvaluationStatus
from .enums import ExperimentStatus
from .enums import RunStatus

BusinessStatus = DatasetStatus | ExperimentStatus | RunStatus | EvaluationStatus | DispatchStatus

# StrEnum values overlap across entities. Index by the concrete type first.
_TRANSITIONS = {
    DatasetStatus: {DatasetStatus.ACTIVE: frozenset({DatasetStatus.RETIRED})},
    ExperimentStatus: {
        ExperimentStatus.DRAFT: frozenset({ExperimentStatus.RUNNING, ExperimentStatus.CANCELLED}),
        ExperimentStatus.RUNNING: frozenset(
            {
                ExperimentStatus.COMPLETED,
                ExperimentStatus.FAILED,
                ExperimentStatus.CANCELLED,
                ExperimentStatus.TIMED_OUT,
            }
        ),
    },
    RunStatus: {
        RunStatus.PENDING: frozenset({RunStatus.RUNNING, RunStatus.FAILED, RunStatus.CANCELLED, RunStatus.TIMED_OUT}),
        RunStatus.RUNNING: frozenset({RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED, RunStatus.TIMED_OUT}),
    },
    EvaluationStatus: {
        EvaluationStatus.PENDING: frozenset(
            {
                EvaluationStatus.RUNNING,
                EvaluationStatus.FAILED,
                EvaluationStatus.CANCELLED,
                EvaluationStatus.TIMED_OUT,
            }
        ),
        EvaluationStatus.RUNNING: frozenset(
            {
                EvaluationStatus.SUCCEEDED,
                EvaluationStatus.FAILED,
                EvaluationStatus.CANCELLED,
                EvaluationStatus.TIMED_OUT,
            }
        ),
    },
    DispatchStatus: {DispatchStatus.PENDING: frozenset({DispatchStatus.ENQUEUED, DispatchStatus.NOT_APPLIED})},
}


def validate_transition(previous: BusinessStatus, target: BusinessStatus) -> None:
    """Validate a state change, not an idempotent replay or its external evidence."""
    transitions = _TRANSITIONS.get(type(previous))
    if transitions is None or type(previous) is not type(target) or target not in transitions.get(previous, ()):
        raise ValueError("invalid Evolution state transition")


def canonical_uuid4(value: object) -> UUID:
    """Accept Python UUIDs or their canonical lowercase wire representation."""
    if isinstance(value, str):
        try:
            identifier = UUID(value)
        except ValueError:
            raise ValueError("expected a canonical UUIDv4") from None
        if str(identifier) != value:
            raise ValueError("expected a canonical UUIDv4")
    elif isinstance(value, UUID):
        identifier = value
    else:
        raise ValueError("expected a canonical UUIDv4")
    if identifier.version != 4:
        raise ValueError("expected a canonical UUIDv4")
    return identifier


def normalize_utc(value: datetime) -> datetime:
    """Normalize an aware timestamp without guessing a zone for naive values."""
    if value.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware")
    return value.astimezone(UTC)


def utc_wire(value: datetime) -> str:
    """Serialize an aware datetime with exactly six fractional digits and a Z suffix."""
    return normalize_utc(value).isoformat(timespec="microseconds").removesuffix("+00:00") + "Z"
