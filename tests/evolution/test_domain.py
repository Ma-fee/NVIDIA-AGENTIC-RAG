# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from datetime import datetime
from itertools import product
from uuid import UUID

import pytest

from deep_researcher_agent.evolution.domain.common import canonical_uuid4
from deep_researcher_agent.evolution.domain.common import utc_wire
from deep_researcher_agent.evolution.domain.common import validate_transition
from deep_researcher_agent.evolution.domain.enums import DatasetStatus
from deep_researcher_agent.evolution.domain.enums import DispatchStatus
from deep_researcher_agent.evolution.domain.enums import EvaluationStatus
from deep_researcher_agent.evolution.domain.enums import ExperimentStatus
from deep_researcher_agent.evolution.domain.enums import RunStatus

STATUS_TYPES = (DatasetStatus, DispatchStatus, EvaluationStatus, ExperimentStatus, RunStatus)
STATES = [state for status_type in STATUS_TYPES for state in status_type]
LEGAL = {
    DatasetStatus: {"ACTIVE": {"RETIRED"}},
    DispatchStatus: {"PENDING": {"ENQUEUED", "NOT_APPLIED"}},
    EvaluationStatus: {
        "PENDING": {"RUNNING", "FAILED", "CANCELLED", "TIMED_OUT"},
        "RUNNING": {"SUCCEEDED", "FAILED", "CANCELLED", "TIMED_OUT"},
    },
    ExperimentStatus: {
        "DRAFT": {"RUNNING", "CANCELLED"},
        "RUNNING": {"COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"},
    },
    RunStatus: {
        "PENDING": {"RUNNING", "FAILED", "CANCELLED", "TIMED_OUT"},
        "RUNNING": {"SUCCEEDED", "FAILED", "CANCELLED", "TIMED_OUT"},
    },
}


@pytest.mark.parametrize(("old", "new"), product(STATES, repeat=2))
def test_transition_matrix(old, new):
    if type(old) is type(new) and new.value in LEGAL[type(old)].get(old.value, ()):
        validate_transition(old, new)
    else:
        with pytest.raises(ValueError, match="invalid Evolution state transition"):
            validate_transition(old, new)


def test_uuid_and_timestamp():
    identifier = UUID("aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee")
    assert canonical_uuid4(str(identifier)) == identifier
    with pytest.raises(ValueError, match="UUIDv4"):
        canonical_uuid4(str(identifier).upper())
    assert utc_wire(datetime.fromisoformat("2026-01-01T01:00:00+01:00")) == "2026-01-01T00:00:00.000000Z"
    with pytest.raises(ValueError, match="timezone"):
        utc_wire(datetime.fromisoformat("2026-01-01T00:00:00"))
