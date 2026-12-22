# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from uuid import uuid4

import pytest
from pydantic import ValidationError

from deep_researcher_agent.evolution.schemas.experiment import Experiment
from deep_researcher_agent.evolution.schemas.experiment import ToolSnapshot
from deep_researcher_agent.evolution.schemas.run import Run

BEFORE = "2025-12-31T23:59:59Z"
CREATED = "2026-01-01T00:00:00Z"
CLOSED = "2026-01-01T00:00:01Z"
STARTED = "2026-01-01T00:00:02Z"
FINISHED = "2026-01-01T00:00:03Z"


@pytest.mark.parametrize(
    ("parent_plan", "retry_plan", "allowed"),
    [
        (None, None, True),
        ("other", "new", True),
        ("other", "other", False),
        (None, "new", False),
        ("other", None, False),
    ],
    ids=["both-independent", "different-experiments", "same-experiment", "only-retry", "only-parent"],
)
def test_retry_experiment_membership(parent_plan, retry_plan, allowed):
    plans = {None: None, "other": uuid4(), "new": uuid4()}
    parent_id, retry_id = uuid4(), uuid4()
    shared = dict(
        scope_id=uuid4(),
        task_id=uuid4(),
        series_id=parent_id,
        execution_mode="SYNC",
        version_counter=0,
        created_at=CREATED,
    )
    parent = Run(
        **shared,
        run_id=parent_id,
        experiment_id=plans[parent_plan],
        attempt=1,
        request_key=uuid4(),
        status="FAILED",
        error_type="EXECUTION",
        finished_at=FINISHED,
        trajectory={"run_id": parent_id},
    )
    retry = Run(
        **shared,
        run_id=retry_id,
        experiment_id=plans[retry_plan],
        retry_of_run_id=parent_id,
        attempt=2,
        request_key=uuid4(),
        status="PENDING",
        trajectory={"run_id": retry_id},
    )
    if allowed:
        retry.validate_retry_of(parent)
    else:
        with pytest.raises(ValueError, match="retry relationship"):
            retry.validate_retry_of(parent)


@pytest.fixture
def sealed():
    return dict(
        experiment_id=uuid4(),
        scope_id=uuid4(),
        request_key=uuid4(),
        name="test",
        status="RUNNING",
        plan_manifest_ref=dict(
            artifact_id=uuid4(),
            uri="artifact://test/plan",
            immutable_version="1",
            digest="sha256:" + "a" * 64,
            media_type="application/json",
        ),
        planned_run_count=3,
        total_run_count=2,
        succeeded_run_count=0,
        failed_run_count=1,
        cancelled_run_count=0,
        timed_out_run_count=0,
        evaluation_completed_count=0,
        stats_version=1,
        created_at=CREATED,
        plan_closed_at=CLOSED,
        started_at=STARTED,
    )


@pytest.mark.parametrize("status", ["FAILED", "TIMED_OUT", "CANCELLED"])
def test_started_terminal_requires_plan_and_times(sealed, status):
    fields = sealed | {"status": status, "finished_at": FINISHED}
    record = Experiment.model_validate(fields)
    assert Experiment.model_validate_json(record.model_dump_json()) == record
    for field in ("plan_manifest_ref", "planned_run_count", "plan_closed_at", "started_at", "finished_at"):
        with pytest.raises(ValidationError):
            Experiment.model_validate(fields | {field: None})
    with pytest.raises(ValidationError):
        Experiment.model_validate(fields | dict(plan_manifest_ref=None, planned_run_count=None, plan_closed_at=None))


@pytest.mark.parametrize("status", ["FAILED", "TIMED_OUT"])
def test_unstarted_experiment_cannot_fail_or_time_out(sealed, status):
    with pytest.raises(ValidationError, match="sealed plan"):
        Experiment.model_validate(
            sealed
            | dict(
                status=status,
                plan_manifest_ref=None,
                planned_run_count=None,
                plan_closed_at=None,
                started_at=None,
                finished_at=FINISHED,
            )
        )


def test_cancelled_draft_requires_finish_but_no_plan_or_start(sealed):
    cancelled = sealed | dict(
        status="CANCELLED",
        plan_manifest_ref=None,
        planned_run_count=None,
        plan_closed_at=None,
        started_at=None,
        finished_at=CREATED,
    )
    record = Experiment.model_validate(cancelled)
    assert Experiment.model_validate_json(record.model_dump_json()) == record
    for invalid in (None, BEFORE):
        with pytest.raises(ValidationError):
            Experiment.model_validate(cancelled | {"finished_at": invalid})


@pytest.mark.parametrize(
    "updates",
    [
        {"plan_closed_at": BEFORE},
        {"started_at": CREATED},
        {"status": "FAILED", "finished_at": CLOSED},
        {"total_run_count": 4},
        {"failed_run_count": 3},
    ],
)
def test_sealed_experiment_rejects_invalid_times_and_counts(sealed, updates):
    with pytest.raises(ValidationError):
        Experiment.model_validate(sealed | updates)


def test_completed_counts_and_equal_lifecycle_timestamps(sealed):
    finished = sealed | dict(
        status="COMPLETED",
        total_run_count=3,
        succeeded_run_count=2,
        plan_closed_at=CREATED,
        started_at=CREATED,
        finished_at=CREATED,
    )
    Experiment.model_validate(finished)
    for changes in ({"succeeded_run_count": 1}, {"planned_run_count": 4}):
        with pytest.raises(ValidationError, match="all planned runs"):
            Experiment.model_validate(finished | changes)


@pytest.mark.parametrize("versions", [None, {"search": None}])
def test_tool_snapshot_rejects_duplicate_names(versions):
    with pytest.raises(ValidationError, match="names must be unique"):
        ToolSnapshot(names=("search", "search"), versions_by_name=versions)
