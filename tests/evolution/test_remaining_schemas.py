# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from uuid import uuid4

import pytest
from pydantic import ValidationError

from deep_researcher_agent.evolution.schemas.common import ArtifactRef
from deep_researcher_agent.evolution.schemas.evaluation import Evaluation
from deep_researcher_agent.evolution.schemas.experiment import Experiment
from deep_researcher_agent.evolution.schemas.experiment import ToolSnapshot
from deep_researcher_agent.evolution.schemas.run import EffectiveRunSnapshot
from deep_researcher_agent.evolution.schemas.run import Run
from deep_researcher_agent.evolution.schemas.task import Task

NOW = "2026-01-01T00:00:00Z"


def artifact():
    return dict(
        artifact_id=uuid4(),
        uri="artifact://sample/object",
        immutable_version="v1",
        digest="sha256:" + "a" * 64,
        media_type="application/json",
    )


def round_trip(record):
    assert type(record).model_validate_json(record.model_dump_json()) == record


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_payload_rejects_non_finite_json_numbers(value):
    task = Task(
        task_id=uuid4(),
        scope_id=uuid4(),
        task_type="INTERACTIVE",
        request_key=uuid4(),
        created_at=NOW,
        input={"kind": "inline", "value": None},
    )
    with pytest.raises(ValidationError):
        Task.model_validate_json(task.model_dump_json().replace('"value":null', f'"value":{value}'))


def test_artifact_validation_boundary():
    fields = artifact()
    ref = ArtifactRef.model_validate(fields)
    round_trip(ref)
    for change in (
        {"artifact_id": "AAAAAAAA-BBBB-4CCC-8DDD-EEEEEEEEEEEE"},
        {"artifact_id": "00000000-0000-1000-8000-000000000000"},
        {"ordinary_extra": "rejected"},
        {"digest": fields["digest"].upper()},
        {"immutable_version": ""},
        {"uri": "artifact://test/a/%2f../object"},
    ):
        with pytest.raises(ValidationError):
            ArtifactRef.model_validate(fields | change)


def test_task():
    fields = dict(
        task_id=uuid4(),
        scope_id=uuid4(),
        task_type="INTERACTIVE",
        created_at=NOW,
        input={"kind": "inline", "value": None},
    )
    task = Task(**fields, request_key=uuid4())
    assert task.input.value is None and task.expected_output is None
    round_trip(task)
    round_trip(Task.model_validate(fields | {"task_type": "QA", "dataset_id": uuid4(), "source_item_id": "item_rep1"}))
    for change in (
        {},
        {"source_item_id": "item"},
        {"dataset_id": uuid4()},
        {"dataset_id": uuid4(), "source_item_id": "item", "request_key": uuid4()},
        {"input": {"kind": "inline", "value": object()}, "request_key": uuid4()},
    ):
        with pytest.raises(ValidationError):
            Task.model_validate(fields | change)
    with pytest.raises(ValidationError, match="Invalid Evolution JSON"):
        Task.model_validate_json(task.model_dump_json().replace('"value":null', '"value":null,"value":false'))


@pytest.mark.parametrize("task_type", ["PDF_QA", "QA", "OTHER"])
def test_dataset_task_types_and_json_round_trip(task_type):
    task = Task(
        task_id=uuid4(),
        scope_id=uuid4(),
        task_type=task_type,
        dataset_id=uuid4(),
        source_item_id="item",
        request_key=None,
        created_at=NOW,
        input={"kind": "inline", "value": None},
    )
    round_trip(task)
    wire = json.loads(task.model_dump_json())
    assert wire["task_type"] == task_type and wire["source_item_id"] == "item" and wire["request_key"] is None


@pytest.mark.parametrize("task_type", ["INTERACTIVE", "PDF_QA", "QA", "OTHER"])
def test_no_dataset_task_types_and_json_round_trip(task_type):
    task = Task(
        task_id=uuid4(),
        scope_id=uuid4(),
        task_type=task_type,
        request_key=uuid4(),
        created_at=NOW,
        input={"kind": "inline", "value": None},
    )
    round_trip(task)
    wire = json.loads(task.model_dump_json())
    assert wire["dataset_id"] is None and wire["source_item_id"] is None and wire["request_key"] is not None


@pytest.mark.parametrize(
    ("task_type", "dataset", "source_item", "has_request"),
    [
        ("INTERACTIVE", True, True, False),
        ("INTERACTIVE", False, True, True),
        ("INTERACTIVE", False, False, False),
        ("QA", True, False, False),
        ("QA", True, True, True),
    ],
    ids=[
        "interactive-dataset",
        "interactive-source-item",
        "interactive-missing-key",
        "dataset-missing-source",
        "dataset-with-key",
    ],
)
def test_task_source_rejected_in_python_and_json(task_type, dataset, source_item, has_request):
    fields = dict(
        task_id=str(uuid4()),
        scope_id=str(uuid4()),
        task_type=task_type,
        dataset_id=str(uuid4()) if dataset else None,
        source_item_id="item" if source_item else None,
        request_key=str(uuid4()) if has_request else None,
        created_at=NOW,
        input={"kind": "inline", "value": None},
    )
    with pytest.raises(ValidationError):
        Task.model_validate(fields)
    with pytest.raises(ValidationError):
        Task.model_validate_json(json.dumps(fields))


def test_experiment_sealed_with_failed_run():
    fields = dict(
        experiment_id=uuid4(),
        scope_id=uuid4(),
        request_key=uuid4(),
        name="sample",
        status="COMPLETED",
        plan_manifest_ref=artifact(),
        planned_run_count=2,
        plan_closed_at=NOW,
        total_run_count=2,
        succeeded_run_count=1,
        failed_run_count=1,
        cancelled_run_count=0,
        timed_out_run_count=0,
        evaluation_completed_count=0,
        stats_version=1,
        created_at=NOW,
        started_at=NOW,
        finished_at=NOW,
        model_snapshot={"roles": {"writer": {"model_id": "writer-v1"}, "planner": None}},
        prompt_snapshot={"entries": [{"role": "writer", "source_id": "prompt-v1"}]},
        retrieval_snapshot={"config": {"top_k": 3}},
        tool_snapshot={"names": ["search"], "versions_by_name": {"search": None}},
        dataset_snapshot={"selection_mode": "ALL"},
        evaluator_snapshot={"entries": []},
    )
    record = Experiment.model_validate(fields)
    assert record.evaluator_snapshot.entries == ()
    round_trip(record)
    for change in (
        {"plan_manifest_ref": None},
        {"planned_run_count": 3},
        {"failed_run_count": 0},
        {"plan_closed_at": None},
        {"total_run_count": True},
        {"finished_at": None},
    ):
        with pytest.raises(ValidationError):
            Experiment.model_validate(fields | change)


@pytest.mark.parametrize(
    ("names", "versions", "valid"),
    [
        (None, None, True),
        (None, {}, False),
        ([], {}, True),
        ([], None, True),
        (["search"], None, True),
        (["search"], {"search": None}, True),
        (["search"], {"search": "v" * 128}, True),
        (["search"], {"search": "v" * 129}, False),
        (["search"], {"search": ""}, False),
        (["search"], {}, False),
        (["search"], {"other": "v1"}, False),
    ],
)
def test_tool_versions(names, versions, valid):
    if valid:
        round_trip(ToolSnapshot(names=names, versions_by_name=versions))
    else:
        with pytest.raises(ValidationError):
            ToolSnapshot(names=names, versions_by_name=versions)


def _run_fields():
    identifier = uuid4()
    return dict(
        run_id=identifier,
        task_id=uuid4(),
        scope_id=uuid4(),
        series_id=identifier,
        attempt=1,
        request_key=uuid4(),
        execution_mode="SYNC",
        status="PENDING",
        version_counter=0,
        created_at=NOW,
        trajectory={"run_id": identifier},
    )


def test_run_outcome_and_binding():
    fields = _run_fields()
    round_trip(Run.model_validate(fields))
    success = fields | dict(status="SUCCEEDED", started_at=NOW, finished_at=NOW)
    round_trip(Run.model_validate(success | {"output_ref": artifact()}))
    with pytest.raises(ValidationError, match="final output"):
        Run.model_validate(success)
    asynchronous = fields | dict(execution_mode="ASYNC_JOB", dispatch_status="PENDING", dispatch_updated_at=NOW)
    round_trip(Run.model_validate(asynchronous))
    round_trip(Run.model_validate(asynchronous | {"job_system": "nat", "job_id": "job"}))
    for state in (
        asynchronous | {"job_id": "job"},
        asynchronous | {"dispatch_updated_at": None},
        fields | {"job_system": "nat", "job_id": "job"},
        fields | {"nat_trace_id": "0" * 32},
        fields | {"trajectory": {"run_id": uuid4()}},
        fields | {"attempt": True},
    ):
        with pytest.raises(ValidationError):
            Run.model_validate(state)


def test_run_retry():
    fields = _run_fields()
    parent = Run.model_validate(fields | {"status": "FAILED", "error_type": "EXECUTION", "finished_at": NOW})
    retry_id = uuid4()
    retry = fields | dict(
        run_id=retry_id, trajectory={"run_id": retry_id}, retry_of_run_id=parent.run_id, request_key=uuid4(), attempt=2
    )
    Run.model_validate(retry).validate_retry_of(parent)
    for change in ({"scope_id": uuid4()}, {"task_id": uuid4()}, {"attempt": 3}, {"request_key": parent.request_key}):
        with pytest.raises(ValueError, match="retry relationship"):
            Run.model_validate(retry | change).validate_retry_of(parent)
    with pytest.raises(ValidationError, match="parent"):
        Run.model_validate(retry | {"retry_of_run_id": retry_id})


def test_effective_snapshot():
    difference = dict(
        path="/z", planned_value=0, effective_value=False, comparison="DIFFERENT", source="RUNTIME_DEFAULT"
    )
    unknown = dict(
        path="/a~1b", planned_value="known", effective_value=None, comparison="EFFECTIVE_UNKNOWN", source="UNKNOWN"
    )
    snapshot = EffectiveRunSnapshot(captured_at=NOW, differences=[difference, unknown])
    assert [entry.path for entry in snapshot.differences] == ["/a~1b", "/z"]
    round_trip(snapshot)
    for bad in (
        [difference, difference],
        [difference | {"effective_value": 0.0}],
        [unknown | {"effective_value": "known"}],
        [difference | {"path": "/bad~2"}],
        [difference | {"comparison": "SAME"}],
        [difference | {"planned_value": float("inf")}],
    ):
        with pytest.raises(ValidationError):
            EffectiveRunSnapshot(captured_at=NOW, differences=bad)


def _metric(kind, **value):
    scale = dict(scale_id="quality", scale_version="1", kind=kind)
    if kind == "CATEGORICAL":
        scale["labels"] = ["acceptable"]
    return dict(name=kind, metric_version="1", scale=scale, status="SCORED", value={"kind": kind, **value})


def test_evaluation_multiple_metrics_and_zero():
    fields = dict(
        evaluation_id=uuid4(),
        scope_id=uuid4(),
        run_id=uuid4(),
        request_key=uuid4(),
        evaluator_name="judge",
        evaluator_snapshot={"config": {"model": "v1"}},
        created_at=NOW,
        started_at=NOW,
        finished_at=NOW,
        status="SUCCEEDED",
        metric_details=[
            _metric("NUMERIC", score=0),
            _metric("BOOLEAN", passed=False),
            _metric("CATEGORICAL", label="acceptable"),
        ],
    )
    evaluation = Evaluation.model_validate(fields)
    assert evaluation.overall_score is None and evaluation.metric_details[0].value.score == 0
    round_trip(evaluation)
    assert Evaluation.model_validate(fields | {"overall_score": 0}).overall_score == 0
    failed = fields | {"status": "FAILED", "error_type": "EVALUATOR", "metric_details": []}
    round_trip(Evaluation.model_validate(failed))
    for bad in (
        failed | {"overall_score": 0},
        failed | {"error_type": None},
        fields | {"overall_score": False},
        fields | {"metric_details": [_metric("NUMERIC", score=True)]},
        fields | {"metric_details": [_metric("CATEGORICAL", label="other")]},
        fields | {"metric_details": [_metric("NUMERIC", score=0) | {"status": "ERROR"}]},
        fields | {"metric_details": [_metric("NUMERIC", score=0)] * 2},
    ):
        with pytest.raises(ValidationError):
            Evaluation.model_validate(bad)
