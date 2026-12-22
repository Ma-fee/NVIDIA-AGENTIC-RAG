# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit typed mapping at the Core/Domain boundary."""

import json
from datetime import datetime
from typing import TypedDict
from uuid import UUID

from pydantic import JsonValue
from pydantic import ValidationError
from sqlalchemy.engine import Row

from ...schemas.dataset import Dataset
from ...schemas.evaluation import Evaluation
from ...schemas.experiment import Experiment
from ...schemas.run import Run
from ...schemas.task import Task
from .base import InvalidStoredRecord


class DatasetColumns(TypedDict):
    dataset_id: UUID
    scope_id: UUID
    name: str
    version: str
    schema_version: str
    source_type: str
    manifest_ref: JsonValue
    sample_count: int
    metadata: JsonValue
    provenance: JsonValue
    status: str
    created_at: datetime
    retired_at: datetime | None


class TaskColumns(TypedDict):
    task_id: UUID
    scope_id: UUID
    dataset_id: UUID | None
    source_item_id: str | None
    task_type: str
    input: JsonValue
    expected_output: JsonValue
    evidence_refs: JsonValue
    metadata: JsonValue
    request_key: UUID | None
    created_at: datetime


class ExperimentColumns(TypedDict):
    experiment_id: UUID
    scope_id: UUID
    name: str
    description: str | None
    dataset_id: UUID | None
    agent_version: str | None
    git_commit: str | None
    dirty_tree: bool | None
    model_snapshot: JsonValue
    prompt_snapshot: JsonValue
    retrieval_snapshot: JsonValue
    tool_snapshot: JsonValue
    dataset_snapshot: JsonValue
    evaluator_snapshot: JsonValue
    request_key: UUID
    status: str
    plan_manifest_ref: JsonValue
    planned_run_count: int | None
    plan_closed_at: datetime | None
    total_run_count: int
    succeeded_run_count: int
    failed_run_count: int
    cancelled_run_count: int
    timed_out_run_count: int
    evaluation_completed_count: int
    stats_version: int
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class EvaluationColumns(TypedDict):
    evaluation_id: UUID
    scope_id: UUID
    run_id: UUID
    evaluator_name: str
    evaluator_version: str | None
    evaluator_snapshot: JsonValue
    judge_model: JsonValue
    metric_details: JsonValue
    overall_score: float | None
    passed: bool | None
    status: str
    reasoning: str | None
    error_type: str | None
    error_message: str | None
    evidence_refs: JsonValue
    result_ref: JsonValue
    request_key: UUID
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class RunColumns(TypedDict):
    run_id: UUID
    scope_id: UUID
    task_id: UUID
    experiment_id: UUID | None
    series_id: UUID
    retry_of_run_id: UUID | None
    attempt: int
    request_key: UUID
    execution_mode: str
    job_system: str | None
    job_id: str | None
    thread_id: str | None
    workflow_run_id: str | None
    relay_root_uuid: str | None
    nat_trace_id: str | None
    status: str
    dispatch_status: str | None
    dispatch_updated_at: datetime | None
    version_counter: int
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    error_type: str | None
    error_message: str | None
    input_ref: JsonValue
    output_ref: JsonValue
    artifact_refs: JsonValue
    effective_snapshot: JsonValue
    trace_id: str | None
    trace_format: str | None
    trace_uri: str | None
    root_link_status: str
    event_completeness: str
    atof_export_status: str
    event_count: int | None
    trace_started_at: datetime | None
    trace_finished_at: datetime | None
    trace_exported_at: datetime | None


def dataset_to_columns(record: Dataset) -> DatasetColumns:
    return {
        "dataset_id": record.dataset_id,
        "scope_id": record.scope_id,
        "name": record.name,
        "version": record.version,
        "schema_version": record.schema_version,
        "source_type": record.source_type.value,
        "manifest_ref": record.manifest_ref.model_dump(mode="json"),
        "sample_count": record.sample_count,
        "metadata": record.metadata.model_dump(mode="json"),
        "provenance": record.provenance.model_dump(mode="json") if record.provenance is not None else None,
        "status": record.status.value,
        "created_at": record.created_at,
        "retired_at": record.retired_at,
    }


def task_to_columns(record: Task) -> TaskColumns:
    return {
        "task_id": record.task_id,
        "scope_id": record.scope_id,
        "dataset_id": record.dataset_id,
        "source_item_id": record.source_item_id,
        "task_type": record.task_type.value,
        "input": record.input.model_dump(mode="json"),
        "expected_output": record.expected_output.model_dump(mode="json")
        if record.expected_output is not None
        else None,
        "evidence_refs": [item.model_dump(mode="json") for item in record.evidence_refs],
        "metadata": record.metadata.model_dump(mode="json"),
        "request_key": record.request_key,
        "created_at": record.created_at,
    }


def experiment_to_columns(record: Experiment) -> ExperimentColumns:
    return {
        "experiment_id": record.experiment_id,
        "scope_id": record.scope_id,
        "name": record.name,
        "description": record.description,
        "dataset_id": record.dataset_id,
        "agent_version": record.agent_version,
        "git_commit": record.git_commit,
        "dirty_tree": record.dirty_tree,
        "model_snapshot": record.model_snapshot.model_dump(mode="json") if record.model_snapshot else None,
        "prompt_snapshot": record.prompt_snapshot.model_dump(mode="json") if record.prompt_snapshot else None,
        "retrieval_snapshot": record.retrieval_snapshot.model_dump(mode="json") if record.retrieval_snapshot else None,
        "tool_snapshot": record.tool_snapshot.model_dump(mode="json") if record.tool_snapshot else None,
        "dataset_snapshot": record.dataset_snapshot.model_dump(mode="json") if record.dataset_snapshot else None,
        "evaluator_snapshot": record.evaluator_snapshot.model_dump(mode="json") if record.evaluator_snapshot else None,
        "request_key": record.request_key,
        "status": record.status.value,
        "plan_manifest_ref": record.plan_manifest_ref.model_dump(mode="json") if record.plan_manifest_ref else None,
        "planned_run_count": record.planned_run_count,
        "plan_closed_at": record.plan_closed_at,
        "total_run_count": record.total_run_count,
        "succeeded_run_count": record.succeeded_run_count,
        "failed_run_count": record.failed_run_count,
        "cancelled_run_count": record.cancelled_run_count,
        "timed_out_run_count": record.timed_out_run_count,
        "evaluation_completed_count": record.evaluation_completed_count,
        "stats_version": record.stats_version,
        "created_at": record.created_at,
        "started_at": record.started_at,
        "finished_at": record.finished_at,
    }


def run_to_columns(record: Run) -> RunColumns:
    trajectory = record.trajectory
    return {
        "run_id": record.run_id,
        "scope_id": record.scope_id,
        "task_id": record.task_id,
        "experiment_id": record.experiment_id,
        "series_id": record.series_id,
        "retry_of_run_id": record.retry_of_run_id,
        "attempt": record.attempt,
        "request_key": record.request_key,
        "execution_mode": record.execution_mode.value,
        "job_system": record.job_system,
        "job_id": record.job_id,
        "thread_id": record.thread_id,
        "workflow_run_id": record.workflow_run_id,
        "relay_root_uuid": record.relay_root_uuid,
        "nat_trace_id": record.nat_trace_id,
        "status": record.status.value,
        "dispatch_status": record.dispatch_status.value if record.dispatch_status else None,
        "dispatch_updated_at": record.dispatch_updated_at,
        "version_counter": record.version_counter,
        "created_at": record.created_at,
        "started_at": record.started_at,
        "finished_at": record.finished_at,
        "error_type": record.error_type,
        "error_message": record.error_message,
        "input_ref": record.input_ref.model_dump(mode="json") if record.input_ref else None,
        "output_ref": record.output_ref.model_dump(mode="json") if record.output_ref else None,
        "artifact_refs": [ref.model_dump(mode="json") for ref in record.artifact_refs],
        "effective_snapshot": record.effective_snapshot.model_dump(mode="json") if record.effective_snapshot else None,
        "trace_id": trajectory.trace_id,
        "trace_format": trajectory.trace_format.value if trajectory.trace_format else None,
        "trace_uri": trajectory.trace_uri,
        "root_link_status": trajectory.root_link_status.value,
        "event_completeness": trajectory.event_completeness.value,
        "atof_export_status": trajectory.atof_export_status.value,
        "event_count": trajectory.event_count,
        "trace_started_at": trajectory.started_at,
        "trace_finished_at": trajectory.finished_at,
        "trace_exported_at": trajectory.exported_at,
    }


def evaluation_to_columns(record: Evaluation) -> EvaluationColumns:
    return {
        "evaluation_id": record.evaluation_id,
        "scope_id": record.scope_id,
        "run_id": record.run_id,
        "evaluator_name": record.evaluator_name,
        "evaluator_version": record.evaluator_version,
        "evaluator_snapshot": record.evaluator_snapshot.model_dump(mode="json"),
        "judge_model": record.judge_model.model_dump(mode="json") if record.judge_model else None,
        "metric_details": [metric.model_dump(mode="json") for metric in record.metric_details],
        "overall_score": record.overall_score,
        "passed": record.passed,
        "status": record.status.value,
        "reasoning": record.reasoning,
        "error_type": record.error_type,
        "error_message": record.error_message,
        "evidence_refs": [ref.model_dump(mode="json") for ref in record.evidence_refs],
        "result_ref": record.result_ref.model_dump(mode="json") if record.result_ref else None,
        "request_key": record.request_key,
        "created_at": record.created_at,
        "started_at": record.started_at,
        "finished_at": record.finished_at,
    }


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(_value: str) -> None:
    raise ValueError("non-finite JSON value")


def _decode_json(raw: str | None) -> object:
    if raw is None:
        return None  # SQL NULL, not JSON null
    result = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    if result is None:
        raise ValueError("top-level JSON null is not a valid record field")
    return result


def dataset_from_row(row: Row) -> Dataset:
    values = row._mapping
    try:
        data: dict[str, object] = {key: values[key] for key in Dataset.model_fields}
        for key in ("manifest_ref", "metadata", "provenance"):
            data[key] = _decode_json(values[key])
        return Dataset.model_validate(data)
    except (ValidationError, ValueError, TypeError, KeyError, RecursionError):
        raise InvalidStoredRecord("stored dataset failed validation") from None


def experiment_from_row(row: Row) -> Experiment:
    values = row._mapping
    try:
        data: dict[str, object] = {key: values[key] for key in Experiment.model_fields}
        for key in (
            "model_snapshot",
            "prompt_snapshot",
            "retrieval_snapshot",
            "tool_snapshot",
            "dataset_snapshot",
            "evaluator_snapshot",
            "plan_manifest_ref",
        ):
            data[key] = _decode_json(values[key])
        return Experiment.model_validate(data)
    except (ValidationError, ValueError, TypeError, KeyError, RecursionError):
        raise InvalidStoredRecord("stored experiment failed validation") from None


def run_from_row(row: Row) -> Run:
    values = row._mapping
    try:
        data: dict[str, object] = {key: values[key] for key in Run.model_fields if key != "trajectory"}
        for key in ("input_ref", "output_ref", "artifact_refs", "effective_snapshot"):
            data[key] = _decode_json(values[key])
        data["trajectory"] = {
            "run_id": values["run_id"],
            "relay_root_uuid": values["relay_root_uuid"],
            "trace_id": values["trace_id"],
            "trace_format": values["trace_format"],
            "trace_uri": values["trace_uri"],
            "root_link_status": values["root_link_status"],
            "event_completeness": values["event_completeness"],
            "atof_export_status": values["atof_export_status"],
            "event_count": values["event_count"],
            "started_at": values["trace_started_at"],
            "finished_at": values["trace_finished_at"],
            "exported_at": values["trace_exported_at"],
        }
        return Run.model_validate(data)
    except (ValidationError, ValueError, TypeError, KeyError, RecursionError):
        raise InvalidStoredRecord("stored run failed validation") from None


def evaluation_from_row(row: Row) -> Evaluation:
    values = row._mapping
    try:
        data: dict[str, object] = {key: values[key] for key in Evaluation.model_fields}
        for key in ("evaluator_snapshot", "judge_model", "metric_details", "evidence_refs", "result_ref"):
            data[key] = _decode_json(values[key])
        return Evaluation.model_validate(data)
    except (ValidationError, ValueError, TypeError, KeyError, RecursionError):
        raise InvalidStoredRecord("stored evaluation failed validation") from None


def task_from_row(row: Row) -> Task:
    values = row._mapping
    try:
        data: dict[str, object] = {key: values[key] for key in Task.model_fields}
        for key in ("input", "expected_output", "evidence_refs", "metadata"):
            data[key] = _decode_json(values[key])
        return Task.model_validate(data)
    except (ValidationError, ValueError, TypeError, KeyError, RecursionError):
        raise InvalidStoredRecord("stored task failed validation") from None
