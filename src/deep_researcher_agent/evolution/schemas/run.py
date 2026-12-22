# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run records and observed configuration, separate from experiment plans."""

from decimal import Decimal
from typing import Annotated
from typing import Self

from pydantic import Field
from pydantic import JsonValue
from pydantic import StringConstraints
from pydantic import model_validator

from ..domain.enums import ComparisonType
from ..domain.enums import DispatchStatus
from ..domain.enums import ExecutionMode
from ..domain.enums import RunStatus
from ..domain.enums import SnapshotSource
from .common import ArtifactRef
from .common import EvolutionID
from .common import Record
from .common import ScopeID
from .common import ShortText
from .common import Timestamp
from .experiment import Count
from .experiment import EvaluatorSnapshot
from .experiment import ModelSnapshot
from .experiment import PositiveCount
from .experiment import PromptSnapshot
from .experiment import RetrievalSnapshot
from .experiment import ToolSnapshot
from .experiment import check_lifecycle
from .task import BoundedJSON
from .task import Identifier
from .task import SafeText
from .trajectory import Trajectory


def _equal_json(left: JsonValue, right: JsonValue) -> bool:
    if type(left) in (int, float) and type(right) in (int, float):
        return Decimal(str(left)) == Decimal(str(right))
    if type(left) is not type(right):
        return False
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_equal_json(value, right[key]) for key, value in left.items())
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_equal_json(x, y) for x, y in zip(left, right, strict=True))
    return left == right


class SnapshotDifference(Record):
    path: Annotated[str, StringConstraints(strict=True, max_length=2048, pattern=r"^(?:/(?:[^~/]|~[01])*)*$")]
    planned_value: BoundedJSON
    effective_value: BoundedJSON
    comparison: ComparisonType
    reason: SafeText | None = None
    source: SnapshotSource

    @model_validator(mode="after")
    def check_comparison(self) -> Self:
        if self.comparison == ComparisonType.PLANNED_UNKNOWN and self.planned_value is not None:
            raise ValueError("PLANNED_UNKNOWN requires a null planned value")
        if self.comparison == ComparisonType.EFFECTIVE_UNKNOWN and self.effective_value is not None:
            raise ValueError("EFFECTIVE_UNKNOWN requires a null effective value")
        if self.comparison == ComparisonType.DIFFERENT and (
            self.planned_value is None
            or self.effective_value is None
            or _equal_json(self.planned_value, self.effective_value)
        ):
            raise ValueError("DIFFERENT requires two known, unequal values")
        return self


class EffectiveRunSnapshot(Record):
    model_snapshot: ModelSnapshot | None = None
    prompt_snapshot: PromptSnapshot | None = None
    retrieval_snapshot: RetrievalSnapshot | None = None
    tool_snapshot: ToolSnapshot | None = None
    evaluator_snapshot: EvaluatorSnapshot | None = None
    differences: Annotated[tuple[SnapshotDifference, ...], Field(max_length=4096)] = ()
    captured_at: Timestamp

    @model_validator(mode="after")
    def sort_differences(self) -> Self:
        if len({entry.path for entry in self.differences}) != len(self.differences):
            raise ValueError("duplicate snapshot difference path")
        object.__setattr__(self, "differences", tuple(sorted(self.differences, key=lambda entry: entry.path)))
        return self


NatTraceID = Annotated[str, StringConstraints(strict=True, min_length=32, max_length=32, pattern=r"^[0-9a-f]{32}$")]
JobSystem = Annotated[str, StringConstraints(strict=True, min_length=1, max_length=64)]


class Run(Record):
    run_id: EvolutionID
    scope_id: ScopeID
    task_id: EvolutionID
    experiment_id: EvolutionID | None = None
    series_id: EvolutionID
    retry_of_run_id: EvolutionID | None = None
    attempt: PositiveCount
    request_key: EvolutionID
    execution_mode: ExecutionMode
    job_system: JobSystem | None = None
    job_id: Identifier | None = None
    thread_id: Identifier | None = None
    workflow_run_id: Identifier | None = None
    nat_trace_id: NatTraceID | None = None
    relay_root_uuid: Identifier | None = None
    status: RunStatus
    dispatch_status: DispatchStatus | None = None
    dispatch_updated_at: Timestamp | None = None
    version_counter: Count
    created_at: Timestamp
    started_at: Timestamp | None = None
    finished_at: Timestamp | None = None
    error_type: ShortText | None = None
    error_message: SafeText | None = None
    input_ref: ArtifactRef | None = None
    output_ref: ArtifactRef | None = None
    artifact_refs: tuple[ArtifactRef, ...] = ()
    effective_snapshot: EffectiveRunSnapshot | None = None
    trajectory: Trajectory

    @model_validator(mode="after")
    def check_identity(self) -> Self:
        if self.attempt == 1:
            if self.retry_of_run_id is not None or self.run_id != self.series_id:
                raise ValueError("initial run must be the first member of its own series")
        elif self.retry_of_run_id in (None, self.run_id) or self.run_id == self.series_id:
            raise ValueError("retry requires a different run ID and a distinct parent")
        if self.trajectory.run_id != self.run_id or self.trajectory.relay_root_uuid != self.relay_root_uuid:
            raise ValueError("trajectory must match its Run")
        if self.nat_trace_id == "0" * 32:
            raise ValueError("NAT trace ID cannot be zero")
        return self

    @model_validator(mode="after")
    def check_execution(self) -> Self:
        if (self.job_id is None) != (self.job_system is None):
            raise ValueError("job_id and job_system must be bound together")
        asynchronous = self.execution_mode == ExecutionMode.ASYNC_JOB
        if any((field is not None) != asynchronous for field in (self.dispatch_status, self.dispatch_updated_at)):
            raise ValueError("dispatch status and time are required only for asynchronous runs")
        if not asynchronous and self.job_id is not None:
            raise ValueError("synchronous runs cannot bind a job")
        if self.status == RunStatus.SUCCEEDED and self.output_ref is None:
            raise ValueError("successful run requires a final output reference")
        if self.status in (RunStatus.FAILED, RunStatus.TIMED_OUT) and self.error_type is None:
            raise ValueError("failed or timed out run requires an error type")
        check_lifecycle(
            self.created_at,
            self.started_at,
            self.finished_at,
            pending=self.status == RunStatus.PENDING,
            needs_start=self.status in (RunStatus.RUNNING, RunStatus.SUCCEEDED),
            terminal=self.status not in (RunStatus.PENDING, RunStatus.RUNNING),
        )
        return self

    def validate_retry_of(self, parent: Self) -> None:
        """Check a supplied parent, without asserting it exists in storage."""
        if (
            self.retry_of_run_id != parent.run_id
            or self.run_id == parent.run_id
            or self.scope_id != parent.scope_id
            or self.task_id != parent.task_id
            or self.series_id != parent.series_id
            or self.attempt != parent.attempt + 1
            or self.request_key == parent.request_key
            or parent.status not in (RunStatus.FAILED, RunStatus.TIMED_OUT, RunStatus.CANCELLED)
            or (self.experiment_id is None) != (parent.experiment_id is None)
            or (self.experiment_id is not None and self.experiment_id == parent.experiment_id)
        ):
            raise ValueError("run does not satisfy the supplied retry relationship")
