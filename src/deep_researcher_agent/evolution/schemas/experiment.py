# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experiment records and typed plan configuration snapshots."""

from typing import Annotated
from typing import Self

from pydantic import Field
from pydantic import StrictBool
from pydantic import StrictInt
from pydantic import model_validator

from ..domain.enums import ExperimentStatus
from .common import ArtifactRef
from .common import EvolutionID
from .common import Record
from .common import ScopeID
from .common import ShortText
from .common import Timestamp
from .dataset import DatasetSnapshot
from .task import BoundedJSON
from .task import Identifier
from .task import SafeText

Count = Annotated[StrictInt, Field(ge=0)]
PositiveCount = Annotated[StrictInt, Field(gt=0)]


def check_lifecycle(
    created: Timestamp,
    started: Timestamp | None,
    finished: Timestamp | None,
    *,
    pending: bool,
    needs_start: bool,
    terminal: bool,
) -> None:
    if (pending and started is not None) or (needs_start and started is None):
        raise ValueError("started_at does not match lifecycle state")
    if (finished is not None) != terminal:
        raise ValueError("finished_at does not match lifecycle state")
    if (started is not None and started < created) or (finished is not None and finished < (started or created)):
        raise ValueError("lifecycle timestamps are out of order")


class ModelRef(Record):
    provider: ShortText | None = None
    model_id: Identifier
    deployment: Identifier | None = None
    revision: Identifier | None = None


class ModelSnapshot(Record):
    roles: Annotated[dict[ShortText, ModelRef | None], Field(max_length=4096)] | None


class PromptEntry(Record):
    role: ShortText
    source_id: Identifier
    revision: Identifier | None = None
    artifact_ref: ArtifactRef | None = None


class PromptSnapshot(Record):
    entries: Annotated[tuple[PromptEntry, ...], Field(max_length=4096)] = ()


# Configuration snapshots accept bounded JSON from trusted, redacting producers.
# A structural validator cannot certify that arbitrary strings contain no sensitive data.
class ToolSnapshot(Record):
    names: Annotated[tuple[Identifier, ...], Field(max_length=4096)] | None
    versions_by_name: Annotated[dict[Identifier, ShortText | None], Field(max_length=4096)] | None
    config: BoundedJSON = None

    @model_validator(mode="after")
    def check_versions(self) -> Self:
        names = None if self.names is None else set(self.names)
        if names is not None and self.names is not None and len(self.names) != len(names):
            raise ValueError("tool names must be unique")
        if self.versions_by_name is not None and (names is None or self.versions_by_name.keys() != names):
            raise ValueError("tool version keys must match known tool names")
        return self


class RetrievalSnapshot(Record):
    backend: ShortText | None = None
    config: BoundedJSON = None
    embedding: ModelRef | None = None
    reranker: ModelRef | None = None
    index_version: Identifier | None = None


class EvaluatorEntry(Record):
    name: ShortText
    version: ShortText | None = None
    config: BoundedJSON = None
    judge: ModelRef | None = None


class EvaluatorSnapshot(Record):
    entries: Annotated[tuple[EvaluatorEntry, ...], Field(max_length=4096)] | None


class EvaluatorConfigSnapshot(Record):
    config: BoundedJSON = None


class Experiment(Record):
    experiment_id: EvolutionID
    scope_id: ScopeID
    name: ShortText
    description: SafeText | None = None
    dataset_id: EvolutionID | None = None
    agent_version: ShortText | None = None
    git_commit: ShortText | None = None
    dirty_tree: StrictBool | None = None
    model_snapshot: ModelSnapshot | None = None
    prompt_snapshot: PromptSnapshot | None = None
    retrieval_snapshot: RetrievalSnapshot | None = None
    tool_snapshot: ToolSnapshot | None = None
    dataset_snapshot: DatasetSnapshot | None = None
    evaluator_snapshot: EvaluatorSnapshot | None = None
    request_key: EvolutionID
    status: ExperimentStatus
    plan_manifest_ref: ArtifactRef | None = None
    planned_run_count: PositiveCount | None = None
    plan_closed_at: Timestamp | None = None
    total_run_count: Count
    succeeded_run_count: Count
    failed_run_count: Count
    cancelled_run_count: Count
    timed_out_run_count: Count
    evaluation_completed_count: Count
    stats_version: Count
    created_at: Timestamp
    started_at: Timestamp | None = None
    finished_at: Timestamp | None = None

    @model_validator(mode="after")
    def check_plan(self) -> Self:
        sealed = self.plan_closed_at is not None
        if any((value is not None) != sealed for value in (self.plan_manifest_ref, self.planned_run_count)):
            raise ValueError("plan reference, count and closure time must be provided together")
        needs_start = self.status in (
            ExperimentStatus.RUNNING,
            ExperimentStatus.COMPLETED,
            ExperimentStatus.FAILED,
            ExperimentStatus.TIMED_OUT,
        )
        if needs_start and not sealed:
            raise ValueError("experiment state requires a sealed plan")
        if self.status == ExperimentStatus.DRAFT and sealed:
            raise ValueError("a draft experiment cannot already be sealed")
        if self.status == ExperimentStatus.CANCELLED and sealed != (self.started_at is not None):
            raise ValueError("a cancelled experiment must be either unsealed and unstarted or sealed and started")
        if self.plan_closed_at is not None:
            if self.plan_closed_at < self.created_at:
                raise ValueError("plan_closed_at precedes creation")
            if self.started_at is not None and self.started_at < self.plan_closed_at:
                raise ValueError("started_at precedes plan closure")
        if self.planned_run_count is not None and self.total_run_count > self.planned_run_count:
            raise ValueError("total run count exceeds sealed plan count")
        terminal_count = (
            self.succeeded_run_count + self.failed_run_count + self.cancelled_run_count + self.timed_out_run_count
        )
        if terminal_count > self.total_run_count:
            raise ValueError("terminal count exceeds total run count")
        if self.status == ExperimentStatus.COMPLETED and not (
            terminal_count == self.total_run_count == self.planned_run_count
        ):
            raise ValueError("completed experiment requires all planned runs to be terminal")
        check_lifecycle(
            self.created_at,
            self.started_at,
            self.finished_at,
            pending=self.status == ExperimentStatus.DRAFT,
            needs_start=needs_start,
            terminal=self.status not in (ExperimentStatus.DRAFT, ExperimentStatus.RUNNING),
        )
        return self
