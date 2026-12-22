# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scope-constrained Run reads and registration; no dispatch or execution."""

from uuid import UUID

from sqlalchemy import Text
from sqlalchemy import cast
from sqlalchemy import insert
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from ...domain.enums import AtofExportStatus
from ...domain.enums import DispatchStatus
from ...domain.enums import EventCompleteness
from ...domain.enums import ExecutionMode
from ...domain.enums import RootLinkStatus
from ...domain.enums import RunStatus
from ...schemas.run import Run
from ..database import TransactionSession
from ..schema import runs
from .base import CommittedRetryParent
from .base import ConcurrentCreateConflict
from .base import IdempotencyConflict
from .base import InvalidCreation
from .base import InvalidRetry
from .base import InvalidStoredRecord
from .base import OperationDeferred
from .base import RepositoryError
from .base import SeriesConflict
from .base import VerifiedReferences
from .base import equal_json
from .base import is_key_conflict
from .base import require_verified
from .coordination import lock_experiment
from .coordination import recompute_statistics
from .coordination import require_open_draft
from .mapping import run_from_row
from .mapping import run_to_columns
from .tasks import TaskRepository


class TaskNotFound(RepositoryError):
    """The task does not exist in this scope."""


class RunRepository:
    def get(self, tx: TransactionSession, scope_id: UUID, run_id: UUID) -> Run | None:
        row = tx.execute(self._select().where(runs.c.scope_id == scope_id, runs.c.run_id == run_id)).first()
        return None if row is None else run_from_row(row)

    def get_by_request_key(self, tx: TransactionSession, scope_id: UUID, request_key: UUID) -> Run | None:
        row = tx.execute(self._select().where(runs.c.scope_id == scope_id, runs.c.request_key == request_key)).first()
        return None if row is None else run_from_row(row)

    def list_by_task(self, tx: TransactionSession, scope_id: UUID, task_id: UUID) -> list[Run]:
        return self._list(tx, scope_id, runs.c.task_id == task_id)

    def list_by_experiment(self, tx: TransactionSession, scope_id: UUID, experiment_id: UUID) -> list[Run]:
        return self._list(tx, scope_id, runs.c.experiment_id == experiment_id)

    def list_by_series(self, tx: TransactionSession, scope_id: UUID, series_id: UUID) -> list[Run]:
        rows = tx.execute(
            self._select().where(runs.c.scope_id == scope_id, runs.c.series_id == series_id).order_by(runs.c.attempt)
        )
        return [run_from_row(row) for row in rows]

    def get_retry_chain(self, tx: TransactionSession, scope_id: UUID, series_id: UUID) -> list[Run]:
        chain = self.list_by_series(tx, scope_id, series_id)
        if chain and (chain[0].attempt != 1 or chain[0].run_id != series_id):
            raise InvalidStoredRecord("retry chain has no valid root")
        for previous, current in zip(chain, chain[1:]):
            try:
                current.validate_retry_of(previous)
            except ValueError:
                raise InvalidStoredRecord("retry chain is invalid") from None
        return chain

    def get_latest_attempt(self, tx: TransactionSession, scope_id: UUID, series_id: UUID) -> Run | None:
        chain = self.get_retry_chain(tx, scope_id, series_id)
        return chain[-1] if chain else None

    def create(
        self,
        tx: TransactionSession,
        record: Run,
        *,
        verification: VerifiedReferences | None = None,
        committed_parent: CommittedRetryParent | None = None,
        expected_experiment_version: int | None = None,
    ) -> Run:
        record = Run.model_validate(record.model_dump(mode="python", warnings=False))
        require_verified(record.scope_id, (record.input_ref,) if record.input_ref else (), verification)
        existing = self.get_by_request_key(tx, record.scope_id, record.request_key)
        if existing is not None:
            require_verified(record.scope_id, (existing.input_ref,) if existing.input_ref else (), verification)
            fields = ("task_id", "experiment_id", "retry_of_run_id", "execution_mode", "input_ref")
            left, right = record.model_dump(mode="json"), existing.model_dump(mode="json")
            if not all(equal_json(left[field], right[field]) for field in fields):
                raise IdempotencyConflict("run creation fields differ for existing key")
            return existing
        if record.experiment_id is not None and expected_experiment_version is None:
            raise OperationDeferred("experiment run creation requires an expected experiment version")
        self._validate_initial_state(record)
        task = TaskRepository().get(tx, record.scope_id, record.task_id)
        if task is None:
            raise TaskNotFound("task does not exist in scope")
        if record.retry_of_run_id is not None:
            parent = self.get(tx, record.scope_id, record.retry_of_run_id)
            if (
                parent is None
                or committed_parent is None
                or not equal_json(parent.model_dump(mode="json"), committed_parent.parent.model_dump(mode="json"))
            ):
                raise InvalidRetry("retry requires a verified committed parent in this scope")
            try:
                record.validate_retry_of(parent)
            except ValueError:
                raise InvalidRetry("parent is not eligible for this retry") from None
            latest = self.get_latest_attempt(tx, record.scope_id, record.series_id)
            if latest is None or latest.run_id != parent.run_id:
                raise SeriesConflict("retry parent already has a successor or series is invalid")
        with tx.write_group():
            if record.experiment_id is not None:
                locked = lock_experiment(tx, record.scope_id, record.experiment_id, expected_experiment_version)
                require_open_draft(locked)
                task = TaskRepository().get(tx, record.scope_id, record.task_id)
                if task is None:
                    raise TaskNotFound("task does not exist in scope")
                if locked.dataset_id != task.dataset_id:
                    raise InvalidCreation("task and experiment datasets do not match")
            self._insert(tx, record)
            if record.experiment_id is not None:
                recompute_statistics(tx, record.scope_id, record.experiment_id)
        return record

    @staticmethod
    def _insert(tx: TransactionSession, record: Run) -> None:
        try:
            tx.execute(insert(runs).values(**run_to_columns(record)))
        except IntegrityError as exc:
            if is_key_conflict(
                exc,
                pg_names={"uq_evolution_runs_scope_series_attempt"},
                sqlite_columns={"evolution_runs.scope_id, evolution_runs.series_id, evolution_runs.attempt"},
            ):
                raise SeriesConflict("concurrent retry series attempt; rollback the transaction") from None
            if is_key_conflict(
                exc,
                pg_names={"uq_evolution_runs_scope_request"},
                sqlite_columns={"evolution_runs.scope_id, evolution_runs.request_key"},
            ):
                raise ConcurrentCreateConflict(
                    "concurrent run creation; rollback and retry in a new transaction"
                ) from None
            raise

    def create_standalone(
        self,
        tx: TransactionSession,
        record: Run,
        *,
        verification: VerifiedReferences | None = None,
        committed_parent: CommittedRetryParent | None = None,
    ) -> Run:
        if record.experiment_id is not None:
            raise OperationDeferred("create_standalone requires a run without an experiment")
        return self.create(tx, record, verification=verification, committed_parent=committed_parent)

    @staticmethod
    def _validate_initial_state(record: Run) -> None:
        trajectory = record.trajectory
        if (
            record.status != RunStatus.PENDING
            or record.version_counter != 0
            or record.job_id is not None
            or record.thread_id is not None
            or record.workflow_run_id is not None
            or record.nat_trace_id is not None
            or record.output_ref is not None
            or record.artifact_refs
            or record.effective_snapshot is not None
            or record.error_type is not None
            or record.error_message is not None
            or trajectory.root_link_status != RootLinkStatus.UNKNOWN
            or trajectory.event_completeness != EventCompleteness.UNKNOWN
            or trajectory.atof_export_status not in (AtofExportStatus.UNKNOWN, AtofExportStatus.NOT_CONFIGURED)
            or any(
                x is not None
                for x in (
                    trajectory.trace_id,
                    trajectory.trace_format,
                    trajectory.trace_uri,
                    trajectory.event_count,
                    trajectory.started_at,
                    trajectory.finished_at,
                    trajectory.exported_at,
                )
            )
            or (record.execution_mode == ExecutionMode.ASYNC_JOB and record.dispatch_status != DispatchStatus.PENDING)
        ):
            raise InvalidCreation("new run must be PENDING without observed execution or trajectory data")

    def _list(self, tx: TransactionSession, scope_id: UUID, condition) -> list[Run]:
        rows = tx.execute(
            self._select().where(runs.c.scope_id == scope_id, condition).order_by(runs.c.created_at, runs.c.run_id)
        )
        return [run_from_row(row) for row in rows]

    @staticmethod
    def _select():
        json_columns = {"input_ref", "output_ref", "artifact_refs", "effective_snapshot"}
        return select(*(cast(col, Text).label(col.name) if col.name in json_columns else col for col in runs.c))
