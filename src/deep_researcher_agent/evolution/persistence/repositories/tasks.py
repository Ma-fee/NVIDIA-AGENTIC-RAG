# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scope-constrained immutable Task operations."""

from uuid import UUID

from sqlalchemy import Text
from sqlalchemy import cast
from sqlalchemy import insert
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from ...schemas.common import ArtifactRef
from ...schemas.task import ReferencePayload
from ...schemas.task import Task
from ..database import TransactionSession
from ..schema import datasets
from ..schema import tasks
from .base import ConcurrentCreateConflict
from .base import IdempotencyConflict
from .base import RepositoryError
from .base import VerifiedReferences
from .base import equal_json
from .base import is_key_conflict
from .base import require_verified
from .mapping import task_from_row
from .mapping import task_to_columns


class DatasetNotFound(RepositoryError):
    """The dataset does not exist in this scope."""


def _references(record: Task) -> tuple[ArtifactRef, ...]:
    refs: list[ArtifactRef] = []
    for payload in (record.input, record.expected_output):
        if isinstance(payload, ReferencePayload):
            refs.append(payload.artifact_ref)
    refs.extend(item.artifact_ref for item in record.evidence_refs if item.artifact_ref is not None)
    return tuple(refs)


class TaskRepository:
    def get(self, tx: TransactionSession, scope_id: UUID, task_id: UUID) -> Task | None:
        row = tx.execute(self._select().where(tasks.c.scope_id == scope_id, tasks.c.task_id == task_id)).first()
        return None if row is None else task_from_row(row)

    def get_by_dataset_item(
        self, tx: TransactionSession, scope_id: UUID, dataset_id: UUID, source_item_id: str
    ) -> Task | None:
        row = tx.execute(
            self._select().where(
                tasks.c.scope_id == scope_id, tasks.c.dataset_id == dataset_id, tasks.c.source_item_id == source_item_id
            )
        ).first()
        return None if row is None else task_from_row(row)

    def get_by_request_key(self, tx: TransactionSession, scope_id: UUID, request_key: UUID) -> Task | None:
        row = tx.execute(self._select().where(tasks.c.scope_id == scope_id, tasks.c.request_key == request_key)).first()
        return None if row is None else task_from_row(row)

    def list_by_scope(self, tx: TransactionSession, scope_id: UUID) -> list[Task]:
        rows = tx.execute(
            self._select().where(tasks.c.scope_id == scope_id).order_by(tasks.c.created_at, tasks.c.task_id)
        )
        return [task_from_row(row) for row in rows]

    def create(self, tx: TransactionSession, record: Task, *, verification: VerifiedReferences | None = None) -> Task:
        record = Task.model_validate(record.model_dump(mode="python", warnings=False))
        require_verified(record.scope_id, _references(record), verification)
        if record.dataset_id is not None:
            # Pydantic has already established this is non-null for dataset tasks.
            assert record.source_item_id is not None
            existing = self.get_by_dataset_item(tx, record.scope_id, record.dataset_id, record.source_item_id)
        else:
            assert record.request_key is not None
            existing = self.get_by_request_key(tx, record.scope_id, record.request_key)
        if existing is not None:
            require_verified(record.scope_id, _references(existing), verification)
            fields = (
                "dataset_id",
                "source_item_id",
                "task_type",
                "input",
                "expected_output",
                "evidence_refs",
                "metadata",
            )
            left, right = record.model_dump(mode="json"), existing.model_dump(mode="json")
            if not all(equal_json(left[field], right[field]) for field in fields):
                raise IdempotencyConflict("task creation fields differ for existing key")
            return existing
        if record.dataset_id is not None:
            exists = tx.execute(
                select(datasets.c.dataset_id).where(
                    datasets.c.scope_id == record.scope_id, datasets.c.dataset_id == record.dataset_id
                )
            ).first()
            if exists is None:
                raise DatasetNotFound("dataset does not exist in scope")
        try:
            tx.execute(insert(tasks).values(**task_to_columns(record)))
        except IntegrityError as exc:
            if is_key_conflict(
                exc,
                pg_names={"uq_evolution_tasks_dataset_source", "uq_evolution_tasks_scope_request"},
                sqlite_columns={
                    "evolution_tasks.dataset_id, evolution_tasks.source_item_id",
                    "evolution_tasks.scope_id, evolution_tasks.request_key",
                },
            ):
                raise ConcurrentCreateConflict(
                    "concurrent task creation; rollback and retry in a new transaction"
                ) from None
            raise
        return record

    @staticmethod
    def _select():
        json_columns = {"input", "expected_output", "evidence_refs", "metadata"}
        return select(*(cast(col, Text).label(col.name) if col.name in json_columns else col for col in tasks.c))
