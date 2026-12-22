# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scope-constrained immutable Dataset version operations."""

from uuid import UUID

from sqlalchemy import Text
from sqlalchemy import cast
from sqlalchemy import insert
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from ...domain.enums import DatasetStatus
from ...schemas.dataset import Dataset
from ..database import TransactionSession
from ..schema import datasets
from .base import ConcurrentCreateConflict
from .base import IdempotencyConflict
from .base import InvalidCreation
from .base import VerifiedReferences
from .base import equal_json
from .base import is_key_conflict
from .base import require_verified
from .mapping import dataset_from_row
from .mapping import dataset_to_columns


class DatasetRepository:
    def get(self, tx: TransactionSession, scope_id: UUID, dataset_id: UUID) -> Dataset | None:
        row = tx.execute(
            self._select().where(datasets.c.scope_id == scope_id, datasets.c.dataset_id == dataset_id)
        ).first()
        return None if row is None else dataset_from_row(row)

    def get_by_version(self, tx: TransactionSession, scope_id: UUID, name: str, version: str) -> Dataset | None:
        row = tx.execute(
            self._select().where(
                datasets.c.scope_id == scope_id, datasets.c.name == name, datasets.c.version == version
            )
        ).first()
        return None if row is None else dataset_from_row(row)

    def list_by_scope(self, tx: TransactionSession, scope_id: UUID) -> list[Dataset]:
        rows = tx.execute(
            self._select().where(datasets.c.scope_id == scope_id).order_by(datasets.c.created_at, datasets.c.dataset_id)
        )
        return [dataset_from_row(row) for row in rows]

    def create(
        self, tx: TransactionSession, record: Dataset, *, verification: VerifiedReferences | None = None
    ) -> Dataset:
        # Frozen Pydantic models can still contain mutable nested containers.
        record = Dataset.model_validate(record.model_dump(mode="python", warnings=False))
        require_verified(record.scope_id, (record.manifest_ref,), verification)
        existing = self.get_by_version(tx, record.scope_id, record.name, record.version)
        if existing is not None:
            require_verified(record.scope_id, (existing.manifest_ref,), verification)
            fields = ("name", "version", "schema_version", "source_type", "sample_count", "metadata", "provenance")
            left = record.model_dump(mode="json")
            right = existing.model_dump(mode="json")
            ref = record.manifest_ref
            old_ref = existing.manifest_ref
            if not all(equal_json(left[field], right[field]) for field in fields) or (
                ref.digest,
                ref.media_type,
                ref.content_encoding,
            ) != (old_ref.digest, old_ref.media_type, old_ref.content_encoding):
                raise IdempotencyConflict("dataset creation fields differ for existing version")
            return existing
        if record.status != DatasetStatus.ACTIVE:
            raise InvalidCreation("new dataset must be ACTIVE")
        try:
            tx.execute(insert(datasets).values(**dataset_to_columns(record)))
        except IntegrityError as exc:
            if is_key_conflict(
                exc,
                pg_names={"uq_evolution_datasets_scope_name_version"},
                sqlite_columns={"evolution_datasets.scope_id, evolution_datasets.name, evolution_datasets.version"},
            ):
                raise ConcurrentCreateConflict(
                    "concurrent dataset version creation; rollback and retry in a new transaction"
                ) from None
            raise
        return record

    @staticmethod
    def _select():
        json_columns = {"manifest_ref", "metadata", "provenance"}
        return select(*(cast(col, Text).label(col.name) if col.name in json_columns else col for col in datasets.c))
