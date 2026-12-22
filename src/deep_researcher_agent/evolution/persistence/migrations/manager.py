# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit, transactional Evolution schema migrations; never called on normal startup."""

from datetime import UTC
from datetime import datetime

from sqlalchemy import Column
from sqlalchemy import Integer
from sqlalchemy import MetaData
from sqlalchemy import String
from sqlalchemy import Table
from sqlalchemy import insert
from sqlalchemy import select
from sqlalchemy import text
from sqlalchemy.schema import CreateTable

from ..database import Database
from ..types import UTCDateTime
from .registry import MIGRATIONS
from .registry import v1_source_checksum


class MigrationError(RuntimeError):
    """Incompatible migration history or registry."""


migration_table = Table(
    "evolution_schema_migrations",
    MetaData(),
    Column("component", String(64), primary_key=True),
    Column("version", Integer, primary_key=True),
    Column("checksum", String(128), nullable=False),
    Column("applied_at", UTCDateTime(), nullable=False),
)
COMPONENT = "evolution"
# Dedicated two-key namespace. Transaction-level lock is released by commit/rollback.
LOCK_NAMESPACE = 1163284300
LOCK_COMPONENT = 1


class MigrationManager:
    def __init__(self, database: Database, migrations=MIGRATIONS):
        self.database = database
        self.migrations = tuple(migrations)
        if [item.version for item in self.migrations] != list(range(1, len(self.migrations) + 1)):
            raise MigrationError("migration registry must be consecutive from version 1")
        if any(not item.checksum for item in self.migrations):
            raise MigrationError("migration checksum cannot be empty")

    def _exists(self, tx):
        if self.database.dialect_name == "sqlite":
            return bool(
                tx.execute(
                    text("SELECT 1 FROM sqlite_master WHERE type='table' AND name='evolution_schema_migrations'")
                ).scalar()
            )
        return bool(tx.execute(text("SELECT to_regclass('evolution_schema_migrations') IS NOT NULL")).scalar())

    def _validate(self, tx):
        if self.migrations and self.migrations[0].apply is MIGRATIONS[0].apply:
            try:
                checksum = v1_source_checksum()
            except OSError as exc:
                raise MigrationError("cannot verify migration source") from exc
            if checksum != MIGRATIONS[0].checksum or self.migrations[0].checksum != MIGRATIONS[0].checksum:
                raise MigrationError("migration source checksum drift")
        if not self._exists(tx):
            return 0
        rows = tx.execute(
            select(migration_table.c.version, migration_table.c.checksum)
            .where(migration_table.c.component == COMPONENT)
            .order_by(migration_table.c.version)
        ).all()
        for expected, row in enumerate(rows, 1):
            if row.version != expected:
                raise MigrationError("migration history has missing versions")
            if row.version > len(self.migrations):
                raise MigrationError("unknown future migration version")
            if row.checksum != self.migrations[row.version - 1].checksum:
                raise MigrationError("migration checksum drift")
        return len(rows)

    def current_version(self):
        """Read and validate history only; never issue DDL."""
        with self.database.transaction() as tx:
            return self._validate(tx)

    def pending_versions(self):
        current = self.current_version()
        return tuple(m.version for m in self.migrations[current:])

    def check_compatible(self):
        if self.current_version() != len(self.migrations):
            raise MigrationError("Evolution database schema is not current")

    def upgrade(self):
        """Run explicitly under a single writer lock and transaction; never downgrade."""
        with self.database.migration_transaction() as tx:
            if self.database.dialect_name == "postgresql":
                tx.execute(
                    text("SELECT pg_advisory_xact_lock(:namespace, :component)"),
                    {"namespace": LOCK_NAMESPACE, "component": LOCK_COMPONENT},
                )
            tx.execute(CreateTable(migration_table, if_not_exists=True))
            current = self._validate(tx)
            for migration in self.migrations[current:]:
                migration.apply(tx)
                tx.execute(
                    insert(migration_table).values(
                        component=COMPONENT,
                        version=migration.version,
                        checksum=migration.checksum,
                        applied_at=datetime.now(UTC),
                    )
                )
        return len(self.migrations)
