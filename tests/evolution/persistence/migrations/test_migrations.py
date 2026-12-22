# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from sqlalchemy import insert
from sqlalchemy import select
from sqlalchemy import text
from sqlalchemy import update

from deep_researcher_agent.evolution.persistence.database import Database
from deep_researcher_agent.evolution.persistence.exceptions import DatabaseTransactionError
from deep_researcher_agent.evolution.persistence.migrations import MigrationError
from deep_researcher_agent.evolution.persistence.migrations import MigrationManager
from deep_researcher_agent.evolution.persistence.migrations.manager import COMPONENT
from deep_researcher_agent.evolution.persistence.migrations.manager import migration_table
from deep_researcher_agent.evolution.persistence.migrations.registry import Migration


def test_upgrade_idempotent_and_drift(tmp_path):
    with Database(f"sqlite:///{tmp_path / 'migration.db'}") as db:
        manager = MigrationManager(db)
        assert manager.current_version() == 0 and manager.pending_versions() == (1,)
        with pytest.raises(MigrationError):
            manager.check_compatible()
        assert manager.upgrade() == manager.upgrade() == 1
        assert manager.current_version() == 1 and manager.pending_versions() == ()
        manager.check_compatible()
        with db.transaction() as tx:
            tx.execute(update(migration_table).where(migration_table.c.component == COMPONENT).values(checksum="drift"))
        with pytest.raises(MigrationError, match="drift"):
            manager.upgrade()


def test_source_checksum_drift_and_invalid_registry(tmp_path, monkeypatch):
    with Database(f"sqlite:///{tmp_path / 'source.db'}") as db:
        manager = MigrationManager(db)
        manager.upgrade()
        monkeypatch.setattr(
            "deep_researcher_agent.evolution.persistence.migrations.manager.v1_source_checksum", lambda: "modified"
        )
        with pytest.raises(MigrationError, match="source checksum drift"):
            manager.check_compatible()
        with pytest.raises(MigrationError, match="consecutive"):
            MigrationManager(db, (Migration(2, "invalid", lambda tx: None),))


def test_unknown_and_missing_versions(tmp_path):
    with Database(f"sqlite:///{tmp_path / 'future.db'}") as db:
        manager = MigrationManager(db)
        manager.upgrade()
        with db.transaction() as tx:
            original = tx.execute(select(migration_table)).first()
            tx.execute(
                insert(migration_table).values(
                    component=COMPONENT, version=2, checksum="unknown", applied_at=original.applied_at
                )
            )
        with pytest.raises(MigrationError, match="future"):
            manager.check_compatible()
        with db.transaction() as tx:
            tx.execute(migration_table.delete().where(migration_table.c.version == 1))
        with pytest.raises(MigrationError, match="missing"):
            manager.current_version()


def test_failed_ddl_and_record_roll_back_together(tmp_path):
    def fail(tx):
        tx.execute(text("CREATE TABLE should_rollback (id INTEGER)"))
        raise RuntimeError("injected failure")

    with Database(f"sqlite:///{tmp_path / 'rollback.db'}") as db:
        broken = MigrationManager(db, (Migration(1, "test", fail),))
        with pytest.raises(RuntimeError, match="injected"):
            broken.upgrade()
        with db.transaction() as tx:
            assert (
                tx.execute(
                    text(
                        "SELECT name FROM sqlite_master WHERE type='table' "
                        "AND name IN ('should_rollback', 'evolution_schema_migrations')"
                    )
                ).all()
                == []
            )
        assert MigrationManager(db).upgrade() == 1


def test_sqlite_lock_conflict_then_retry(tmp_path):
    url = f"sqlite:///{tmp_path / 'locked.db'}"
    with Database(url) as first, Database(url) as second:
        with second._engine.connect() as connection:
            connection.exec_driver_sql("PRAGMA busy_timeout=20")
        with first.migration_transaction():
            with pytest.raises(DatabaseTransactionError) as error:
                MigrationManager(second).upgrade()
            assert error.value.__cause__ is not None
        assert MigrationManager(second).upgrade() == 1


def test_concurrent_migrations_are_serialized(tmp_path):
    url = f"sqlite:///{tmp_path / 'race.db'}"
    barrier = Barrier(2)

    def run():
        with Database(url) as db:
            barrier.wait(timeout=5)
            return MigrationManager(db).upgrade()

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: run(), range(2)))
    assert results == [1, 1]
    with Database(url) as db:
        with db.transaction() as tx:
            assert tx.execute(select(migration_table.c.version)).scalars().all() == [1]
