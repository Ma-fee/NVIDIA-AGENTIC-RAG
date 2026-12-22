# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Isolated SQLite foundation tests; test-only tables are not Evolution business tables."""

from datetime import UTC
from datetime import datetime
from datetime import timedelta
from datetime import timezone

import pytest
from sqlalchemy import Column
from sqlalchemy import Integer
from sqlalchemy import MetaData
from sqlalchemy import Table
from sqlalchemy import event
from sqlalchemy import insert
from sqlalchemy import select
from sqlalchemy import text
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import IntegrityError
from sqlalchemy.exc import OperationalError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.exc import StatementError

from deep_researcher_agent.evolution.persistence.database import Database
from deep_researcher_agent.evolution.persistence.exceptions import DatabaseConfigurationError
from deep_researcher_agent.evolution.persistence.exceptions import DatabaseConnectionError
from deep_researcher_agent.evolution.persistence.exceptions import DatabaseTransactionError
from deep_researcher_agent.evolution.persistence.exceptions import UnsupportedDialectError
from deep_researcher_agent.evolution.persistence.types import UTCDateTime


@pytest.fixture
def db(tmp_path):
    database = Database(f"sqlite:///{tmp_path / 'foundation.db'}", pool_size=2)
    yield database
    database.close()


@pytest.fixture
def table(db):
    # Test-only Core table, never an Evolution schema table.
    table = Table("test_values", MetaData(), Column("id", Integer, primary_key=True), Column("time", UTCDateTime()))
    with db.transaction() as tx:
        from sqlalchemy.schema import CreateTable

        tx.execute(CreateTable(table))
    return table


def test_memory_requires_opt_in_and_dispose():
    with pytest.raises(DatabaseConfigurationError, match="opt-in"):
        Database("sqlite:///:memory:")
    db = Database("sqlite:///:memory:", allow_memory=True)
    with db.transaction() as tx:
        assert tx.execute(text("SELECT 1")).scalar_one() == 1
    db.close()
    db.close()
    with pytest.raises(DatabaseConnectionError, match="closed"):
        with db.transaction():
            pass


def test_multiple_connections_and_pool_reuse_enable_foreign_keys(db):
    # Two simultaneously checked-out connections and then the reused connection.
    with db._engine.connect() as first, db._engine.connect() as second:
        assert first.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1
        assert second.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1
        first.exec_driver_sql("PRAGMA foreign_keys=OFF")
    with db.transaction() as tx:
        assert tx.execute(text("PRAGMA foreign_keys")).scalar_one() == 1
    with db.transaction() as tx:
        assert tx.execute(text("PRAGMA foreign_keys")).scalar_one() == 1


def test_foreign_keys_are_actually_enforced(db):
    with db.transaction() as tx:
        tx.execute(text("CREATE TABLE parent (id INTEGER PRIMARY KEY)"))
        tx.execute(text("CREATE TABLE child (parent_id INTEGER REFERENCES parent(id))"))
    with pytest.raises(IntegrityError), db.transaction() as tx:
        tx.execute(text("INSERT INTO child (parent_id) VALUES (42)"))
    with db.transaction() as tx:
        assert tx.execute(text("SELECT COUNT(*) FROM child")).scalar_one() == 0


def test_utc_round_trip_and_naive_rejection(db, table):
    original = datetime(2026, 2, 3, 4, 5, 6, 123456, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    with db.transaction() as tx:
        tx.execute(insert(table).values(id=1, time=original))
        tx.execute(insert(table).values(id=2, time=original - timedelta(microseconds=1)))
        tx.execute(insert(table).values(id=3, time=None))
    with db.transaction() as tx:
        rows = tx.execute(select(table.c.id, table.c.time).order_by(table.c.id)).all()
        ordered = tx.execute(select(table.c.id).where(table.c.time.is_not(None)).order_by(table.c.time)).scalars().all()
    result = rows[0].time
    assert result == original.astimezone(UTC) and result.tzinfo is UTC
    assert rows[1].time == result - timedelta(microseconds=1)
    assert rows[2].time is None and ordered == [2, 1]
    with pytest.raises(StatementError) as error, db.transaction() as tx:
        tx.execute(insert(table).values(id=2, time=original.replace(tzinfo=None)))
    assert isinstance(error.value.orig, ValueError)
    assert "WITH TIME ZONE" in str(UTCDateTime().compile(dialect=postgresql.dialect()))


def test_commit_rollback_and_release(db, table):
    with db.transaction() as tx:
        tx.execute(insert(table).values(id=1))
    assert db._engine.pool.checkedout() == 0
    with pytest.raises(LookupError, match="business failure"), db.transaction() as tx:
        tx.execute(insert(table).values(id=2))
        raise LookupError("business failure")
    assert db._engine.pool.checkedout() == 0
    with db.transaction() as tx:
        assert tx.execute(select(table.c.id)).scalars().all() == [1]
    with pytest.raises(DatabaseTransactionError, match="no longer active"):
        tx.execute(select(table.c.id))


def test_nested_transaction_and_close_during_work(db):
    with db.transaction() as tx:
        with pytest.raises(DatabaseTransactionError, match="nested"):
            with db.transaction():
                pass
        with pytest.raises(DatabaseConnectionError, match="active"):
            db.close()
        assert tx.execute(text("SELECT 1")).scalar_one() == 1
        assert not hasattr(tx, "commit")
        assert not hasattr(tx, "rollback")


def test_commit_failure_is_not_success(db, table):
    def fail_commit(_connection):
        raise SQLAlchemyError("simulated commit failure")

    event.listen(db._engine, "commit", fail_commit)
    try:
        with pytest.raises(DatabaseTransactionError, match="outcome may be unknown") as error, db.transaction() as tx:
            tx.execute(insert(table).values(id=1))
        assert isinstance(error.value.__cause__, SQLAlchemyError)
    finally:
        event.remove(db._engine, "commit", fail_commit)
    assert db._engine.pool.checkedout() == 0
    with db.transaction() as tx:
        assert tx.execute(select(table.c.id)).scalars().all() == []


def test_invalidated_connection_cannot_commit(db):
    with pytest.raises(DatabaseTransactionError, match="invalidated"):
        with db.transaction() as tx:
            tx._connection.invalidate()
            with pytest.raises(DatabaseTransactionError, match="no longer active"):
                tx.execute(text("SELECT 1"))
    with db.transaction() as tx:
        assert tx.execute(text("SELECT 1")).scalar_one() == 1


def test_postgres_engine_is_lazy_and_uses_bounded_pool():
    db = Database("postgresql://localhost/test", pool_size=2, max_overflow=1)
    try:
        assert db._engine.dialect.name == "postgresql"
        assert db._engine.pool.size() == 2
        assert db._engine.pool.checkedout() == 0
        assert db._engine.hide_parameters
    finally:
        db.close()


def test_configuration_and_connection_errors(tmp_path):
    with pytest.raises(UnsupportedDialectError):
        Database("mysql://example/db")
    with pytest.raises(DatabaseConfigurationError):
        Database("not-a-url")
    with pytest.raises(DatabaseConfigurationError):
        Database("sqlite:///:memory:", allow_memory=True, pool_size=0)
    db = Database(f"sqlite:///{tmp_path / 'missing' / 'test.db'}")
    try:
        with pytest.raises(DatabaseConnectionError) as error, db.transaction():
            pass
        assert isinstance(error.value.__cause__, OperationalError)
    finally:
        db.close()
