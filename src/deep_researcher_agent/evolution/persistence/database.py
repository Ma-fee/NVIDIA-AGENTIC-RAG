# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit database ownership and bounded transaction lifecycle.

Only the transaction owner opens/closes/commits; pass its session to dependent code.
Sessions have no public commit, rollback or nested transaction methods. They are intended
for trusted application code, not as a sandbox against raw SQL/DBAPI access. Nested
transactions on the same Database in the same context are rejected rather than creating
an independent transaction or savepoint. Engine disposal is refused while work is active.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextlib import suppress
from contextvars import ContextVar
from threading import Lock

from sqlalchemy import create_engine
from sqlalchemy import event
from sqlalchemy.engine import Connection
from sqlalchemy.engine import make_url
from sqlalchemy.exc import DBAPIError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.pool import QueuePool

from .exceptions import DatabaseConfigurationError
from .exceptions import DatabaseConnectionError
from .exceptions import DatabaseTransactionError
from .exceptions import UnsupportedDialectError


class TransactionSession:
    """Borrowed execute-only view valid inside its owning context only."""

    def __init__(self, connection: Connection) -> None:
        self._connection = connection
        self._active = True
        self._rollback_only = False

    @contextmanager
    def write_group(self) -> Iterator[None]:
        """Require owner rollback if a multi-statement write fails, even if caught."""
        try:
            yield
        except BaseException:
            self._rollback_only = True
            raise

    def execute(self, statement, parameters=None):
        if (
            not self._active
            or self._rollback_only
            or self._connection.closed
            or self._connection.invalidated
            or not self._connection.in_transaction()
        ):
            raise DatabaseTransactionError("transaction session is no longer active")
        try:
            return self._connection.execute(statement, parameters)
        except DBAPIError as exc:
            if exc.connection_invalidated:
                raise DatabaseConnectionError("database connection was invalidated") from exc
            raise

    def _close(self) -> None:
        self._active = False


class Database:
    """Own one lazily connected Engine; use explicit transaction() and close()."""

    def __init__(self, url: str, *, allow_memory: bool = False, pool_size: int = 5, max_overflow: int = 0) -> None:
        if type(pool_size) is not int or pool_size < 1 or type(max_overflow) is not int or max_overflow < 0:
            raise DatabaseConfigurationError("invalid pool configuration")
        try:
            parsed = make_url(url)
        except (SQLAlchemyError, TypeError, ValueError) as exc:
            raise DatabaseConfigurationError("invalid database URL") from exc
        backend = parsed.get_backend_name()
        if backend not in {"sqlite", "postgresql"}:
            raise UnsupportedDialectError("only SQLite and PostgreSQL are supported")
        if backend == "sqlite":
            if parsed.drivername not in {"sqlite", "sqlite+pysqlite"} or parsed.query:
                raise DatabaseConfigurationError("only standard SQLite URLs without query options are supported")
            memory = parsed.database in (None, "", ":memory:")
            if memory and not allow_memory:
                raise DatabaseConfigurationError("SQLite memory databases require explicit test opt-in")
            # A pool of one prevents accidental independent :memory: databases.
            if memory:
                pool_size, max_overflow = 1, 0
        elif parsed.drivername == "postgresql":
            parsed = parsed.set(drivername="postgresql+psycopg")
        elif parsed.drivername not in {"postgresql+psycopg", "postgresql+psycopg2"}:
            raise UnsupportedDialectError("unsupported synchronous PostgreSQL driver")
        try:
            self._engine = create_engine(
                parsed,
                poolclass=QueuePool,
                pool_size=pool_size,
                max_overflow=max_overflow,
                pool_pre_ping=True,
                hide_parameters=True,
            )
        except (SQLAlchemyError, ImportError, TypeError, ValueError) as exc:
            raise DatabaseConfigurationError("database engine configuration failed") from exc
        if backend == "sqlite":
            event.listen(self._engine, "connect", self._enable_foreign_keys)
            event.listen(self._engine, "checkout", self._check_foreign_keys)
        self._closed = False
        self._active = 0
        self._lock = Lock()
        self._in_transaction = ContextVar(f"evolution_transaction_{id(self)}", default=False)

    @staticmethod
    def _enable_foreign_keys(dbapi_connection, _record) -> None:
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=ON")
            if cursor.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
                raise DatabaseConnectionError("SQLite foreign key enforcement could not be enabled")
        finally:
            cursor.close()

    @staticmethod
    def _check_foreign_keys(dbapi_connection, _record, _proxy) -> None:
        # Repair a pooled connection whose previous owner disabled the pragma.
        Database._enable_foreign_keys(dbapi_connection, _record)

    @contextmanager
    def transaction(self, *, _sqlite_immediate: bool = False, _raw_busy: bool = False) -> Iterator[TransactionSession]:
        if _sqlite_immediate and self._engine.dialect.name != "sqlite":
            raise DatabaseTransactionError("BEGIN IMMEDIATE requires SQLite")
        if self._in_transaction.get():
            raise DatabaseTransactionError("nested transactions are not supported")
        with self._lock:
            if self._closed:
                raise DatabaseConnectionError("database is closed")
            self._active += 1
        token = self._in_transaction.set(True)
        try:
            try:
                connection = self._engine.connect()
            except (SQLAlchemyError, DatabaseConnectionError) as exc:
                raise DatabaseConnectionError("database connection could not be acquired") from exc
            try:
                try:
                    transaction = connection.begin()
                    if _sqlite_immediate:
                        # sqlite3's legacy mode does not begin a DB transaction for DDL.
                        connection.exec_driver_sql("BEGIN IMMEDIATE")
                except DBAPIError as exc:
                    if _raw_busy and _sqlite_immediate:
                        raise  # Preserve SQLite busy classification for the write transaction owner.
                    raise DatabaseTransactionError("transaction could not be started") from exc
                except SQLAlchemyError as exc:
                    raise DatabaseTransactionError("transaction could not be started") from exc
                session = TransactionSession(connection)
                try:
                    yield session
                except BaseException:
                    if transaction.is_active:
                        try:
                            transaction.rollback()
                        except SQLAlchemyError as exc:
                            with suppress(SQLAlchemyError):
                                connection.invalidate()
                            raise DatabaseTransactionError("transaction rollback failed") from exc
                    raise
                else:
                    if session._rollback_only:
                        transaction.rollback()
                        raise DatabaseTransactionError("transaction was marked rollback-only")
                    if not transaction.is_active or connection.invalidated:
                        raise DatabaseTransactionError("transaction ended or connection was invalidated")
                    try:
                        transaction.commit()
                    except SQLAlchemyError as exc:
                        # Never return a possibly open or broken transaction to the pool.
                        with suppress(SQLAlchemyError):
                            connection.invalidate()
                        raise DatabaseTransactionError("transaction commit failed; outcome may be unknown") from exc
                finally:
                    session._close()
            finally:
                connection.close()
        finally:
            self._in_transaction.reset(token)
            with self._lock:
                self._active -= 1

    def write_transaction(self):
        """Own a write transaction; SQLite obtains writer access before any read."""
        return self.transaction(_sqlite_immediate=self.dialect_name == "sqlite", _raw_busy=True)

    def migration_transaction(self):
        """Own a transaction that serializes SQLite writers before any migration DDL."""
        return self.transaction(_sqlite_immediate=self._engine.dialect.name == "sqlite")

    @property
    def dialect_name(self) -> str:
        """The configured Core dialect, without exposing connection credentials."""
        return self._engine.dialect.name

    def close(self) -> None:
        """Dispose idle pooled connections exactly once; reject closure during active work."""
        with self._lock:
            if self._closed:
                return
            if self._active:
                raise DatabaseConnectionError("cannot close a database with active transactions")
            self._engine.dispose()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, _type, _value, _traceback):
        self.close()
