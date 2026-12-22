# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded retries owned by the caller, for database-only registration operations."""

from collections.abc import Callable
from typing import TypeVar

from sqlalchemy.exc import DBAPIError
from sqlalchemy.exc import IntegrityError

from .database import Database
from .database import TransactionSession
from .repositories.base import ConcurrentCreateConflict
from .repositories.base import RepositoryError
from .repositories.base import SeriesConflict
from .repositories.base import VersionConflict

T = TypeVar("T")
_MAX_ATTEMPTS = 3
_SQLITE_BUSY = 5


class WriteContention(RepositoryError):
    """The database did not grant write access within the retry budget."""


def _retryable(exc: DBAPIError) -> bool:
    original = exc.orig
    state = getattr(original, "sqlstate", None) or getattr(original, "pgcode", None)
    code = getattr(original, "sqlite_errorcode", 0) or 0
    return not exc.connection_invalidated and (state in {"40001", "40P01"} or code & 0xFF == _SQLITE_BUSY)


def _known_primary_conflict(exc: IntegrityError) -> bool:
    original = exc.orig
    names = {f"pk_evolution_{table}" for table in ("datasets", "tasks", "experiments", "runs", "evaluations")}
    columns = {
        f"evolution_{table}.{singular}_id"
        for table, singular in (
            ("datasets", "dataset"),
            ("tasks", "task"),
            ("experiments", "experiment"),
            ("runs", "run"),
            ("evaluations", "evaluation"),
        )
    }
    state = getattr(original, "sqlstate", None) or getattr(original, "pgcode", None)
    if state == "23505":
        return getattr(getattr(original, "diag", None), "constraint_name", None) in names
    return (
        getattr(original, "sqlite_errorcode", None) == 1555
        and str(original).removeprefix("UNIQUE constraint failed: ") in columns
    )


def atomic_create(database: Database, register: Callable[[TransactionSession], T]) -> T:
    """Call a repository create with stable inputs; never put external work in register.

    PostgreSQL uniqueness losers restart only after rollback, then compare the winner.
    SQLite acquires its writer slot before reading. On a version/series conflict, a
    single unchanged replay can find the same-key winner; no new CAS token is fetched.
    Commit/connection failures propagate; resolve unknown outcomes via the business key.
    """
    replayed_conflict = False
    replayed_primary = False
    for attempt in range(_MAX_ATTEMPTS):
        try:
            with database.write_transaction() as tx:
                result = register(tx)
            return result
        except ConcurrentCreateConflict:
            if attempt == _MAX_ATTEMPTS - 1:
                raise
        except IntegrityError as exc:
            if replayed_primary or attempt == _MAX_ATTEMPTS - 1 or not _known_primary_conflict(exc):
                raise
            replayed_primary = True
        except (SeriesConflict, VersionConflict):
            if replayed_conflict or attempt == _MAX_ATTEMPTS - 1:
                raise
            replayed_conflict = True
        except DBAPIError as exc:
            if not _retryable(exc):
                raise
            if attempt == _MAX_ATTEMPTS - 1:
                raise WriteContention("database write contention; retry the database operation later") from None
    raise AssertionError("unreachable retry state")
