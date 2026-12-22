# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Repository errors and trusted, externally obtained reference verification evidence."""

from dataclasses import dataclass
from decimal import Decimal
from uuid import UUID

from sqlalchemy.exc import IntegrityError

from ...schemas.common import ArtifactRef
from ...schemas.run import Run


class RepositoryError(RuntimeError):
    """Repository operation failed; messages never include record contents."""


class IdempotencyConflict(RepositoryError):
    """A business key is already bound to different immutable creation fields."""


class ConcurrentCreateConflict(RepositoryError):
    """A competing insert won a business-key race; the transaction must be rolled back."""


class ReferenceVerificationRequired(RepositoryError):
    """A reference was not independently authorized and verified in the supplied scope."""


class InvalidStoredRecord(RepositoryError):
    """A stored row cannot be faithfully validated as a domain record."""


class InvalidCreation(RepositoryError):
    """The requested initial state is not permitted."""


class ConfigurationVerificationRequired(RepositoryError):
    """Trusted upstream must establish that configuration unknowns are comparable."""


class OperationDeferred(RepositoryError):
    """Operation needs serialization and plan verification not implemented in this phase."""


class NotFound(RepositoryError):
    """No matching record is visible in the authorized scope."""


class ScopeMismatch(RepositoryError):
    """Two supplied trusted inputs disagree on scope; never inferred across scopes."""


class VersionConflict(RepositoryError):
    """The caller's expected CAS token is stale."""


class InvalidTransition(RepositoryError):
    """The requested state or evidence does not permit this change."""


class PlanMismatch(InvalidTransition):
    """The verified manifest does not match the experiment and its registered Runs."""


class InvalidRetry(RepositoryError):
    """Retry parent is missing, invalid, not committed, or already has a successor."""


class SeriesConflict(RepositoryError):
    """A retry series and attempt already have a different Run."""


@dataclass(frozen=True)
class CommittedRetryParent:
    """Trusted caller attests this exact parent was read after its transaction committed.

    This assertion is not a proof mechanism and must not be accepted from API clients.
    """

    parent: Run


@dataclass(frozen=True)
class VerifiedReferences:
    """Assertions from a trusted caller, not a verifier or an authorization mechanism.

    The caller must verify each exact reference and its authorization for this scope,
    outside the DB transaction, and ensure evidence remains valid for this operation.
    Untrusted clients must never be allowed to construct or choose these assertions.
    """

    scope_id: UUID
    references: tuple[ArtifactRef, ...]


def require_verified(scope_id: UUID, references: tuple[ArtifactRef, ...], evidence: VerifiedReferences | None) -> None:
    if not references:
        return
    if evidence is None or evidence.scope_id != scope_id or any(ref not in evidence.references for ref in references):
        raise ReferenceVerificationRequired("authorized verification required for all referenced artifacts")


def equal_json(left: object, right: object) -> bool:
    """Compare canonical JSON per P0-03 §19; bool is not a number."""
    if type(left) in (int, float) and type(right) in (int, float):
        return Decimal(str(left)) == Decimal(str(right))
    if type(left) is not type(right):
        return False
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(equal_json(value, right[key]) for key, value in left.items())
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(equal_json(a, b) for a, b in zip(left, right, strict=True))
    return left == right


def is_key_conflict(exc: IntegrityError, *, pg_names: set[str], sqlite_columns: set[str]) -> bool:
    """Identify only known business UQs; never relabel FK/CHECK/other integrity failures."""
    original = exc.orig
    if getattr(original, "sqlstate", None) == "23505" or getattr(original, "pgcode", None) == "23505":
        return getattr(getattr(original, "diag", None), "constraint_name", None) in pg_names
    if getattr(original, "sqlite_errorcode", None) == 2067:
        message = str(original)
        return (
            message.startswith("UNIQUE constraint failed: ")
            and message.removeprefix("UNIQUE constraint failed: ") in sqlite_columns
        )
    return False
