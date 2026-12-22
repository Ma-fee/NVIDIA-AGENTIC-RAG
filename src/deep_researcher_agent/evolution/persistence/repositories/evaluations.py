# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scope-constrained Evaluation reads and standalone PENDING registration."""

from uuid import UUID

from sqlalchemy import Text
from sqlalchemy import cast
from sqlalchemy import insert
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from ...domain.enums import EvaluationStatus
from ...domain.enums import RunStatus
from ...schemas.common import ArtifactRef
from ...schemas.evaluation import Evaluation
from ..database import TransactionSession
from ..schema import evaluations
from .base import ConcurrentCreateConflict
from .base import ConfigurationVerificationRequired
from .base import IdempotencyConflict
from .base import InvalidCreation
from .base import OperationDeferred
from .base import RepositoryError
from .base import VerifiedReferences
from .base import equal_json
from .base import is_key_conflict
from .base import require_verified
from .coordination import lock_experiment
from .coordination import recompute_statistics
from .mapping import evaluation_from_row
from .mapping import evaluation_to_columns
from .runs import RunRepository


class RunNotFound(RepositoryError):
    """The run does not exist in this scope."""


def _references(record: Evaluation) -> tuple[ArtifactRef, ...]:
    refs = [ref.artifact_ref for ref in record.evidence_refs if ref.artifact_ref is not None]
    refs.extend(
        ref.artifact_ref for metric in record.metric_details for ref in metric.evidence_refs if ref.artifact_ref
    )
    if record.result_ref is not None:
        refs.append(record.result_ref)
    return tuple(refs)


class EvaluationRepository:
    def get(self, tx: TransactionSession, scope_id: UUID, evaluation_id: UUID) -> Evaluation | None:
        row = tx.execute(
            self._select().where(evaluations.c.scope_id == scope_id, evaluations.c.evaluation_id == evaluation_id)
        ).first()
        return None if row is None else evaluation_from_row(row)

    def get_by_request_key(
        self, tx: TransactionSession, scope_id: UUID, run_id: UUID, request_key: UUID
    ) -> Evaluation | None:
        row = tx.execute(
            self._select().where(
                evaluations.c.scope_id == scope_id,
                evaluations.c.run_id == run_id,
                evaluations.c.request_key == request_key,
            )
        ).first()
        return None if row is None else evaluation_from_row(row)

    def list_by_run(self, tx: TransactionSession, scope_id: UUID, run_id: UUID) -> list[Evaluation]:
        return self._list(tx, scope_id, evaluations.c.run_id == run_id)

    def list_by_evaluator(self, tx: TransactionSession, scope_id: UUID, evaluator_name: str) -> list[Evaluation]:
        return self._list(tx, scope_id, evaluations.c.evaluator_name == evaluator_name)

    def list_by_scope(self, tx: TransactionSession, scope_id: UUID) -> list[Evaluation]:
        return self._list(tx, scope_id)

    def get_latest_successful(self, tx: TransactionSession, scope_id: UUID, run_id: UUID) -> Evaluation | None:
        row = tx.execute(
            self._select()
            .where(
                evaluations.c.scope_id == scope_id,
                evaluations.c.run_id == run_id,
                evaluations.c.status == EvaluationStatus.SUCCEEDED.value,
            )
            .order_by(
                evaluations.c.finished_at.desc(), evaluations.c.created_at.desc(), evaluations.c.evaluation_id.desc()
            )
            .limit(1)
        ).first()
        return None if row is None else evaluation_from_row(row)

    def create(
        self,
        tx: TransactionSession,
        record: Evaluation,
        *,
        verification: VerifiedReferences | None = None,
        configuration_resolved: bool = False,
        expected_experiment_version: int | None = None,
    ) -> Evaluation:
        record = Evaluation.model_validate(record.model_dump(mode="python", warnings=False))
        if configuration_resolved is not True:
            raise ConfigurationVerificationRequired("trusted configuration comparability assertion is required")
        run = RunRepository().get(tx, record.scope_id, record.run_id)
        if run is None:
            raise RunNotFound("run does not exist in scope")
        if run.status != RunStatus.SUCCEEDED or run.output_ref is None:
            raise InvalidCreation("evaluation requires a succeeded run with a verified output")
        require_verified(record.scope_id, (run.output_ref,) + _references(record), verification)
        existing = self.get_by_request_key(tx, record.scope_id, record.run_id, record.request_key)
        if existing is not None:
            require_verified(record.scope_id, _references(existing), verification)
            fields = ("run_id", "evaluator_name", "evaluator_version", "evaluator_snapshot", "judge_model")
            left, right = record.model_dump(mode="json"), existing.model_dump(mode="json")
            if not all(equal_json(left[field], right[field]) for field in fields):
                raise IdempotencyConflict("evaluation creation fields differ for existing key")
            return existing
        if run.experiment_id is not None and expected_experiment_version is None:
            raise OperationDeferred("experiment evaluation creation requires an expected experiment version")
        if (
            record.status != EvaluationStatus.PENDING
            or record.metric_details
            or record.overall_score is not None
            or record.passed is not None
            or record.reasoning is not None
            or record.error_type is not None
            or record.error_message is not None
            or record.evidence_refs
            or record.result_ref is not None
        ):
            raise InvalidCreation("new evaluation must be PENDING without observed results")
        with tx.write_group():
            if run.experiment_id is not None:
                lock_experiment(tx, record.scope_id, run.experiment_id, expected_experiment_version)
            self._insert(tx, record)
            if run.experiment_id is not None:
                recompute_statistics(tx, record.scope_id, run.experiment_id)
        return record

    @staticmethod
    def _insert(tx: TransactionSession, record: Evaluation) -> None:
        try:
            tx.execute(insert(evaluations).values(**evaluation_to_columns(record)))
        except IntegrityError as exc:
            if is_key_conflict(
                exc,
                pg_names={"uq_evolution_evaluations_run_request"},
                sqlite_columns={"evolution_evaluations.run_id, evolution_evaluations.request_key"},
            ):
                raise ConcurrentCreateConflict(
                    "concurrent evaluation creation; rollback and retry in a new transaction"
                ) from None
            raise

    def _list(self, tx: TransactionSession, scope_id: UUID, *conditions) -> list[Evaluation]:
        rows = tx.execute(
            self._select()
            .where(evaluations.c.scope_id == scope_id, *conditions)
            .order_by(evaluations.c.created_at, evaluations.c.evaluation_id)
        )
        return [evaluation_from_row(row) for row in rows]

    @staticmethod
    def _select():
        json_columns = {"evaluator_snapshot", "judge_model", "metric_details", "evidence_refs", "result_ref"}
        return select(*(cast(col, Text).label(col.name) if col.name in json_columns else col for col in evaluations.c))
