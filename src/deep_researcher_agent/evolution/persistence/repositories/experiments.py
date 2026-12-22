# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experiment registration, reads and serialized plan sealing."""

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from sqlalchemy import Text
from sqlalchemy import cast
from sqlalchemy import insert
from sqlalchemy import literal
from sqlalchemy import select
from sqlalchemy import update
from sqlalchemy.exc import IntegrityError

from ...domain.enums import DatasetStatus
from ...domain.enums import ExperimentStatus
from ...schemas.common import ArtifactRef
from ...schemas.experiment import Experiment
from ..database import TransactionSession
from ..schema import datasets
from ..schema import experiments
from .base import ConcurrentCreateConflict
from .base import ConfigurationVerificationRequired
from .base import IdempotencyConflict
from .base import InvalidCreation
from .base import InvalidTransition
from .base import PlanMismatch
from .base import ReferenceVerificationRequired
from .base import VerifiedReferences
from .base import equal_json
from .base import is_key_conflict
from .base import require_verified
from .coordination import lock_experiment
from .coordination import recompute_statistics
from .coordination import require_open_draft
from .coordination import scoped
from .datasets import DatasetRepository
from .mapping import experiment_from_row
from .mapping import experiment_to_columns
from .plans import VerifiedPlan
from .plans import compare_registered_runs
from .plans import validate_plan_binding
from .tasks import DatasetNotFound


@dataclass(frozen=True)
class ExperimentPlan:
    manifest_ref: ArtifactRef
    planned_run_count: int
    closed_at: datetime


def _references(record: Experiment) -> tuple[ArtifactRef, ...]:
    refs: list[ArtifactRef] = []
    if record.prompt_snapshot is not None:
        refs.extend(item.artifact_ref for item in record.prompt_snapshot.entries if item.artifact_ref is not None)
    if record.dataset_snapshot is not None:
        for item in (record.dataset_snapshot.filter_ref, record.dataset_snapshot.selected_item_ids_ref):
            if item is not None:
                refs.append(item)
    return tuple(refs)


class ExperimentRepository:
    """Caller supplies authorized scope, verified refs and semantically resolved configuration."""

    def get(self, tx: TransactionSession, scope_id: UUID, experiment_id: UUID) -> Experiment | None:
        row = tx.execute(
            self._select().where(experiments.c.scope_id == scope_id, experiments.c.experiment_id == experiment_id)
        ).first()
        return None if row is None else experiment_from_row(row)

    def get_by_request_key(self, tx: TransactionSession, scope_id: UUID, request_key: UUID) -> Experiment | None:
        row = tx.execute(
            self._select().where(experiments.c.scope_id == scope_id, experiments.c.request_key == request_key)
        ).first()
        return None if row is None else experiment_from_row(row)

    def list_by_scope(self, tx: TransactionSession, scope_id: UUID) -> list[Experiment]:
        rows = tx.execute(
            self._select()
            .where(experiments.c.scope_id == scope_id)
            .order_by(experiments.c.created_at, experiments.c.experiment_id)
        )
        return [experiment_from_row(row) for row in rows]

    def get_plan(self, tx: TransactionSession, scope_id: UUID, experiment_id: UUID) -> ExperimentPlan | None:
        record = self.get(tx, scope_id, experiment_id)
        if record is None or record.plan_manifest_ref is None:
            return None
        assert record.planned_run_count is not None and record.plan_closed_at is not None
        return ExperimentPlan(record.plan_manifest_ref, record.planned_run_count, record.plan_closed_at)

    def bind_plan(
        self,
        tx: TransactionSession,
        scope_id: UUID,
        experiment_id: UUID,
        manifest_ref: ArtifactRef,
        planned_run_count: int,
        closed_at: datetime,
        *,
        verified_plan: VerifiedPlan | None = None,
        expected_version: int | None = None,
    ) -> Experiment:
        if verified_plan is None or verified_plan.reference != manifest_ref:
            raise ReferenceVerificationRequired("verified manifest contents bound to this reference are required")
        existing = self.get(tx, scope_id, experiment_id)
        if existing is not None and existing.plan_manifest_ref is not None:
            manifest = validate_plan_binding(verified_plan, scope_id, experiment_id, existing.dataset_id)
            if (
                existing.plan_manifest_ref == manifest_ref
                and existing.planned_run_count == planned_run_count == len(manifest.entries)
                and existing.plan_closed_at == closed_at
            ):
                compare_registered_runs(tx, manifest)
                return existing
            raise InvalidTransition("experiment already has a different sealed plan")
        with tx.write_group():
            row = lock_experiment(tx, scope_id, experiment_id, expected_version)
            require_open_draft(row)
            manifest = validate_plan_binding(verified_plan, scope_id, experiment_id, row.dataset_id)
            if type(planned_run_count) is not int or planned_run_count != len(manifest.entries):
                raise PlanMismatch("manifest count does not match requested count")
            compare_registered_runs(tx, manifest)
            recompute_statistics(tx, scope_id, experiment_id)
            current = self.get(tx, scope_id, experiment_id)
            if current is None:
                raise InvalidTransition("locked experiment is missing")
            updated = Experiment.model_validate(
                current.model_dump(mode="python")
                | {
                    "plan_manifest_ref": manifest_ref,
                    "planned_run_count": planned_run_count,
                    "plan_closed_at": closed_at,
                    "started_at": closed_at,
                    "status": ExperimentStatus.RUNNING,
                }
            )
            tx.execute(
                update(experiments)
                .where(*scoped(experiments, scope_id, experiments.c.experiment_id, experiment_id))
                .values(
                    plan_manifest_ref=updated.plan_manifest_ref.model_dump(mode="json"),
                    planned_run_count=updated.planned_run_count,
                    plan_closed_at=updated.plan_closed_at,
                    started_at=updated.started_at,
                    status=updated.status.value,
                )
            )
            return updated

    def create(
        self,
        tx: TransactionSession,
        record: Experiment,
        *,
        verification: VerifiedReferences | None = None,
        configuration_resolved: bool = False,
    ) -> Experiment:
        record = Experiment.model_validate(record.model_dump(mode="python", warnings=False))
        if configuration_resolved is not True:
            raise ConfigurationVerificationRequired("trusted configuration comparability assertion is required")
        require_verified(record.scope_id, _references(record), verification)
        existing = self.get_by_request_key(tx, record.scope_id, record.request_key)
        if existing is not None:
            require_verified(record.scope_id, _references(existing), verification)
            fields = (
                "name",
                "description",
                "dataset_id",
                "agent_version",
                "git_commit",
                "dirty_tree",
                "model_snapshot",
                "prompt_snapshot",
                "retrieval_snapshot",
                "tool_snapshot",
                "dataset_snapshot",
                "evaluator_snapshot",
            )
            left, right = record.model_dump(mode="json"), existing.model_dump(mode="json")
            if not all(equal_json(left[field], right[field]) for field in fields):
                raise IdempotencyConflict("experiment creation fields differ for existing key")
            return existing
        if record.status != ExperimentStatus.DRAFT or any(
            (
                record.total_run_count,
                record.succeeded_run_count,
                record.failed_run_count,
                record.cancelled_run_count,
                record.timed_out_run_count,
                record.evaluation_completed_count,
                record.stats_version,
            )
        ):
            raise InvalidCreation("new experiment must be an empty DRAFT")
        if record.dataset_id is not None:
            dataset = DatasetRepository().get(tx, record.scope_id, record.dataset_id)
            if dataset is None:
                raise DatasetNotFound("dataset does not exist in scope")
            if dataset.status != DatasetStatus.ACTIVE:
                raise InvalidCreation("retired dataset cannot be used for a new experiment")
        columns = experiment_to_columns(record)
        if record.dataset_id is None:
            statement = insert(experiments).inline().values(**columns)
        else:
            # Recheck ACTIVE inside the insertion statement, not just in an earlier SELECT.
            active = (
                select(datasets.c.dataset_id)
                .where(
                    datasets.c.scope_id == record.scope_id,
                    datasets.c.dataset_id == record.dataset_id,
                    datasets.c.status == DatasetStatus.ACTIVE.value,
                )
                .exists()
            )
            values = [literal(value, type_=experiments.c[name].type) for name, value in columns.items()]
            statement = insert(experiments).inline().from_select(list(columns), select(*values).where(active))
        try:
            inserted_id = tx.execute(statement.returning(experiments.c.experiment_id)).scalar_one_or_none()
            if inserted_id is None:
                raise InvalidCreation("dataset is no longer active in scope")
        except IntegrityError as exc:
            if is_key_conflict(
                exc,
                pg_names={"uq_evolution_experiments_scope_request"},
                sqlite_columns={"evolution_experiments.scope_id, evolution_experiments.request_key"},
            ):
                raise ConcurrentCreateConflict(
                    "concurrent experiment creation; rollback and retry in a new transaction"
                ) from None
            raise
        return record

    @staticmethod
    def _select():
        json_columns = {
            "model_snapshot",
            "prompt_snapshot",
            "retrieval_snapshot",
            "tool_snapshot",
            "dataset_snapshot",
            "evaluator_snapshot",
            "plan_manifest_ref",
        }
        return select(*(cast(col, Text).label(col.name) if col.name in json_columns else col for col in experiments.c))
