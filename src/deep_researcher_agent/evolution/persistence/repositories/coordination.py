# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared Experiment write token and transactional row-count projection."""

from sqlalchemy import case
from sqlalchemy import func
from sqlalchemy import select
from sqlalchemy import update

from ...domain.enums import EvaluationStatus
from ...domain.enums import RunStatus
from ..schema import evaluations
from ..schema import experiments
from ..schema import runs
from .base import InvalidTransition
from .base import NotFound
from .base import VersionConflict


def scoped(table, scope_id, pk, record_id):
    return (table.c.scope_id == scope_id, pk == record_id)


def validate_version(version):
    if type(version) is not int or version < 0:
        raise VersionConflict("expected version must be a nonnegative integer")


def lock_experiment(tx, scope_id, experiment_id, expected_version):
    validate_version(expected_version)
    criteria = scoped(experiments, scope_id, experiments.c.experiment_id, experiment_id)
    row = tx.execute(
        update(experiments)
        .where(*criteria, experiments.c.stats_version == expected_version)
        .values(stats_version=experiments.c.stats_version + 1)
        .returning(experiments.c.status, experiments.c.dataset_id, experiments.c.plan_closed_at)
    ).one_or_none()
    if row is not None:
        return row
    if tx.execute(select(experiments.c.experiment_id).where(*criteria)).scalar_one_or_none() is None:
        raise NotFound("experiment does not exist in scope")
    raise VersionConflict("experiment statistics version is stale")


def require_open_draft(row):
    if row.status != "DRAFT" or row.plan_closed_at is not None:
        raise InvalidTransition("experiment is not an unsealed DRAFT")


def recompute_statistics(tx, scope_id, experiment_id):
    """Private helper: caller must already hold the Experiment write token."""
    run_filter = (runs.c.scope_id == scope_id, runs.c.experiment_id == experiment_id)
    terminal = (RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED, RunStatus.TIMED_OUT)
    total, *counts = tx.execute(
        select(func.count(), *(func.count(case((runs.c.status == status.value, 1))) for status in terminal))
        .select_from(runs)
        .where(*run_filter)
    ).one()
    scored = tx.execute(
        select(func.count())
        .select_from(
            evaluations.join(
                runs, (evaluations.c.run_id == runs.c.run_id) & (evaluations.c.scope_id == runs.c.scope_id)
            )
        )
        .where(
            *run_filter, evaluations.c.scope_id == scope_id, evaluations.c.status == EvaluationStatus.SUCCEEDED.value
        )
    ).scalar_one()
    tx.execute(
        update(experiments)
        .where(*scoped(experiments, scope_id, experiments.c.experiment_id, experiment_id))
        .values(
            total_run_count=total,
            succeeded_run_count=counts[0],
            failed_run_count=counts[1],
            cancelled_run_count=counts[2],
            timed_out_run_count=counts[3],
            evaluation_completed_count=scored,
        )
    )
    return total, sum(counts)
