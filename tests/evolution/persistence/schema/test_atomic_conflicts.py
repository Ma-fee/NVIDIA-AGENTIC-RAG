# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC
from datetime import datetime
from threading import Barrier
from uuid import uuid4

from sqlalchemy import update

from deep_researcher_agent.evolution.persistence.atomic import atomic_create
from deep_researcher_agent.evolution.persistence.repositories import DatasetRepository
from deep_researcher_agent.evolution.persistence.repositories import EvaluationRepository
from deep_researcher_agent.evolution.persistence.repositories import ExperimentRepository
from deep_researcher_agent.evolution.persistence.repositories import IdempotencyConflict
from deep_researcher_agent.evolution.persistence.repositories import RunRepository
from deep_researcher_agent.evolution.persistence.repositories import TaskRepository
from deep_researcher_agent.evolution.persistence.repositories import VerifiedReferences
from deep_researcher_agent.evolution.persistence.schema import runs
from deep_researcher_agent.evolution.schemas.common import ArtifactRef
from deep_researcher_agent.evolution.schemas.dataset import Dataset
from deep_researcher_agent.evolution.schemas.evaluation import Evaluation
from deep_researcher_agent.evolution.schemas.experiment import Experiment
from deep_researcher_agent.evolution.schemas.run import Run
from deep_researcher_agent.evolution.schemas.task import Task


def race(first, second):
    barrier = Barrier(2)

    def perform(fn):
        barrier.wait(timeout=5)
        try:
            return fn()
        except Exception as exc:
            return exc

    with ThreadPoolExecutor(max_workers=2) as pool:
        return list(pool.map(perform, (first, second)))


def winners(outcomes):
    assert sum(not isinstance(outcome, Exception) for outcome in outcomes) == 1, outcomes
    assert sum(isinstance(outcome, IdempotencyConflict) for outcome in outcomes) == 1, outcomes
    return next(outcome for outcome in outcomes if not isinstance(outcome, Exception))


def test_concurrent_different_payloads_for_all_five_keys(database):
    now, scope = datetime.now(UTC), uuid4()
    ref = ArtifactRef(
        artifact_id=uuid4(),
        uri="artifact://bucket/object",
        immutable_version="1",
        digest="sha256:" + "a" * 64,
        media_type="application/json",
    )
    proof = VerifiedReferences(scope, (ref,))
    dataset = Dataset(
        dataset_id=uuid4(),
        scope_id=scope,
        name="name",
        version="1",
        schema_version="1",
        source_type="JSON",
        manifest_ref=ref,
        sample_count=1,
        status="ACTIVE",
        created_at=now,
    )
    outcome = race(
        lambda: atomic_create(database, lambda tx: DatasetRepository().create(tx, dataset, verification=proof)),
        lambda: atomic_create(
            database,
            lambda tx: DatasetRepository().create(
                tx, dataset.model_copy(update={"sample_count": 2}), verification=proof
            ),
        ),
    )
    dataset = winners(outcome)
    task = Task(
        task_id=uuid4(),
        scope_id=scope,
        dataset_id=dataset.dataset_id,
        source_item_id="1",
        task_type="QA",
        input={"kind": "inline", "value": 1},
        created_at=now,
    )
    outcome = race(
        lambda: atomic_create(database, lambda tx: TaskRepository().create(tx, task)),
        lambda: atomic_create(
            database,
            lambda tx: TaskRepository().create(tx, task.model_copy(update={"input": {"kind": "inline", "value": 2}})),
        ),
    )
    task = winners(outcome)
    exp = Experiment(
        experiment_id=uuid4(),
        scope_id=scope,
        name="name",
        dataset_id=dataset.dataset_id,
        request_key=uuid4(),
        status="DRAFT",
        total_run_count=0,
        succeeded_run_count=0,
        failed_run_count=0,
        cancelled_run_count=0,
        timed_out_run_count=0,
        evaluation_completed_count=0,
        stats_version=0,
        created_at=now,
    )
    outcome = race(
        lambda: atomic_create(database, lambda tx: ExperimentRepository().create(tx, exp, configuration_resolved=True)),
        lambda: atomic_create(
            database,
            lambda tx: ExperimentRepository().create(
                tx, exp.model_copy(update={"name": "different"}), configuration_resolved=True
            ),
        ),
    )
    exp = winners(outcome)
    rid = uuid4()
    run = Run(
        run_id=rid,
        scope_id=scope,
        task_id=task.task_id,
        experiment_id=exp.experiment_id,
        series_id=rid,
        attempt=1,
        request_key=uuid4(),
        execution_mode="SYNC",
        status="PENDING",
        version_counter=0,
        created_at=now,
        trajectory={"run_id": rid},
    )
    alternate = run.model_copy(
        update={"execution_mode": "ASYNC_JOB", "dispatch_status": "PENDING", "dispatch_updated_at": now}
    )
    outcome = race(
        lambda: atomic_create(database, lambda tx: RunRepository().create(tx, run, expected_experiment_version=0)),
        lambda: atomic_create(
            database, lambda tx: RunRepository().create(tx, alternate, expected_experiment_version=0)
        ),
    )
    run = winners(outcome)
    with database.write_transaction() as tx:
        tx.execute(
            update(runs)
            .where(runs.c.scope_id == scope, runs.c.run_id == rid)
            .values(status="SUCCEEDED", started_at=now, finished_at=now, output_ref=ref.model_dump(mode="json"))
        )
    ev = Evaluation(
        evaluation_id=uuid4(),
        scope_id=scope,
        run_id=rid,
        evaluator_name="e",
        evaluator_version="1",
        evaluator_snapshot={"config": {}},
        status="PENDING",
        request_key=uuid4(),
        created_at=now,
    )

    def create(item):
        return atomic_create(
            database,
            lambda tx: EvaluationRepository().create(
                tx, item, verification=proof, configuration_resolved=True, expected_experiment_version=1
            ),
        )

    outcome = race(lambda: create(ev), lambda: create(ev.model_copy(update={"evaluator_version": "2"})))
    winners(outcome)
    with database.transaction() as tx:
        assert len(DatasetRepository().list_by_scope(tx, scope)) == 1
        assert len(TaskRepository().list_by_scope(tx, scope)) == 1
        assert len(ExperimentRepository().list_by_scope(tx, scope)) == 1
        assert len(RunRepository().list_by_experiment(tx, scope, exp.experiment_id)) == 1
        assert len(EvaluationRepository().list_by_run(tx, scope, rid)) == 1
        assert ExperimentRepository().get(tx, scope, exp.experiment_id).stats_version == 2
