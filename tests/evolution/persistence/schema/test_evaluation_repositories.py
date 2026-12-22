# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from datetime import UTC
from datetime import datetime
from datetime import timedelta
from uuid import uuid4

import pytest
from pydantic import ValidationError
from sqlalchemy import JSON
from sqlalchemy import insert
from sqlalchemy import update

from deep_researcher_agent.evolution.persistence.repositories import ConcurrentCreateConflict
from deep_researcher_agent.evolution.persistence.repositories import ConfigurationVerificationRequired
from deep_researcher_agent.evolution.persistence.repositories import EvaluationRepository
from deep_researcher_agent.evolution.persistence.repositories import ExperimentRepository
from deep_researcher_agent.evolution.persistence.repositories import IdempotencyConflict
from deep_researcher_agent.evolution.persistence.repositories import InvalidCreation
from deep_researcher_agent.evolution.persistence.repositories import InvalidStoredRecord
from deep_researcher_agent.evolution.persistence.repositories import OperationDeferred
from deep_researcher_agent.evolution.persistence.repositories import ReferenceVerificationRequired
from deep_researcher_agent.evolution.persistence.repositories import RunNotFound
from deep_researcher_agent.evolution.persistence.repositories import RunRepository
from deep_researcher_agent.evolution.persistence.repositories import TaskRepository
from deep_researcher_agent.evolution.persistence.repositories import VerifiedReferences
from deep_researcher_agent.evolution.persistence.repositories.mapping import evaluation_to_columns
from deep_researcher_agent.evolution.persistence.schema import evaluations
from deep_researcher_agent.evolution.persistence.schema import runs
from deep_researcher_agent.evolution.schemas.common import ArtifactRef
from deep_researcher_agent.evolution.schemas.evaluation import Evaluation
from deep_researcher_agent.evolution.schemas.experiment import Experiment
from deep_researcher_agent.evolution.schemas.run import Run
from deep_researcher_agent.evolution.schemas.task import Task


def artifact():
    return ArtifactRef(
        artifact_id=uuid4(),
        uri="artifact://bucket/item",
        immutable_version="1",
        digest="sha256:" + "a" * 64,
        media_type="application/json",
    )


def insert_task(tx, scope):
    task = Task(
        task_id=uuid4(),
        scope_id=scope,
        request_key=uuid4(),
        task_type="QA",
        input={"kind": "inline", "value": None},
        created_at=datetime.now(UTC),
    )
    return TaskRepository().create(tx, task)


def make_run(scope, task):
    run_id = uuid4()
    return Run(
        run_id=run_id,
        scope_id=scope,
        task_id=task.task_id,
        series_id=run_id,
        attempt=1,
        request_key=uuid4(),
        execution_mode="SYNC",
        status="PENDING",
        version_counter=0,
        created_at=datetime.now(UTC),
        trajectory={"run_id": run_id},
    )


def make_experiment(scope):
    return Experiment(
        experiment_id=uuid4(),
        scope_id=scope,
        name="exp",
        request_key=uuid4(),
        status="DRAFT",
        total_run_count=0,
        succeeded_run_count=0,
        failed_run_count=0,
        cancelled_run_count=0,
        timed_out_run_count=0,
        evaluation_completed_count=0,
        stats_version=0,
        created_at=datetime.now(UTC),
    )


def setup_run(tx, scope):
    task = insert_task(tx, scope)
    run = RunRepository().create_standalone(tx, make_run(scope, task))
    ref = artifact()
    tx.execute(
        update(runs)
        .where(runs.c.scope_id == scope, runs.c.run_id == run.run_id)
        .values(
            status="SUCCEEDED",
            started_at=run.created_at,
            finished_at=run.created_at,
            output_ref=ref.model_dump(mode="json"),
        )
    )
    return run, ref


def evaluation(scope, run, **updates):
    values = {
        "evaluation_id": uuid4(),
        "scope_id": scope,
        "run_id": run.run_id,
        "evaluator_name": "quality",
        "evaluator_version": "1",
        "evaluator_snapshot": {"config": {"x": None}},
        "status": "PENDING",
        "request_key": uuid4(),
        "created_at": run.created_at,
    }
    return Evaluation.model_validate(values | updates)


def test_creation_idempotency_scope_and_references(database):
    scope, repo = uuid4(), EvaluationRepository()
    with database.transaction() as tx:
        run, ref = setup_run(tx, scope)
        item = evaluation(scope, run)
        proof = VerifiedReferences(scope, (ref,))
        with pytest.raises(ConfigurationVerificationRequired):
            repo.create(tx, item, verification=proof)
        with pytest.raises(ReferenceVerificationRequired):
            repo.create(tx, item, configuration_resolved=True)
        assert repo.create(tx, item, verification=proof, configuration_resolved=True) == item
        assert (
            repo.create(
                tx, item.model_copy(update={"evaluation_id": uuid4()}), verification=proof, configuration_resolved=True
            )
            == item
        )
        with pytest.raises(IdempotencyConflict):
            repo.create(
                tx, item.model_copy(update={"evaluator_version": "2"}), verification=proof, configuration_resolved=True
            )
        assert repo.get(tx, scope, item.evaluation_id) == item
        assert repo.get_by_request_key(tx, scope, run.run_id, item.request_key) == item
        assert repo.list_by_run(tx, scope, run.run_id) == [item]
        assert repo.list_by_evaluator(tx, scope, "quality") == [item]
        assert repo.list_by_scope(tx, scope) == [item]
        other = uuid4()
        assert repo.get(tx, other, item.evaluation_id) is None
        assert repo.get_by_request_key(tx, other, run.run_id, item.request_key) is None
        assert repo.list_by_run(tx, other, run.run_id) == []
        assert repo.list_by_evaluator(tx, other, "quality") == []
        assert repo.list_by_scope(tx, other) == []
        assert repo.get_latest_successful(tx, other, run.run_id) is None
        with pytest.raises(RunNotFound):
            repo.create(tx, item.model_copy(update={"scope_id": other}), configuration_resolved=True)


def test_new_evaluation_requires_succeeded_run_and_pending_state(database):
    scope, repo = uuid4(), EvaluationRepository()
    with database.transaction() as tx:
        task = insert_task(tx, scope)
        run = RunRepository().create_standalone(tx, make_run(scope, task))
        item = evaluation(scope, run)
        with pytest.raises(InvalidCreation):
            repo.create(tx, item, configuration_resolved=True)
        ref = artifact()
        tx.execute(
            update(runs)
            .where(runs.c.scope_id == scope, runs.c.run_id == run.run_id)
            .values(
                status="SUCCEEDED",
                started_at=run.created_at,
                finished_at=run.created_at,
                output_ref=ref.model_dump(mode="json"),
            )
        )
        terminal = item.model_copy(
            update={"status": "SUCCEEDED", "started_at": item.created_at, "finished_at": item.created_at}
        )
        with pytest.raises(InvalidCreation):
            repo.create(tx, terminal, verification=VerifiedReferences(scope, (ref,)), configuration_resolved=True)


def test_experiment_linked_create_deferred_but_history_replay_allowed(database):
    scope, repo = uuid4(), EvaluationRepository()
    with database.transaction() as tx:
        run, ref = setup_run(tx, scope)
        exp = make_experiment(scope)
        ExperimentRepository().create(tx, exp, configuration_resolved=True)
        tx.execute(
            update(runs)
            .where(runs.c.scope_id == scope, runs.c.run_id == run.run_id)
            .values(experiment_id=exp.experiment_id)
        )
        item = evaluation(scope, run)
        proof = VerifiedReferences(scope, (ref,))
        with pytest.raises(OperationDeferred):
            repo.create(tx, item, verification=proof, configuration_resolved=True)
        tx.execute(insert(evaluations).values(**evaluation_to_columns(item)))  # synthetic historical row
        assert repo.create(tx, item, verification=proof, configuration_resolved=True) == item
        assert repo.get(tx, scope, item.evaluation_id) == item


def metrics():
    return [
        {
            "name": "numeric",
            "metric_version": "1",
            "scale": {"kind": "NUMERIC", "scale_id": "n", "scale_version": "1"},
            "status": "SCORED",
            "value": {"kind": "NUMERIC", "score": 0.0},
        },
        {
            "name": "boolean",
            "metric_version": "1",
            "scale": {"kind": "BOOLEAN", "scale_id": "b", "scale_version": "1"},
            "status": "SCORED",
            "value": {"kind": "BOOLEAN", "passed": False},
        },
        {
            "name": "category",
            "metric_version": "1",
            "scale": {"kind": "CATEGORICAL", "scale_id": "c", "scale_version": "1", "labels": ["a", "b"]},
            "status": "SCORED",
            "value": {"kind": "CATEGORICAL", "label": "a"},
        },
        {
            "name": "error",
            "metric_version": "1",
            "scale": {"kind": "NUMERIC", "scale_id": "n", "scale_version": "1"},
            "status": "ERROR",
            "error_type": "e",
        },
        {
            "name": "skipped",
            "metric_version": "1",
            "scale": {"kind": "NUMERIC", "scale_id": "n", "scale_version": "1"},
            "status": "SKIPPED",
        },
    ]


def test_historical_metrics_zero_null_and_multiple_versions(database):
    scope, repo = uuid4(), EvaluationRepository()
    with database.transaction() as tx:
        run, ref = setup_run(tx, scope)
        now = run.created_at
        first = evaluation(
            scope,
            run,
            status="SUCCEEDED",
            started_at=now,
            finished_at=now,
            metric_details=metrics(),
            overall_score=0.0,
            passed=None,
        )
        second = evaluation(
            scope,
            run,
            evaluator_version="2",
            status="SUCCEEDED",
            started_at=now,
            finished_at=now + timedelta(seconds=1),
            overall_score=None,
            passed=None,
        )
        third = evaluation(scope, run, evaluator_name="other")
        for item in (first, second):
            tx.execute(insert(evaluations).values(**evaluation_to_columns(item)))
        repo.create(tx, third, verification=VerifiedReferences(scope, (ref,)), configuration_resolved=True)
        assert repo.get(tx, scope, first.evaluation_id) == first
        assert repo.get_latest_successful(tx, scope, run.run_id) == second
        assert len(repo.list_by_run(tx, scope, run.run_id)) == 3
        assert len(repo.list_by_evaluator(tx, scope, "quality")) == 2
        assert repo.get(tx, scope, first.evaluation_id).metric_details[0].value.score == 0.0
        assert repo.get(tx, scope, first.evaluation_id).metric_details[3].value is None
        assert repo.get(tx, scope, first.evaluation_id).metric_details[4].value is None
        with pytest.raises(ValidationError):
            evaluation(scope, run, metric_details=metrics() + [metrics()[0]])


def test_historical_result_replay_verifies_nested_references(database):
    scope, repo = uuid4(), EvaluationRepository()
    with database.transaction() as tx:
        run, output = setup_run(tx, scope)
        result, evidence = artifact(), artifact()
        pending = evaluation(scope, run, judge_model={"model_id": "judge"})
        metric_details = metrics()
        metric_details[0]["evidence_refs"] = [{"document_id": "doc", "artifact_ref": evidence}]
        historic = evaluation(
            scope,
            run,
            request_key=pending.request_key,
            judge_model=pending.judge_model,
            status="SUCCEEDED",
            started_at=run.created_at,
            finished_at=run.created_at,
            metric_details=metric_details,
            result_ref=result,
            evidence_refs=[{"document_id": "doc", "artifact_ref": result}],
        )
        tx.execute(insert(evaluations).values(**evaluation_to_columns(historic)))
        with pytest.raises(ReferenceVerificationRequired):
            repo.create(
                tx, pending, verification=VerifiedReferences(scope, (output, result)), configuration_resolved=True
            )
        proof = VerifiedReferences(scope, (output, result, evidence))
        assert repo.create(tx, pending, verification=proof, configuration_resolved=True) == historic
        assert repo.list_by_run(tx, scope, run.run_id) == [historic]

        another_run, another_output = setup_run(tx, scope)
        another = evaluation(scope, another_run, request_key=pending.request_key)
        assert (
            repo.create(
                tx,
                another,
                verification=VerifiedReferences(scope, (another_output,)),
                configuration_resolved=True,
            )
            == another
        )


def test_conflict_and_invalid_json_rollback(database):
    scope, repo = uuid4(), EvaluationRepository()
    with database.transaction() as tx:
        run, ref = setup_run(tx, scope)
        item = evaluation(scope, run)
        proof = VerifiedReferences(scope, (ref,))
        repo.create(tx, item, verification=proof, configuration_resolved=True)

    class Stale(EvaluationRepository):
        def get_by_request_key(self, tx, scope_id, run_id, request_key):
            return None

    with pytest.raises(ConcurrentCreateConflict), database.transaction() as tx:
        Stale().create(
            tx, item.model_copy(update={"evaluation_id": uuid4()}), verification=proof, configuration_resolved=True
        )
    with database.transaction() as tx:
        assert repo.get(tx, scope, item.evaluation_id) == item
        tx.execute(
            update(evaluations)
            .where(evaluations.c.scope_id == scope, evaluations.c.evaluation_id == item.evaluation_id)
            .values(judge_model=JSON.NULL)
        )
        with pytest.raises(InvalidStoredRecord):
            repo.get(tx, scope, item.evaluation_id)


def test_external_transaction_rollback(database):
    scope, repo = uuid4(), EvaluationRepository()
    with database.transaction() as tx:
        run, ref = setup_run(tx, scope)
    item = evaluation(scope, run)
    with pytest.raises(RuntimeError, match="rollback"), database.transaction() as tx:
        repo.create(tx, item, verification=VerifiedReferences(scope, (ref,)), configuration_resolved=True)
        raise RuntimeError("rollback")
    with database.transaction() as tx:
        assert repo.get(tx, scope, item.evaluation_id) is None
