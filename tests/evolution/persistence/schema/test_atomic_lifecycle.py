# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC
from datetime import datetime
from threading import Barrier
from threading import Event
from uuid import uuid4

import pytest
from sqlalchemy import event
from sqlalchemy import update
from sqlalchemy.exc import SQLAlchemyError

from deep_researcher_agent.evolution.domain.enums import DispatchStatus
from deep_researcher_agent.evolution.domain.enums import EvaluationStatus
from deep_researcher_agent.evolution.domain.enums import ExperimentStatus
from deep_researcher_agent.evolution.domain.enums import RunStatus
from deep_researcher_agent.evolution.persistence.atomic import WriteContention
from deep_researcher_agent.evolution.persistence.atomic import atomic_create
from deep_researcher_agent.evolution.persistence.exceptions import DatabaseTransactionError
from deep_researcher_agent.evolution.persistence.repositories import CommittedRetryParent
from deep_researcher_agent.evolution.persistence.repositories import DatasetRepository
from deep_researcher_agent.evolution.persistence.repositories import EvaluationRepository
from deep_researcher_agent.evolution.persistence.repositories import ExperimentRepository
from deep_researcher_agent.evolution.persistence.repositories import IdempotencyConflict
from deep_researcher_agent.evolution.persistence.repositories import InvalidCreation
from deep_researcher_agent.evolution.persistence.repositories import InvalidTransition
from deep_researcher_agent.evolution.persistence.repositories import LifecycleRepository
from deep_researcher_agent.evolution.persistence.repositories import NotFound
from deep_researcher_agent.evolution.persistence.repositories import PlanManifestV1
from deep_researcher_agent.evolution.persistence.repositories import PlanMismatch
from deep_researcher_agent.evolution.persistence.repositories import RunRepository
from deep_researcher_agent.evolution.persistence.repositories import ScopeMismatch
from deep_researcher_agent.evolution.persistence.repositories import SeriesConflict
from deep_researcher_agent.evolution.persistence.repositories import TaskRepository
from deep_researcher_agent.evolution.persistence.repositories import VerifiedPlan
from deep_researcher_agent.evolution.persistence.repositories import VerifiedReferences
from deep_researcher_agent.evolution.persistence.repositories import VerifiedRootLink
from deep_researcher_agent.evolution.persistence.repositories import VerifiedRunEvent
from deep_researcher_agent.evolution.persistence.repositories import VersionConflict
from deep_researcher_agent.evolution.persistence.schema import runs
from deep_researcher_agent.evolution.schemas.common import ArtifactRef
from deep_researcher_agent.evolution.schemas.dataset import Dataset
from deep_researcher_agent.evolution.schemas.evaluation import Evaluation
from deep_researcher_agent.evolution.schemas.experiment import Experiment
from deep_researcher_agent.evolution.schemas.run import Run
from deep_researcher_agent.evolution.schemas.task import Task


def ref():
    return ArtifactRef(
        artifact_id=uuid4(),
        uri="artifact://bucket/item",
        immutable_version="1",
        digest="sha256:" + "a" * 64,
        media_type="application/json",
    )


def initial(scope=None):
    now = datetime.now(UTC)
    scope = scope or uuid4()
    data = Dataset(
        dataset_id=uuid4(),
        scope_id=scope,
        name="d",
        version="1",
        schema_version="1",
        source_type="JSON",
        manifest_ref=ref(),
        sample_count=1,
        status="ACTIVE",
        created_at=now,
    )
    task = Task(
        task_id=uuid4(),
        scope_id=scope,
        dataset_id=data.dataset_id,
        source_item_id="1",
        task_type="QA",
        input={"kind": "inline", "value": 1},
        created_at=now,
    )
    exp = Experiment(
        experiment_id=uuid4(),
        scope_id=scope,
        name="e",
        dataset_id=data.dataset_id,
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
    ev = Evaluation(
        evaluation_id=uuid4(),
        scope_id=scope,
        run_id=rid,
        evaluator_name="quality",
        evaluator_version="1",
        evaluator_snapshot={"config": {}},
        status="PENDING",
        request_key=uuid4(),
        created_at=now,
    )
    return data, task, exp, run, ev


def register_base(db, data, task, exp):
    with db.write_transaction() as tx:
        DatasetRepository().create(tx, data, verification=VerifiedReferences(data.scope_id, (data.manifest_ref,)))
        TaskRepository().create(tx, task)
        ExperimentRepository().create(tx, exp, configuration_resolved=True)


def plan(run, exp, artifact=None):
    manifest = PlanManifestV1.model_validate(
        {
            "schema_version": "1",
            "scope_id": str(exp.scope_id),
            "experiment_id": str(exp.experiment_id),
            "dataset_id": str(exp.dataset_id) if exp.dataset_id else None,
            "entries": [
                {
                    "run_id": str(run.run_id),
                    "request_key": str(run.request_key),
                    "task_id": str(run.task_id),
                    "series_id": str(run.series_id),
                    "attempt": run.attempt,
                    "retry_of_run_id": str(run.retry_of_run_id) if run.retry_of_run_id else None,
                    "eval_item_id": "item",
                    "rep_index": 0,
                }
            ],
        }
    )
    artifact = artifact or ref()
    content = json.dumps(
        manifest.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return VerifiedPlan.from_verified_bytes(
        exp.scope_id, artifact, content, verification=VerifiedReferences(exp.scope_id, (artifact,))
    )


def race(functions):
    gate = Barrier(len(functions))

    def run(fn):
        gate.wait(timeout=5)
        try:
            return fn()
        except Exception as exc:
            return exc

    with ThreadPoolExecutor(max_workers=len(functions)) as pool:
        return list(pool.map(run, functions))


def test_plan_lifecycle_statistics_and_late_trace(database):
    data, task, exp, run, ev = initial()
    scope, now = exp.scope_id, exp.created_at
    register_base(database, data, task, exp)
    er, rr, lr, vr = ExperimentRepository(), RunRepository(), LifecycleRepository(), EvaluationRepository()
    with database.write_transaction() as tx:
        rr.create(tx, run, expected_experiment_version=0)
    proof = plan(run, exp)
    with database.write_transaction() as tx:
        sealed = er.bind_plan(
            tx, scope, exp.experiment_id, proof.reference, 1, now, verified_plan=proof, expected_version=1
        )
        assert (sealed.status, sealed.total_run_count, sealed.stats_version) == (ExperimentStatus.RUNNING, 1, 2)
    with database.write_transaction() as tx:
        started = lr.transition_run(
            tx,
            scope,
            run.model_copy(update={"status": "RUNNING", "started_at": now}),
            expected_status=RunStatus.PENDING,
            expected_version=0,
            expected_experiment_version=2,
            evidence=VerifiedRunEvent(scope, run.run_id, RunStatus.RUNNING),
        )
    output = ref()
    verification = VerifiedReferences(scope, (output,))
    with database.write_transaction() as tx:
        success = lr.transition_run(
            tx,
            scope,
            started.model_copy(update={"status": "SUCCEEDED", "finished_at": now, "output_ref": output}),
            expected_status=RunStatus.RUNNING,
            expected_version=1,
            expected_experiment_version=3,
            evidence=VerifiedRunEvent(scope, run.run_id, RunStatus.SUCCEEDED, output_verification=verification),
        )
        assert success.version_counter == 2
    with database.write_transaction() as tx:
        completed = lr.finish_experiment(
            tx,
            scope,
            exp.experiment_id,
            expected_version=4,
            expected_status=ExperimentStatus.RUNNING,
            status=ExperimentStatus.COMPLETED,
            finished_at=now,
            verified_plan=proof,
        )
        assert completed.succeeded_run_count == 1 and completed.stats_version == 5
    with database.write_transaction() as tx:
        vr.create(tx, ev, configuration_resolved=True, verification=verification, expected_experiment_version=5)
    with database.write_transaction() as tx:
        running = lr.transition_evaluation(
            tx,
            scope,
            ev.model_copy(update={"status": "RUNNING", "started_at": now}),
            expected_status=EvaluationStatus.PENDING,
            expected_experiment_version=6,
        )
    with database.write_transaction() as tx:
        finished = lr.transition_evaluation(
            tx,
            scope,
            running.model_copy(update={"status": "SUCCEEDED", "finished_at": now, "overall_score": 0.0}),
            expected_status=EvaluationStatus.RUNNING,
            expected_experiment_version=7,
        )
        assert finished.overall_score == 0.0
        stored = er.get(tx, scope, exp.experiment_id)
        assert stored.evaluation_completed_count == 1 and stored.stats_version == 8
        assert stored.status == ExperimentStatus.COMPLETED and stored.finished_at == now
    with database.write_transaction() as tx:
        traced = lr.bind_trace_root(tx, scope, VerifiedRootLink(scope, run.run_id, "root-one"))
        assert traced.status == RunStatus.SUCCEEDED
        conflict = lr.bind_trace_root(tx, scope, VerifiedRootLink(scope, run.run_id, "root-two"))
        assert conflict.relay_root_uuid == "root-one" and conflict.trajectory.root_link_status == "CONFLICT"
        assert conflict.status == RunStatus.SUCCEEDED


def test_plan_bytes_and_scope_fail_closed(database):
    data, task, exp, run, _ = initial()
    proof = plan(run, exp)
    body = json.dumps(proof.manifest.model_dump(mode="json"), indent=2).encode()
    with pytest.raises(PlanMismatch):
        VerifiedPlan.from_verified_bytes(
            exp.scope_id, proof.reference, body, verification=VerifiedReferences(exp.scope_id, (proof.reference,))
        )
    canonical = json.dumps(
        proof.manifest.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    with pytest.raises(ScopeMismatch):
        other = uuid4()
        VerifiedPlan.from_verified_bytes(
            other, proof.reference, canonical, verification=VerifiedReferences(other, (proof.reference,))
        )
    register_base(database, data, task, exp)
    rid = uuid4()
    standalone = Run.model_validate(
        run.model_dump(mode="python")
        | {"run_id": rid, "series_id": rid, "experiment_id": None, "trajectory": {"run_id": rid}}
    )
    with database.write_transaction() as tx:
        RunRepository().create_standalone(tx, standalone)
    with database.transaction() as tx:
        other = uuid4()
        proposed = standalone.model_copy(
            update={"scope_id": other, "status": "RUNNING", "started_at": standalone.created_at}
        )
        with pytest.raises(NotFound):
            LifecycleRepository().transition_run(
                tx,
                other,
                proposed,
                expected_status=RunStatus.PENDING,
                expected_version=0,
                evidence=VerifiedRunEvent(other, rid, RunStatus.RUNNING),
            )
        with pytest.raises(ScopeMismatch):
            LifecycleRepository().transition_run(
                tx,
                exp.scope_id,
                proposed,
                expected_status=RunStatus.PENDING,
                expected_version=0,
                evidence=VerifiedRunEvent(other, rid, RunStatus.RUNNING),
            )


def test_bad_plan_or_dataset_rolls_back_even_when_caught(database):
    data, task, exp, run, _ = initial()
    register_base(database, data, task, exp)
    rr, er = RunRepository(), ExperimentRepository()
    foreign = run.model_copy(update={"task_id": uuid4()})
    wrong = task.model_copy(
        update={"task_id": foreign.task_id, "dataset_id": None, "source_item_id": None, "request_key": uuid4()}
    )
    with database.write_transaction() as tx:
        TaskRepository().create(tx, wrong)
    with pytest.raises(DatabaseTransactionError, match="rollback-only"), database.write_transaction() as tx:
        with pytest.raises(InvalidCreation):
            rr.create(tx, foreign, expected_experiment_version=0)
    with database.write_transaction() as tx:
        assert er.get(tx, exp.scope_id, exp.experiment_id).stats_version == 0
        rr.create(tx, run, expected_experiment_version=0)
    different = run.model_copy(update={"task_id": wrong.task_id})
    proof = plan(different, exp)
    with pytest.raises(PlanMismatch), database.write_transaction() as tx:
        er.bind_plan(
            tx,
            exp.scope_id,
            exp.experiment_id,
            proof.reference,
            1,
            exp.created_at,
            verified_plan=proof,
            expected_version=1,
        )
    with database.transaction() as tx:
        assert er.get(tx, exp.scope_id, exp.experiment_id).stats_version == 1
        assert er.get(tx, exp.scope_id, exp.experiment_id).status == ExperimentStatus.DRAFT


def test_plan_vs_run_race_preserves_registered_set(database):
    data, task, exp, first, _ = initial()
    register_base(database, data, task, exp)
    rr, er = RunRepository(), ExperimentRepository()
    with database.write_transaction() as tx:
        rr.create(tx, first, expected_experiment_version=0)
    rid = uuid4()
    second = Run.model_validate(
        first.model_dump(mode="python")
        | {"run_id": rid, "series_id": rid, "request_key": uuid4(), "trajectory": {"run_id": rid}}
    )
    verified = plan(first, exp)

    def seal():
        with database.write_transaction() as tx:
            return er.bind_plan(
                tx,
                exp.scope_id,
                exp.experiment_id,
                verified.reference,
                1,
                exp.created_at,
                verified_plan=verified,
                expected_version=1,
            )

    def add():
        with database.write_transaction() as tx:
            return rr.create(tx, second, expected_experiment_version=1)

    results = race((seal, add))
    assert sum(not isinstance(result, Exception) for result in results) == 1
    assert any(isinstance(result, VersionConflict) for result in results)
    with database.transaction() as tx:
        current = er.get(tx, exp.scope_id, exp.experiment_id)
        records = rr.list_by_experiment(tx, exp.scope_id, exp.experiment_id)
        assert len(records) == current.total_run_count
        assert (current.status == ExperimentStatus.RUNNING and len(records) == 1) or (
            current.status == ExperimentStatus.DRAFT and len(records) == 2
        )


def test_atomic_same_key_and_conflict_across_five_entities(database):
    data, task, exp, run, ev = initial()
    scope = exp.scope_id
    dp = VerifiedReferences(scope, (data.manifest_ref,))
    steps = [
        (
            lambda tx: DatasetRepository().create(tx, data, verification=dp),
            lambda tx: DatasetRepository().create(tx, data.model_copy(update={"sample_count": 2}), verification=dp),
        ),
        (
            lambda tx: TaskRepository().create(tx, task),
            lambda tx: TaskRepository().create(tx, task.model_copy(update={"input": {"kind": "inline", "value": 2}})),
        ),
        (
            lambda tx: ExperimentRepository().create(tx, exp, configuration_resolved=True),
            lambda tx: ExperimentRepository().create(
                tx, exp.model_copy(update={"name": "different"}), configuration_resolved=True
            ),
        ),
        (
            lambda tx: RunRepository().create(tx, run, expected_experiment_version=0),
            lambda tx: RunRepository().create(
                tx,
                run.model_copy(
                    update={
                        "execution_mode": "ASYNC_JOB",
                        "dispatch_status": "PENDING",
                        "dispatch_updated_at": run.created_at,
                    }
                ),
                expected_experiment_version=0,
            ),
        ),
    ]
    for create, different in steps:
        result = race((lambda: atomic_create(database, create), lambda: atomic_create(database, create)))
        assert not any(isinstance(value, Exception) for value in result), result
        assert result[0] == result[1]
        with pytest.raises(IdempotencyConflict):
            atomic_create(database, different)
    out = ref()
    with database.write_transaction() as tx:
        tx.execute(
            update(runs)
            .where(runs.c.scope_id == scope, runs.c.run_id == run.run_id)
            .values(
                status="SUCCEEDED",
                started_at=run.created_at,
                finished_at=run.created_at,
                output_ref=out.model_dump(mode="json"),
            )
        )
    proof = VerifiedReferences(scope, (out,))

    def create_ev(tx):
        return EvaluationRepository().create(
            tx, ev, verification=proof, configuration_resolved=True, expected_experiment_version=1
        )

    result = race((lambda: atomic_create(database, create_ev), lambda: atomic_create(database, create_ev)))
    assert not any(isinstance(value, Exception) for value in result), result
    assert result[0] == result[1]
    with pytest.raises(IdempotencyConflict):
        atomic_create(
            database,
            lambda tx: EvaluationRepository().create(
                tx,
                ev.model_copy(update={"evaluator_version": "2"}),
                verification=proof,
                configuration_resolved=True,
                expected_experiment_version=1,
            ),
        )
    with database.transaction() as tx:
        assert len(RunRepository().list_by_experiment(tx, scope, exp.experiment_id)) == 1
        assert len(EvaluationRepository().list_by_run(tx, scope, run.run_id)) == 1


def test_two_seals_conflict_and_recompute_cas(database):
    data, task, exp, run, _ = initial()
    register_base(database, data, task, exp)
    with database.write_transaction() as tx:
        RunRepository().create(tx, run, expected_experiment_version=0)
    a, b = plan(run, exp), plan(run, exp)

    def seal(proof):
        with database.write_transaction() as tx:
            return ExperimentRepository().bind_plan(
                tx,
                exp.scope_id,
                exp.experiment_id,
                proof.reference,
                1,
                exp.created_at,
                verified_plan=proof,
                expected_version=1,
            )

    result = race((lambda: seal(a), lambda: seal(b)))
    assert sum(not isinstance(value, Exception) for value in result) == 1
    assert any(isinstance(value, (InvalidTransition, VersionConflict)) for value in result)

    def recalc():
        with database.write_transaction() as tx:
            return LifecycleRepository().recompute_experiment(tx, exp.scope_id, exp.experiment_id, expected_version=2)

    result = race((recalc, recalc))
    assert sum(not isinstance(value, Exception) for value in result) == 1
    assert any(isinstance(value, VersionConflict) for value in result)
    with database.transaction() as tx:
        item = ExperimentRepository().get(tx, exp.scope_id, exp.experiment_id)
        assert item.total_run_count == 1 and item.stats_version == 3
        assert item.plan_manifest_ref in (a.reference, b.reference)


def test_commit_error_is_not_automatically_retried(database):
    data, _, _, _, _ = initial()
    proof = VerifiedReferences(data.scope_id, (data.manifest_ref,))
    calls = []

    def register(tx):
        calls.append(1)
        return DatasetRepository().create(tx, data, verification=proof)

    def fail_commit(_connection):
        raise SQLAlchemyError("synthetic commit failure")

    event.listen(database._engine, "commit", fail_commit, once=True)
    with pytest.raises(DatabaseTransactionError):
        atomic_create(database, register)
    assert len(calls) == 1
    with database.transaction() as tx:
        assert DatasetRepository().get(tx, data.scope_id, data.dataset_id) is None


def test_sqlite_busy_bounded_and_recovery(database):
    if database.dialect_name != "sqlite":
        pytest.skip("SQLite busy classification")
    data, _, _, _, _ = initial()
    proof = VerifiedReferences(data.scope_id, (data.manifest_ref,))
    with database._engine.connect() as first, database._engine.connect() as second:
        first.exec_driver_sql("PRAGMA busy_timeout=20")
        second.exec_driver_sql("PRAGMA busy_timeout=20")
    ready, release = Event(), Event()

    def holder():
        with database.write_transaction():
            ready.set()
            assert release.wait(5)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(holder)
        assert ready.wait(5)
        try:
            with pytest.raises(WriteContention):
                atomic_create(database, lambda tx: DatasetRepository().create(tx, data, verification=proof))
        finally:
            release.set()
            future.result(timeout=5)
    assert atomic_create(database, lambda tx: DatasetRepository().create(tx, data, verification=proof)) == data


def test_concurrent_experiment_stats_and_mixed_terminal_counts(database):
    data, task, exp, first, _ = initial()
    register_base(database, data, task, exp)
    records = [first]
    for _ in range(3):
        rid = uuid4()
        records.append(
            Run.model_validate(
                first.model_dump(mode="python")
                | {
                    "run_id": rid,
                    "series_id": rid,
                    "request_key": uuid4(),
                    "trajectory": {"run_id": rid},
                }
            )
        )
    rr, er, life, scope = RunRepository(), ExperimentRepository(), LifecycleRepository(), exp.scope_id
    for version, run in enumerate(records):
        with database.write_transaction() as tx:
            rr.create(tx, run, expected_experiment_version=version)
    entries = [
        {
            "run_id": str(run.run_id),
            "request_key": str(run.request_key),
            "task_id": str(run.task_id),
            "series_id": str(run.series_id),
            "attempt": 1,
            "retry_of_run_id": None,
            "eval_item_id": str(i),
            "rep_index": i,
        }
        for i, run in enumerate(records)
    ]
    entries.sort(key=lambda item: item["run_id"])
    manifest = PlanManifestV1.model_validate(
        {
            "schema_version": "1",
            "scope_id": str(scope),
            "experiment_id": str(exp.experiment_id),
            "dataset_id": str(data.dataset_id),
            "entries": entries,
        }
    )
    artifact = ref()
    content = json.dumps(
        manifest.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    verified = VerifiedPlan.from_verified_bytes(
        scope, artifact, content, verification=VerifiedReferences(scope, (artifact,))
    )
    with database.write_transaction() as tx:
        er.bind_plan(
            tx, scope, exp.experiment_id, artifact, 4, exp.created_at, verified_plan=verified, expected_version=4
        )
    statuses = (RunStatus.RUNNING, RunStatus.FAILED, RunStatus.CANCELLED, RunStatus.TIMED_OUT)

    def move(index, version):
        run, status = records[index], statuses[index]
        values = {"status": status}
        if status == RunStatus.RUNNING:
            values["started_at"] = exp.created_at
        else:
            values["finished_at"] = exp.created_at
            if status in (RunStatus.FAILED, RunStatus.TIMED_OUT):
                values["error_type"] = "error"
        with database.write_transaction() as tx:
            return life.transition_run(
                tx,
                scope,
                run.model_copy(update=values),
                expected_status=RunStatus.PENDING,
                expected_version=0,
                expected_experiment_version=version,
                evidence=VerifiedRunEvent(scope, run.run_id, status),
            )

    outcomes = race(tuple(lambda index=i: move(index, 5) for i in range(4)))
    assert sum(not isinstance(value, Exception) for value in outcomes) == 1, outcomes
    assert all(not isinstance(value, Exception) or isinstance(value, VersionConflict) for value in outcomes)
    for index, result in enumerate(outcomes):
        if isinstance(result, Exception):
            with database.transaction() as tx:
                version = er.get(tx, scope, exp.experiment_id).stats_version
            move(index, version)
    with database.transaction() as tx:
        current = er.get(tx, scope, exp.experiment_id)
        running = rr.get(tx, scope, first.run_id)
        assert (
            current.total_run_count,
            current.failed_run_count,
            current.cancelled_run_count,
            current.timed_out_run_count,
        ) == (4, 1, 1, 1)
    output = ref()
    with database.write_transaction() as tx:
        life.transition_run(
            tx,
            scope,
            running.model_copy(update={"status": "SUCCEEDED", "finished_at": exp.created_at, "output_ref": output}),
            expected_status=RunStatus.RUNNING,
            expected_version=1,
            expected_experiment_version=current.stats_version,
            evidence=VerifiedRunEvent(
                scope, first.run_id, RunStatus.SUCCEEDED, output_verification=VerifiedReferences(scope, (output,))
            ),
        )
    with database.transaction() as tx:
        current = er.get(tx, scope, exp.experiment_id)
        assert (
            current.succeeded_run_count,
            current.failed_run_count,
            current.cancelled_run_count,
            current.timed_out_run_count,
        ) == (1, 1, 1, 1)
    with database.write_transaction() as tx:
        done = life.finish_experiment(
            tx,
            scope,
            exp.experiment_id,
            expected_version=current.stats_version,
            expected_status=ExperimentStatus.RUNNING,
            status=ExperimentStatus.COMPLETED,
            finished_at=exp.created_at,
            verified_plan=verified,
        )
        assert done.status == ExperimentStatus.COMPLETED


def test_async_success_requires_committed_job_output(database):
    data, task, exp, base, _ = initial()
    register_base(database, data, task, exp)
    rid = uuid4()
    run = Run.model_validate(
        base.model_dump(mode="python")
        | {
            "run_id": rid,
            "series_id": rid,
            "experiment_id": None,
            "trajectory": {"run_id": rid},
            "execution_mode": "ASYNC_JOB",
            "dispatch_status": "PENDING",
            "dispatch_updated_at": base.created_at,
        }
    )
    life, scope, now = LifecycleRepository(), exp.scope_id, exp.created_at
    with database.write_transaction() as tx:
        RunRepository().create_standalone(tx, run)
        dispatched = life.record_dispatch(
            tx,
            scope,
            rid,
            expected_version=0,
            status=DispatchStatus.ENQUEUED,
            observed_at=now,
            job_system="jobstore",
            job_id="job",
        )
    with database.write_transaction() as tx:
        started = life.transition_run(
            tx,
            scope,
            dispatched.model_copy(update={"status": "RUNNING", "started_at": now}),
            expected_status=RunStatus.PENDING,
            expected_version=1,
            evidence=VerifiedRunEvent(scope, rid, RunStatus.RUNNING, "jobstore", "job"),
        )
    output = ref()
    successful = started.model_copy(update={"status": "SUCCEEDED", "finished_at": now, "output_ref": output})
    proof = VerifiedReferences(scope, (output,))
    with database.write_transaction() as tx:
        with pytest.raises(InvalidTransition):
            life.transition_run(
                tx,
                scope,
                successful,
                expected_status=RunStatus.RUNNING,
                expected_version=2,
                evidence=VerifiedRunEvent(
                    scope, rid, RunStatus.SUCCEEDED, "jobstore", "job", output_verification=proof
                ),
            )
        assert RunRepository().get(tx, scope, rid).status == RunStatus.RUNNING
    with database.write_transaction() as tx:
        done = life.transition_run(
            tx,
            scope,
            successful,
            expected_status=RunStatus.RUNNING,
            expected_version=2,
            evidence=VerifiedRunEvent(
                scope,
                rid,
                RunStatus.SUCCEEDED,
                "jobstore",
                "job",
                committed_job_output=output,
                output_verification=proof,
            ),
        )
        assert done.status == RunStatus.SUCCEEDED
    with database.write_transaction() as tx:
        replay = life.transition_run(
            tx,
            scope,
            successful,
            expected_status=RunStatus.RUNNING,
            expected_version=2,
            evidence=VerifiedRunEvent(
                scope,
                rid,
                RunStatus.SUCCEEDED,
                "jobstore",
                "job",
                committed_job_output=output,
                output_verification=proof,
            ),
        )
        assert replay.version_counter == done.version_counter


def test_concurrent_retry_cannot_fork(database):
    data, task, exp, base, _ = initial()
    register_base(database, data, task, exp)
    rid = uuid4()
    parent = Run.model_validate(
        base.model_dump(mode="python")
        | {"run_id": rid, "series_id": rid, "experiment_id": None, "trajectory": {"run_id": rid}}
    )
    with database.write_transaction() as tx:
        RunRepository().create_standalone(tx, parent)
        tx.execute(
            update(runs)
            .where(runs.c.scope_id == exp.scope_id, runs.c.run_id == rid)
            .values(status="FAILED", finished_at=base.created_at, error_type="failed")
        )
    with database.transaction() as tx:
        parent = RunRepository().get(tx, exp.scope_id, rid)

    def child():
        new_id = uuid4()
        return Run.model_validate(
            parent.model_dump(mode="python")
            | {
                "run_id": new_id,
                "request_key": uuid4(),
                "retry_of_run_id": rid,
                "attempt": 2,
                "status": "PENDING",
                "finished_at": None,
                "error_type": None,
                "trajectory": {"run_id": new_id},
            }
        )

    first, second = child(), child()

    def create(item):
        return atomic_create(
            database,
            lambda tx: RunRepository().create_standalone(tx, item, committed_parent=CommittedRetryParent(parent)),
        )

    result = race((lambda: create(first), lambda: create(second)))
    assert sum(not isinstance(value, Exception) for value in result) == 1, result
    assert any(isinstance(value, SeriesConflict) for value in result), result
    with database.transaction() as tx:
        assert len(RunRepository().get_retry_chain(tx, exp.scope_id, rid)) == 2
        assert RunRepository().get(tx, exp.scope_id, rid) == parent


def test_run_cas_concurrent_and_scope_isolation(database):
    data, task, exp, run, _ = initial()
    register_base(database, data, task, exp)
    standalone_id = uuid4()
    standalone = Run.model_validate(
        run.model_dump(mode="python")
        | {
            "run_id": standalone_id,
            "series_id": standalone_id,
            "experiment_id": None,
            "trajectory": {"run_id": standalone_id},
        }
    )
    with database.write_transaction() as tx:
        RunRepository().create_standalone(tx, standalone)
    now = run.created_at

    def start():
        with database.write_transaction() as tx:
            return LifecycleRepository().transition_run(
                tx,
                exp.scope_id,
                standalone.model_copy(update={"status": "RUNNING", "started_at": now}),
                expected_status=RunStatus.PENDING,
                expected_version=0,
                evidence=VerifiedRunEvent(exp.scope_id, standalone_id, RunStatus.RUNNING),
            )

    results = race((start, start))
    assert any(not isinstance(x, Exception) for x in results), results
    assert all(not isinstance(x, Exception) or isinstance(x, VersionConflict) for x in results), results
    with database.transaction() as tx:
        assert RunRepository().get(tx, exp.scope_id, standalone_id).version_counter == 1
        assert RunRepository().get(tx, uuid4(), standalone_id) is None

    def fail(error):
        with database.write_transaction() as tx:
            return LifecycleRepository().transition_run(
                tx,
                exp.scope_id,
                standalone.model_copy(
                    update={"status": "FAILED", "started_at": now, "finished_at": now, "error_type": error}
                ),
                expected_status=RunStatus.RUNNING,
                expected_version=1,
                evidence=VerifiedRunEvent(exp.scope_id, standalone_id, RunStatus.FAILED),
            )

    outcomes = race((lambda: fail("one"), lambda: fail("two")))
    assert sum(not isinstance(result, Exception) for result in outcomes) == 1
    assert any(isinstance(result, (VersionConflict, InvalidTransition)) for result in outcomes)
    with database.transaction() as tx:
        current = RunRepository().get(tx, exp.scope_id, standalone_id)
        assert current.status == RunStatus.FAILED and current.version_counter == 2
