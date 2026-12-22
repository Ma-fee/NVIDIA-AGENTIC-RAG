# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from datetime import UTC
from datetime import datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError
from sqlalchemy import JSON
from sqlalchemy import insert
from sqlalchemy import update
from sqlalchemy.exc import IntegrityError

from deep_researcher_agent.evolution.persistence.repositories import CommittedRetryParent
from deep_researcher_agent.evolution.persistence.repositories import ConcurrentCreateConflict
from deep_researcher_agent.evolution.persistence.repositories import ConfigurationVerificationRequired
from deep_researcher_agent.evolution.persistence.repositories import DatasetRepository
from deep_researcher_agent.evolution.persistence.repositories import ExperimentRepository
from deep_researcher_agent.evolution.persistence.repositories import IdempotencyConflict
from deep_researcher_agent.evolution.persistence.repositories import InvalidCreation
from deep_researcher_agent.evolution.persistence.repositories import InvalidRetry
from deep_researcher_agent.evolution.persistence.repositories import InvalidStoredRecord
from deep_researcher_agent.evolution.persistence.repositories import OperationDeferred
from deep_researcher_agent.evolution.persistence.repositories import ReferenceVerificationRequired
from deep_researcher_agent.evolution.persistence.repositories import RunRepository
from deep_researcher_agent.evolution.persistence.repositories import SeriesConflict
from deep_researcher_agent.evolution.persistence.repositories import TaskNotFound
from deep_researcher_agent.evolution.persistence.repositories import TaskRepository
from deep_researcher_agent.evolution.persistence.repositories import VerifiedReferences
from deep_researcher_agent.evolution.persistence.repositories.mapping import run_to_columns
from deep_researcher_agent.evolution.persistence.schema import datasets
from deep_researcher_agent.evolution.persistence.schema import experiments
from deep_researcher_agent.evolution.persistence.schema import runs
from deep_researcher_agent.evolution.schemas.common import ArtifactRef
from deep_researcher_agent.evolution.schemas.dataset import Dataset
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


def make_dataset(scope):
    return Dataset(
        dataset_id=uuid4(),
        scope_id=scope,
        name="d",
        version="1",
        schema_version="1",
        source_type="JSON",
        manifest_ref=artifact(),
        sample_count=1,
        status="ACTIVE",
        created_at=datetime.now(UTC),
    )


def make_task(scope, dataset=None):
    return Task(
        task_id=uuid4(),
        scope_id=scope,
        dataset_id=dataset.dataset_id if dataset else None,
        source_item_id="item" if dataset else None,
        request_key=None if dataset else uuid4(),
        task_type="QA",
        input={"kind": "inline", "value": None},
        created_at=datetime.now(UTC),
    )


def make_experiment(scope, dataset=None, **updates):
    data = dict(
        experiment_id=uuid4(),
        scope_id=scope,
        name="exp",
        dataset_id=dataset.dataset_id if dataset else None,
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
    return Experiment.model_validate(data | updates)


def make_run(scope, task, **updates):
    run_id = uuid4()
    data = dict(
        run_id=run_id,
        scope_id=scope,
        task_id=task.task_id,
        experiment_id=None,
        series_id=run_id,
        attempt=1,
        request_key=uuid4(),
        execution_mode="SYNC",
        status="PENDING",
        version_counter=0,
        created_at=datetime.now(UTC),
        trajectory={"run_id": run_id},
    )
    data.update(updates)
    data["trajectory"] = {"run_id": data["run_id"]}
    return Run.model_validate(data)


def insert_task(tx, scope, dataset=None):
    task = make_task(scope, dataset)
    TaskRepository().create(tx, task)
    return task


def set_failed(tx, run):
    tx.execute(
        update(runs)
        .where(runs.c.scope_id == run.scope_id, runs.c.run_id == run.run_id)
        .values(status="FAILED", error_type="error", finished_at=run.created_at)
    )


def test_experiment_roundtrip_scope_idempotency(database):
    scope, ref = uuid4(), artifact()
    item = make_experiment(
        scope,
        prompt_snapshot={"entries": [{"role": "planner", "source_id": "p", "artifact_ref": ref}]},
        tool_snapshot={"names": [], "versions_by_name": {}, "config": {"flag": None}},
    )
    repo = ExperimentRepository()
    proof = VerifiedReferences(scope, (ref,))
    with database.transaction() as tx:
        with pytest.raises(ConfigurationVerificationRequired):
            repo.create(tx, item, verification=proof)
        with pytest.raises(ReferenceVerificationRequired):
            repo.create(tx, item, configuration_resolved=True)
        assert repo.create(tx, item, verification=proof, configuration_resolved=True) == item
        assert repo.get(tx, scope, item.experiment_id) == item
        assert repo.get(tx, uuid4(), item.experiment_id) is None
        assert repo.get_by_request_key(tx, scope, item.request_key) == item
        assert repo.get_by_request_key(tx, uuid4(), item.request_key) is None
        assert repo.list_by_scope(tx, scope) == [item]
        assert repo.list_by_scope(tx, uuid4()) == []
        assert repo.get_plan(tx, scope, item.experiment_id) is None
        assert (
            repo.create(
                tx, item.model_copy(update={"experiment_id": uuid4()}), verification=proof, configuration_resolved=True
            )
            == item
        )
        with pytest.raises(IdempotencyConflict):
            repo.create(tx, item.model_copy(update={"name": "other"}), verification=proof, configuration_resolved=True)
        with pytest.raises(IdempotencyConflict):
            repo.create(
                tx,
                item.model_copy(update={"tool_snapshot": {"names": [], "versions_by_name": {}, "config": {"flag": 1}}}),
                verification=proof,
                configuration_resolved=True,
            )
        with pytest.raises(OperationDeferred):
            repo.bind_plan(tx, scope, item.experiment_id, ref, 1, item.created_at, verification=proof)
        assert repo.get(tx, scope, item.experiment_id) == item


def test_retired_dataset_new_experiment_rejected_and_existing_readable(database):
    scope = uuid4()
    dataset = make_dataset(scope)
    repo = ExperimentRepository()
    item = make_experiment(scope, dataset)
    with database.transaction() as tx:
        DatasetRepository().create(tx, dataset, verification=VerifiedReferences(scope, (dataset.manifest_ref,)))
        repo.create(tx, item, configuration_resolved=True)
        tx.execute(
            update(datasets)
            .where(datasets.c.dataset_id == dataset.dataset_id)
            .values(status="RETIRED", retired_at=dataset.created_at)
        )
        assert repo.get(tx, scope, item.experiment_id) == item
        assert repo.create(tx, item, configuration_resolved=True) == item
        with pytest.raises(InvalidCreation):
            repo.create(tx, make_experiment(scope, dataset), configuration_resolved=True)


def test_active_dataset_is_rechecked_at_insert(database, monkeypatch):
    scope = uuid4()
    dataset = make_dataset(scope)
    item = make_experiment(scope, dataset)
    with database.transaction() as tx:
        DatasetRepository().create(tx, dataset, verification=VerifiedReferences(scope, (dataset.manifest_ref,)))

    class RetiringDatasetRepository(DatasetRepository):
        def get(self, tx, scope_id, dataset_id):
            result = super().get(tx, scope_id, dataset_id)
            tx.execute(
                update(datasets)
                .where(datasets.c.scope_id == scope_id, datasets.c.dataset_id == dataset_id)
                .values(status="RETIRED", retired_at=dataset.created_at)
            )
            return result

    monkeypatch.setattr(
        "deep_researcher_agent.evolution.persistence.repositories.experiments.DatasetRepository",
        RetiringDatasetRepository,
    )
    with pytest.raises(InvalidCreation), database.transaction() as tx:
        ExperimentRepository().create(tx, item, configuration_resolved=True)
    with database.transaction() as tx:
        assert ExperimentRepository().get(tx, scope, item.experiment_id) is None
        assert DatasetRepository().get(tx, scope, dataset.dataset_id).status == "ACTIVE"


def test_experiment_create_rejects_non_draft_and_plan(database):
    scope, repo, ref = uuid4(), ExperimentRepository(), artifact()
    draft = make_experiment(scope)
    now = draft.created_at
    plan = {"plan_manifest_ref": ref, "planned_run_count": 1, "plan_closed_at": now, "started_at": now}
    with database.transaction() as tx:
        with pytest.raises(ValidationError):
            repo.create(tx, draft.model_copy(update=plan), configuration_resolved=True)
        running = draft.model_copy(update=plan | {"status": "RUNNING"})
        with pytest.raises(InvalidCreation):
            repo.create(tx, running, configuration_resolved=True, verification=VerifiedReferences(scope, (ref,)))
        assert repo.list_by_scope(tx, scope) == []


def test_running_without_plan_rejected_by_database(database):
    scope, repo = uuid4(), ExperimentRepository()
    item = make_experiment(scope)
    with database.transaction() as tx:
        repo.create(tx, item, configuration_resolved=True)
    with pytest.raises(IntegrityError), database.transaction() as tx:
        tx.execute(
            update(experiments)
            .where(experiments.c.scope_id == scope, experiments.c.experiment_id == item.experiment_id)
            .values(status="RUNNING", started_at=item.created_at)
        )
    with database.transaction() as tx:
        assert repo.get(tx, scope, item.experiment_id).status == "DRAFT"


def test_historical_plan_read_and_seal_deferred(database):
    scope, repo, ref = uuid4(), ExperimentRepository(), artifact()
    item = make_experiment(scope)
    with database.transaction() as tx:
        repo.create(tx, item, configuration_resolved=True)
        tx.execute(
            update(experiments)
            .where(experiments.c.experiment_id == item.experiment_id)
            .values(
                status="RUNNING",
                started_at=item.created_at,
                plan_closed_at=item.created_at,
                plan_manifest_ref=ref.model_dump(mode="json"),
                planned_run_count=1,
            )
        )
        plan = repo.get_plan(tx, scope, item.experiment_id)
        assert plan.manifest_ref == ref and plan.planned_run_count == 1
        assert repo.get_plan(tx, uuid4(), item.experiment_id) is None
        with pytest.raises(OperationDeferred):
            repo.bind_plan(
                tx, scope, item.experiment_id, ref, 1, item.created_at, verification=VerifiedReferences(scope, (ref,))
            )


def test_run_creation_scope_idempotency_and_deferred_experiment(database):
    scope, rr = uuid4(), RunRepository()
    with database.transaction() as tx:
        task = insert_task(tx, scope)
        item = make_run(scope, task)
        assert rr.create_standalone(tx, item) == item
        assert rr.get(tx, scope, item.run_id) == item
        assert rr.get(tx, uuid4(), item.run_id) is None
        assert rr.get_by_request_key(tx, scope, item.request_key) == item
        assert rr.get_by_request_key(tx, uuid4(), item.request_key) is None
        assert rr.list_by_task(tx, scope, task.task_id) == [item]
        assert rr.list_by_task(tx, uuid4(), task.task_id) == []
        assert rr.list_by_series(tx, scope, item.series_id) == [item]
        assert rr.list_by_series(tx, uuid4(), item.series_id) == []
        assert rr.get_retry_chain(tx, scope, item.series_id) == [item]
        assert rr.get_latest_attempt(tx, scope, item.series_id) == item
        replay = item.model_copy(update={"run_id": uuid4(), "series_id": uuid4()})
        # A new candidate must still obey Run's own identity validation.
        new_id = uuid4()
        replay = item.model_copy(update={"run_id": new_id, "series_id": new_id, "trajectory": {"run_id": new_id}})
        assert rr.create(tx, replay) == item
        with pytest.raises(IdempotencyConflict):
            rr.create(
                tx,
                item.model_copy(
                    update={
                        "execution_mode": "ASYNC_JOB",
                        "dispatch_status": "PENDING",
                        "dispatch_updated_at": item.created_at,
                    }
                ),
            )
        with pytest.raises(TaskNotFound):
            rr.create(tx, make_run(scope, make_task(scope)))
        for dataset in (None, make_dataset(scope)):
            exp = make_experiment(scope, dataset)
            linked = make_run(scope, task, experiment_id=exp.experiment_id)
            with pytest.raises(OperationDeferred):
                rr.create_standalone(tx, linked)
            with pytest.raises(OperationDeferred):
                rr.create(tx, linked)
        assert rr.list_by_experiment(tx, scope, uuid4()) == []


def test_async_initial_state_and_observed_fields_rejected(database):
    scope, repo = uuid4(), RunRepository()
    with database.transaction() as tx:
        task = insert_task(tx, scope)
        now = datetime.now(UTC)
        record = make_run(scope, task, execution_mode="ASYNC_JOB", dispatch_status="PENDING", dispatch_updated_at=now)
        assert repo.create(tx, record) == record
        assert repo.get(tx, scope, record.run_id) == record
        invalid = make_run(scope, task).model_copy(update={"version_counter": 1})
        with pytest.raises(InvalidCreation):
            repo.create(tx, invalid)


def test_historical_run_mapping_and_experiment_listing(database):
    scope, er, rr = uuid4(), ExperimentRepository(), RunRepository()
    item = make_experiment(scope)
    with database.transaction() as tx:
        task = insert_task(tx, scope)
        er.create(tx, item, configuration_resolved=True)
        now = datetime.now(UTC)
        raw = make_run(scope, task, experiment_id=item.experiment_id)
        tx.execute(
            insert(runs).values(**run_to_columns(raw))
        )  # Synthetic historical row; repository creation is deferred.
        tx.execute(
            update(runs)
            .where(runs.c.run_id == raw.run_id)
            .values(
                relay_root_uuid="root",
                root_link_status="LINKED",
                event_completeness="PARTIAL",
                trace_id="trace",
                trace_format="OTLP",
                trace_uri="trace://sink/record",
                event_count=0,
                trace_started_at=now,
                effective_snapshot={"captured_at": now.isoformat(), "differences": []},
            )
        )
        result = rr.get(tx, scope, raw.run_id)
        assert result.trajectory.trace_id == "trace"
        assert result.trajectory.relay_root_uuid == "root"
        assert result.trajectory.event_count == 0
        assert result.effective_snapshot.captured_at == now
        assert rr.list_by_experiment(tx, scope, item.experiment_id) == [result]
        assert rr.list_by_experiment(tx, uuid4(), item.experiment_id) == []
        assert rr.create(tx, raw) == result  # Existing-key replay does not create an Experiment Run.


def test_run_reference_verification(database):
    scope, rr, ref = uuid4(), RunRepository(), artifact()
    with database.transaction() as tx:
        task = insert_task(tx, scope)
        item = make_run(scope, task, input_ref=ref)
        with pytest.raises(ReferenceVerificationRequired):
            rr.create(tx, item)
        proof = VerifiedReferences(scope, (ref,))
        assert rr.create(tx, item, verification=proof) == item
        assert rr.create(tx, item, verification=proof) == item
        with pytest.raises(ReferenceVerificationRequired):
            rr.create(tx, item, verification=VerifiedReferences(uuid4(), (ref,)))


def test_retry_chain_requires_committed_terminal_parent(database):
    scope, rr = uuid4(), RunRepository()
    with database.transaction() as tx:
        task = insert_task(tx, scope)
        parent = rr.create(tx, make_run(scope, task))

    def child_of(parent):
        return make_run(
            scope, task, series_id=parent.series_id, retry_of_run_id=parent.run_id, attempt=parent.attempt + 1
        )

    with database.transaction() as tx:
        child = child_of(parent)
        with pytest.raises(InvalidRetry):
            rr.create(tx, child, committed_parent=CommittedRetryParent(parent))
        with pytest.raises(InvalidRetry):
            rr.create(tx, child)
        set_failed(tx, parent)
    with database.transaction() as tx:
        parent = rr.get(tx, scope, parent.run_id)
    with database.transaction() as tx:
        child = rr.create(tx, child_of(parent), committed_parent=CommittedRetryParent(parent))
        with pytest.raises(SeriesConflict):
            rr.create(tx, child_of(parent), committed_parent=CommittedRetryParent(parent))
        assert [r.attempt for r in rr.get_retry_chain(tx, scope, parent.series_id)] == [1, 2]
        assert rr.get_latest_attempt(tx, scope, parent.series_id) == child
        assert rr.get_retry_chain(tx, uuid4(), parent.series_id) == []

    class StaleSeries(RunRepository):
        def get_latest_attempt(self, tx, scope_id, series_id):
            return parent

    with pytest.raises(SeriesConflict), database.transaction() as tx:
        StaleSeries().create(tx, child_of(parent), committed_parent=CommittedRetryParent(parent))
    with database.transaction() as tx:
        set_failed(tx, child)
    with database.transaction() as tx:
        child = rr.get(tx, scope, child.run_id)
    with database.transaction() as tx:
        grandchild = rr.create(tx, child_of(child), committed_parent=CommittedRetryParent(child))
        assert [r.run_id for r in rr.get_retry_chain(tx, scope, parent.series_id)] == [
            parent.run_id,
            child.run_id,
            grandchild.run_id,
        ]
        # Even a historically corrupted cycle introduced outside the Repository is rejected.
        tx.execute(
            update(runs)
            .where(runs.c.scope_id == scope, runs.c.run_id == child.run_id)
            .values(retry_of_run_id=grandchild.run_id)
        )
        with pytest.raises(InvalidStoredRecord):
            rr.get_retry_chain(tx, scope, parent.series_id)


@pytest.mark.parametrize(
    "status,allowed",
    [
        ("PENDING", False),
        ("RUNNING", False),
        ("SUCCEEDED", False),
        ("FAILED", True),
        ("TIMED_OUT", True),
        ("CANCELLED", True),
    ],
)
def test_retry_parent_statuses(database, status, allowed):
    scope, repo = uuid4(), RunRepository()
    with database.transaction() as tx:
        task = insert_task(tx, scope)
        original = repo.create(tx, make_run(scope, task))
        values = {"status": status}
        if status in ("RUNNING", "SUCCEEDED"):
            values["started_at"] = original.created_at
        if status not in ("PENDING", "RUNNING"):
            values["finished_at"] = original.created_at
        if status in ("FAILED", "TIMED_OUT"):
            values["error_type"] = "error"
        if status == "SUCCEEDED":
            values["output_ref"] = artifact().model_dump(mode="json")
        tx.execute(update(runs).where(runs.c.scope_id == scope, runs.c.run_id == original.run_id).values(**values))
    with database.transaction() as tx:
        parent = repo.get(tx, scope, original.run_id)
    child = make_run(scope, task, series_id=parent.series_id, retry_of_run_id=parent.run_id, attempt=2)
    with database.transaction() as tx:
        if allowed:
            assert repo.create(tx, child, committed_parent=CommittedRetryParent(parent)) == child
        else:
            with pytest.raises(InvalidRetry):
                repo.create(tx, child, committed_parent=CommittedRetryParent(parent))


def test_invalid_retry_identity_and_scope(database):
    scope, rr = uuid4(), RunRepository()
    with database.transaction() as tx:
        first, other = insert_task(tx, scope), insert_task(tx, scope)
        parent = rr.create(tx, make_run(scope, first))
        set_failed(tx, parent)
    with database.transaction() as tx:
        parent = rr.get(tx, scope, parent.run_id)
    with database.transaction() as tx:
        for candidate in (
            make_run(scope, first, series_id=parent.series_id, retry_of_run_id=uuid4(), attempt=2),
            make_run(scope, other, series_id=parent.series_id, retry_of_run_id=parent.run_id, attempt=2),
            make_run(scope, first, series_id=uuid4(), retry_of_run_id=parent.run_id, attempt=2),
            make_run(scope, first, series_id=parent.series_id, retry_of_run_id=parent.run_id, attempt=3),
        ):
            with pytest.raises(InvalidRetry):
                rr.create(tx, candidate, committed_parent=CommittedRetryParent(parent))
        alien_scope = uuid4()
        alien = insert_task(tx, alien_scope)
        candidate = make_run(alien_scope, alien, series_id=parent.series_id, retry_of_run_id=parent.run_id, attempt=2)
        with pytest.raises(InvalidRetry):
            rr.create(tx, candidate, committed_parent=CommittedRetryParent(parent))


def test_unique_race_is_translated_and_transaction_rolled_back(database):
    scope, er, rr = uuid4(), ExperimentRepository(), RunRepository()
    exp = make_experiment(scope)
    with database.transaction() as tx:
        task = insert_task(tx, scope)
        run = rr.create(tx, make_run(scope, task))
        er.create(tx, exp, configuration_resolved=True)

    class StaleExperiment(ExperimentRepository):
        def get_by_request_key(self, tx, scope_id, request_key):
            return None

    class StaleRun(RunRepository):
        def get_by_request_key(self, tx, scope_id, request_key):
            return None

    with pytest.raises(ConcurrentCreateConflict), database.transaction() as tx:
        StaleExperiment().create(tx, exp.model_copy(update={"experiment_id": uuid4()}), configuration_resolved=True)
    run_id = uuid4()
    with pytest.raises(ConcurrentCreateConflict), database.transaction() as tx:
        StaleRun().create(
            tx, run.model_copy(update={"run_id": run_id, "series_id": run_id, "trajectory": {"run_id": run_id}})
        )
    with database.transaction() as tx:
        assert er.get(tx, scope, exp.experiment_id) == exp
        assert rr.get(tx, scope, run.run_id) == run


def test_transaction_ownership_and_invalid_json(database):
    scope, er, rr = uuid4(), ExperimentRepository(), RunRepository()
    dataset = make_dataset(scope)
    exp = make_experiment(scope, dataset)
    proof = VerifiedReferences(scope, (dataset.manifest_ref,))
    with pytest.raises(RuntimeError, match="rollback"), database.transaction() as tx:
        DatasetRepository().create(tx, dataset, verification=proof)
        task = insert_task(tx, scope, dataset)
        er.create(tx, exp, configuration_resolved=True)
        run = rr.create(tx, make_run(scope, task))  # This Run is deliberately not linked to the Experiment.
        raise RuntimeError("rollback")
    with database.transaction() as tx:
        assert DatasetRepository().get(tx, scope, dataset.dataset_id) is None
        assert TaskRepository().get(tx, scope, task.task_id) is None
        assert er.get(tx, scope, exp.experiment_id) is None
        assert rr.get(tx, scope, run.run_id) is None
        DatasetRepository().create(tx, dataset, verification=proof)
        TaskRepository().create(tx, task)
        er.create(tx, exp, configuration_resolved=True)
        rr.create(tx, run)
    with database.transaction() as tx:
        assert rr.get(tx, scope, run.run_id) == run
        assert er.get(tx, scope, exp.experiment_id) == exp
        tx.execute(
            update(experiments).where(experiments.c.experiment_id == exp.experiment_id).values(model_snapshot=JSON.NULL)
        )
        with pytest.raises(InvalidStoredRecord):
            er.get(tx, scope, exp.experiment_id)
