# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import itertools
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC
from datetime import datetime
from threading import Barrier
from uuid import uuid4

import pytest
from pydantic import ValidationError
from sqlalchemy import JSON
from sqlalchemy import BigInteger
from sqlalchemy import Boolean
from sqlalchemy import Double
from sqlalchemy import Integer
from sqlalchemy import String
from sqlalchemy import Text
from sqlalchemy import Uuid
from sqlalchemy import insert
from sqlalchemy import inspect
from sqlalchemy import text
from sqlalchemy import update
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError

from deep_researcher_agent.evolution.persistence.database import Database
from deep_researcher_agent.evolution.persistence.migrations import MigrationError
from deep_researcher_agent.evolution.persistence.migrations import MigrationManager
from deep_researcher_agent.evolution.persistence.migrations.manager import LOCK_COMPONENT
from deep_researcher_agent.evolution.persistence.migrations.manager import LOCK_NAMESPACE
from deep_researcher_agent.evolution.persistence.migrations.manager import migration_table
from deep_researcher_agent.evolution.persistence.migrations.registry import MIGRATIONS
from deep_researcher_agent.evolution.persistence.migrations.registry import Migration
from deep_researcher_agent.evolution.persistence.schema import datasets
from deep_researcher_agent.evolution.persistence.schema import evaluations
from deep_researcher_agent.evolution.persistence.schema import experiments
from deep_researcher_agent.evolution.persistence.schema import runs
from deep_researcher_agent.evolution.persistence.schema import tasks
from deep_researcher_agent.evolution.persistence.types import UTCDateTime
from deep_researcher_agent.evolution.schemas.task import Task


@pytest.fixture(params=["sqlite", "postgresql"])
def database(request, tmp_path):
    if request.param == "sqlite":
        with Database(f"sqlite:///{tmp_path / 'schema.db'}") as db:
            MigrationManager(db).upgrade()
            yield db
        return
    url = os.environ.get("EVOLUTION_TEST_POSTGRES_URL")
    if not url:
        pytest.skip("EVOLUTION_TEST_POSTGRES_URL not provided")
    admin = Database(url)
    schema = "evo_test_" + uuid4().hex
    try:
        with admin.transaction() as tx:
            tx.execute(text(f'CREATE SCHEMA "{schema}"'))
        scoped_url = make_url(url).update_query_dict({"options": f"-csearch_path={schema}"})
        with Database(scoped_url) as db:
            MigrationManager(db).upgrade()
            yield db
    finally:
        with admin.transaction() as tx:
            tx.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        admin.close()


def dataset_values(scope, dataset_id):
    return dict(
        dataset_id=dataset_id,
        scope_id=scope,
        name="d",
        version="1",
        schema_version="1",
        source_type="JSON",
        manifest_ref={},
        sample_count=0,
        metadata={},
        status="ACTIVE",
        created_at=datetime.now(UTC),
    )


def test_schema_constraints_inventory(database):
    inspector = inspect(database._engine)
    expected_columns = {
        "evolution_datasets": "dataset_id scope_id name version schema_version source_type manifest_ref sample_count "
        "metadata provenance status created_at retired_at",
        "evolution_tasks": "task_id scope_id dataset_id source_item_id task_type input expected_output evidence_refs "
        "metadata request_key created_at",
        "evolution_experiments": "experiment_id scope_id name description dataset_id agent_version git_commit "
        "dirty_tree model_snapshot prompt_snapshot retrieval_snapshot tool_snapshot dataset_snapshot "
        "evaluator_snapshot request_key status plan_manifest_ref planned_run_count plan_closed_at total_run_count "
        "succeeded_run_count failed_run_count cancelled_run_count timed_out_run_count "
        "evaluation_completed_count stats_version created_at started_at finished_at",
        "evolution_runs": "run_id scope_id task_id experiment_id series_id retry_of_run_id attempt request_key "
        "execution_mode job_system job_id thread_id workflow_run_id relay_root_uuid nat_trace_id status "
        "dispatch_status dispatch_updated_at version_counter created_at started_at finished_at error_type "
        "error_message input_ref "
        "output_ref artifact_refs effective_snapshot trace_id trace_format trace_uri root_link_status "
        "event_completeness atof_export_status event_count trace_started_at trace_finished_at trace_exported_at",
        "evolution_evaluations": "evaluation_id scope_id run_id evaluator_name evaluator_version evaluator_snapshot "
        "judge_model metric_details overall_score passed status reasoning error_type error_message evidence_refs "
        "result_ref request_key created_at started_at finished_at",
    }
    for name, columns in expected_columns.items():
        assert {col["name"] for col in inspector.get_columns(name)} == set(columns.split())
    assert set(inspector.get_table_names()) == {
        "evolution_datasets",
        "evolution_tasks",
        "evolution_experiments",
        "evolution_runs",
        "evolution_evaluations",
        "evolution_schema_migrations",
    }
    expected = {
        "evolution_tasks": [("scope_id", "dataset_id")],
        "evolution_experiments": [("scope_id", "dataset_id")],
        "evolution_runs": [
            ("scope_id", "task_id"),
            ("scope_id", "experiment_id"),
            ("scope_id", "retry_of_run_id", "task_id", "series_id"),
        ],
        "evolution_evaluations": [("scope_id", "run_id")],
    }
    for name, columns in expected.items():
        foreign_keys = inspector.get_foreign_keys(name)
        assert {tuple(fk["constrained_columns"]) for fk in foreign_keys} == set(columns)
        assert all(
            fk["options"].get("ondelete") == "RESTRICT" and fk["options"].get("onupdate") == "RESTRICT"
            for fk in foreign_keys
        )
    expected_unique = {
        "evolution_datasets": [("scope_id", "dataset_id"), ("scope_id", "name", "version")],
        "evolution_tasks": [("scope_id", "task_id"), ("dataset_id", "source_item_id"), ("scope_id", "request_key")],
        "evolution_experiments": [("scope_id", "experiment_id"), ("scope_id", "request_key")],
        "evolution_runs": [
            ("scope_id", "run_id", "task_id", "series_id"),
            ("scope_id", "run_id"),
            ("scope_id", "request_key"),
            ("scope_id", "series_id", "attempt"),
        ],
        "evolution_evaluations": [("run_id", "request_key")],
    }
    for name, uniques in expected_unique.items():
        assert {tuple(item["column_names"]) for item in inspector.get_unique_constraints(name)} == set(uniques)
    expected_indexes = {
        "evolution_datasets": [("scope_id", "status", "created_at")],
        "evolution_tasks": [("scope_id", "created_at"), ("scope_id", "dataset_id")],
        "evolution_experiments": [("dataset_id",), ("scope_id", "dataset_id"), ("scope_id", "status", "created_at")],
        "evolution_runs": [
            ("scope_id", "task_id"),
            ("scope_id", "experiment_id"),
            ("scope_id", "retry_of_run_id", "task_id", "series_id"),
            ("task_id", "created_at"),
            ("experiment_id", "status", "created_at"),
            ("scope_id", "job_system", "job_id"),
            ("scope_id", "relay_root_uuid"),
            ("status", "dispatch_status", "dispatch_updated_at"),
        ],
        "evolution_evaluations": [
            ("scope_id", "run_id"),
            ("run_id", "evaluator_name", "evaluator_version"),
            ("scope_id", "status", "created_at"),
        ],
    }
    for name, indexes in expected_indexes.items():
        assert {
            tuple(item["column_names"]) for item in inspector.get_indexes(name) if not item.get("duplicates_constraint")
        } == set(indexes)
    for table in (datasets, tasks, experiments, runs, evaluations):
        columns = {col["name"]: col for col in inspector.get_columns(table.name)}
        assert set(columns) == set(table.c.keys())
        assert all(columns[col.name]["nullable"] == col.nullable for col in table.c)
        assert inspector.get_pk_constraint(table.name)["constrained_columns"] == [next(iter(table.primary_key)).name]
        assert all(col.server_default is None for col in table.c)
        assert len(inspector.get_check_constraints(table.name)) == sum(
            c.__class__.__name__ == "CheckConstraint" for c in table.constraints
        )
        assert (
            str(columns["created_at"]["type"])
            .upper()
            .startswith("TIMESTAMP" if database.dialect_name == "postgresql" else "DATETIME")
        )
    dataset_columns = {col["name"]: col for col in inspector.get_columns("evolution_datasets")}
    assert str(dataset_columns["dataset_id"]["type"]).upper() == (
        "UUID" if database.dialect_name == "postgresql" else "CHAR(32)"
    )
    assert str(dataset_columns["manifest_ref"]["type"]).upper() == (
        "JSONB" if database.dialect_name == "postgresql" else "JSON"
    )
    if database.dialect_name == "postgresql":
        assert dataset_columns["created_at"]["type"].timezone


def test_all_column_types_and_nullability(database):
    specs = {
        datasets: (
            {
                "U": "dataset_id scope_id",
                "V128": "name version",
                "V32": "schema_version",
                "V24": "source_type status",
                "J": "manifest_ref metadata provenance",
                "L": "sample_count",
                "T": "created_at retired_at",
            },
            "provenance retired_at",
        ),
        tasks: (
            {
                "U": "task_id scope_id dataset_id request_key",
                "V512": "source_item_id",
                "V32": "task_type",
                "J": "input expected_output evidence_refs metadata",
                "T": "created_at",
            },
            "dataset_id source_item_id expected_output request_key",
        ),
        experiments: (
            {
                "U": "experiment_id scope_id dataset_id request_key",
                "V128": "name agent_version git_commit",
                "V24": "status",
                "TEXT": "description",
                "B": "dirty_tree",
                "J": "model_snapshot prompt_snapshot retrieval_snapshot tool_snapshot dataset_snapshot "
                "evaluator_snapshot plan_manifest_ref",
                "L": "planned_run_count total_run_count succeeded_run_count failed_run_count cancelled_run_count "
                "timed_out_run_count evaluation_completed_count stats_version",
                "T": "plan_closed_at created_at started_at finished_at",
            },
            "description dataset_id agent_version git_commit dirty_tree model_snapshot prompt_snapshot "
            "retrieval_snapshot tool_snapshot dataset_snapshot evaluator_snapshot plan_manifest_ref "
            "planned_run_count plan_closed_at started_at finished_at",
        ),
        runs: (
            {
                "U": "run_id scope_id task_id experiment_id series_id retry_of_run_id request_key",
                "I": "attempt",
                "V24": "execution_mode status dispatch_status trace_format root_link_status "
                "event_completeness atof_export_status",
                "V64": "job_system",
                "V512": "job_id thread_id workflow_run_id relay_root_uuid trace_id",
                "V32": "nat_trace_id",
                "V128": "error_type",
                "V2048": "trace_uri",
                "TEXT": "error_message",
                "L": "version_counter event_count",
                "J": "input_ref output_ref artifact_refs effective_snapshot",
                "T": "dispatch_updated_at created_at started_at finished_at trace_started_at "
                "trace_finished_at trace_exported_at",
            },
            "experiment_id retry_of_run_id job_system job_id thread_id workflow_run_id relay_root_uuid nat_trace_id "
            "dispatch_status dispatch_updated_at started_at finished_at error_type error_message input_ref output_ref "
            "effective_snapshot trace_id trace_format trace_uri event_count trace_started_at trace_finished_at "
            "trace_exported_at",
        ),
        evaluations: (
            {
                "U": "evaluation_id scope_id run_id request_key",
                "V128": "evaluator_name evaluator_version error_type",
                "V24": "status",
                "TEXT": "reasoning error_message",
                "B": "passed",
                "F": "overall_score",
                "J": "evaluator_snapshot judge_model metric_details evidence_refs result_ref",
                "T": "created_at started_at finished_at",
            },
            "evaluator_version judge_model overall_score passed reasoning error_type error_message result_ref "
            "started_at finished_at",
        ),
    }
    classes = {
        "U": Uuid,
        "J": JSON,
        "L": BigInteger,
        "I": Integer,
        "B": Boolean,
        "F": Double,
        "T": UTCDateTime,
        "TEXT": Text,
    }
    inspector = inspect(database._engine)
    for table, (groups, nullable) in specs.items():
        expected_names = set()
        actual = {item["name"]: item for item in inspector.get_columns(table.name)}
        for kind, names in groups.items():
            for name in names.split():
                expected_names.add(name)
                col = table.c[name]
                if kind.startswith("V"):
                    assert type(col.type) is String and col.type.length == int(kind[1:])
                else:
                    assert type(col.type) is classes[kind]
                assert col.nullable == (name in nullable.split())
                assert actual[name]["nullable"] == col.nullable
                assert actual[name]["type"].compile(dialect=database._engine.dialect) == col.type.compile(
                    dialect=database._engine.dialect
                )
        assert expected_names == set(table.c.keys())


def test_task_domain_database_combination_parity(database):
    scope, dataset = uuid4(), uuid4()
    with database.transaction() as tx:
        tx.execute(insert(datasets).values(**dataset_values(scope, dataset)))
    for task_type, has_dataset, has_source, has_request in itertools.product(
        ["PDF_QA", "QA", "OTHER", "INTERACTIVE"], [False, True], [False, True], [False, True]
    ):
        values = dict(
            task_id=uuid4(),
            scope_id=scope,
            task_type=task_type,
            dataset_id=dataset if has_dataset else None,
            source_item_id=uuid4().hex if has_source else None,
            request_key=uuid4() if has_request else None,
            input={"kind": "inline", "value": None},
            evidence_refs=[],
            metadata={},
            created_at=datetime.now(UTC),
        )
        try:
            Task.model_validate(values)
            domain_ok = True
        except ValidationError:
            domain_ok = False
        try:
            with database.transaction() as tx:
                tx.execute(insert(tasks).values(**values))
            database_ok = True
        except IntegrityError:
            database_ok = False
        assert database_ok == domain_ok, (task_type, has_dataset, has_source, has_request)


def test_fk_scope_and_dataset_existence(database):
    scope, dataset = uuid4(), uuid4()
    with database.transaction() as tx:
        tx.execute(insert(datasets).values(**dataset_values(scope, dataset)))
    base = dict(
        task_id=uuid4(),
        scope_id=scope,
        dataset_id=dataset,
        source_item_id="item",
        task_type="QA",
        input={"kind": "inline", "value": None},
        evidence_refs=[],
        metadata={},
        created_at=datetime.now(UTC),
    )
    for updates in ({"scope_id": uuid4()}, {"dataset_id": uuid4()}):
        with pytest.raises(IntegrityError), database.transaction() as tx:
            tx.execute(insert(tasks).values(**(base | updates)))
    with database.transaction() as tx:
        tx.execute(insert(tasks).values(**base))
    with pytest.raises(IntegrityError), database.transaction() as tx:
        tx.execute(datasets.delete().where(datasets.c.dataset_id == dataset))


def test_run_retry_evaluation_and_dataset_boundaries(database):
    now = datetime.now(UTC)
    scope, other_scope, da, db, ta, tb, exp, parent, other_task = (uuid4() for _ in range(9))
    with database.transaction() as tx:
        tx.execute(insert(datasets).values(**dataset_values(scope, da)))
        tx.execute(insert(datasets).values(**(dataset_values(scope, db) | {"name": "other"})))
        for task_id, data_id in ((ta, da), (tb, db)):
            tx.execute(
                insert(tasks).values(
                    task_id=task_id,
                    scope_id=scope,
                    dataset_id=data_id,
                    source_item_id="x",
                    task_type="QA",
                    input={},
                    evidence_refs=[],
                    metadata={},
                    created_at=now,
                )
            )
        tx.execute(
            insert(tasks).values(
                task_id=other_task,
                scope_id=other_scope,
                task_type="QA",
                request_key=uuid4(),
                input={},
                evidence_refs=[],
                metadata={},
                created_at=now,
            )
        )
        tx.execute(
            insert(experiments).values(
                experiment_id=exp,
                scope_id=scope,
                name="e",
                dataset_id=db,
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
        )
    base = dict(
        run_id=parent,
        scope_id=scope,
        task_id=ta,
        experiment_id=exp,
        series_id=parent,
        attempt=1,
        request_key=uuid4(),
        execution_mode="SYNC",
        status="PENDING",
        version_counter=0,
        created_at=now,
        artifact_refs=[],
        root_link_status="UNKNOWN",
        event_completeness="UNKNOWN",
        atof_export_status="UNKNOWN",
    )
    with database.transaction() as tx:
        # Dataset A/B mismatch is deliberately NOT a database constraint; future repository must reject it.
        tx.execute(insert(runs).values(**base))
    with pytest.raises(IntegrityError), database.transaction() as tx:
        tx.execute(insert(datasets).values(**dataset_values(scope, uuid4())))
    with pytest.raises(IntegrityError), database.transaction() as tx:
        tx.execute(
            insert(tasks).values(
                task_id=uuid4(),
                scope_id=scope,
                dataset_id=da,
                source_item_id="x",
                task_type="QA",
                input={},
                evidence_refs=[],
                metadata={},
                created_at=now,
            )
        )
    retry = base | {"run_id": uuid4(), "retry_of_run_id": parent, "attempt": 2, "request_key": uuid4()}
    with pytest.raises(IntegrityError), database.transaction() as tx:
        tx.execute(
            insert(runs).values(**(retry | {"scope_id": other_scope, "task_id": other_task, "experiment_id": None}))
        )
    new_id = uuid4()
    with pytest.raises(IntegrityError), database.transaction() as tx:
        tx.execute(
            insert(runs).values(
                **(
                    base
                    | {
                        "scope_id": other_scope,
                        "task_id": other_task,
                        "run_id": new_id,
                        "series_id": new_id,
                        "request_key": uuid4(),
                    }
                )
            )
        )
    for change in ({"task_id": tb}, {"scope_id": other_scope}, {"series_id": uuid4()}):
        with pytest.raises(IntegrityError), database.transaction() as tx:
            tx.execute(insert(runs).values(**(retry | change)))
    with database.transaction() as tx:
        tx.execute(insert(runs).values(**retry))
    with pytest.raises(IntegrityError), database.transaction() as tx:
        tx.execute(insert(runs).values(**(retry | {"run_id": uuid4(), "request_key": uuid4()})))
    with pytest.raises(IntegrityError), database.transaction() as tx:
        tx.execute(insert(runs).values(**(retry | {"run_id": uuid4(), "attempt": 3})))
    evaluation = dict(
        evaluation_id=uuid4(),
        scope_id=scope,
        run_id=parent,
        evaluator_name="eval",
        evaluator_snapshot={},
        metric_details=[],
        status="PENDING",
        evidence_refs=[],
        request_key=uuid4(),
        created_at=now,
    )
    with database.transaction() as tx:
        tx.execute(insert(evaluations).values(**evaluation))
        tx.execute(insert(evaluations).values(**(evaluation | {"evaluation_id": uuid4(), "request_key": uuid4()})))
    with database.transaction() as tx:
        tx.execute(
            insert(evaluations).values(
                **(
                    evaluation
                    | {
                        "evaluation_id": uuid4(),
                        "request_key": uuid4(),
                        "status": "SUCCEEDED",
                        "started_at": now,
                        "finished_at": now,
                        "overall_score": None,
                        "passed": None,
                    }
                )
            )
        )
        tx.execute(
            insert(evaluations).values(
                **(
                    evaluation
                    | {
                        "evaluation_id": uuid4(),
                        "request_key": uuid4(),
                        "status": "SUCCEEDED",
                        "started_at": now,
                        "finished_at": now,
                        "overall_score": 0.0,
                        "passed": False,
                    }
                )
            )
        )
    with pytest.raises(IntegrityError), database.transaction() as tx:
        tx.execute(insert(evaluations).values(**(evaluation | {"evaluation_id": uuid4()})))
    with pytest.raises(IntegrityError), database.transaction() as tx:
        tx.execute(
            insert(evaluations).values(
                **(evaluation | {"evaluation_id": uuid4(), "scope_id": other_scope, "request_key": uuid4()})
            )
        )
    with pytest.raises(IntegrityError), database.transaction() as tx:
        tx.execute(runs.delete().where(runs.c.run_id == parent))


def test_scope_request_uniqueness_for_task_and_experiment(database):
    now, scope, task_key, experiment_key = datetime.now(UTC), uuid4(), uuid4(), uuid4()
    task = dict(
        task_id=uuid4(),
        scope_id=scope,
        task_type="INTERACTIVE",
        request_key=task_key,
        input={},
        evidence_refs=[],
        metadata={},
        created_at=now,
    )
    experiment = dict(
        experiment_id=uuid4(),
        scope_id=scope,
        name="e",
        request_key=experiment_key,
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
    with database.transaction() as tx:
        tx.execute(insert(tasks).values(**task))
        tx.execute(insert(experiments).values(**experiment))
    with pytest.raises(IntegrityError), database.transaction() as tx:
        tx.execute(insert(tasks).values(**(task | {"task_id": uuid4()})))
    with pytest.raises(IntegrityError), database.transaction() as tx:
        tx.execute(insert(experiments).values(**(experiment | {"experiment_id": uuid4()})))
    with database.transaction() as tx:
        tx.execute(insert(tasks).values(**(task | {"task_id": uuid4(), "scope_id": uuid4()})))
        tx.execute(insert(experiments).values(**(experiment | {"experiment_id": uuid4(), "scope_id": uuid4()})))


def test_database_check_constraints(database):
    now = datetime.now(UTC)
    scope, dataset, task, experiment, run = (uuid4() for _ in range(5))
    task_row = dict(
        task_id=task,
        scope_id=scope,
        dataset_id=dataset,
        source_item_id="item",
        task_type="QA",
        input={},
        evidence_refs=[],
        metadata={},
        created_at=now,
    )
    exp_row = dict(
        experiment_id=experiment,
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
        created_at=now,
    )
    run_row = dict(
        run_id=run,
        scope_id=scope,
        task_id=task,
        series_id=run,
        attempt=1,
        request_key=uuid4(),
        execution_mode="SYNC",
        status="PENDING",
        version_counter=0,
        artifact_refs=[],
        root_link_status="UNKNOWN",
        event_completeness="UNKNOWN",
        atof_export_status="UNKNOWN",
        created_at=now,
    )
    evaluation_row = dict(
        evaluation_id=uuid4(),
        scope_id=scope,
        run_id=run,
        evaluator_name="eval",
        evaluator_snapshot={},
        metric_details=[],
        status="PENDING",
        evidence_refs=[],
        request_key=uuid4(),
        created_at=now,
    )
    with database.transaction() as tx:
        tx.execute(insert(datasets).values(**dataset_values(scope, dataset)))
        tx.execute(insert(tasks).values(**task_row))
        tx.execute(insert(experiments).values(**exp_row))
        tx.execute(insert(runs).values(**run_row))
    with pytest.raises(IntegrityError), database.transaction() as tx:
        tx.execute(
            insert(experiments).values(
                **(
                    exp_row
                    | {"experiment_id": uuid4(), "scope_id": uuid4(), "dataset_id": dataset, "request_key": uuid4()}
                )
            )
        )
    checks = [
        (datasets, dataset_values(scope, uuid4()), "sample_count", {"sample_count": -1}),
        (datasets, dataset_values(scope, uuid4()), "source_type", {"source_type": "BAD"}),
        (datasets, dataset_values(scope, uuid4()), "status", {"status": "BAD"}),
        (datasets, dataset_values(scope, uuid4()), "retired_at", {"status": "RETIRED"}),
        (tasks, task_row, "task_type", {"task_type": "BAD", "source_item_id": "other"}),
        (tasks, task_row, "source_request", {"source_item_id": None}),
        (tasks, task_row, "interactive_dataset", {"task_type": "INTERACTIVE"}),
        (experiments, exp_row, "status", {"status": "BAD"}),
        (experiments, exp_row, "counts_nonnegative", {"stats_version": -1}),
        (experiments, exp_row, "terminal_counts", {"failed_run_count": 1}),
        (experiments, exp_row, "plan", {"plan_manifest_ref": {}}),
        (experiments, exp_row, "plan_status", {"status": "RUNNING"}),
        (
            experiments,
            exp_row,
            "completed_counts",
            {
                "status": "COMPLETED",
                "plan_manifest_ref": {},
                "planned_run_count": 1,
                "plan_closed_at": now,
                "started_at": now,
                "finished_at": now,
            },
        ),
        (experiments, exp_row, "lifecycle", {"finished_at": now}),
        (runs, run_row, "attempt", {"attempt": 2}),
        (runs, run_row, "counters", {"version_counter": -1}),
        (runs, run_row, "status", {"status": "BAD"}),
        (runs, run_row, "execution_mode", {"execution_mode": "BAD"}),
        (runs, run_row, "dispatch_status", {"dispatch_status": "BAD"}),
        (runs, run_row, "trace_format", {"trace_format": "BAD"}),
        (runs, run_row, "trace_statuses", {"event_completeness": "BAD"}),
        (runs, run_row, "output", {"status": "SUCCEEDED", "started_at": now, "finished_at": now}),
        (runs, run_row, "dispatch_job", {"job_system": "x"}),
        (runs, run_row, "lifecycle", {"started_at": now}),
        (runs, run_row, "error_type", {"status": "FAILED", "finished_at": now}),
        (runs, run_row, "root_link", {"root_link_status": "LINKED"}),
        (
            runs,
            run_row,
            "atof_export",
            {"atof_export_status": "EXPORTED", "root_link_status": "LINKED", "relay_root_uuid": "root"},
        ),
        (
            runs,
            run_row,
            "trace_times",
            {"trace_started_at": now, "trace_finished_at": datetime(2020, 1, 1, tzinfo=UTC)},
        ),
        (evaluations, evaluation_row, "status", {"status": "BAD"}),
        (evaluations, evaluation_row, "overall_result", {"overall_score": 0.0}),
        (evaluations, evaluation_row, "error_type", {"status": "FAILED", "finished_at": now}),
        (evaluations, evaluation_row, "lifecycle", {"started_at": now}),
    ]
    for table, values, constraint, updates in checks:
        row = values | updates
        # Unique ids avoid accidentally exercising primary keys instead of CHECK constraints.
        id_column = next(iter(table.primary_key.columns)).name
        row[id_column] = uuid4()
        if table is runs and constraint != "attempt":
            row["series_id"] = row["run_id"]
        with pytest.raises(IntegrityError) as error, database.transaction() as tx:
            tx.execute(insert(table).values(**row))
        if constraint not in {"status", "execution_mode", "dispatch_status"}:
            assert f"ck_{table.name}_{constraint}" in str(error.value), constraint


def test_real_migration_repeat_and_failed_upgrade(database):
    manager = MigrationManager(database)
    assert manager.current_version() == 1
    assert manager.upgrade() == 1

    def failure(tx):
        tx.execute(text("CREATE TABLE migration_failure_test (id INTEGER)"))
        raise RuntimeError("injected")

    broken = MigrationManager(database, (*MIGRATIONS, Migration(2, "injected-test", failure)))
    with pytest.raises(RuntimeError, match="injected"):
        broken.upgrade()
    assert manager.current_version() == 1
    with database.transaction() as tx:
        if database.dialect_name == "postgresql":
            assert tx.execute(text("SELECT to_regclass('migration_failure_test') IS NULL")).scalar_one()
        else:
            assert not tx.execute(text("SELECT 1 FROM sqlite_master WHERE name='migration_failure_test'")).scalar()


def test_ddl_and_registered_version_roll_back_together(database):
    if database.dialect_name == "postgresql":
        schema = "evo_test_" + uuid4().hex
        with database.transaction() as tx:
            tx.execute(text(f'CREATE SCHEMA "{schema}"'))
        url = database._engine.url.update_query_dict({"options": f"-csearch_path={schema}"})
        isolated = Database(url)
    else:
        schema = None
        isolated = Database("sqlite:///:memory:", allow_memory=True)

    def first(tx):
        tx.execute(text("CREATE TABLE rollback_first (id INTEGER)"))

    def second(tx):
        tx.execute(text("CREATE TABLE rollback_second (id INTEGER)"))
        raise RuntimeError("injected second migration failure")

    try:
        manager = MigrationManager(isolated, (Migration(1, "first", first), Migration(2, "second", second)))
        with pytest.raises(RuntimeError, match="second migration"):
            manager.upgrade()
        with isolated.transaction() as tx:
            if isolated.dialect_name == "sqlite":
                assert not tx.execute(
                    text(
                        "SELECT 1 FROM sqlite_master WHERE name IN "
                        "('rollback_first','rollback_second','evolution_schema_migrations')"
                    )
                ).all()
            else:
                assert tx.execute(
                    text(
                        "SELECT to_regclass('rollback_first') IS NULL AND to_regclass('rollback_second') IS NULL "
                        "AND to_regclass('evolution_schema_migrations') IS NULL"
                    )
                ).scalar_one()
        assert MigrationManager(isolated).upgrade() == 1
    finally:
        isolated.close()
        if schema:
            with database.transaction() as tx:
                tx.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))


def test_checksum_drift_fails_closed(database):
    with database.transaction() as tx:
        tx.execute(update(migration_table).values(checksum="tampered"))
    with pytest.raises(MigrationError, match="drift"):
        MigrationManager(database).upgrade()


def test_postgres_concurrent_initial_upgrade(database):
    if database.dialect_name != "postgresql":
        pytest.skip("PostgreSQL advisory-lock concurrency test")
    schema = "evo_test_" + uuid4().hex
    with database.transaction() as tx:
        tx.execute(text(f'CREATE SCHEMA "{schema}"'))
    url = database._engine.url.update_query_dict({"options": f"-csearch_path={schema}"})
    barrier = Barrier(2)

    def execute():
        with Database(url) as independent:
            barrier.wait(timeout=5)
            return MigrationManager(independent).upgrade()

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            assert list(executor.map(lambda _: execute(), range(2))) == [1, 1]
        with Database(url) as independent:
            assert MigrationManager(independent).current_version() == 1
    finally:
        with database.transaction() as tx:
            tx.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))


def test_postgres_advisory_lock_is_transaction_scoped(database):
    if database.dialect_name != "postgresql":
        pytest.skip("PostgreSQL advisory lock is dialect-specific")
    sql = text("SELECT pg_try_advisory_xact_lock(:namespace, :component)")
    args = {"namespace": LOCK_NAMESPACE, "component": LOCK_COMPONENT}
    blocking = text("SELECT pg_advisory_xact_lock(:namespace, :component)")
    with database.transaction() as tx:
        tx.execute(blocking, args)
        with database._engine.connect() as other:
            assert not other.execute(sql, args).scalar_one()
    with database.transaction() as tx:
        tx.execute(blocking, args)
        assert tx.execute(sql, args).scalar_one()
