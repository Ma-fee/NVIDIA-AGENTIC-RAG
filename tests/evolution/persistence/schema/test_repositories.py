# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import itertools
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from threading import Barrier
from uuid import uuid4

import pytest
from pydantic import ValidationError
from sqlalchemy import JSON
from sqlalchemy import text
from sqlalchemy import update
from sqlalchemy.exc import IntegrityError

from deep_researcher_agent.evolution.persistence.repositories import ConcurrentCreateConflict
from deep_researcher_agent.evolution.persistence.repositories import DatasetNotFound
from deep_researcher_agent.evolution.persistence.repositories import DatasetRepository
from deep_researcher_agent.evolution.persistence.repositories import IdempotencyConflict
from deep_researcher_agent.evolution.persistence.repositories import InvalidCreation
from deep_researcher_agent.evolution.persistence.repositories import InvalidStoredRecord
from deep_researcher_agent.evolution.persistence.repositories import ReferenceVerificationRequired
from deep_researcher_agent.evolution.persistence.repositories import TaskRepository
from deep_researcher_agent.evolution.persistence.repositories import VerifiedReferences
from deep_researcher_agent.evolution.persistence.schema import datasets
from deep_researcher_agent.evolution.persistence.schema import tasks
from deep_researcher_agent.evolution.schemas.common import ArtifactRef
from deep_researcher_agent.evolution.schemas.dataset import Dataset
from deep_researcher_agent.evolution.schemas.task import Task


def make_dataset(scope=None):
    return Dataset(
        dataset_id=uuid4(),
        scope_id=scope or uuid4(),
        name="dataset",
        version="1",
        schema_version="1",
        source_type="JSON",
        manifest_ref=ArtifactRef(
            artifact_id=uuid4(),
            uri="artifact://bucket/manifest",
            immutable_version="1",
            digest="sha256:" + "a" * 64,
            media_type="application/json",
        ),
        sample_count=3,
        metadata={"tags": ["safe"]},
        provenance={"factory_id": "factory"},
        status="ACTIVE",
        created_at=datetime.now(UTC),
    )


def make_task(scope, dataset_id=None, source_item_id=None, request_key=None, task_type="QA", value=None):
    return Task(
        task_id=uuid4(),
        scope_id=scope,
        dataset_id=dataset_id,
        source_item_id=source_item_id,
        request_key=request_key,
        task_type=task_type,
        input={"kind": "inline", "value": value},
        metadata={"tags": ["t"]},
        created_at=datetime.now(UTC),
    )


def proof(dataset):
    return VerifiedReferences(dataset.scope_id, (dataset.manifest_ref,))


def test_dataset_roundtrip_idempotency_scope_and_retired(database):
    repo, item = DatasetRepository(), make_dataset()
    with database.transaction() as tx:
        with pytest.raises(ReferenceVerificationRequired):
            repo.create(tx, item)
        with pytest.raises(ReferenceVerificationRequired):
            repo.create(tx, item, verification=VerifiedReferences(uuid4(), (item.manifest_ref,)))
        assert repo.create(tx, item, verification=proof(item)) == item
        stored = repo.get(tx, item.scope_id, item.dataset_id)
        assert stored == item
        assert stored.created_at.utcoffset() == timedelta(0)
        assert isinstance(stored.dataset_id, type(item.dataset_id))
        assert repo.get_by_version(tx, item.scope_id, item.name, item.version) == item
        assert repo.get(tx, uuid4(), item.dataset_id) is None
        assert repo.list_by_scope(tx, item.scope_id) == [item]
        replay = item.model_copy(update={"dataset_id": uuid4(), "created_at": datetime.now(UTC)})
        assert repo.create(tx, replay, verification=proof(item)) == item
        with pytest.raises(IdempotencyConflict):
            repo.create(tx, item.model_copy(update={"sample_count": 4}), verification=proof(item))
        tx.execute(
            update(datasets)
            .where(datasets.c.dataset_id == item.dataset_id)
            .values(status="RETIRED", retired_at=item.created_at)
        )
        assert repo.create(tx, item, verification=proof(item)).status == "RETIRED"
        assert repo.get(tx, item.scope_id, item.dataset_id).status == "RETIRED"
    another = item.model_copy(
        update={"dataset_id": uuid4(), "version": "2", "status": "RETIRED", "retired_at": item.created_at}
    )
    with pytest.raises(InvalidCreation), database.transaction() as tx:
        repo.create(tx, another, verification=proof(item))


@pytest.mark.parametrize(
    "change",
    [
        {"schema_version": "2"},
        {"source_type": "CSV"},
        {"sample_count": 99},
        {"metadata": {"language": "fr"}},
        {"provenance": {"factory_id": "other"}},
    ],
)
def test_dataset_immutable_creation_fields(database, change):
    repo, item = DatasetRepository(), make_dataset()
    with database.transaction() as tx:
        repo.create(tx, item, verification=proof(item))
        with pytest.raises(IdempotencyConflict):
            repo.create(tx, item.model_copy(update=change), verification=proof(item))


def test_verified_reference_identity_and_missing_existing_evidence(database):
    repo, item = DatasetRepository(), make_dataset()
    second_ref = item.manifest_ref.model_copy(update={"artifact_id": uuid4(), "immutable_version": "2"})
    replay = item.model_copy(update={"dataset_id": uuid4(), "manifest_ref": second_ref})
    with database.transaction() as tx:
        repo.create(tx, item, verification=proof(item))
        with pytest.raises(ReferenceVerificationRequired):
            repo.create(tx, replay, verification=VerifiedReferences(item.scope_id, (second_ref,)))
        assert (
            repo.create(tx, replay, verification=VerifiedReferences(item.scope_id, (item.manifest_ref, second_ref)))
            == item
        )


def test_task_roundtrip_idempotency_and_scope(database):
    d, dr, tr = make_dataset(), DatasetRepository(), TaskRepository()
    with database.transaction() as tx:
        dr.create(tx, d, verification=proof(d))
        item = make_task(d.scope_id, d.dataset_id, "source", value={"key": [None, False, 0]})
        interactive = make_task(d.scope_id, request_key=uuid4(), task_type="INTERACTIVE", value=None)
        assert tr.create(tx, item) == item
        assert tr.create(tx, interactive) == interactive
        assert tr.get(tx, d.scope_id, item.task_id) == item
        assert tr.get_by_dataset_item(tx, d.scope_id, d.dataset_id, "source") == item
        assert tr.get_by_request_key(tx, d.scope_id, interactive.request_key) == interactive
        assert tr.get(tx, uuid4(), item.task_id) is None
        assert tr.get_by_dataset_item(tx, uuid4(), d.dataset_id, "source") is None
        assert tr.get_by_request_key(tx, uuid4(), interactive.request_key) is None
        assert len(tr.list_by_scope(tx, d.scope_id)) == 2
        assert tr.create(tx, item.model_copy(update={"task_id": uuid4()})) == item
        assert tr.create(tx, interactive.model_copy(update={"task_id": uuid4()})) == interactive
        for original in (item, interactive):
            changed = original.model_copy(update={"input": {"kind": "inline", "value": "different"}})
            with pytest.raises(IdempotencyConflict):
                tr.create(tx, changed)
        with pytest.raises(DatasetNotFound):
            tr.create(tx, make_task(d.scope_id, uuid4(), "missing"))
    with pytest.raises(IntegrityError), database.transaction() as tx:
        tx.execute(datasets.delete().where(datasets.c.dataset_id == d.dataset_id))


def test_task_all_source_combinations(database):
    d, dr, tr = make_dataset(), DatasetRepository(), TaskRepository()
    with database.transaction() as tx:
        dr.create(tx, d, verification=proof(d))
        for task_type, has_dataset, has_source, has_request in itertools.product(
            ("PDF_QA", "QA", "INTERACTIVE", "OTHER"), (False, True), (False, True), (False, True)
        ):
            kwargs = dict(
                scope=d.scope_id,
                dataset_id=d.dataset_id if has_dataset else None,
                source_item_id=uuid4().hex if has_source else None,
                request_key=uuid4() if has_request else None,
                task_type=task_type,
            )
            valid = (
                has_dataset == has_source
                and has_request != has_dataset
                and not (task_type == "INTERACTIVE" and has_dataset)
            )
            if valid:
                record = make_task(**kwargs)
                assert tr.create(tx, record) == record
            else:
                with pytest.raises(ValidationError):
                    make_task(**kwargs)
                # Bypass Pydantic construction deliberately; the repository must revalidate.
                unsafe = make_task(d.scope_id, request_key=uuid4()).model_copy(
                    update={key: value for key, value in kwargs.items() if key != "scope"}
                )
                with pytest.raises(ValidationError):
                    tr.create(tx, unsafe)


def test_non_utc_timestamp_and_scope_restrictions(database):
    dr, tr = DatasetRepository(), TaskRepository()
    item = make_dataset()
    data = item.model_dump(mode="python")
    data["created_at"] = datetime(2025, 1, 1, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    item = Dataset.model_validate(data)
    with database.transaction() as tx:
        dr.create(tx, item, verification=proof(item))
        assert dr.get(tx, item.scope_id, item.dataset_id).created_at == datetime(2024, 12, 31, 18, 30, tzinfo=UTC)
        with pytest.raises(DatasetNotFound):
            tr.create(tx, make_task(uuid4(), item.dataset_id, "item"))


def test_task_references_and_json_semantic_comparison(database):
    d, dr, tr = make_dataset(), DatasetRepository(), TaskRepository()
    ref = d.manifest_ref
    item = make_task(d.scope_id, request_key=uuid4(), task_type="INTERACTIVE", value={"n": 1})
    with database.transaction() as tx:
        dr.create(tx, d, verification=proof(d))
        assert tr.create(tx, item) == item
        same = item.model_copy(update={"input": {"kind": "inline", "value": {"n": 1.0}}})
        assert tr.create(tx, same) == item
        different = item.model_copy(update={"input": {"kind": "inline", "value": {"n": True}}})
        with pytest.raises(IdempotencyConflict):
            tr.create(tx, different)
        ref_task = item.model_copy(
            update={
                "task_id": uuid4(),
                "request_key": uuid4(),
                "input": {"kind": "ref", "artifact_ref": ref.model_dump(mode="python")},
            }
        )
        with pytest.raises(ReferenceVerificationRequired):
            tr.create(tx, ref_task)
        stored = tr.create(tx, ref_task, verification=proof(d))
        assert tr.get(tx, d.scope_id, stored.task_id) == stored
        assert tr.create(tx, ref_task, verification=proof(d)) == stored
        nan_task = item.model_copy(
            update={"task_id": uuid4(), "request_key": uuid4(), "input": {"kind": "inline", "value": float("nan")}}
        )
        with pytest.raises(ValidationError):
            tr.create(tx, nan_task)


def test_transaction_rollback_and_composition(database):
    d, dr, tr = make_dataset(), DatasetRepository(), TaskRepository()
    item = make_task(d.scope_id, d.dataset_id, "item")
    with pytest.raises(RuntimeError, match="rollback"), database.transaction() as tx:
        dr.create(tx, d, verification=proof(d))
        tr.create(tx, item)
        assert tr.get(tx, d.scope_id, item.task_id) == item
        raise RuntimeError("rollback")
    with database.transaction() as tx:
        assert dr.get(tx, d.scope_id, d.dataset_id) is None
        assert tr.get(tx, d.scope_id, item.task_id) is None
        dr.create(tx, d, verification=proof(d))
        tr.create(tx, item)
    with database.transaction() as tx:
        assert dr.get(tx, d.scope_id, d.dataset_id) == d
        assert tr.get(tx, d.scope_id, item.task_id) == item


def test_stored_json_null_and_invalid_records_fail_closed(database):
    d, dr, tr = make_dataset(), DatasetRepository(), TaskRepository()
    item = make_task(d.scope_id, request_key=uuid4(), task_type="INTERACTIVE", value=None)
    with database.transaction() as tx:
        dr.create(tx, d, verification=proof(d))
        tr.create(tx, item)
        assert tr.get(tx, d.scope_id, item.task_id).input.value is None
        explicit_null = item.model_copy(
            update={"task_id": uuid4(), "request_key": uuid4(), "expected_output": {"kind": "inline", "value": None}}
        )
        explicit_null = tr.create(tx, explicit_null)
        assert tr.get(tx, d.scope_id, explicit_null.task_id).expected_output.value is None
        assert tr.get(tx, d.scope_id, item.task_id).expected_output is None
        tx.execute(update(tasks).where(tasks.c.task_id == item.task_id).values(expected_output=JSON.NULL))
        with pytest.raises(InvalidStoredRecord):
            tr.get(tx, d.scope_id, item.task_id)
        tx.execute(update(datasets).where(datasets.c.dataset_id == d.dataset_id).values(provenance=JSON.NULL))
        with pytest.raises(InvalidStoredRecord):
            dr.get(tx, d.scope_id, d.dataset_id)


def test_sqlite_duplicate_json_keys_fail_closed(database):
    if database.dialect_name != "sqlite":
        pytest.skip("PostgreSQL JSONB canonicalizes keys on input")
    item = make_task(uuid4(), request_key=uuid4(), task_type="INTERACTIVE")
    repo = TaskRepository()
    with database.transaction() as tx:
        repo.create(tx, item)
        tx.execute(text("UPDATE evolution_tasks SET input = :data"), {"data": '{"kind":"inline","value":1,"value":2}'})
        with pytest.raises(InvalidStoredRecord):
            repo.get(tx, item.scope_id, item.task_id)


def test_unique_key_translation_and_unrelated_integrity(database):
    d, dr, tr = make_dataset(), DatasetRepository(), TaskRepository()
    task = make_task(d.scope_id, request_key=uuid4(), task_type="INTERACTIVE")
    dataset_task = make_task(d.scope_id, d.dataset_id, "source")
    with database.transaction() as tx:
        dr.create(tx, d, verification=proof(d))
        tr.create(tx, task)
        tr.create(tx, dataset_task)

    class StaleDataset(DatasetRepository):
        def get_by_version(self, tx, scope_id, name, version):
            return None

    class StaleTask(TaskRepository):
        def get_by_request_key(self, tx, scope_id, request_key):
            return None

        def get_by_dataset_item(self, tx, scope_id, dataset_id, source_item_id):
            return None

    with pytest.raises(ConcurrentCreateConflict), database.transaction() as tx:
        StaleDataset().create(tx, d.model_copy(update={"dataset_id": uuid4()}), verification=proof(d))
    with pytest.raises(ConcurrentCreateConflict), database.transaction() as tx:
        StaleTask().create(tx, task.model_copy(update={"task_id": uuid4()}))
    with pytest.raises(ConcurrentCreateConflict), database.transaction() as tx:
        StaleTask().create(tx, dataset_task.model_copy(update={"task_id": uuid4()}))
    with pytest.raises(IntegrityError), database.transaction() as tx:
        dr.create(tx, d.model_copy(update={"version": "new"}), verification=proof(d))


def test_postgres_task_key_race(database):
    if database.dialect_name != "postgresql":
        pytest.skip("PostgreSQL-specific concurrent unique violation")
    barrier = Barrier(2)
    item = make_task(uuid4(), request_key=uuid4(), task_type="INTERACTIVE")

    class RacingRepository(TaskRepository):
        def get_by_request_key(self, tx, scope_id, request_key):
            result = super().get_by_request_key(tx, scope_id, request_key)
            barrier.wait(timeout=10)
            return result

    def worker():
        try:
            with database.transaction() as tx:
                RacingRepository().create(tx, item.model_copy(update={"task_id": uuid4()}))
            return "created"
        except ConcurrentCreateConflict:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(lambda _: worker(), range(2))) == ["conflict", "created"]


def test_postgres_unique_race_reported_without_querying_failed_transaction(database):
    if database.dialect_name != "postgresql":
        pytest.skip("PostgreSQL-specific concurrent unique violation")
    item, barrier = make_dataset(), Barrier(2)

    class RacingRepository(DatasetRepository):
        def get_by_version(self, tx, scope_id, name, version):
            existing = super().get_by_version(tx, scope_id, name, version)
            barrier.wait(timeout=10)
            return existing

    def worker():
        try:
            with database.transaction() as tx:
                RacingRepository().create(tx, item.model_copy(update={"dataset_id": uuid4()}), verification=proof(item))
            return "created"
        except ConcurrentCreateConflict:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(lambda _: worker(), range(2))) == ["conflict", "created"]
