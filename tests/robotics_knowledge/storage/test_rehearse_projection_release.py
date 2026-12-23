# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import psycopg
import pytest

from pipelines.robotics.curation.table_projection_contract import Cell
from pipelines.robotics.curation.table_projection_contract import ImageRef
from pipelines.robotics.curation.table_projection_contract import PendingReview
from pipelines.robotics.curation.table_projection_contract import Prose
from pipelines.robotics.curation.table_projection_contract import Row
from pipelines.robotics.curation.table_projection_contract import Source
from pipelines.robotics.curation.table_projection_contract import Table
from pipelines.robotics.storage.rehearse_projection_release import DocumentSample
from pipelines.robotics.storage.rehearse_projection_release import Head
from pipelines.robotics.storage.rehearse_projection_release import ReleaseRejected
from pipelines.robotics.storage.rehearse_projection_release import activate_sample
from pipelines.robotics.storage.rehearse_projection_release import disposable_release
from pipelines.robotics.storage.rehearse_projection_release import read_published_page
from pipelines.robotics.storage.rehearse_projection_release import stage_sample
from pipelines.robotics.storage.rehearse_projection_release import validate_sample


@pytest.fixture(scope="module")
def release_db(postgres_bin):
    with disposable_release(postgres_bin) as db:
        yield db


@pytest.fixture
def reader(release_db):
    with psycopg.connect(release_db.info.dsn, autocommit=True) as db:
        db.execute("SET ROLE projection_sample_reader")
        yield db


def make_sample(doc: str, text: str = "001", *, bad_span: bool = False) -> DocumentSample:
    source = Source(document_id=doc, pdf_page=2)
    cell = Cell(
        column=1,
        row_span=2 if bad_span else 1,
        column_span=1,
        text=text,
        images=[ImageRef(asset_id="img:" + "b" * 20, offset=1)],
    )
    return DocumentSample(
        document_id=doc,
        records=[
            Table(record_id="3" * 64, source=source, rows=[Row(number=1, role="header", cells=[cell])]),
            Prose(record_id="2" * 64, source=source, text="Plain text\nSecond line"),
        ],
        pending_reviews=[],
    )


def test_release_and_rollback_are_atomic_and_page_scoped(release_db, reader):
    doc, other = "a" * 64, "b" * 64
    original, replacement = make_sample(doc), make_sample(doc, "002")
    v1, v2 = (stage_sample(release_db, sample) for sample in (original, replacement))
    with pytest.raises(ReleaseRejected, match="requires a validated"):
        activate_sample(release_db, doc, v1, expected_generation=0)
    with release_db.transaction():
        for version in (v1, v2):
            validate_sample(release_db, doc, version)
        assert release_db.execute("SELECT to_regclass('pg_temp.projection_records')").fetchone() == (None,)
    assert read_published_page(reader, doc, 2) == []
    assert activate_sample(release_db, doc, v1, expected_generation=0) == Head(v1, 1)
    assert read_published_page(reader, doc, 2) == [r.model_dump() for r in original.records]
    assert read_published_page(reader, doc, 1) == []
    assert read_published_page(reader, other, 2) == []
    with pytest.raises(ReleaseRejected, match="previously published"):
        activate_sample(release_db, doc, v2, expected_generation=1, rollback=True)

    # The reader sees only the committed head while a publisher holds the lock.
    with release_db.transaction(force_rollback=True):
        assert activate_sample(release_db, doc, v2, expected_generation=1) == Head(v2, 2)
        assert read_published_page(reader, doc, 2) == [r.model_dump() for r in original.records]
    with pytest.raises(ReleaseRejected, match="previously published"):
        activate_sample(release_db, doc, v2, expected_generation=1, rollback=True)
    assert activate_sample(release_db, doc, v2, expected_generation=1) == Head(v2, 2)
    assert read_published_page(reader, doc, 2) == [r.model_dump() for r in replacement.records]
    assert activate_sample(release_db, doc, v2, expected_generation=2) == Head(v2, 2)
    assert activate_sample(release_db, doc, v1, expected_generation=2, rollback=True) == Head(v1, 3)
    assert read_published_page(reader, doc, 2) == [r.model_dump() for r in original.records]
    with pytest.raises(ReleaseRejected, match="Stale"):
        activate_sample(release_db, doc, v1, expected_generation=1)
    assert stage_sample(release_db, original) == v1
    validate_sample(release_db, doc, v1)
    with release_db.transaction():
        assert release_db.execute(
            "SELECT count(*) FROM projection_rehearsal.records WHERE document_id = %s", (doc,)
        ).fetchone() == (4,)


def test_pending_and_invalid_versions_do_not_replace_the_active_sample(release_db, reader):
    doc = "c" * 64
    original = make_sample(doc)
    active = stage_sample(release_db, original)
    validate_sample(release_db, doc, active)
    activate_sample(release_db, doc, active, expected_generation=0)

    mixed = make_sample(doc, "003")
    mixed.pending_reviews.append(
        PendingReview(document_id=doc, pdf_page=3, content_id="c:" + "c" * 20, reason="crossing_span")
    )
    blocked = stage_sample(release_db, mixed)
    assert stage_sample(release_db, mixed) == blocked
    with pytest.raises(ReleaseRejected, match="unresolved reviews"):
        validate_sample(release_db, doc, blocked)
    with pytest.raises(ReleaseRejected, match="requires a validated"):
        activate_sample(release_db, doc, blocked, expected_generation=1)
    with pytest.raises(psycopg.errors.ForeignKeyViolation), release_db.transaction():
        release_db.execute(
            "INSERT INTO projection_rehearsal.publications (document_id, version_id) VALUES (%s, %s)",
            (doc, blocked),
        )
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        reader.execute("SELECT pending_reviews FROM projection_rehearsal.versions")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        reader.execute("SELECT payload FROM projection_rehearsal.records")

    bad = stage_sample(release_db, make_sample(doc, "004", bad_span=True))
    for _ in range(2):
        with pytest.raises(ValueError, match="extends beyond"):
            validate_sample(release_db, doc, bad)
        assert read_published_page(reader, doc, 2) == [r.model_dump() for r in original.records]
    with release_db.transaction():
        assert release_db.execute(
            "SELECT state FROM projection_rehearsal.versions WHERE document_id = %s AND version_id = %s", (doc, bad)
        ).fetchone() == ("staged",)
    fixed = make_sample(doc, "004")
    corrected = stage_sample(release_db, fixed)
    assert corrected != bad
    validate_sample(release_db, doc, corrected)
    assert activate_sample(release_db, doc, corrected, expected_generation=1) == Head(corrected, 2)
    assert read_published_page(reader, doc, 2) == [r.model_dump() for r in fixed.records]


def test_concurrent_publishers_cannot_overwrite_a_newer_head(release_db, reader):
    doc = "d" * 64
    samples = [make_sample(doc, text) for text in ("005", "006")]
    versions = [stage_sample(release_db, sample) for sample in samples]
    for version in versions:
        validate_sample(release_db, doc, version)
    dsn = release_db.info.dsn
    ready = Barrier(len(versions), timeout=5)

    def publish(version):
        with psycopg.connect(dsn) as db:
            ready.wait()
            try:
                return activate_sample(db, doc, version, expected_generation=0)
            except ReleaseRejected as exc:
                return str(exc)

    with ThreadPoolExecutor(max_workers=len(versions)) as pool:
        outcomes = list(pool.map(publish, versions))
    winner = [outcome for outcome in outcomes if isinstance(outcome, Head)]
    assert len(winner) == 1
    assert "Stale publication generation" in outcomes
    expected = samples[versions.index(winner[0].version_id)]
    assert read_published_page(reader, doc, 2) == [r.model_dump() for r in expected.records]


def test_validation_checks_persisted_page_and_document_identity(release_db, reader):
    doc = "e" * 64
    sample = make_sample(doc)
    with pytest.raises(ValueError, match="only records and reviews"):
        stage_sample(release_db, sample.model_copy(update={"document_id": "f" * 64}))
    version = stage_sample(release_db, sample)
    with release_db.transaction():
        release_db.execute(
            "UPDATE projection_rehearsal.records SET pdf_page = 9 WHERE document_id = %s AND version_id = %s",
            (doc, version),
        )
    with pytest.raises(ValueError, match="fingerprint"):
        validate_sample(release_db, doc, version)
    assert read_published_page(reader, doc, 9) == []
