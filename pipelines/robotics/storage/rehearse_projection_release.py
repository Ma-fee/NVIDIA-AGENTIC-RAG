# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rehearse publication of reviewed samples in a disposable PostgreSQL cluster."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal

import psycopg
from psycopg.types.json import Jsonb
from pydantic import Field
from pydantic import model_validator

from pipelines.robotics.curation.table_projection_contract import Contract
from pipelines.robotics.curation.table_projection_contract import PendingReview
from pipelines.robotics.curation.table_projection_contract import ProjectionRecord
from pipelines.robotics.curation.table_projection_contract import StagingBundle
from pipelines.robotics.storage.verify_table_projection_postgres import disposable_postgres
from pipelines.robotics.storage.verify_table_projection_postgres import verify_records

_SCHEMA = Path(__file__).with_name("projection_release_rehearsal.sql")


class DocumentSample(Contract):
    scope: Literal["reviewed_sample"] = "reviewed_sample"
    projection_version: Literal[2] = 2
    document_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    records: list[ProjectionRecord]
    pending_reviews: list[PendingReview]

    @model_validator(mode="after")
    def check_scope(self) -> DocumentSample:
        if not (self.records or self.pending_reviews):
            raise ValueError("Cannot stage an empty document sample")
        if any(record.source.document_id != self.document_id for record in self.records) or any(
            review.document_id != self.document_id for review in self.pending_reviews
        ):
            raise ValueError("Sample must contain only records and reviews from its own document")
        if len({record.record_id for record in self.records}) != len(self.records):
            raise ValueError("Duplicate sample record IDs")
        if len({(review.pdf_page, review.content_id) for review in self.pending_reviews}) != len(self.pending_reviews):
            raise ValueError("Duplicate pending review sources")
        return self

    @property
    def version_id(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class Head:
    version_id: str | None
    generation: int


class ReleaseRejected(ValueError):
    """An operation was refused by the sample release policy."""


@contextmanager
def disposable_release(bin_dir: Path):
    with disposable_postgres(bin_dir) as db:
        with db.transaction():
            db.execute(_SCHEMA.read_text(encoding="utf-8"))
        yield db


def split_samples(bundle: StagingBundle) -> list[DocumentSample]:
    records = defaultdict(list)
    reviews = defaultdict(list)
    for record in bundle.records:
        records[record.source.document_id].append(record)
    for review in bundle.pending_reviews:
        reviews[review.document_id].append(review)
    return [
        DocumentSample(document_id=doc, records=records[doc], pending_reviews=reviews[doc])
        for doc in sorted(records.keys() | reviews.keys())
    ]


def stage_sample(db: psycopg.Connection, sample: DocumentSample) -> str:
    # Recheck even model instances: their lists may have been edited by the caller.
    sample = DocumentSample.model_validate(sample.model_dump())
    doc, version = sample.document_id, sample.version_id
    with db.transaction():
        db.execute("INSERT INTO projection_rehearsal.documents VALUES (%s) ON CONFLICT DO NOTHING", (doc,))
        inserted = db.execute(
            """INSERT INTO projection_rehearsal.versions (document_id, version_id, state, record_count, pending_reviews)
               VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING RETURNING version_id""",
            (
                doc,
                version,
                "review_required" if sample.pending_reviews else "staged",
                len(sample.records),
                Jsonb([review.model_dump() for review in sample.pending_reviews]),
            ),
        ).fetchone()
        if inserted:
            with db.cursor() as cursor:
                cursor.executemany(
                    """INSERT INTO projection_rehearsal.records (document_id, version_id, ordinal, pdf_page,
                                                                 record_id, payload)
                       VALUES (%s, %s, %s, %s, %s, %s)""",
                    [
                        (doc, version, ordinal, record.source.pdf_page, record.record_id, Jsonb(record.model_dump()))
                        for ordinal, record in enumerate(sample.records, 1)
                    ],
                )
    return version


def validate_sample(db: psycopg.Connection, doc: str, version: str) -> None:
    with db.transaction():
        candidate = db.execute(
            """SELECT state, record_count FROM projection_rehearsal.versions
               WHERE document_id = %s AND version_id = %s FOR UPDATE""",
            (doc, version),
        ).fetchone()
        if not candidate:
            raise ReleaseRejected("Unknown sample version")
        state, count = candidate
        if state == "review_required":
            raise ReleaseRejected("Sample has unresolved reviews")
        if state == "validated":
            return
        stored = db.execute(
            """SELECT ordinal, pdf_page, record_id, payload FROM projection_rehearsal.records
               WHERE document_id = %s AND version_id = %s ORDER BY ordinal""",
            (doc, version),
        ).fetchall()
        sample = DocumentSample(document_id=doc, records=[row[3] for row in stored], pending_reviews=[])
        if (
            len(stored) != count
            or sample.version_id != version
            or any(
                row[:3] != (index, record.source.pdf_page, record.record_id)
                for index, (row, record) in enumerate(zip(stored, sample.records, strict=True), 1)
            )
        ):
            raise ValueError("Stored sample does not match its inventory or version fingerprint")
        # Discard the verifier's temporary tables at the savepoint before marking the version ready.
        with db.transaction(force_rollback=True):
            verify_records(db, sample.records)
        db.execute(
            """UPDATE projection_rehearsal.versions SET state = 'validated'
               WHERE document_id = %s AND version_id = %s""",
            (doc, version),
        )


def activate_sample(
    db: psycopg.Connection, doc: str, version: str, *, expected_generation: int, rollback: bool = False
) -> Head:
    # Lock only the affected document. The generation detects stale writers, including after a rollback.
    with db.transaction():
        row = db.execute(
            """SELECT active_version, generation FROM projection_rehearsal.documents
               WHERE document_id = %s FOR UPDATE""",
            (doc,),
        ).fetchone()
        if not row:
            raise ReleaseRejected("Unknown sample document")
        current = Head(*row)
        if current.generation != expected_generation:
            raise ReleaseRejected("Stale publication generation")
        if current.version_id == version:
            return current
        published = db.execute(
            "SELECT 1 FROM projection_rehearsal.publications WHERE document_id = %s AND version_id = %s",
            (doc, version),
        ).fetchone()
        if rollback and not published:
            raise ReleaseRejected("Rollback requires a previously published version of this document")
        if not rollback:
            if published:
                raise ReleaseRejected("Use rollback to reactivate a historical version")
            inserted = db.execute(
                """INSERT INTO projection_rehearsal.publications (document_id, version_id)
                   SELECT document_id, version_id FROM projection_rehearsal.versions
                   WHERE document_id = %s AND version_id = %s AND state = 'validated' RETURNING version_id""",
                (doc, version),
            ).fetchone()
            if not inserted:
                raise ReleaseRejected("Publication requires a validated version of this document")
        new_head = Head(version, current.generation + 1)
        db.execute(
            "UPDATE projection_rehearsal.documents SET active_version = %s, generation = %s WHERE document_id = %s",
            (new_head.version_id, new_head.generation, doc),
        )
        return new_head


def read_published_page(db: psycopg.Connection, doc: str, page: int) -> list[dict]:
    return [
        row[0]
        for row in db.execute(
            """SELECT payload FROM projection_rehearsal.published_page_records
               WHERE document_id = %s AND pdf_page = %s ORDER BY ordinal""",
            (doc, page),
        )
    ]


def _check_readback(db: psycopg.Connection, sample: DocumentSample, pages: set[int], *, visible: bool) -> None:
    with db.transaction():
        db.execute("SET LOCAL ROLE projection_sample_reader")
        for page in pages:
            expected = [r.model_dump() for r in sample.records if visible and r.source.pdf_page == page]
            if read_published_page(db, sample.document_id, page) != expected:
                raise ValueError("Published sample does not match expected page records")


def rehearse(db: psycopg.Connection, bundle: StagingBundle) -> dict:
    samples = split_samples(bundle)
    follow_up = next(
        (s for s in samples if not s.pending_reviews and len({r.source.pdf_page for r in s.records}) > 1), None
    )
    if not follow_up or not any(sample.pending_reviews for sample in samples):
        raise ValueError("Rehearsal needs a clean multi-page sample and a sample with pending reviews")
    published = held = 0
    for sample in samples:
        doc = sample.document_id
        pages = {r.source.pdf_page for r in sample.records} | {r.pdf_page for r in sample.pending_reviews}
        version = stage_sample(db, sample)
        _check_readback(db, sample, pages, visible=False)
        if sample.pending_reviews:
            try:
                activate_sample(db, doc, version, expected_generation=0)
            except ReleaseRejected:
                held += 1
            else:
                raise RuntimeError("Sample with pending reviews became visible")
            _check_readback(db, sample, pages, visible=False)
        else:
            validate_sample(db, doc, version)
            _check_readback(db, sample, pages, visible=False)
            activate_sample(db, doc, version, expected_generation=0)
            _check_readback(db, sample, pages, visible=True)
            published += 1

    # Use a strict subset of reviewed pages to exercise a distinct version without inventing corpus text.
    first_page = follow_up.records[0].source.pdf_page
    second = DocumentSample(
        document_id=follow_up.document_id,
        records=[r for r in follow_up.records if r.source.pdf_page == first_page],
        pending_reviews=[],
    )
    pages = {r.source.pdf_page for r in follow_up.records}
    version = stage_sample(db, second)
    validate_sample(db, second.document_id, version)
    _check_readback(db, follow_up, pages, visible=True)
    head = activate_sample(db, second.document_id, version, expected_generation=1)
    _check_readback(db, second, pages, visible=True)
    activate_sample(db, second.document_id, follow_up.version_id, expected_generation=head.generation, rollback=True)
    _check_readback(db, follow_up, pages, visible=True)
    return {
        "scope": "disposable_reviewed_samples_only",
        "documents_staged": len(samples),
        "documents_published_in_rehearsal": published,
        "documents_held_for_review": held,
        "pending_reviews": len(bundle.pending_reviews),
        "exact_active_page_readback": True,
        "rollback_verified": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--postgres-bin", required=True, type=Path, help="Directory containing initdb and pg_ctl")
    args = parser.parse_args()
    try:
        bundle = StagingBundle.model_validate_json(args.bundle.read_bytes())
        with disposable_release(args.postgres_bin) as db:
            report = rehearse(db, bundle)
    except (OSError, RuntimeError, ValueError, psycopg.Error, subprocess.SubprocessError) as exc:
        print(json.dumps({"error_type": type(exc).__name__}))
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
