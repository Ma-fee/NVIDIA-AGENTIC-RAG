# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Round-trip a staged table bundle in a disposable, socket-only PostgreSQL cluster."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
from collections import defaultdict
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import psycopg
from psycopg.types.json import Jsonb

from pipelines.robotics.curation.table_projection_contract import Notice
from pipelines.robotics.curation.table_projection_contract import Prose
from pipelines.robotics.curation.table_projection_contract import StagingBundle
from pipelines.robotics.curation.table_projection_contract import Table
from pipelines.robotics.curation.table_projection_contract import TextRecord

_SCHEMA = Path(__file__).with_name("table_projection_staging.sql")
_PORT = 5432  # private Unix socket only; the server has no TCP listener
_ROLE = "robotics_stage"


@contextmanager
def disposable_postgres(bin_dir: Path):
    """Bootstrap a new cluster, without taking a DSN or using project connection settings."""
    if any(os.environ.get(name) for name in ("PGHOSTADDR", "PGSERVICE")):
        raise ValueError("Unset PGHOSTADDR and PGSERVICE before creating a disposable cluster")
    with TemporaryDirectory(prefix="robotics-pg-", dir="/tmp") as directory:
        root = Path(directory)
        data = root / "data"
        pg_ctl = str(bin_dir / "pg_ctl")
        # The socket and cluster live in a private directory owned by this user.
        subprocess.run(
            [str(bin_dir / "initdb"), "-D", str(data), "-U", _ROLE, "--auth=trust", "--encoding=UTF8", "--no-locale"],
            check=True,
            capture_output=True,
            timeout=40,
        )
        options = shlex.join(
            ["-k", directory, "-p", str(_PORT), "-c", "listen_addresses=", "-c", "unix_socket_permissions=0700"]
        )
        try:
            subprocess.run(
                [pg_ctl, "-D", str(data), "-l", str(root / "server.log"), "-o", options, "-t", "20", "-w", "start"],
                check=True,
                capture_output=True,
                timeout=25,
            )
            with psycopg.connect(host=directory, port=_PORT, user=_ROLE, dbname="postgres", connect_timeout=5) as db:
                if db.info.host != directory or db.info.hostaddr:
                    raise RuntimeError("Expected a connection to the private Unix socket")
                yield db
        finally:
            if (data / "postmaster.pid").exists():
                subprocess.run(
                    [pg_ctl, "-D", str(data), "-m", "immediate", "-t", "10", "-w", "stop"],
                    check=True,
                    capture_output=True,
                    timeout=15,
                )


def _check_geometry(db: psycopg.Connection) -> None:
    contiguous = db.execute(
        """SELECT record_id FROM pg_temp.projection_rows GROUP BY record_id
           HAVING min(row_number) <> 1 OR max(row_number) <> count(*) LIMIT 1"""
    ).fetchone()
    if contiguous:
        raise ValueError("Table row numbers must be contiguous and start at one")
    overrun = db.execute(
        """WITH sizes AS (SELECT record_id, max(row_number) AS last_row FROM pg_temp.projection_rows GROUP BY record_id)
           SELECT 1 FROM pg_temp.projection_cells AS c JOIN sizes USING (record_id)
           WHERE c.row_number::bigint + c.row_span - 1 > sizes.last_row LIMIT 1"""
    ).fetchone()
    if overrun:
        raise ValueError("Cell row span extends beyond the table")
    overlap = db.execute(
        """WITH boxes AS (
               SELECT record_id, row_number, column_number,
                   int8range(row_number, row_number::bigint + row_span) AS y,
                   int8range(column_number, column_number::bigint + column_span) AS x
               FROM pg_temp.projection_cells
           )
           SELECT 1 FROM boxes AS a JOIN boxes AS b USING (record_id)
           WHERE (a.row_number, a.column_number) < (b.row_number, b.column_number)
             AND a.y && b.y AND a.x && b.x LIMIT 1"""
    ).fetchone()
    if overlap:
        raise ValueError("Projected cells overlap")


def read_page(db: psycopg.Connection, document_id: str, page: int) -> list[dict]:
    """Read only the normalized, citation-ready records associated with this page."""
    return [
        result[0]
        for result in db.execute(
            """SELECT payload FROM pg_temp.projection_page_records
               WHERE document_id = %s AND pdf_page = %s ORDER BY ordinal""",
            (document_id, page),
        )
    ]


def verify_records(db: psycopg.Connection, records: Sequence[Table | Notice | Prose]) -> dict:
    if not records:
        raise ValueError("No accepted records to verify")
    db.execute(_SCHEMA.read_text(encoding="utf-8"))
    rows = []
    cells = []
    image_refs = 0
    for record in records:
        if isinstance(record, Table):
            for row in record.rows:
                rows.append((record.record_id, row.number, row.role))
                for cell in row.cells:
                    image_refs += len(cell.images)
                    cells.append(
                        (
                            record.record_id,
                            row.number,
                            cell.column,
                            cell.row_span,
                            cell.column_span,
                            cell.text,
                            Jsonb([image.model_dump() for image in cell.images]),
                        )
                    )
        else:
            image_refs += len(record.images)
    with db.cursor() as cursor:
        cursor.executemany(
            """INSERT INTO pg_temp.projection_records
               (record_id, document_id, pdf_page, ordinal, kind, text_content, images)
               VALUES (%s, %s, %s, %s, %s, %s, %s)""",
            [
                (
                    record.record_id,
                    record.source.document_id,
                    record.source.pdf_page,
                    ordinal,
                    record.kind,
                    record.text if isinstance(record, TextRecord) else None,
                    Jsonb([image.model_dump() for image in record.images] if isinstance(record, TextRecord) else []),
                )
                for ordinal, record in enumerate(records, 1)
            ],
        )
        cursor.executemany("INSERT INTO pg_temp.projection_rows (record_id, row_number, role) VALUES (%s,%s,%s)", rows)
        cursor.executemany(
            """INSERT INTO pg_temp.projection_cells
               (record_id, row_number, column_number, row_span, column_span, cell_text, images)
               VALUES (%s,%s,%s,%s,%s,%s,%s)""",
            cells,
        )
    _check_geometry(db)
    expected = defaultdict(list)
    for record in records:
        expected[(record.source.document_id, record.source.pdf_page)].append(record.model_dump())
    if any(read_page(db, *page) != payload for page, payload in expected.items()):
        raise ValueError("Ordered page readback does not exactly match the staged bundle")
    return {
        "records": len(records),
        "source_pages": len(expected),
        "rows": len(rows),
        "anchored_cells": len(cells),
        "image_refs": image_refs,
        "exact_page_readback": True,
    }


def verify_bundle(db: psycopg.Connection, bundle: StagingBundle) -> dict:
    return {
        **verify_records(db, bundle.records),
        "projection_version": bundle.projection_version,
        "staging_only": True,
        "pending_reviews": len(bundle.pending_reviews),
        "counts": bundle.counts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--postgres-bin", required=True, type=Path, help="Directory containing initdb and pg_ctl")
    args = parser.parse_args()
    try:
        bundle = StagingBundle.model_validate_json(args.bundle.read_bytes())
        with disposable_postgres(args.postgres_bin) as db:
            result = verify_bundle(db, bundle)
    except (OSError, RuntimeError, ValueError, psycopg.Error, subprocess.SubprocessError) as exc:
        # The report must not expose corpus text from a failed SQL statement.
        print(json.dumps({"error_type": type(exc).__name__}))
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
