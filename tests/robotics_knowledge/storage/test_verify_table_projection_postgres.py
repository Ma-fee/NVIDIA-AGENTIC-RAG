# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError

from pipelines.robotics.curation.table_projection_contract import Cell
from pipelines.robotics.curation.table_projection_contract import ImageRef
from pipelines.robotics.curation.table_projection_contract import Notice
from pipelines.robotics.curation.table_projection_contract import Prose
from pipelines.robotics.curation.table_projection_contract import Row
from pipelines.robotics.curation.table_projection_contract import Source
from pipelines.robotics.curation.table_projection_contract import StagingBundle
from pipelines.robotics.curation.table_projection_contract import Table
from pipelines.robotics.storage.verify_table_projection_postgres import disposable_postgres
from pipelines.robotics.storage.verify_table_projection_postgres import read_page
from pipelines.robotics.storage.verify_table_projection_postgres import verify_bundle


@pytest.fixture(scope="module")
def postgres():
    if os.geteuid() == 0:
        pytest.skip("initdb requires a non-root user")
    configured = os.environ.get("ROBOTICS_TEST_POSTGRES_BIN")
    pg_config = shutil.which("pg_config")
    if configured:
        bin_dir = Path(configured)
    elif pg_config:
        bindir = subprocess.check_output([pg_config, "--bindir"], text=True, timeout=5).strip()
        bin_dir = Path(bindir)
    else:
        pytest.skip("PostgreSQL server binaries are not installed")
    if not all((bin_dir / name).is_file() for name in ("initdb", "pg_ctl")):
        pytest.skip("PostgreSQL server binaries are not installed")
    with disposable_postgres(bin_dir) as db:
        yield db


def sample_bundle() -> StagingBundle:
    source = Source(document_id="a" * 64, pdf_page=2)
    image = ImageRef(asset_id="img:" + "d" * 20, offset=0)
    table = Table(
        record_id="4" * 64,
        source=source,
        rows=[
            Row(
                number=1,
                role="header",
                cells=[Cell(column=1, row_span=1, column_span=2, text="部件", images=[image])],
            ),
            Row(number=2, role="data", cells=[Cell(column=2, row_span=1, column_span=1, text="001")]),
        ],
    )
    return StagingBundle(
        projection_version=2,
        staging_only=True,
        source_cases=2,
        counts={"table": 1, "notice": 2, "prose": 1},
        records=[
            table,
            Notice(record_id="2" * 64, source=source, text="注意：核对源文档。", images=[image]),
            Prose(record_id="1" * 64, source=source, text="Context\nPlain text"),
            Notice(record_id="3" * 64, source=Source(document_id="b" * 64, pdf_page=2), text="Other document"),
        ],
        pending_reviews=[],
    )


def test_bundle_rejects_extra_fields_and_invalid_inventory():
    data = sample_bundle().model_dump()
    with pytest.raises(ValidationError, match="Extra inputs"):
        StagingBundle.model_validate({**data, "raw_html": "<table></table>"})
    with pytest.raises(ValidationError, match="inventory"):
        StagingBundle.model_validate({**data, "counts": {"table": 2, "notice": 2}})


def test_postgres_roundtrip_is_page_scoped_and_preserves_text(postgres):
    bundle = sample_bundle()
    with postgres.transaction():
        result = verify_bundle(postgres, bundle)
        assert result["exact_page_readback"] is True
        assert result["image_refs"] == 2
        assert read_page(postgres, "a" * 64, 2) == [record.model_dump() for record in bundle.records[:3]]
        assert read_page(postgres, "a" * 64, 3) == []
        assert postgres.execute("SELECT inet_server_addr()").fetchone() == (None,)
    with postgres.transaction():
        assert postgres.execute("SELECT to_regclass('pg_temp.projection_records')").fetchone() == (None,)


@pytest.mark.parametrize(
    ("bad_rows", "reason"),
    [
        ([Row(number=2, role="data", cells=[])], "contiguous"),
        ([Row(number=1, role="data", cells=[Cell(column=1, row_span=2, column_span=1, text="x")])], "beyond"),
        (
            [
                Row(
                    number=1,
                    role="data",
                    cells=[
                        Cell(column=1, row_span=1, column_span=2, text="x"),
                        Cell(column=2, row_span=1, column_span=1, text="y"),
                    ],
                )
            ],
            "overlap",
        ),
    ],
)
def test_postgres_rejects_invalid_geometry(postgres, bad_rows, reason):
    bundle = sample_bundle()
    table = bundle.records[0]
    assert isinstance(table, Table)
    table.rows = bad_rows
    with pytest.raises(ValueError, match=reason), postgres.transaction():
        verify_bundle(postgres, bundle)
