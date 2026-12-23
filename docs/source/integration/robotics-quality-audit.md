<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Robotics corpus quality checks

Use these checks to review the robotics curation pipeline before changing published data. The checks operate on local artifacts, read-only storage snapshots, or staging output. They do not start retrieval ingestion or send content to an embedding provider. Reports may contain internal identifiers or corpus text; keep them out of Git.

## Data boundaries

- **Source and evidence:** retain the original PDF and unmodified MinerU output in S3. Offline checks may use local copies to verify layout, page coverage, and provenance.
- **Formal corpus:** PostgreSQL holds the documents and curated structures used by downstream consumers. The present retrieval service reads formal chunks and image metadata; table row extraction still runs in the retrieval layer. The table projection below is a staging contract, not a PostgreSQL schema or a retrieval API.
- **Derived retrieval state:** the loopback service uses Chroma and a local SQLite index. A `ready` index status says ingestion completed, not that source interpretation was correct. See [local retrieval](robotics-local-retrieval.md) for the current indexing workflow.

## Artifact and storage checks

Run from the repository root:

```bash
.venv/bin/python pipelines/robotics/curation/audit_curated_quality.py \
  robotics_library/curator_trials > /tmp/robotics-curation-audit.json
.venv/bin/python pipelines/robotics/storage/audit_library_inventory.py \
  > /tmp/robotics-inventory-audit.json
```

The artifact audit validates Pydantic record schemas, report counts, duplicate IDs, section references and cycles, page ranges, chunk sources, and image-group references. It cannot detect an entirely absent curated directory. The inventory audit compares local reports, PostgreSQL rows, and S3 keys. It checks inventory and references, not object bytes or semantic correctness. Run during an idle sync window: the database read-only snapshot does not make the S3 listing or local files part of the same transaction. Unreferenced objects are review findings, not authorization to delete. Both commands return 0 for a nonempty clean inspection, 1 for findings or an empty inspection, and 2 for audit setup failure.

## Language comparison

The production curator uses a Han/ASCII ratio as a `zh`/`en` heuristic unless given a manual language override; catalog language comes from the source index. These fields can disagree. Treat the heuristic as a coarse signal, not a verified language label.

To compare the labels without changing them, run Curator's `FastTextLangId` in an isolated environment with a local fastText model:

```bash
<isolated-python> pipelines/robotics/curation/shadow_language_audit.py robotics_library/curator_trials \
  --curator-source <path-to-nemo_curator-source> --model <path-to-lid.176.ftz> > /tmp/robotics-langid-shadow.json
```

The shadow command records predictions, scores, and the model file hash. It samples the first chunk characters, not a balanced sample of a document. Exit 0 means the discovered reports were compared, not that labels agree or predictions are accurate. An ARM64/CPython 3.13 test built `fasttext-wheel==0.9.2` in isolation with `CXXFLAGS='-include cstdint'`; this is not a supported production dependency profile. Production use would require a reproducible environment, reviewed model licensing, and evaluation against independent labels, including short, empty and multilingual inputs. The checked-in language strings are smoke cases, not document ground truth.

## Table structure and source layout checks

The shadow HTML adapter uses Beautiful Soup and pandas/lxml. It gives pandas cell tokens rather than original text, so expanding spans does not coerce identifiers such as `001` or numeric spelling such as `2.00`. Actual cell text is recovered from the source HTML after whitespace normalization. The adapter does not infer that the first row is a header.

```bash
.venv/bin/python -m pipelines.robotics.retrieval.evaluate_table_parsers \
  tests/robotics_knowledge/curation/quality_fixtures/table_grid_cases.json
.venv/bin/python -m pipelines.robotics.retrieval.evaluate_table_parsers \
  --sample-postgres 4 > /tmp/robotics-table-shadow.json
.venv/bin/python pipelines/robotics/retrieval/audit_table_source_layout.py \
  robotics_library tests/robotics_knowledge/curation/quality_fixtures/table_source_layout_cases.json \
  > /tmp/robotics-table-source-layout.json
```

The PostgreSQL mode samples deterministically per document and records differences, source pages and layout hints without emitting table text. Hint row numbers refer to the original HTML, not the expanded grid or the PDF. Full-width blank cells and notice labels are review hints; no rows are suppressed. Explicit HTML header markup is reported separately. The PDF audit verifies the raw PDF hash and MinerU source references, then uses pdfplumber to detect vector grids with centers inside the MinerU region. It reports nested detections separately. Grid absence is not proof of table absence, particularly for scanned or borderless tables.

The reviewed fixture set includes original PDF pages where MinerU groups two tables into one region, adds a standalone notice to a table region, or labels prose as a table. It also includes ordinary merged-cell data. In-cell notices are part of their data rows. A visible warning elsewhere on the page is not evidence that it belongs to a particular row. Use source layout to distinguish these cases; neither `colspan` nor a notice label alone is sufficient.

## Stage reviewed table projections

```bash
.venv/bin/python -m pipelines.robotics.curation.stage_table_projection \
  robotics_library/curator_trials tests/robotics_knowledge/curation/quality_fixtures/table_projection_review_plan.json \
  > /tmp/robotics-table-projection-v1.json
```

The staging command takes an explicit review plan, checks the source content ID and page reference, and requires each original row to be assigned exactly once. It writes a JSON bundle to stdout with stable IDs, source document and page, ordered rows, explicitly reviewed header roles, anchored cell text and spans, and separate notice records. It rejects media, changed content, unassigned rows, nonempty spacers, and spans crossing a reviewed table boundary. It does not project raw HTML or parser-specific metadata. The five text-only review cases stage seven tables and one independent notice. Illustrated tables and prose regions are outside this staging plan; they are not omitted from or altered in the formal corpus.

## Verify the projection in PostgreSQL

Pass a staged bundle to the PostgreSQL round-trip check. It requires PostgreSQL server binaries (`initdb`, `pg_ctl`) and a non-root OS user:

```bash
.venv/bin/python -m pipelines.robotics.storage.verify_table_projection_postgres \
  /tmp/robotics-table-projection-v1.json --postgres-bin "$(pg_config --bindir)"
```

The command starts a disposable PostgreSQL cluster on a private Unix socket with TCP disabled. It does not read `deploy/.env` or connect to the formal library. It checks the bundle schema, loads temporary record, row and cell tables, and verifies foreign keys, ordered row numbering and non-overlapping, in-bounds spans. Then it reads back records by document ID and PDF page and compares the normalized payloads exactly, including cell text and independent notices. The cluster is shut down and removed on exit; the summary contains counts, not corpus text. The integration tests run when local server binaries are available (set `ROBOTICS_TEST_POSTGRES_BIN` to select them).

The bundle and PostgreSQL check are **staging-only**. PostgreSQL has no published table projection yet. Before promotion, validate image asset references and non-table text handling, then implement a catalog projection for accepted records. The future retrieval adapter should read that typed projection without reparsing MinerU output. Keep source references in the formal records; preserve detailed review and parser evidence offline. Validate retrieval separately before any index cutover or external embedding calls.
