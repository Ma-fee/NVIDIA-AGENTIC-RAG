<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Robotics corpus quality checks

Use these checks to review the robotics curation pipeline before changing published data. The checks operate on local artifacts, read-only storage snapshots, or staging output. They do not start retrieval ingestion or send content to an embedding provider. Reports may contain internal identifiers or corpus text; keep them out of Git.

## Data boundaries

- **Source and evidence:** retain the original PDF and unmodified MinerU output in S3. Offline checks may use local copies to verify layout, page coverage, and provenance.
- **Formal corpus:** PostgreSQL holds the documents and curated structures used by downstream consumers. The present retrieval service reads formal chunks and image metadata; table row extraction still runs in the retrieval layer. The table projection below is a staging contract, not a published PostgreSQL schema or a retrieval API.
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

### Compare table-of-contents exclusions

The current curator still uses its existing text-heading state for table-of-contents removal. The following audit is a read-only comparison; it does not rewrite curated artifacts. It uses top-level PDF bookmarks to bound the contents section, checks page-numbered entry blocks against internal PDF link rectangles, and stops the window at the next top-level bookmark. A repeated header alone is insufficient. Uncertain pages remain pending for review.

```bash
.venv/bin/python -m pipelines.robotics.curation.shadow_toc_audit \
  robotics_library tests/robotics_knowledge/curation/quality_fixtures/toc_review_points.json \
  > /tmp/robotics-toc-shadow.json
```

The comparison checks the PDF digest and page count, complete MinerU v1 segment coverage, and reviewed element positions. In the current 54-document corpus, 52 PDFs have a usable top-level bookmark window and 14 manually checked points match. The candidate retains two regions with nonempty MinerU table HTML that the current filter suppresses; PDF review found that one is prose and the other is a data table. It also marks some continuation content for review when the source page cannot independently establish the boundary. This is an exclusion shadow, not a replacement curation run or proof that all retained text is correct. Keep it separate from formal output until a broader sample covers outline gaps, languages, link layouts and pages where headings and links are split across MinerU elements.

The shared local-part reader verifies source hashes, complete non-overlapping page ranges, and each element's page before downstream offline tools consume the v1 content lists. It does not alter those lists.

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

The reviewed fixture set includes original PDF pages where MinerU groups two tables into one region, adds a standalone notice to a table region, or labels prose as a table. It also includes ordinary merged-cell data. In-cell notices are part of their data rows. A visible warning elsewhere on the page is not evidence that it belongs to a particular row. Use source layout to distinguish these cases; neither `colspan` nor a notice label alone is sufficient. The layout audit exits nonzero when geometry disagrees with the reviewed labels. For example, on `3HAC052610-001` PDF page 54, pdfplumber detects a small grid in the warning icon, not a data table. Keep the PDF-reviewed label and report the discrepancy rather than tuning the detector to hide it.

## Stage reviewed table projections

```bash
.venv/bin/python -m pipelines.robotics.curation.stage_table_projection \
  robotics_library/curator_trials tests/robotics_knowledge/curation/quality_fixtures/table_projection_review_plan.json \
  > /tmp/robotics-table-projection.json
```

The review plan assigns each source row once: to a table range with explicit header rows, an independent notice (which may span adjacent source rows), a prose record, or an empty spacer. Spacers may not contain text or images. The bundle includes stable record IDs, source document and PDF page, ordered rows, and anchored cell spans. Text and notices are separate records when the review calls for it; a notice genuinely inside a table is not automatically removed. Raw HTML and local image paths do not enter the normalized records.

For illustrated cases, the plan lists reviewed asset IDs in source order. An embedded image must match an asset occurrence at the same PDF page, parse part and source element. The staging verifier checks the local file's RGB pixel identity against that asset ID; it does not fetch an HTML URL. Cell and notice images keep the document-scoped asset ID, the zero-based Unicode offset in the normalized text, and source alternative text if present. This preserves the order of images and nearby text without inventing captions. It does not validate published S3 object references.

The plan covers illustrated tables, in-cell and standalone warnings, a two-row notice-only region, and footnotes recovered as prose. Cases with ambiguous occurrences, unresolved assets, unsupported media, crossing row spans, or explicit PDF review findings are listed under `pending_reviews` with document, page, content ID and reason; none of that case's records are staged. A source image can have a valid asset ID and still belong to the wrong row. A list that has lost its item boundaries is not reconstructed from punctuation or numbering guesses. A stale content ID or invalid row assignment is a hard failure rather than a quiet omission.

### Check the reviewed outcomes

```bash
.venv/bin/python -m pipelines.robotics.curation.audit_projection_review \
  robotics_library/curator_trials \
  tests/robotics_knowledge/curation/quality_fixtures/table_projection_review_plan.json \
  tests/robotics_knowledge/curation/quality_fixtures/table_projection_expectations.json \
  > /tmp/robotics-table-projection-regression.json
```

The separate expectations file records the PDF findings and checks each staged case, not just totals. Accepted cases must match record kind and order, table row and header positions, and the cells containing images. Held cases must have the expected reason and no staged records. The check fails on missing or extra cases and unexpected outcomes; its report does not emit corpus text. This stratified sample is a regression check for reviewed boundaries, not an accuracy estimate or a corpus-wide publishing decision.

## Verify the projection in PostgreSQL

Pass a staged bundle to the PostgreSQL round-trip check. It requires PostgreSQL server binaries (`initdb`, `pg_ctl`) and a non-root OS user:

```bash
.venv/bin/python -m pipelines.robotics.storage.verify_table_projection_postgres \
  /tmp/robotics-table-projection.json --postgres-bin "$(pg_config --bindir)"
```

The command starts a disposable PostgreSQL cluster on a private Unix socket with TCP disabled. It does not read `deploy/.env` or connect to the formal library. It checks the bundle schema, loads temporary record, row and cell tables, and verifies foreign keys, ordered row numbering and non-overlapping, in-bounds spans. Then it reads back records by document ID and PDF page and compares the ordered normalized payloads exactly, including cell text, image references, prose and independent notices. Pending cases do not enter the staging tables. The cluster is shut down and removed on exit; the summary contains counts, not corpus text. The integration tests run when local server binaries are available (set `ROBOTICS_TEST_POSTGRES_BIN` to select them).

## Rehearse document release and rollback

Use the same staged bundle to exercise the release lifecycle in a new **disposable** PostgreSQL cluster:

```bash
.venv/bin/python -m pipelines.robotics.storage.rehearse_projection_release \
  /tmp/robotics-table-projection.json --postgres-bin "$(pg_config --bindir)"
```

The rehearsal schema is not a migration. The command accepts no target DSN, uses only a private Unix socket, and emits counts rather than record text. It needs at least one clean multi-page sample and one sample with pending reviews. It stages each document separately, checks the reader view before and after activation, then activates a second sample version and rolls back. The second version contains a subset of the first version's reviewed pages; the rehearsal treats each version as a complete **sample**, never as a complete document corpus.

- **Stage:** a version identifies the ordered normalized records and pending reasons for one document. Restaging identical input returns the same version without adding rows or resetting its status. Any pending review holds the entire sample, including otherwise accepted records.
- **Validate:** the staged rows must match the version fingerprint and page inventory, then pass the same normalized PostgreSQL round-trip and geometry checks. Failure leaves the version staged and the active pointer unchanged. A transient failure can be retried; a content correction creates a new version. A held version remains as review evidence rather than being edited in place.
- **Publish or roll back:** a single transaction switches the document's active pointer. The caller supplies the generation it observed; concurrent or stale changes are rejected, including after a rollback. A rollback target must have been published before for that document. After an uncertain commit, reconcile the current pointer and generation before retrying. The sample reader can select only the view of active page records, not staged records or review reasons.

## Audit table coverage across the full PDF

Run the offline coverage audit before treating a reviewed sample as a complete table projection:

```bash
.venv/bin/python -m pipelines.robotics.curation.audit_table_release_coverage \
  robotics_library tests/robotics_knowledge/curation/quality_fixtures/table_projection_review_plan.json \
  --gap-reviews tests/robotics_knowledge/curation/quality_fixtures/table_gap_pdf_reviews.json \
  > /tmp/robotics-table-release-coverage.json
```

For every indexed PDF, the audit verifies the local file digest and page count, checks that completed MinerU segments cover all pages exactly once, and compares raw table regions with curated table chunk occurrences. Matching uses PDF page, segment, element index and bounding box. A reviewed page/content pair clears a region only when it uniquely identifies the source, matches the raw inventory and produces accepted staging records. Regions lacking curated output are listed even if the raw table body is empty, since only PDF review can determine whether the region may be excluded. Repeated content on one page, unreviewed regions and pending cases remain visible as separate findings. The command returns 1 for incomplete coverage or a document inventory error, 2 for setup or review-plan failure, and 0 when the local checks cover all detected regions. The report contains source coordinates and counts, not corpus text.

The optional `--gap-reviews` file records the visible PDF layout of missing regions. Each review is bound to the verified document digest, PDF page, parse part, element index, bounding box and the presence of table HTML. Duplicate or stale annotations fail the audit. The report labels the matched regions but leaves all of them in `missing_curated_source`. Even a heading-only region needs its navigation or text coverage checked before approving the document.

For the current 54-document corpus, visual review of the 85 regions across 27 PDFs found 43 table regions, 11 mixed regions (for example, prose near a grid, separate warnings, or multiple grids), 23 prose or definition blocks, 6 heading-only regions and 2 uncertain regions. Of the 83 regions without v1 table HTML, 42 are classified as table regions. For 54 of the 83, a MinerU v2 item with the same box also lacks table HTML; the other 29 have no v2 list. Neither an empty table body nor a PDF region label supplies the missing structured content.

The two regions with HTML are different recovery cases. On `3HAC050917-010` PDF page 19, the region is introductory prose with field labels. The HTML flattens paragraph/list boundaries, so its prose projection is not ready. On `3HAC065040-010` page 20, the local heading `目录` introduces a data table, not the document's table of contents. In a local probe, the existing projector produced seven rows and three columns; cell text matched the PDF vector grid after Unicode and whitespace normalization, and disposable PostgreSQL read back the projected records exactly. Neither probe modifies the formal corpus or clears the release gate.

This audit accounts for **detected table regions only**; it cannot find tables absent from MinerU output, assert PDF fidelity, or approve prose or an entire document. The formal catalog has no published projection yet. Before production release, verify full-document coverage and document/page/asset provenance, check image references against the formal asset catalog and S3, and review the production schema and privileges. The rehearsal and audit provide no production writer or retrieval cutover. The future retrieval adapter should consume the published normalized records without reparsing MinerU output. Validate it separately before any index cutover or external embedding calls.
