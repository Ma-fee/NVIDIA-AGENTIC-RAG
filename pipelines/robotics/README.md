<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Robotics offline data pipelines

These are operational data-preparation and evaluation scripts, not deployed services. They use
the layered package under `services/robotics_knowledge/` for persistence and retrieval
contracts.

```text
pipelines/robotics/
  acquisition/   PDF discovery, download, validation and index utilities
  parsing/       MinerU VLM parser and heartbeat watchdog
  curation/      Curator-based cleaning, deduplication and chunking
  storage/       S3/PostgreSQL sync, inventory audits and local cleanup
  retrieval/     Read-only retrieval evaluation and index audits

src/robotics_meta_harness/
  dataset/       Independent evidence-grounded dataset authoring and publication
  target/        Retrieval QA agent evolved and evaluated by the Harness
  meta/          Autonomous coding agent and candidate lineage
  evaluation/    Host-owned evaluation contracts, evaluator and gateway
  sandbox_service/  Trusted isolated worker pool
```

Command names identify an action and its target: `sync_library` writes corpus
storage, `audit_library_inventory` inspects it, and `cleanup_redundant` previews
removals unless explicitly applied. Keep deployed command paths stable; put reusable
artifact classification in `robotics_knowledge.domain.artifacts` instead of importing
it from another command or a write workflow. In `curation/`, the imperative
module `curate_mineru_document.py` is the stable CLI and owns optional sync;
`document_curation.py` owns the local artifact workflow, and `embedding_chunks.py`
implements chunking. The document workflow itself does not write to S3 or PostgreSQL.

| Stage | Reads | Produces / resumes from |
| --- | --- | --- |
| Acquisition | Document metadata and source PDFs | Local `pdf_originals/` and `metadata/document_index.json` |
| Parsing | Original PDFs | MinerU parts and per-part state under `parsed/` |
| Curation | Complete, source-matching parts | Curated output for sync; the batch skips documents already curated in PostgreSQL |
| Storage sync | Local source, parse and curated artifacts | PostgreSQL curated records and S3 objects; separate from retrieval ingestion |
| Retrieval evaluation | Local retrieval HTTP API or a disposable copy of Chroma | Regression and ANN audit reports; does not write source data or the active index |
| Meta Harness | Autonomous controller with host-approved tools and private workspace | Private research and candidate artifacts. See the [NAT workflow guide](../../docs/source/integration/robotics-meta-research.md). |

Set `ROBOTICS_DATA_ROOT` to an absolute directory outside the repository to
keep corpus data separate from source code. The default remains
`robotics_library/` at the repository root for local development; it can also be
an ignored compatibility symlink to an external directory. The acquisition tools
write PDFs to `pdf_originals/` and the index to `metadata/document_index.json`
below the data root. Export the variable in the shell that runs the pipeline
commands. Configure local runtime paths, secrets, and storage endpoints in the
ignored `deploy/.env`.
For offline curation, set `ROBOTICS_CURATOR_SOURCE` to the `nemo_curator/` source
directory if the `Curator` checkout is not next to this repository. See
[corpus quality checks](../../docs/source/integration/robotics-quality-audit.md)
for tokenizer selection, candidate validation and inventory checks.

Run from the repository root:

```bash
# Dry run: no MinerU, S3 or PostgreSQL writes
.venv/bin/python pipelines/robotics/parsing/mineru_batch_parse.py --dry-run

# Resume parsing with the heartbeat watchdog (bounded concurrency)
setsid .venv/bin/python -u pipelines/robotics/parsing/mineru_watchdog.py \
  --workers 3 --max-workers 4 --ramp-every 3 \
  > robotics_library/mineru_watchdog.log 2>&1 &

# Import curated output for one document into object storage + PostgreSQL
.venv/bin/python pipelines/robotics/storage/sync_library.py \
  --source-root robotics_library --document-id <pdf-sha256>

# Prepare one candidate without writing to PostgreSQL, S3 or the vector index
.venv/bin/python -m pipelines.robotics.curation.curate_mineru_document \
  <parts-dir> <pdf> --no-sync --output <scratch-candidate-dir> \
  --tokenizer <local-tokenizer.json> --max-input-tokens <effective-text-tokens>

# Preview and then curate completed, not-yet-curated PDFs and sync them
.venv/bin/python -m pipelines.robotics.curation.curate_completed_documents --dry-run
.venv/bin/python -m pipelines.robotics.curation.curate_completed_documents \
  --tokenizer <local-tokenizer.json> --max-input-tokens <effective-text-tokens>

# Clean regenerable local artifacts after verified complete segments (dry run by default)
.venv/bin/python pipelines/robotics/storage/cleanup_redundant.py \
  --source-root robotics_library
```

The batch curation command reads PostgreSQL to skip already-curated documents.
It skips incomplete segments and continues after a document fails; rerun it to
retry documents that have not synced. Run only one curation batch at a time.
It does not start retrieval ingestion or call the embedding API.

Raw MinerU files and curated report JSON are stored in the S3-compatible bucket,
while PostgreSQL contains only `documents` plus the curated tables. The local
S3-compatible service is SeaweedFS; its systemd user unit lives in
`deploy/systemd/robotics-object-storage.service`.

```bash
cp deploy/systemd/robotics-object-storage.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now robotics-object-storage.service
loginctl enable-linger "$USER"
```
