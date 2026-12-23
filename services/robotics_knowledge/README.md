<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Robotics knowledge layered package

The package code follows a one-way dependency rule:

```text
interfaces/  →  application/  →  domain/
                     ↑
              infrastructure/  (implements domain ports)
```

- `domain/` contains dataclasses, domain errors, and `Protocol` interfaces
  (ports). It imports no I/O libraries.
- `application/` contains use cases and depends on domain types and ports.
  - `library_sync/` keeps the public `sync_library` entrypoint. `discovery.py`
    inventories local files and derives parse status; `curation_records.py`
    converts curated files and resolves object references; `object_uploads.py`
    archives individual files; `service.py` coordinates uploads and catalog
    updates. `local_files.py` provides shared file readers and checksums.
  - `retrieval/` keeps the public `RetrievalService` entrypoint. `service.py`
    coordinates navigation and search, `ingestion.py` owns index jobs and their
    bounded workers, `documents.py` provides the shared curated-document lookup,
    and `evidence.py` assembles results without calling storage or a model.
  - Shared rules live in `domain/index_identity.py` for indexed IDs,
    `domain/provenance.py` for occurrence metadata, and `domain/artifacts.py`
    for archive and cleanup file classification.
- `infrastructure/` implements the ports with PostgreSQL, S3-compatible
  storage, SQLite FTS-like lexical/table index and Chroma, and SiliconFlow
  embeddings. SQL migrations live in `infrastructure/migrations/`.
- `interfaces/` contains the FastAPI HTTP adapter. It parses requests, maps
  domain errors to HTTP responses, and delegates to `application/`.

Use `snake_case` for Python files and directories. Group related code by use case
and name modules by responsibility (`evidence.py`), not by implementation order or
experiment name. Keep public imports and deployed entrypoints stable when moving
internal modules.

PostgreSQL retains only the formal curated schema in `robotics`:
`documents`, `sections`, `blocks`, `chunks`, `image_assets`, and `image_groups`.
Raw MinerU files and curated report JSON are archived in S3-compatible object
storage instead of database tables.

Install this package in editable mode when running from the repository root:

```bash
uv pip install --python .venv/bin/python --no-deps -e services/robotics_knowledge
```

Deployment entrypoints and offline scripts live outside this package:

- `pipelines/robotics/` — acquisition, MinerU parsing, curation, storage CLI commands
- `services/retrieval/` — thin ASGI entrypoint for the retrieval service
- `tests/robotics_knowledge/` — package and retrieval service tests
