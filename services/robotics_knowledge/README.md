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
- `application/` contains use cases: archiving/importing curated library data
  and retrieval ingestion/search. It depends only on domain ports.
- `infrastructure/` implements the ports with PostgreSQL, S3-compatible
  storage, SQLite FTS-like lexical/table index and Chroma, and SiliconFlow
  embeddings. SQL migrations live in `infrastructure/migrations/`.
- `interfaces/` contains the FastAPI HTTP adapter. It parses requests, maps
  domain errors to HTTP responses, and delegates to `application/`.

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
