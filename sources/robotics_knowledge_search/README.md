<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Robotics knowledge search tool

NAT source tool that turns the local robotics retrieval HTTP service into a
planner/researcher-callable knowledge tool.

- YAML type: `robotics_knowledge_search`
- Tool name: `robotics_knowledge_search` (the NAT function instance name)
- Input: `query: str` (single string so the Deep Researcher source-tool batcher
  can wrap it as `queries: str | list[str]`)
- Output: knowledge-layer-compatible text with `Source:` and `Citation:` lines,
  captured by `SourceRegistryMiddleware` and accepted by citation verification.
  Results with multiple source pages list them for PDF verification but cite
  only the filename, since a result does not localize individual sentences.
  Linked images are emitted as absolute URLs using the configured service base
  URL; matched table rows are included when lexical table-row retrieval hits.

The tool calls the local retrieval service at `ROBOTICS_RETRIEVAL_URL`
(default `http://127.0.0.1:8765`). Start the service and ingest/curate documents
first; see `docs/source/integration/robotics-local-retrieval.md`.

```yaml
functions:
  robotics_knowledge_search:
    _type: robotics_knowledge_search
    retrieval_url: ${ROBOTICS_RETRIEVAL_URL:-http://127.0.0.1:8765}
    top_k: 5
    modality: text
    timeout_seconds: 30
    max_content_chars: 4000
```

Register it under `data_source_registry` so agents inherit it and the UI can
toggle it:

```yaml
data_sources:
  _type: data_source_registry
  sources:
    - id: robotics_library
      name: "ABB Robotics Library"
      description: "Search local ABB robot manuals, error codes, part numbers, maintenance and installation procedures."
      tools:
        - robotics_knowledge_search
```

The service is local-only and has no authentication. Do not expose it outside
the trusted host. Tool failures are returned as error strings so a missing
service does not crash an agent; inspect server logs or `/health` for details.
