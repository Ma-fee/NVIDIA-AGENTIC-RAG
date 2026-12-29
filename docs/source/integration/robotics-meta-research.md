<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Robotics Meta Harness workflow

The robotics Meta Harness and the retrieval QA agent it evolves live in the independent package under
`src/robotics_meta_harness/`. The NAT entry point is `meta_harness_workflow`, configured in
`configs/config_cli_meta_harness.yml`.

The Controller is an `AgentLoop` with a shared collaboration workspace and explicitly configured tools. Its
specialists (`diagnostician`, `researcher`, `builder`) are also `AgentLoop`s assembled from YAML. The Controller
chooses how to inspect evidence, delegate work, try a candidate and record a result; host code keeps only approval,
budget, immutable snapshots, independent evaluation and release boundaries.

Legacy fixed actions (`inspect_trace`, `inspect_chunk_result`, `diagnose`, `strategize`, `experiment`), the manual CLI,
the provider shim and the fixed diagnostic-probe registry were removed during the subtraction pass. Only the autonomous
Controller request remains: a JSON object with `task`, optional `case_id` and host-owned approval bits. The follow-up
SearchEvo-style RSI workflow lives in [Robotics Retrieval QA RSI](./robotics-rsi.md): an independent Evolver edits a
private single-layer workspace with generic filesystem and practice-evaluation tools while the host keeps evaluation,
snapshots, promotion, and rollback boundaries.

## Run the workflow

From the repository root, refresh the editable package metadata and validate the NAT config:

```bash
uv pip install --no-deps -e .
uv run nat validate --config_file configs/config_cli_meta_harness.yml
```

Run one bounded Controller task:

```bash
set -a; . deploy/.env; set +a
uv run --no-sync nat run \
  --config_file configs/config_cli_meta_harness.yml \
  --input '{"task":"Inspect the current failure evidence and choose the next bounded experiment.","case_id":"irb360-example"}'
```

The Controller receives filesystem tools, configured specialist delegates and host-owned capability tools. It never
receives shell execution unless `filesystem.tools` explicitly includes `execute`; releases are performed only by the
host functions in `runtime/release.py` after independent evidence review.

Use `/chunk-search` or the `retrieval_qa` workflow for target-harness validation. The existing
`pipelines/robotics/retrieval/evaluate_retrieval.py` evaluates `/search`; its metrics do not represent end-to-end QA.
