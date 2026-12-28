<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Robotics retrieval QA baseline

`configs/config_cli_robotics_retrieval_qa.yml` defines an isolated, single-question NAT workflow. It does not change
the chat, deep research, or QA builder workflows. It takes a question string and returns a JSON string containing an
answer and a per-invocation trace. Reference answers and qrels must stay outside the question and must not be supplied
to the model. This is a baseline runner, not an evaluator, optimizer, persistent experiment store, or reviewed dataset.

The only exposed tools are the configured chunk group's hybrid search, section listing, and section reader. Search
returns ranked text/table chunks; section listing is navigation, not evidence; section reading is a direct paginated
read without similarity ranking. The runner records only text/table IDs actually returned by search or section read
as observed evidence. An `answered` result must cite at least one observed ID; an `insufficient_evidence` result may
have no citations. This identity check does **not** prove a chunk supports any claim. Tool failures, invalid outputs,
unobserved citations, timeouts, and exhausted budgets produce `status: error` with a `termination_reason` rather than
an evidence-insufficient answer.

`max_tool_calls` bounds retrieval and navigation calls and is checked before execution: if a model proposes a batch
larger than the remaining retrieval budget, the entire batch is rejected. Skill loads have a separate limit of ten per
invocation. Calls within an accepted batch execute sequentially. `max_model_calls` counts runner-level model
invocations, not provider HTTP retries; `timeout_seconds` bounds the overall run, subject to cancellation by dependencies.
When tool calls are exhausted, a remaining model invocation can return a tool-free final answer. A timeout can leave a
started tool event without a completed result. Tool client configuration bounds each returned chunk's characters, but
not the total trace size. Provider-supplied token usage is included when available; costs are not calculated.

The JSON result has `status`, `question`, `answer`, `citations`, `termination_reason`, `observed_chunk_ids`,
`model_calls`, `tool_calls`, `retrieval_calls`, `skill_calls`, `elapsed_seconds`, and `trace`. Skill calls have a separate
limit and do not consume the retrieval-call budget. Model events record proposed tool calls, output and usage;
tool events record the arguments and exact returned text. **The trace may contain questions, retrieved document text,
and model output.** Treat it as sensitive, restrict access and retention, and do not commit it to Git. This workflow
returns the trace to its caller; it does not persist it or provide redaction. No automatic candidate promotion occurs.

`decision_instructions` on `retrieval_qa_agent` is an optional instruction field for controlled experiments, appended
to the fixed base prompt. The CLI profile sets `active_snapshot_root` to `ROBOTICS_EVOLUTION_ROOT` (default
`artifacts_out_meta`) and reads the host-owned `active/current.json` at the start of each QA request. A missing pointer
selects `<EVOLVE>`. A host rollback moves the pointer to the verified parent; the next request sees the parent without
restarting the agent. See [Meta Harness configuration](robotics-meta-harness-config.md) for the host review process.

For offline inspection only, a host may instead pin an immutable promoted snapshot by setting all three fields below.
A pinned version does not follow the managed pointer and should not serve rollback-aware traffic:

```yaml
active_snapshot_root: artifacts_out_meta/case-1/artifacts
active_version_id: snapshot-abc123
promotion_record_path: /path/to/promoted.json
```

The loader verifies the snapshot hashes, candidate plan hash, promotion status, candidate version, and parent lineage
before using its `decision_instructions`. It rejects missing, non-promoted, mismatched, or symlinked artifacts. The
loader is read-only; candidate creation, approval, promotion recording, and rollback remain Meta Harness operations.
Record the complete config, prompt, code, tool settings, index snapshot and model revision outside the workflow when
comparing runs. No DSPy integration is required to run this baseline.

The target agent also exposes replaceable Harness component protocols for model access, prompt context, Skills, tools
and execution, orchestration, state, feedback validation, permissions, evaluation, and observation. The packaged
`retrieval-evidence` Skill is listed in the system context and loaded on demand through `load_skill`. The current runner
uses bounded defaults and remains single-question. A host may inject a LangGraph checkpoint saver into
`RetrievalQARunner` and call it with a `session_id`, which maps to LangGraph's `thread_id`. Checkpointing is disabled by
default because graph state contains tool output and trace data; hosts must provide a reviewed, protected checkpoint
backend before enabling it. Configure `checkpoint_path` only to a host-owned private SQLite file. When enabled, invoke
the workflow with JSON such as `{"question":"...","session_id":"case-1"}`; calls without `session_id` are rejected.
See the [Harness design](robotics-agent-harness.md) for the interfaces and reference articles.

Install the workspace and separately install the local robotics retrieval service package if needed. The local retrieval
service must be running and `DEEPSEEK_API_KEY` must be available before a live call. Only run against data and a model
provider authorized for sharing the questions, evidence, and tool results. For an authorized live CLI run:

```bash
uv run nat run --config_file configs/config_cli_robotics_retrieval_qa.yml --input "Your question"
```

The CLI output includes the sensitive trace. Offline unit tests use mock models and tools.
