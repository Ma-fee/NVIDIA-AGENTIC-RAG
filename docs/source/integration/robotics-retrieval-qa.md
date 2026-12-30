<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Robotics retrieval QA baseline

`configs/config_cli_robotics_retrieval_qa.yml` defines an isolated, single-question NAT workflow. It does not change
the chat, deep research, or QA builder workflows. It takes a question string and returns a JSON string containing an
answer and a per-invocation trace. Reference answers and qrels must stay outside the question and must not be supplied
to the model. This is a baseline runner, not an evaluator, optimizer, persistent experiment store, or reviewed dataset.

NAT resolves the model and tools; Deep Agents and LangGraph own the execution loop. The default Target exposes
hybrid search, section listing, section reading and the packaged `load_skill` tool. The Target middleware filters
out filesystem, shell and delegation tools and rejects calls to them. The backend is virtual state, not host storage.
Independent read-only tools in a batch may run concurrently. Section listing is navigation, not evidence.

Only successful search or section-read output can contribute observed text/table IDs. `answered` requires at least
one citation; every cited ID must be observed in the current invocation. `insufficient_evidence` can omit citations.
An ID match does not establish that the chunk supports a claim; the independent host evaluator still owns that
assessment. Failed tools return sanitized feedback so the model can try another approach. Invalid final answers,
unobserved citations and terminal runtime failures return `status: error`, without echoing the invalid model output.

The old `max_tool_calls`, `max_model_calls` and `recover_errors` fields were removed. The optional
`timeout_seconds` bounds the invocation when configured; `recursion_limit` is a framework safeguard (default 10000).
The result retains `status`, `question`, `answer`, `citations`, `termination_reason`, `observed_chunk_ids`,
`model_calls`, `tool_calls`, `retrieval_calls`, `skill_calls`, `elapsed_seconds`, and `trace`. Tool trace entries
contain only a tool name and status, not arguments, result bodies or provider exceptions. Counts are agent-level
observations, not HTTP retry or billing totals. The question, answer and evidence IDs in the result remain sensitive.
Candidate Target parsing and trusted host validation share one output protocol in `common/protocol.py`: final
answers use only `answered` or `insufficient_evidence`, contain at most 20 unique nonempty citation IDs (each at
most 256 characters), and bounded answer text. Unknown status, duplicates, blank IDs and 21 citations are rejected
consistently. The host still independently resolves cited IDs against its frozen ready corpus; Target-reported
`observed_chunk_ids` and counts are diagnostics, not trusted host attestations.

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

`build_target_agent` in `target/agent.py` is the candidate-owned composition point. An experiment
can replace the prompt, tools, native middleware or graph without implementing a project-specific runtime interface.
The `retrieval-evidence` Skill is listed in the system prompt and loaded on demand through `load_skill`.

Checkpointing is off by default. Configure `checkpoint_path` only to a private, host-owned SQLite path, and pass
`{"question":"...","session_id":"case-1"}`. The native thread namespace is separate from the retired loop. This
continues conversation history; it is not a resume API for interrupted tool execution. Checkpoints can contain raw
model and tool messages. Previously observed IDs must be retrieved again before they can be cited in a new turn.
Host isolation, evaluation and promotion are independent of the Target middleware.

Install the workspace and separately install the local robotics retrieval service package if needed. The local retrieval
service must be running and `DEEPSEEK_API_KEY` must be available before a live call. Only run against data and a model
provider authorized for sharing the questions, evidence, and tool results. For an authorized live CLI run:

```bash
uv run nat run --config_file configs/config_cli_robotics_retrieval_qa.yml --input "Your question"
```

Offline tests use scripted LangChain models with the real Deep Agents graph. These tests do not establish live provider compatibility or answer quality.
