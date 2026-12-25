<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Robotics Meta Harness workflow

The robotics Meta Harness and the retrieval QA agent it evolves live in the independent package under
`src/robotics_meta_harness/`. The original `src/deep_researcher_agent/` package remains the host application and supplies
shared runtime integrations such as NAT, Relay, and prompt utilities.
`pipelines/robotics/evolution/` provides compatibility imports for the earlier workbench package. The NAT entry point is
`meta_harness_workflow`, configured in `configs/config_cli_meta_harness.yml`.

The design keeps a small number of runtime components while preserving the Meta roles as separate modes and
permission boundaries. The target Retrieval QA agent is colocated under `target_agent/retrieval_qa/`, so the Harness can
inspect and evaluate it without adding files to the original host package:

| Capability layer | Responsibilities | Runtime implementation |
| --- | --- | --- |
| Perception | Observer collects structural trace signals; Evaluator locates observed failure surfaces and metrics. | Deterministic `inspect_trace` / `inspect_chunk_result` |
| Cognition | Researcher discovers public mechanisms; Diagnostician separates causes from unknowns. | One configured LLM with bounded search and opened-page receipts |
| Transformation | Optimizer/Builder prepares one falsifiable change plan; Skill Evolver drafts reusable procedures after validation. | Tool-free `plan` mode and versioned artifacts |
| Learning | Memory Curator minimizes approved experience; Experiment Runner executes a fixed comparison. | Deterministic contracts and read-only `experiment` mode |
| Control | Governance enforces grants and budgets; Evolution Strategist selects the next evidence investment; Meta Orchestrator routes one requested mode. | Explicit approvals, `EvolutionAgenda`, and one action per workflow invocation |

The Researcher receives only an approved public `ResearchTicket`, public search results, and bodies of pages discovered in
the same run. It does not receive local trace files, qrels, manual content, or source snapshots. The Builder receives
allowlisted source excerpts only when `approve_share_code` is true. The public provider is selected in NAT config and is
never silently replaced. Local output files use exclusive creation and mode `0600`; an existing stage artifact requires
a new case directory. No action edits target source, evaluation criteria, or an approved budget.

## Run the workflow

From the repository root, install the updated local package entry points and validate the NAT config:

```bash
uv pip install --no-deps -e .
uv run nat validate --config_file configs/config_cli_meta_harness.yml
```

Each call to `nat run` invokes exactly one stage. Inputs and artifacts are JSON; the `output_dir` field is optional and,
when supplied, receives the private stage artifact using O_EXCL creation.

```bash
uv run --env-file deploy/.env nat run \
  --config_file configs/config_cli_meta_harness.yml \
  --input '{"action":"inspect_chunk_result","case_id":"irb360-identifier-spacing","origin":"observed","chunk_result_path":"artifacts_out_meta/irb360-identifier-spacing-tavily-retry/probe-result.json","expected_chunk_ids":["<reviewed-reference-chunk-id>"],"output_dir":"artifacts_out_meta/new-case"}'
```

Supported action payloads:

- `inspect_trace`: `trace_path`, `case_id`, `origin`, optional `expected_chunk_ids`.
- `inspect_chunk_result`: `chunk_result_path`, `case_id`, `origin`, and required `expected_chunk_ids`.
- `research`: approved `ticket_path` and `approve_public_ticket: true`.
- `plan`: `ticket_path`, `brief_path`, and `approve_share_code: true` when the brief contains findings.
- `strategize`: `failure_case_path`, `candidate_review_path`.
- `experiment`: `failure_case_path`, `agenda_path`.

The existing case review can be converted to the strict `CandidateReview` contract by recording `rejected_surface` as
`bm25-lexical-candidate-generation`. `strategize` then emits a bounded `EvolutionAgenda`. `experiment` runs four fixed
`POST /chunk-search` calls against the local loopback service: canonical identifier and one-space variant, each with
BM25 and hybrid ranking, `top_k=5`. It checks the fixture's `sec:1.2.2` reference set from the canonical BM25 control.
Hybrid is skipped when embeddings are not configured; active ingestion stops the experiment. The report distinguishes
`hybrid_recovers_miss`, `hybrid_still_misses`, and `inconclusive`, and states its one-document scope.

Use `/chunk-search` or the `retrieval_qa` workflow for target-harness validation. The existing
`pipelines/robotics/retrieval/evaluate_retrieval.py` evaluates `/search`; its metrics do not represent end-to-end QA.
