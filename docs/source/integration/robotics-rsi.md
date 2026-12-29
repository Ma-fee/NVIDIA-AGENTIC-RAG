<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Robotics Retrieval QA RSI

The RSI workflow implements a minimal SearchEvo-style evolution loop for the formal Retrieval QA target. It keeps the
Solver, retrieval gateway, and Judge fixed while an independent Evolver edits a private layer workspace and uses a
generic practice evaluation tool.

## Layers and boundaries

Editable harness layers (copied into a private per-round workspace):

- `L1_research_planning.md`
- `L2_loop_control.md`
- `L3_evidence_memory.md`
- `L4_retrieval_tools.md`

Only one layer may differ from the preceding session candidate in a round. Locked host boundaries are not in the
workspace: the workspace path confinement, fresh-run evaluation path without cross-run agent checkpoints, and the
independent Judge. The host owns evaluation datasets, immutable snapshots, acceptance, and the append-only ledger.
Practice-accepted candidates remain session-local: this workflow never changes the serving active pointer. A sealed
pass reports `pending_host_approval`; this is not a production release. A trusted host must independently review the
private evidence and explicitly invoke the host-only release function below.

Each round gives the Evolver only the private workspace, general filesystem tools, and `evaluate_practice`. The tool
returns aggregate metrics, fixed failure-category counts, a bottom-up suggested layer (`L4 -> L3 -> L2 -> L1`), and
changed-layer names. It never returns question text, answer text, retrieved chunk text, tool arguments, or provider
exceptions. Practice observations drive edits; sealed data is evaluated only by the host after the evolution loop.

## Configuration

`configs/config_cli_robotics_rsi.yml` declares three independent LLM aliases:

- `evolver_chat` through `ROBOTICS_EVOLVER_MODEL`
- `solver_chat` through `ROBOTICS_SOLVER_MODEL`
- `judge_chat` through `ROBOTICS_JUDGE_MODEL`

The SearchEvo paper does not disclose the Evolver model; these are explicit deployment choices, not a claim of matching
the paper. The Solver is pinned through the formal `retrieval_qa_agent` configuration and factory. The Judge is
tool-free and evaluates every final sealed Solver answer; when a candidate was promoted, the host reruns the baseline
on the same sealed cases for comparison. Required environment paths:

```bash
ROBOTICS_RSI_PRACTICE_DATASET=/private/practice-cases.json
ROBOTICS_RSI_SEALED_DATASET=/private/sealed-cases.json
ROBOTICS_RSI_OUTPUT_DIR=/private/rsi-runs
ROBOTICS_EVOLUTION_ROOT=/private/evolution
```

Dataset files are JSON arrays (or `{ "cases": [...] }`) of host-owned cases with `case_id`, `question`,
`reference_chunk_ids`, optional `reference_answer`, and optional `group`. Practice and sealed datasets must not
share case IDs or identical questions; the host must also independently ensure they have no semantic or historical
leakage. Old sessions with invalid sealed data must not be reused as blind evaluation evidence. Interrupted legacy
sessions cannot be resumed by the workflow; start a new session with independently prepared data.

Run one bounded evolution session:

```bash
set -a; . deploy/.env; set +a
unset ALL_PROXY all_proxy
uv pip install --no-deps -e .
uv run --no-sync nat validate --config_file configs/config_cli_robotics_rsi.yml
export ROBOTICS_RSI_PRACTICE_DATASET=/private/practice-cases.json
export ROBOTICS_RSI_SEALED_DATASET=/private/sealed-cases.json
export ROBOTICS_RSI_OUTPUT_DIR=/private/rsi-runs
export ROBOTICS_EVOLUTION_ROOT=/private/evolution
export ROBOTICS_RETRIEVAL_URL=http://127.0.0.1:8765
uv run --no-sync nat run --config_file configs/config_cli_robotics_rsi.yml \
  --input '{"session_id":"rsi-live-001","case_id":"rsi-case","max_rounds":2}'
```

## Artifacts

Each session writes `0600` files under a fresh directory:

- `evolution_ledger.jsonl` — append-only baseline, round verdicts (`Accept` / `Reject` / `Invalidate`), fixed reasons,
  metrics, layer hashes, and final sealed comparison;
- `round-NN/round.json` — one round decision record;
- `round-NN/workspace/` — the Evolver's working layer files;
- `baseline_practice.json`, `final_sealed.json`, and `result.json` — fixed metric and version summaries;
- candidate snapshots under the evolution root `candidates/`; a candidate snapshot is not a release record.

The terminal output and ledger never contain raw Solver answers, questions, retrieved text, model output, or Judge
reason text. No promotion or shell tool is exposed to the Evolver. The workflow does not activate candidates.

## Host-reviewed publication

After independently checking dataset separation, answer support and the sealed comparison, an authorized host process
may call `release_reviewed_session(evolution_root, session_directory, approve=True, evidence_support_verified=True)`
from `robotics_meta_harness.rsi.release`. This is not registered as a NAT function or agent tool. It validates the
sealed report against the ledger, candidate hashes and session lineage, checks the active baseline has not changed,
and creates a new release snapshot with the same evaluated instructions and the pre-session active version as parent.
A release evidence file records the source candidate and sealed report hash. Roll back through the host-only
`rollback_active_version` function using the release version and case ID. These checks cannot prove semantic evidence
support or historical holdout independence; those remain explicit host review responsibilities.
