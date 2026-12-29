# Robotics QA adversarial game

The game implementation lives under `src/robotics_meta_harness/target_agent/qa_builder/adversarial/`; the NAT entry
point remains registered by `qa_builder/register.py`.

The game has **two logical agents**: QA Builder and Retrieval QA. Builder has separate challenge and judge
invocation modes sharing the same configured Builder model. Judge mode has **no registered tools**. Separate mode
loops are permission and output-contract boundaries, not a third autonomous agent.

The game runs a host-fixed number of independent Solver invocations for each committed question, then reports
per-question difficulty buckets. This phase adapts Dr. Zero's repeated-solving/curriculum idea to test-time interaction;
it does not train model weights:

```text
Host resolves and pins the current Retrieval QA version and budgets for one game
  ↓
Builder challenge mode retrieves curated text/table chunks
  ↓
Commit question + reference answer + evidence IDs/hashes BEFORE solving
  ↓
Retrieval QA receives ONLY the question and independently searches and answers
  ↓
Run the host-configured N independent Solver invocations with fresh graph state; finish all N after an early success
  ↓
For each invocation, check execution, answer contract, citation membership and reference evidence
  ↓
Builder judge mode compares each structurally valid answer against the same committed standard, without tools
  ↓
Keep planned, completed, scored, successful and faulted attempt counts; summarize one difficulty bucket per question
  ↓
Send a bounded summary of completed questions to Builder for the next challenge
  ↓
Export one pending-review QA candidate per question, never one per successful attempt
```

Curriculum feedback schema version 2 contains only game-local counts and bounded challenge summaries; it does not
repeat topic or Solver-profile hashes. The committed challenge and its evidence fingerprints remain host-owned audit
material. Earlier session artifacts retain their original schema and are not rewritten.

The game does not call Meta Harness, assign evaluation splits, publish versions or modify either agent's instructions.
Meta Harness autonomy and its current workflow constraints are a separate follow-up design discussion. Difficulty feedback
is a game-local curriculum signal, not evidence for self-evolution or candidate promotion.

## Start without the UI

Start the local retrieval service first, using the environment required by your installation:

```bash
set -a; . deploy/.env; set +a
.venv/bin/python -m uvicorn app:app \
  --app-dir services/retrieval \
  --host 127.0.0.1 \
  --port 8765 \
  --workers 1
```

Then run the game with a **new output directory or session ID**:

```bash
set -a; . deploy/.env; set +a
unset ALL_PROXY all_proxy
ROBOTICS_QA_GAME_OUTPUT_DIR=artifacts_out_meta/qa-game-run-001 \
  uv run --no-sync nat run \
  --config_file configs/config_cli_robotics_qa_adversarial_game.yml \
  --input '{"topic":"robot maintenance procedures","session_id":"run-001","max_rounds":10,"target_samples":5}'
```

`session_id` selects a hashed output subdirectory, not a checkpoint thread. Solver checkpoints are disabled in games;
Builder modes also use invocation-local graph state. No prior answer or retrieved evidence is carried into the next
Solver invocation. Request limits may reduce but cannot exceed the host-configured `max_rounds` and `target_samples`.
Requests cannot select models, instructions, tools, versions, approval flags, budgets or repeat counts. The
host-configured `solver_attempts` is fixed before challenge generation and applies to every committed challenge.
All N runs receive the same question and pinned Solver profile; each call starts with fresh graph state and no
shared checkpoint. The calls are separate samples but are not claimed to be statistically independent model draws.
A question is never stopped early because one attempt passed. `game.json` records worst-case Builder challenge,
Solver and judge call ceilings before the first challenge.

All private game stage files use exclusive creation (`O_EXCL`, `O_NOFOLLOW`, mode `0600`). The game writes an attempt
start marker before each Solver invocation and a completion record once its result is available. After interruption,
the commitment still declares N, completed records show the completed subset and unmatched start markers identify
unfinished calls. Reusing a completed or partially written game directory fails before a new challenge is generated.
Never delete or rewrite an old commitment to repair a run: use a new session/output directory.

## YAML assembly and formal Solver reuse

The shipped profile uses:

```yaml
functions:
  qa_adversarial_game:
    _type: qa_adversarial_game
    llm: deepseek_chat  # One Builder model for both modes.
    challenge:
      tools: [list_documents, list_sections, search_chunks_hybrid, read_section_chunks]
      evidence_tools: [search_chunks_hybrid, read_section_chunks]
      max_tool_calls: 40
      max_model_calls: 24
      timeout_seconds: 900
    judge:
      max_model_calls: 1
      protocol_retries: 1
      timeout_seconds: 60
      max_input_chars: 128000
    solver_attempts: 3  # Fixed 1..5 invocations for every committed question.
    curriculum:
      enabled: true
      recent_challenges: 4
      max_groups: 8
    solver:
      _type: retrieval_qa_agent
      llm: deepseek_chat
      tool_group: robotics_chunk_tools
      max_tool_calls: 12
      max_model_calls: 16
      timeout_seconds: 180
      active_snapshot_root: ${ROBOTICS_EVOLUTION_ROOT:-artifacts_out_meta}
```

The Solver uses `RetrievalQAConfig`, `resolve_qa_instructions` and `build_qa_runner_factory`, the same configuration,
version resolver and factory used by standalone Retrieval QA. It retains the formal prompt, registered retrieval tools,
Skills and audit middleware; there is no game-specific replacement decision prompt. The Builder and Solver budgets
are separate. Updating one does not silently enlarge the other.

Resolve the active instructions **once when creating a game**. All challenges in that game use that exact instructions
string and version. A host promotion or rollback during the game affects the **next game**, not the current one.
Standalone QA continues resolving the host pointer on each request. Explicit pinned promoted versions and host-configured
instructions follow the same resolver rules as standalone QA.

For mode customization, `challenge` and `judge` each accept `prompt_file` and `prompt_variables`. Relative prompt paths
are relative to the process working directory. Defaults are packaged Jinja templates `prompts/game_challenge.j2` and
`prompts/game_judge.j2`. The challenge template receives `tools` and `challenge_schema`; the judge template receives
`judgment_schema`. Reserved runtime variables cannot be replaced by custom prompt variables. Challenge mode also accepts
`tool_descriptions`, keyed by selected tool names. Navigation tools cannot be configured as evidence producers. Judge mode
has no `tools` field; attempting to add tools is a configuration error, not a prompt-based exception.

`max_input_chars` bounds structured mode requests (challenge default 64000, judge default 128000). The shared AgentLoop
still defaults to 10000 characters for other callers. Judge input is allowed to contain the complete bounded Solver
answer: the game does not truncate an answer to fit and accidentally hide a contradiction.

Migration from the original game config: replace the top-level game `tool_group`, `max_tool_calls` and `max_model_calls`
with the explicit `solver`, `challenge` and `judge` blocks. The required `solver` block prevents old profiles silently
using an unrelated target. The game's top-level `timeout_seconds` now describes the Builder retrieval HTTP timeout;
Agent execution timeouts belong to their respective mode/Solver blocks.

## Pre-answer standard

Builder challenge mode must produce one `QuestionChallenge`, for example:

```json
{
  "question": "What interval applies to maintenance under normal operating conditions?",
  "reference_answer": "Every 12 months under normal operating conditions.",
  "reference_chunk_ids": ["chunk-returned-by-the-tool"],
  "difficulty_group": "applicability"
}
```

The example is an illustrative contract, not a fact about a robot model. Only answerable challenges are supported in this
phase. All declared references must have been returned as nonempty text/table evidence in Builder's **current** graph
`domain_state`. Navigation metadata is not evidence.

The proposal is a **pseudo-label pending review**, not a certified reference answer. It is committed with the pinned
Solver profile and reference-content hashes before invoking the Solver. Commitments contain canonical JSON and a SHA-256
of the full payload. Integrity is checked again after solving and judging. A changed commitment stops the run without
exporting a dataset. Follow-up questions create new commitments with a parent ID; they never alter prior standards.

## Repeated attempts and curriculum

`solver_attempts` is a host setting from 1 to 5. It is stored inside every pre-answer challenge commitment alongside
`judge_protocol_retries`. The Solver receives the identical question and fixed game version on each attempt, without
challenge follow-up or curriculum data. Every attempt has a unique ID, an `attempts/started/<id>.json` marker written
before invocation and a private `attempts/<id>.json` completion record with Solver model/tool/retrieval calls and judge
invocation/model/tool calls. The loops run sequentially and do not short-circuit after a success. Builder challenge
model/tool calls are reported too.

A challenge report keeps `planned_attempts`, `completed_attempts`, `scored_attempts`, successes, answer failures,
Solver faults and judge faults. The buckets are:

- `single_attempt`: one completed attempt; no difficulty reward.
- `mastered`: all repeated, fault-free attempts pass.
- `frontier`: at least one, but not all, pass and all planned attempts completed without operational faults.
- `unresolved`: all planned, fault-free attempts fail.
- `operational_fault`: any Solver execution or judge protocol/provider fault.
- `incomplete`: the committed plan has more attempts than were completed.

Only `frontier` receives `D=(N-k)/(N-1)` with fixed planned count `N` and success count `k`, for `N>1` and
`0<k<N`. The displayed acceptance rate is always `k/N`. Faulty or incomplete attempts never disappear from the
reported denominator and never produce a difficulty reward. A question with any operational fault is quarantined from
accepted QA export, even if another attempt passed. Each accepted question uses the first passing attempt for its answer
and qrels intersection; evidence from different attempts is never unioned. `incomplete` applies when fewer than N calls
completed; `operational_fault` applies when all N calls completed and at least one Solver or judge call faulted.

After all attempts of a question finish, the next challenge receives the updated game-local curriculum. It includes a
bounded list of recent questions with counts/buckets/rejection categories and bounded group aggregates. It excludes
reference answers, Solver answers, chunk IDs, chunk text and traces. Builder chooses what question and
difficulty to try; host code does not prescribe the next task. Duplicate normalized questions are not run again. The
snapshot is also written after each completed challenge and at game end. The game-start manifest records worst-case
Builder challenge, Solver and judge call ceilings. Curriculum can be disabled; this does not change Solver sampling or
judge permissions.

The checks below define an accepted attempt; repeated attempts do not change them.

## Acceptance and judgment

Before calling the judge, the host checks:

- normal `submitted` termination and a valid `Answer` output (`answer` plus `citations`; the host derives
  `status` from citations when the model omits it);
- `answered` status;
- every citation belongs to that Solver invocation's observed chunks;
- at least one predeclared reference was observed and cited.

Structural failures do not spend a judge call. In particular, timeouts, tool errors and budget exhaustion are execution
failures, not evidence that Builder generated a high-value difficult question.

The judge receives the frozen question, reference answer and reference IDs, the complete Solver answer, citation IDs
and only the relevant observed IDs. It receives **no chunk bodies, raw tool results, traces or new retrieval access**.
It returns only `accepted` and `reason`; acceptance is advisory consistency against the proposed standard.

`judge.protocol_retries` allows at most two additional invocations to repair a malformed judgment. All attempts receive the
same committed standard and Solver answer; the Solver is not rerun. A valid rejection is final. Provider/tool/runtime
failures do not trigger protocol-repair retries. Exhausted judgment validation is recorded as `invalid_judgment`, not as a
Solver answer error. A retry does not count as another game round.

The judge compares against the proposed standard only. Without original source bodies, it cannot certify evidence
entailment. **Human review of the authorized source documents remains required**, especially for numbers, units,
applicability, prerequisites and safe procedure ordering. An accepted game turn is never automatically approved for
optimization, validation, holdout or release.

## Private outputs

A successful export contains:

- `game.json` — pinned Solver profile, sampling plan, curriculum bounds and worst-case call ceilings, written before challenge generation;
- `challenges/challenge-<hash>.json` — immutable pre-answer standard, evidence hashes and optional parent challenge ID;
- `attempts/started/<attempt-id>.json` — exclusive start marker written immediately before each planned Solver invocation;
- `attempts/<attempt-id>.json` — one Solver response/judgment and per-attempt counters, created as soon as an invocation completes;
- `challenge_reports/<challenge-id>.json` — full per-question denominators and one difficulty bucket;
- `curriculum/after-round-<n>.json` and `curriculum.json` — append-only game-local Builder feedback snapshots;
- `game_result.json` — aggregate attempts, reports, runtime counters and final curriculum, without raw tool bodies;
- `topics.tsv` — accepted questions and **precommitted reference answers**, not Solver answers repurposed as gold;
- `qrels.txt` — pending-review question-to-evidence relations;
- `rejected_questions.json` — failed questions with their original reference answer, declared references,
  commitment identity and reason, retained separately from qrels;
- `dataset.json` — schema version 3, pending-review metadata and artifact paths.

Qrels preserve the existing conservative rule:

```text
Builder predeclared references ∩ Solver observed IDs ∩ Solver citations
```

The game never infers new reference IDs from the answer. This intersection is a candidate positive evidence set, not a
complete relevance annotation. Failed questions
retain their original declared references, even when the Solver found none; they require host review before reuse.

The Solver profile records its version, instruction hash, model/tool-group aliases, configured budgets and a request-context
hash. `environment_id` is an optional host label for retrieval/index provenance; `unversioned` explicitly means no such version
was supplied. This label and the aliases do **not** freeze model weights, sampling configuration or the underlying index.
For reproducible live experiments, operators must keep those external services/configurations stable and supply their
own audited environment version. No credentials or provider configuration dumps are stored in these artifacts.

## RSI paper model comparison

SearchEvo's paper names three frozen **Solver backbones**: DeepSeek-V4.1-Flash-1017 (552B MoE), Qwen3.8-27B and
Qwen3.5-9B. It describes Evolver as a distinct outer LLM optimizer but does not disclose its model family/version in
the methods or experiments. Controlled experiments explicitly use DeepSeek-V4.1-Flash-1017 as Judge; the uncapped
DRACO result separately reports an Opus 5 Judge. The paper's 25% DRACO practice set, 75% sealed blind set and hosted
models are not interchangeable with our private robotics corpus or current DeepSeek API alias.

| Role | SearchEvo paper | Current adversarial game |
|---|---|---|
| Evolver / Builder | Distinct outer LLM; exact model not disclosed | `deepseek_chat` (`DEEPSEEK_MODEL`, default alias `deepseek-flash`) |
| Solver | Frozen DeepSeek-V4.1-Flash-1017, Qwen3.8-27B or Qwen3.5-9B | `deepseek_chat` (`DEEPSEEK_MODEL`, default alias `deepseek-flash`) |
| Judge | Controlled experiments use DeepSeek-V4.1-Flash-1017; uncapped DRACO cites Opus 5 | Same Builder model in a tool-free invocation |

These roles are not equivalent implementations: the paper's evaluation Judge differs from our game Builder judge mode.
The [Coding Agent Harness](./robotics-meta-research.md) replaces the former instruction-only RSI workflow. It uses
an independent Meta model, frozen Target access and tool-free host Judge, with full-project candidate execution and
separate development/holdout evaluation. There is no prescribed layer order. Repeated game success is not
self-evolution or promotion evidence.
