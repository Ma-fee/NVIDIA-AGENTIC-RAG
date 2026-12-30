<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Robotics Coding Agent Harness

Meta is a **Coding Agent over a full candidate project**, not an optimization workflow.
The user supplies a goal. The agent decides what to read, change, execute, test, undo, or retain.
Trusted evaluation, not the agent's summary, owns the acceptance decision.

## Architecture (7-Layer Filesystem-First Meta-Harness)

```text
Host (trusted, never mounted in a candidate container)
  NAT model integration -> Deep Agents create_deep_agent -> SQLite checkpoint
                           | CompositeBackend:
                           |   /            -> CandidateSandbox (writable repo + /scratch)
                           |   /history/    -> ReadOnlyFilesystemBackend (store.index_dir)
                           |   /experience/ -> FilesystemBackend (optional cross-session memory)
                           v
              Persistent sandbox service (private Unix socket, Layer 1: runtime/ + sandbox_service/)
                ├─ coding worker lease: long-lived, resumable workspace
                └─ evaluation worker pool: reset between independent cases
                           |
                           v
                 Docker container (read-only rootfs, network=none)
                   /workspace/repo  full candidate, writable volume, independent Git
                   /scratch         persistent experiments, logs, tool offloads
                   /corpus          host-staged read-only index / optional objects and wheels
                           +-> lease gateway -> host-selected model resources

  evaluate_snapshot / replicate_snapshot tools (Layers 2–4: dataset/, store/, evaluation/)
                           -> freeze current candidate code into SessionStore
                           -> independent reset/initialized evaluation worker(s)
                           -> host-owned metrics, failure-stage attribution, statistical/cost gate
                           -> automatically materialize read-only /history/ (frontier.json, history.json,
                              per-candidate read-only repo/ + summary.json + diagnostics.json)

  Read-only observability CLI (`inspect`, Layer 5: observability/)
                           -> lineage table, per-case/per-group frontier, offline/online dual cost ledger

  Host-only holdout CLI (`holdout`, Layer 7: governance/)
                           -> irreversibly seal session BEFORE any holdout execution
                           -> single or batch frozen candidate holdout evaluation -> host review record
                           -> NO serving deployment
```

Only the isolated Target Seed (`seeds/robotics_rag/` by default, or an external Target repository) is
packaged into `/workspace/repo`—host `src/robotics_meta_harness/` framework and evaluator modules are
never copied into candidate sandboxes. When a worker initializes `/workspace/repo`, it creates a clean
single-commit local Git repository tagged `baseline` with no host `.git` metadata.

The default evaluation entrypoint (`bash run_candidate.sh`) runs the candidate's **in-process
`CorpusRetriever` and `RAGAgent`** directly against the operator-staged offline `/corpus` without
spawning per-case HTTP servers, PostgreSQL, or S3. A missing/mismatched corpus fails the task or
invalidates review rather than falling back to the host. BM25 runs directly against the immutable SQLite
catalog; optional dense/hybrid retrieval copies staged Chroma vectors to `/scratch` and calls the
host-authorized embedding alias. Image bytes are only available if deliberately packaged under
`objects/`. No arbitrary internet access is available. Offline wheels can be supplied separately under
`/corpus/wheels/`.

The Meta runtime never imports candidate modules into its own Python process. Deep Agents alone owns the
Meta coding loop.

### Removed mechanisms

- Monorepo self-archiving into candidate sandboxes and `bootstrap.py` dynamic package-symlink shims.
- Per-case `uvicorn` Retrieval Service subprocess cold-starts and candidate-side NAT YAML/DeepAgents wrapping.
- Diagnose/Research/Plan/Build specialists, Business Budget Manager, fixed optimization rounds, and RSI L1–L4 string workspaces.
- Legacy `<EVOLVE>` placeholder slots, `target/version.py` instruction-only promotion loaders, and separate RSI entrypoints.

## Reused frameworks

Installed compatibility baseline: Deep Agents **0.7.7**, LangChain **1.3.15**, LangGraph **1.2.11**,
NAT **1.8.0** (see `uv.lock`; no new agent-framework dependency).

Deep Agents supplies native function calling, filesystem tools (including deletion), shell tool,
large-result offload, context summarization, general-purpose optional delegation, skills/memory,
patching interrupted tool calls and the agent loop. LangGraph/SQLite supplies durable checkpoints.
NAT supplies independently configured model adapters and its existing integration/telemetry surfaces.
The small custom backend is a client of the persistent sandbox service; stock `BaseSandbox` builds
filesystem operations on top of its command/transfer interface. Ordinary tool/argument errors become
observations.

References: [Deep Agents sandboxes](https://docs.langchain.com/oss/python/deepagents/sandboxes),
[Deep Agents customization](https://docs.langchain.com/oss/python/deepagents/customization).

## Isolation and persistent workers

Docker execution uses a **trusted, long-running sandbox service**; ordinary commands, evaluation cases
and resumed sessions never call `docker run` or restart a container. The service creates the configured
coding and evaluation worker containers once, then allocates/resets leases on those existing containers.
There is **no local-shell fallback** and no arbitrary Docker API exposed to NAT or the Agent.

The service reads `deploy/sandbox/service.yml`; clients can only select a lease role/identity and send
command/file/snapshot requests. The control socket is a private, same-owner Unix socket under the short
service root. Images, mounts, capabilities, network and resource policy are operator-owned and verified
again when adopting an existing container.

Each worker runs with read-only root filesystem, `network=none`, dropped capabilities except the fixed
helper set (`CHOWN`, `SETUID`, `SETGID`, `KILL`, `DAC_OVERRIDE`), `no-new-privileges`, memory/PID/CPU limits
and no Docker socket. `CHOWN` is used by the trusted root helper to assign the candidate UID to workspace
files; candidate processes execute non-root and receive no capabilities. A dedicated volume
(`/data`, containing the candidate repository and scratch), this worker's gateway directory, and an
optional operator-staged read-only `/corpus` are mounted. Candidate processes run as a fresh high non-root UID; trusted root helpers run via Docker exec
solely to reset/initialize/snapshot/control the worker. Candidate code cannot read lease metadata or
signal the persistent gateway listener.

The independent candidate Git repository contains no host `.git` metadata. Snapshots reject devices,
hard links, escaping/cyclic symlinks, special files and archive traversal before host extraction. Safe
internal relative symlinks (including this repository's skill links) are preserved. Files are extracted
before links; the complete link graph is validated without following host paths. Service and worker
both validate what crosses their boundary; expansion is bounded by the configured snapshot ceiling.

Host-side gateway bridges expose only the current attachment's tokenized route to its leaf gateway.
The gateway supports host-pinned OpenAI-compatible chat/responses, embeddings and reranking resources.
The target may choose only explicitly configured aliases and native parameters, including thinking and
local function calls. Remote built-in tools, provider-side file handles and arbitrary URLs are rejected.
Provider credentials stay on the host. Responses stream through both Unix bridges; known credentials
are filtered across chunk boundaries, while private upstream error bodies are replaced by categorized
errors. Optional read-only document/image routes are disabled for evaluation. Other provider protocols
need a reviewed adapter.

### Lease lifecycle

- A coding lease retains its container, candidate Git, files and background processes after the Agent
  invocation ends. Resume with the same session ID and a new task; the service verifies pool/image/lease
  identity and reconnects the gateway to the same container. A new attachment does not silently reset
  or replace the candidate.
- Each development/holdout case acquires an evaluation lease on an already-running evaluation worker.
  Before reuse, the worker is reset: all candidate processes are killed, candidate-owned files in the
  work volume and temporary filesystems are removed, and emptiness is verified. A reset failure
  quarantines that worker; it is never handed to another case.
- Commands can start services that persist across later commands and paused coding sessions. A command
  timeout kills its process group, leaving independently started services alive. Explicit cancellation/reset
  kills all candidate processes for the lease; files remain after cancellation. Gateway attachment is absent
  while detached. A process that deliberately escapes its command's process group may survive its timeout;
  worker reset is the hard cleanup boundary.
- A full pool returns an error; it never creates an extra container on demand. Expanding capacity means
  starting a new explicitly sized pool/root, not silently mutating a live one.
- A control-plane restart adopts and verifies existing containers/volumes and cancels in-flight commands.
  Missing volume/container, changed image/config or a quarantined helper is refused; an operator may use
  the explicit host-only `release --discard` command to destroy a candidate workspace and recover/replace
  that worker. This is failure recovery, not a task path.

Docker shares the host kernel and is not a VM boundary. Workspace size is checked after each command,
not enforced as a hard live quota; use a dedicated host/VM and a filesystem/volume quota for adversarial
workloads. Never mount
sensitive host paths into a candidate or remove isolation to work around Docker permission errors.

## Configuration and startup

See [configuration](robotics-meta-harness-config.md). `configs/config_cli_meta_harness.yml` is host-owned;
`configs/config_cli_robotics_candidate.yml` is editable Target code. No unverified Meta model ID is assumed.

Prepare a dedicated offline index snapshot while all index and Chroma writers are stopped. The source
index is not mounted directly: SQLite backup creates a consistent independent file; `--include-vectors`
copies Chroma for dense search. The destination must not exist. Files are made world-readable inside the
host filesystem because workers use distinct UIDs: choose a host-protected parent accessible only to the
operator and do not place credentials, holdout or unrelated data in this bundle. Files must remain immutable
through the whole session; hashes are checked before and after evaluation. Read-only bind mounts do not
prevent a trusted host process from modifying files; use immutable storage/filesystem snapshots for strong
assurance. The index metadata reconstruction is approximate and warrants corpus review.

```bash
uv run --no-sync python scripts/robotics/stage_corpus.py \
  --index /path/to/offline/retrieval_index --output /path/to/new/corpus \
  --wheels /path/to/reviewed/wheels --objects /path/to/reviewed/image-objects \
  --documents /path/to/reviewed/documents.json
# Optional: add --include-vectors only if embedding is provisioned and scratch space is sufficient.
# Omit --wheels, --objects or --documents when those resources are not needed.
export META_CORPUS_SNAPSHOT=/path/to/new/corpus
```

`--documents` accepts a reviewed JSON object keyed by ready document ID. Each value may contain `title`,
`category`, `language`, `pages` and `source_filename`; unknown documents or fields are rejected. This file
is copied into the frozen bundle and included in its digest. It supplies document metadata only; packaging
image files under `objects/` does not reconstruct image-asset relationships.

To rebuild candidate-only Python dependencies, a host operator may stage reviewed wheels in `corpus/wheels/`
before starting the pool. The candidate supplies `requirements.candidate.txt` with pinned versions and hashes;
`scripts/robotics/run_candidate.sh` installs the wheels offline into a fresh `/scratch` cache. This does not
re-resolve the base image or install missing transitive dependencies: include and pin each needed wheel.
The frozen source lockfiles, image identity, corpus digest, model aliases and pool configuration are recorded.
The same immutable bundle must be configured for both the sandbox service and the host evaluator. Updating
any file requires a new pool and session. For dense search, set `META_EMBEDDING_MODEL` to the exact model
name recorded in the Chroma collections, and configure a gateway resource alias with that same name pointing
to the matching deployed model. The service copies vectors to scratch on first use in each lease; missing
collections or a model-name mismatch cause startup to fail rather than creating an empty index. Dense
service/model provisioning, image contents, sufficient disk quota, and provider version attestation are host
responsibilities.

Build the reviewed worker image and start the service **before** any Agent invocation. The image build
requires package downloads once; candidate containers have no network. `--target runtime` is the full
workspace runtime; tests use the smaller `worker` target. Rebuild after changing the helper protocol
or Python dependencies. If the host's Docker isolation policy changes, start a **new pool root** with
`--root /tmp/robotics-sandbox-<uid>-v2`; existing worker capabilities are immutable and are never
silently upgraded in place. Point `META_SANDBOX_SOCKET` at that root's `control.sock` for clients.
Keep the old pool until the new one is verified, then inspect and explicitly remove the old idle pool.

```bash
uv pip install --no-deps -e .
docker build --target runtime --file deploy/sandbox/Dockerfile \
  -t robotics-sandbox-runtime:local .
uv run --no-sync python -m robotics_meta_harness.sandbox_service serve \
  --config deploy/sandbox/service.yml --root /tmp/robotics-sandbox-new
# In another terminal, inspect the prewarmed pool:
export META_SANDBOX_SOCKET=/tmp/robotics-sandbox-new/control.sock
uv run --no-sync python -m robotics_meta_harness.sandbox_service status
```

Startup failures identify the failed Docker stage without forwarding raw Docker stderr. A missing
local runtime image is distinct from inaccessible daemon/socket permissions, worker creation or helper
execution failure. Installing Docker does not build `robotics-sandbox-runtime:local`: build the `runtime`
target above with the same Docker daemon/context used by the service. The smaller `worker` test image
is not a substitute for the full Target runtime. Do not remove isolation settings or delete existing
worker volumes to repair an image lookup error.

The service is intentionally a foreground long-running process; supervise it with systemd/container
service management if needed. Its default root is short (`/tmp/robotics-sandbox-<uid>`, needed for Unix
socket path limits). If the root changes, set `META_SANDBOX_SOCKET` (or `sandbox.service_socket` in host
config) for both service clients and Agent commands. Exiting a coding process merely detaches its lease.

```bash
set -a; . deploy/.env; set +a
unset ALL_PROXY all_proxy
# Set META_MODEL/META_API_KEY, JUDGE_MODEL/JUDGE_API_KEY, TARGET_MODEL/TARGET_API_KEY/
# TARGET_BASE_URL, META_CORPUS_SNAPSHOT, META_BENCHMARK_MANIFEST,
# META_DEVELOPMENT_DATASET and META_HOLDOUT_DATASET privately.
uv run --no-sync nat validate --config_file configs/config_cli_meta_harness.yml
uv run --no-sync python -m robotics_meta_harness.meta run \
  --session coding-001 \
  --task 'Improve the Target Harness reliability and verify the result with experiments and development evaluation.'
```

Explicit host-only workspace discard (destructive; only after inspecting pool status):

```bash
uv run --no-sync python -m robotics_meta_harness.sandbox_service release \
  --lease <lease_id> --discard
```

`baseline_ref` must point to a committed revision containing the standalone Target entrypoint/config.
Only committed files are exported; uncommitted user changes and ignored credentials are never copied.
Choose a reviewed baseline revision. The host worktree is not modified by the Meta Agent.
Resume with the same session ID: omit `--task` to resume pending LangGraph work, or supply a new
`--task` after a completed turn. If the graph completed but the final snapshot failed, omitting `--task`
retries delivery using the completed checkpoint without replaying model calls or tools. A checkpoint
that already has a delivery manifest cannot be delivered again through this recovery path.
Configuration, frozen baseline, corpus and datasets must match. External SIGINT/SIGTERM is the cancellation mechanism; there is no HTTP-request-derived task deadline.
NAT remains an alternative entrypoint:

```bash
uv run --no-sync nat run --config_file configs/config_cli_meta_harness.yml \
  --input '{"session_id":"coding-001","task":"Continue from the current candidate and verify it."}'
```

There is no Meta tool-call, model-call, evaluation-count or optimization-round quota. `recursion_limit: 10000`
is the configurable graph safety ceiling, not a requested iteration count. Native reasoning parameters
are passed through. The private Journal records event categories and counts, not questions, answers,
retrieved content, tool arguments or provider exception text. `/experience/` is an independent writable
Deep Agents filesystem for the optimizer's own notes and skills across sessions (toggleable via
`enable_experience: false` for A/B transfer controls), not a trusted record and not mounted in Target
workers. `/history/` is a read-only virtual filesystem materialized by `SessionStore` exposing
`frontier.json` (global best, A/A noise calibration, per-group and per-case leaders), `history.json`,
`cross_session.json`, `baseline/`, and `candidates/<short_id>/{repo/,summary.json,diagnostics.json}`
directly to native `ls`, `glob`, `grep` and `read_file` tools—eliminating pagination RPCs and `/scratch/`
file-upload glue while never exposing holdout results, private questions, or reference answers.

Each new development comparison is stored as an immutable private record under the session's
`records/evaluations/`. The final return value includes `delivery` and `delivery_manifest`, pointing to
`records/deliveries/<run_id>.json`. This separates the final snapshot from the exact snapshots measured
in development and from the best candidate eligible for host review in this session. The best-candidate
record states its metric, experiment and selection scope; it is not a holdout result or a release approval.
A final snapshot modified after evaluation is explicitly `not_evaluated`, even if an earlier snapshot
scored well. Comparisons with changed baseline, dataset, corpus or evaluator environment cannot be mixed
into this lineage. Existing historical sessions without these records are not retroactively certified.

Formal sessions require `META_CORPUS_SNAPSHOT` and `META_BENCHMARK_MANIFEST` to point at the immutable
corpus and the publisher's `manifest.json` beside `development.json` and `holdout.json`. The host validates
both split hashes, the actual corpus digest, and that `approved_records` covers every published case with a
valid approved record digest before freezing the session. This is content integrity and host publication
provenance, not publisher authentication or expert human approval: SHA-256 is not a digital signature and
does not prove who approved a release. The verified manifest digest is part of the persisted evaluation
identity and is checked again before and after evaluation. Missing files, missing or mismatched approval
provenance, changed reference labels, changed evidence IDs or changed corpus data fail closed for new and
resumed sessions.

Development feedback keeps bounded diagnostics in three separate buckets: host-computed `trusted`
(`citation_recall`, `citation_validity`, Judge dimensions, contract and evaluation error), gateway/runtime
`runtime_observed` execution data (`exit_code`, `truncated`, execution status, `model_calls`, usage and
latency), and untrusted `candidate_reported` fields (`termination_reason`, `observed_chunk_ids`, computed
`observed_reference_recall`, retrieval/model/tool counts, `tool_sequence` and a bounded trace). Candidate
claims are never used to change trusted scores. Raw traces remain in the private development `report.json`;
`comparison.json` exposes compact per-case diagnostics and the report remains available through the
existing exported artifact path. Holdout feedback is host-only and is never included in Meta-accessible
development reports or history.

The Meta can request fresh fixed-snapshot Development replications with `replicate_snapshot` (optionally
selecting a saved `snapshot_id`). The default `evaluation.replication_count` is three and is configurable;
each round executes baseline and candidate again without reusing cached scores. The persisted replication
record keeps every round score, mean, sample standard deviation, calibrated RRSI `noise_band`, `stable_pass_ids`,
`stable_pass_regressions`, per-case outcomes, baseline A/A classification (`stable_pass`, `stable_fail`,
`fluctuating` or `incomplete`), fluctuation counts and failed or incomplete attempts. Search
`historical_best_candidate` remains best-observed single-run evidence only; `validated_replication` is
separate and requires a complete context-matching replication. Unreplicated single-run highs are not validated
gains, and holdout remains host-only after candidate selection.

### OpenAI-compatible relay APIs

Direct official-provider endpoints are not required. Set `META_BASE_URL`, `TARGET_BASE_URL` and
`JUDGE_BASE_URL` to the authorized relay's API prefix (usually ending in `/v1`), and use its advertised
model aliases and credentials in the corresponding role variables. A common relay may serve all three
roles, but the host still configures each role explicitly; an unrelated existing key is never selected
automatically. Function calling, streaming, reasoning parameters and reported usage depend on what that
relay actually supports and must be validated against it. Provider-reported model identity and costs are
not independent attestations of the relay's underlying model. Keep the Target upstream key in the host
Gateway; the candidate receives only a local gateway placeholder.

### Standalone Target Seed

Outside Meta, run the standalone seed directly against a frozen corpus snapshot and model endpoint:

```bash
cd seeds/robotics_rag
export META_CORPUS_ROOT="$META_CORPUS_SNAPSHOT"
export OPENAI_BASE_URL="$TARGET_BASE_URL" OPENAI_API_KEY="$TARGET_API_KEY" TARGET_MODEL="$TARGET_MODEL"
PYTHONPATH=src python -m robotics_rag.smoke
printf '%s\n' '{"question":"Your authorized robotics question"}' | bash run_candidate.sh
```

Pin the candidate snapshot digest and evaluation configuration to reproduce an earlier run. No production service is started automatically.

## Evaluation and host review

Development and holdout are separate host JSON arrays, with nonempty unique cases:

```json
[{"case_id":"example-1","question":"...","reference_answer":"...","reference_chunk_ids":["..."]}]
```

No fixed twenty-case limit. Identity/question overlap is rejected. Semantic overlap, prior usage and
reference correctness still require trusted data curation: an automated equality check cannot prove
historical independence. The host freezes the datasets for the session and rejects changes on resume.

Only the question enters a fresh Target process. References and judge instructions remain host-side.
Candidate stdout contains `answer` and `citations`, never trusted scores. Target and Evaluator share one
protocol: at most 20 unique nonempty citation IDs (each at most 256 characters), bounded answer text, and
only `answered` or `insufficient_evidence` status. Unknown status or malformed output is rejected; the host
re-validates independently and does not trust candidate-side checks. Citation IDs are checked against the
host's frozen ready corpus data; changed chunk IDs can include `citation_evidence` mapping to an original
`source_id` and exact `excerpt`. Observation during a candidate invocation is enforced inside Target, not
attested by the trusted host, so `observed_chunk_ids` remains candidate-reported diagnostics. The independent judge assesses correctness, completeness, groundedness and citation
quality against verified evidence. These are model judgments, not proofs. Failures stay in the denominator;
provider/measurement and access failures invalidate acceptance, while successfully recovered upstream errors
are counted. The host configures a primary metric, direction and optional non-regression metrics; default is
judge accept rate with reliability and task-success guardrails. Input/output/reasoning token totals and
estimated cost are null unless all required provider usage and host prices are available. Target-reported tool
counts are labeled untrusted and cannot be chosen as an acceptance objective. Model aliases can still be
silently repointed; operators must attest immutable provider revisions.

Development reports contain metrics, identities and bounded diagnostics, not question, answer, retrieval
body or provider exception. Host records are private 0600 files in 0700 directories. Candidate-owned experimental logs live
in `/scratch`; the host journal is separate.

Inspect read-only lineage, per-case frontier, and dual (offline search vs. online inference) cost ledger:

```bash
uv run --no-sync python -m robotics_meta_harness.meta inspect \
  --session coding-001 --format markdown
```

Only the host can open holdout (single snapshot or multi-candidate batch sealed review):

```bash
uv run --no-sync python -m robotics_meta_harness.meta holdout \
  --session coding-001 --snapshot <snapshot_id>
# Or joint batch holdout across multiple frozen candidates:
uv run --no-sync python -m robotics_meta_harness.meta holdout \
  --session coding-001 --snapshots <snapshot_a> <snapshot_b>
# Add --approve only after independent review; this records approval, NOT deployment.
```

Opening holdout permanently seals the optimization session before any holdout feedback. No holdout tool,
release tool or serving pointer is exposed. Keep holdout fresh across sessions too. Version control and
candidate rollback use ordinary candidate Git. Completed candidate snapshots are content-addressed,
exclusive-write host artifacts. Publishing a full code/service bundle requires a separate reviewed
host deployment process; the old instruction-only promotion API is deliberately not reused.

## Validation scope

`tests/robotics_meta_harness/coding/` separates scripted graph/service contract tests,
immutable/evaluation/gateway boundary tests, opt-in real Docker integration tests and opt-in live-model
autonomy tests. Scripted models, fake Docker transports and mocked sandboxes are **not** evidence of
real container isolation or live autonomous optimization. A skipped Docker test means real isolation
was not validated; daemon permission/runtime image availability must be fixed rather than bypassed.

Evaluation reports and session metadata use semantic digest field names (`snapshot_digest`,
`baseline_digest`, `dataset_digest`, `configuration_digest`) rather than encoding the hash algorithm in
field names.

For release packaging, build the wheel from a fresh source distribution (`uv build --no-build-isolation`
when build requirements are already installed), then inspect the wheel contents. Reusing an old local
`build/lib` with `uv build --wheel` can reintroduce deleted modules and shadow the new `runtime.py`;
a successful build exit code alone does not establish that the retired architecture is absent.
