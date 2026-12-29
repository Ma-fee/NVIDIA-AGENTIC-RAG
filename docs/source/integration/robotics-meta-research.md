<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Robotics Coding Agent Harness

Meta is a **Coding Agent over a full candidate project**, not an optimization workflow.
The user supplies a goal. The agent decides what to read, change, execute, test, undo, or retain.
Trusted evaluation, not the agent's summary, owns the acceptance decision.

## Architecture

```text
Host (trusted, never mounted in a candidate)
  NAT model integration -> Deep Agents create_deep_agent -> SQLite checkpoint
                           | native file/execute tools
                           v
              Persistent sandbox service (private Unix socket)
                ├─ coding worker lease: long-lived, resumable workspace
                └─ evaluation worker pool: reset between independent cases
                           |
                           v
                 Docker container (read-only rootfs, network=none)
                   /workspace/repo  full candidate, writable volume, independent Git
                   /scratch         persistent experiments, logs, tool offloads
                           |
                           +-> lease gateway -> pinned Target model / read-only retrieval APIs

  evaluate_development tool -> freeze current candidate code
                           -> independent reset/initialized evaluation worker
                           -> candidate code on PYTHONPATH; host references stay outside
                           -> host-owned metrics + independent no-tool judge
                           -> complete development traces available by reference

  Host-only holdout CLI -> freeze session against further optimization
                        -> baseline/candidate evaluation -> host review record
                        -> NO serving deployment
```

The repository's Retrieval Service, tools, evidence assembly, Target loop, domain code, model
configuration and tests are all present in the candidate, not just selected snippets. Candidate
scripts execute against that same filesystem. A default Target command loads its NAT configuration
and modules from `/workspace/repo`; the host repository source is not mounted.

The default benchmark still uses the host's read-only retrieval service as its corpus boundary.
Editing that service's source in the candidate does **not** replace the host service. Agent/tool/query/
context code is evaluated from the candidate; a candidate-hosted retrieval/index experiment requires an
explicitly reviewed data/runtime arrangement. The sandbox also has no arbitrary internet/package-download
access; it uses the installed read-only runtime and candidate sources.

The Meta runtime never imports candidate modules into its own Python process. The existing
Retrieval QA/QA Builder domain loop remains Target code and is independently runnable and evolvable.
The unused alternate Target DeepAgents compiler and the hand-written filesystem adapter were deleted.
This is not two competing Meta runtimes: Deep Agents alone owns the Meta agent loop.

### Removed mechanisms

- Diagnose/Research/Plan/Build specialists and delegated invocation schemas.
- Failure classification and prescribed layer selection as optimization policy.
- Business Budget Manager, stage budgets, fixed optimization rounds, per-layer gates,
  mandatory proposals/research tickets and intermediate structured artifacts.
- RSI L1–L4 string workspaces and in-process instruction-only candidate evaluation.
- Legacy release/experiment/capability wrappers and the separate RSI NAT entrypoint/config.

Historical serving instruction snapshots still have a read-only integrity loader. This preserves
existing explicitly approved serving versions without keeping their old optimizer/publication code.
Historical experiment artifacts are not rewritten and are not acceptance evidence for this architecture.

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
files; candidate processes execute non-root and receive no capabilities. Only a dedicated volume
(`/data`, containing the candidate repository and scratch) and this lease's gateway directory are
mounted. Candidate processes run as a fresh high non-root UID; trusted root helpers run via Docker exec
solely to reset/initialize/snapshot/control the worker. Candidate code cannot read lease metadata or
signal the persistent gateway listener.

The independent candidate Git repository contains no host `.git` metadata. Snapshots reject devices,
hard links, escaping/cyclic symlinks, special files and archive traversal before host extraction. Safe
internal relative symlinks (including this repository's skill links) are preserved. Files are extracted
before links; the complete link graph is validated without following host paths. Service and worker
both validate what crosses their boundary; expansion is bounded by the configured snapshot ceiling.

Host-side gateway bridges expose only the current attachment's tokenized route to its leaf gateway.
The gateway supports OpenAI-compatible chat/responses APIs (including DeepSeek/Qwen-compatible
deployments). Every request is pinned to `target.model`; requests for another model, remote built-in
tools or arbitrary URLs are rejected. Provider credentials stay on the host. Native thinking/reasoning
arguments are not fabricated or disabled. Retrieval access is limited to read APIs; ingestion is not
proxied. Other Target wire protocols need an explicitly reviewed gateway adapter.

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
  timeout or cancellation kills **all** candidate processes for that lease while preserving files; restart
  services when continuing. Gateway attachment is absent while detached.
- A full pool returns an error; it never creates an extra container on demand. Expanding capacity means
  starting a new explicitly sized pool/root, not silently mutating a live one.
- A control-plane restart adopts and verifies existing containers/volumes and cancels in-flight commands.
  Missing volume/container, changed image/config or a quarantined helper is refused; an operator may use
  the explicit host-only `release --discard` command to destroy a candidate workspace and recover/replace
  that worker. This is failure recovery, not a task path.

Docker shares the host kernel and is not a VM boundary. Aggregate volume disk size is not hard-quotaed
by this service; use a dedicated host/VM and storage quota for adversarial workloads. Never mount
sensitive host paths into a candidate or remove isolation to work around Docker permission errors.

## Configuration and startup

See [configuration](robotics-meta-harness-config.md). `configs/config_cli_meta_harness.yml` is host-owned;
`configs/config_cli_robotics_candidate.yml` is editable Target code. No unverified Meta model ID is assumed.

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
  --config deploy/sandbox/service.yml
# In another terminal, inspect the prewarmed pool:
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
# TARGET_BASE_URL, META_DEVELOPMENT_DATASET and META_HOLDOUT_DATASET in the private environment.
uv run --no-sync nat validate --config_file configs/config_cli_meta_harness.yml
uv run --no-sync python -m robotics_meta_harness.meta_harness run \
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
Resume by using the same session ID and a **new task message**. Configuration, frozen baseline and datasets
must match. External SIGINT/SIGTERM is the cancellation mechanism; there is no HTTP-request-derived task deadline.
NAT remains an alternative entrypoint:

```bash
uv run --no-sync nat run --config_file configs/config_cli_meta_harness.yml \
  --input '{"session_id":"coding-001","task":"Continue from the current candidate and verify it."}'
```

There is no Meta tool-call, model-call, evaluation-count or optimization-round quota. `recursion_limit: 1000`
is the configurable graph safety ceiling, not a requested iteration count. Native reasoning parameters
are passed to the configured provider adapter without a custom thinking prompt/budget. Statistics include
model/tool calls, token usage when supplied, elapsed time and full gateway I/O. Monetary cost is not inferred
without a trusted price table.

### Standalone Target

Outside Meta, supply the usual model endpoint/key and actual model name:

```bash
export OPENAI_BASE_URL="$TARGET_BASE_URL" OPENAI_API_KEY="$TARGET_API_KEY"
printf '%s\n' '{"question":"Your authorized robotics question"}' | \
  uv run --no-sync python -m robotics_meta_harness.target_agent.retrieval_qa.cli
# Existing domain-serving workflow also remains available:
uv run --no-sync nat serve --config_file configs/config_cli_robotics_retrieval_qa.yml --port 8000
```

The candidate Target profile disables call/task quotas by default and enables recoverable tool/answer
correction. Explicit bounded profiles, including the adversarial sampling workflow, remain reproducible.
QA Builder candidate count is independent of tool/model calls; its retrieval HTTP timeout is no longer
also its total task timeout. No production service is started automatically by this refactor.

## Evaluation and host review

Development and holdout are separate host JSON arrays, with nonempty unique cases:

```json
[{"case_id":"example-1","question":"...","reference_answer":"...","reference_chunk_ids":["..."]}]
```

No fixed twenty-case limit. Identity/question overlap is rejected. Semantic overlap, prior usage and
reference correctness still require trusted data curation: an automated equality check cannot prove
historical independence. The host freezes the datasets for the session and rejects changes on resume.

Only `question` enters a fresh Target process. References and judge instructions remain host-side.
Candidate stdout is a JSON object with `answer` and `citations`; it does not supply trusted scores.
Failed cases remain in the denominator. Execution/protocol/judge/access faults invalidate acceptance.
The gate requires citation-recall improvement and no contract/judge regression relative to the frozen
baseline. Citation membership is a proxy; independent semantic judgment and trusted review are still necessary.
Model aliases which the provider silently re-points are not immutable versions; operators must use and
attest an immutable deployed revision for meaningful comparisons.

The Meta sees development reports/traces and its public context through paginated observations and
`/scratch/evaluations/`. Full content is not all injected into the initial prompt. Host records are private
0600 files in 0700 directories; credentials are redacted. Candidate logs and experiments live in `/scratch`.

Only the host can open holdout:

```bash
uv run --no-sync python -m robotics_meta_harness.meta_harness holdout \
  --session coding-001 --snapshot <snapshot_id>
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
