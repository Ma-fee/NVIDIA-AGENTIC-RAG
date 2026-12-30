<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Target Agent framework migration: architecture investigation

**Status: proposed design, not an implemented migration.** This investigation uses repository
revision `82082167a339256114d7e2d8e843d71470f92d63`. No runtime, model configuration,
retrieval implementation, sandbox pool or evaluation policy was changed for this investigation.
See [existing boundaries](robotics-agent-harness.md) for current behavior and
[the Coding Harness](robotics-meta-research.md) for the independent optimizer.

## 1. Installed framework capabilities

The local root environment reports these distribution versions; this is an environment observation,
not a claim about every deployment image:

| Distribution | Installed version |
| --- | --- |
| `langchain` | 1.3.15 |
| `langchain-core` | 1.5.6 |
| `langgraph` | 1.2.11 |
| `deepagents` | 0.7.7 |
| `nvidia-nat` | 1.8.0 |
| `langchain-openai` | 1.2.2 |

The installed `langchain.agents.create_agent` returns a compiled LangGraph state graph. Its public
construction arguments include tools, middleware, state/context schemas, checkpointer, store,
interrupts and response format. This is a native agent executor, unlike a wrapper which merely
calls `StateGraph.compile()` on a project-authored model/tool loop.

Installed Deep Agents also builds on `create_agent`. Its default assembly adds filesystem,
context-management and potentially delegation capabilities. Those are useful for Meta, but are
not a reason to grant Target filesystem or engineering tools. Some Deep Agents scaffolding is
protected against middleware exclusion in this version. A minimal native LangChain agent running
on LangGraph is therefore the recommended first Target implementation; Deep Agents remains an
option for a later task that actually needs its additional facilities.

Important inspected framework source locations, relative to the installed distribution:

- `langchain/agents/factory.py`: `create_agent`, native model/tool routing and middleware assembly.
- `langchain/agents/middleware/types.py`: `AgentState`, hooks and model/tool wrappers.
- `langgraph/prebuilt/tool_node.py`: `_afunc` executes a batch using `asyncio.gather`.
- `langchain/agents/middleware/model_retry.py` and `tool_retry.py`: configurable retries.
- `deepagents/graph.py`: default middleware assembly and final `create_agent` construction.
- `nat/plugins/langchain/llm.py`: NAT's actual LangChain model construction.

## 2. Current architecture and actual entry points

```text
Standalone serving / candidate execution
  NAT YAML / run_candidate.sh -> retrieval_qa/cli.py
    -> WorkflowBuilder -> retrieval_qa/register.py: build_qa_runner_factory
       -> NAT get_llm(... LANGCHAIN) -> ChatOpenAI-compatible client
       -> NAT get_tools(... LANGCHAIN) -> selected chunk tools + load_skill
       -> HarnessComponents -> RetrievalQARunner(AgentLoop)
          -> custom StateGraph: model -> tools -> model / stop / end
             -> model.bind_tools(...).ainvoke(...)
             -> ToolExecutionEnvironment -> registered_tool.ainvoke(...)
             -> RetrievalResultProcessor + RetrievalFeedbackValidator
          -> existing answer / citations / trace / counters JSON

QA dataset generation
  qa_builder/register.py -> QABuilderRunner(AgentLoop)
    -> ChunkSearchClient -> retrieval HTTP API
    -> QABuilderResultProcessor -> pending-review dataset artifacts

Adversarial QA game
  qa_builder/register.py -> adversarial/runtime.py: build_game_factory
    -> challenge AgentLoop + tool-free judge AgentLoop
    -> same build_qa_runner_factory for Solver
    -> adversarial/orchestrator.py: challenge commitment, repeated attempts,
       judgment, difficulty accounting and pending-review artifacts

Independent host evaluation
  Meta evaluate_development -> frozen candidate snapshot -> evaluation lease
    -> host-selected candidate command -> Target subprocess -> JSON output
    -> host-owned RetrievalQATask -> corpus evidence resolution + separate Judge
    -> comparison / lineage; holdout and approval remain host-only
```

The HTTP retrieval engine is downstream of the tools, not part of the model loop:
`services/robotics_knowledge/interfaces/retrieval_api.py` calls
`application/retrieval/service.py`, with lexical/vector storage and evidence construction behind it.
BM25, dense retrieval, hybrid RRF, table/text handling and section navigation must remain there.
A Gateway rerank resource is supported, but that alone does not establish that a reranker is invoked
by the current Target's default retrieval path.

### Runtime findings

- `harness/agent_loop.py` implements model invocation, tool binding, tool-call checks, sequential
  dispatch, ToolMessage construction, error feedback, provider retry/backoff, routing and result
  assembly. LangGraph already owns graph scheduling, message reduction and checkpoint persistence.
  The problem is duplicated agent orchestration, not an absence of LangGraph.
- `LangGraphRuntime.compile_graph` only compiles that custom graph. Replacing this compiler alone
  would leave the custom runtime intact. The synthetic `nodes` inspection surface is not the
  framework's actual tool node and should not become a new compatibility requirement.
- `HarnessComponents.middleware` is populated by Retrieval QA registration but is not consumed by
  `AgentLoop`. Auditing currently works through `AuditHook`, an adapter to the custom hook system,
  not because native middleware is active.
- `RetrievalQARunner.__init__` replaces `prompt_context` with `PromptContext(prompt)`, dropping the
  configured context builder from registration. Skill prompt augmentation repeats that replacement.
  This is a concrete context-wiring defect to test during migration, not behavior to preserve.
- `InMemorySessionState` receives records after graph execution; it is not the durable execution
  state and is separate from the graph state. Maintaining both obscures the state owner.
- The current tool loop is sequential. A test named `test_parallel_over_budget_is_rejected_before_any_execution`
  checks whole-batch rejection, not successful concurrent tool execution.
- Target's public `run` path uses graph `ainvoke` and returns final JSON. Gateway SSE forwarding
  is tested separately; it does not prove Target exposes model-token streaming.
- Checkpointed `run(question, session_id=...)` appends a new user turn while retaining domain state.
  That is conversation continuation, not an explicit interrupted-run resume API using `ainvoke(None)`.
- The candidate YAML explicitly uses null model/tool/time limits, but `RetrievalQAConfig` and
  `RetrievalQARunner` still default to 5 tool calls, 8 model calls and 120 seconds. These defaults
  must not be carried into a new general-purpose Target runtime.

These findings make Meta optimization unnecessarily indirect: to add native middleware or change
context handling, Meta currently has to understand the custom loop, custom hook bridge, component
container, registration and runner overrides. Meta is already allowed to edit the whole candidate;
this is a composability and maintenance problem rather than a prompt-only permission restriction.

## 3. Keep, replace, merge and delete mapping

| Current component | Decision and native destination |
| --- | --- |
| `AgentLoop._build_graph`, custom model/tools routing | Replace with `create_agent`; do not recreate the loop in another class |
| `LangGraphRuntime` compiler wrapper | Remove once callers migrate; use the compiled graph directly |
| `ModelClient` protocol / repeated `bind_tools` | Use NAT-resolved LangChain model objects and native model middleware |
| `StaticToolRegistry` / `ToolExecutionEnvironment` | Replace dispatch with native Tools/ToolNode; keep only explicit evidence, permission and effect metadata |
| Custom orchestration hooks / `AuditHook` | Merge into native `AgentMiddleware` and sanitized callbacks; avoid duplicate audit events |
| `HarnessComponents` container | Gradually remove redundant factories/protocols; compose ordinary model, Tools, middleware and graph arguments |
| `LoopState.messages`, manual ToolMessage dispatch | Use native `AgentState` and framework ToolMessage handling |
| `InMemorySessionState` | Remove duplicate state; use graph state for durable fields and invocation context for transient dependencies |
| Existing SQLite checkpointer | Keep framework saver; separate Target namespaces and explicit continue/resume APIs |
| Custom provider retry loop | Prefer configured native/client retry with classified exceptions and sanitized terminal errors |
| `BoundedStopCondition` and generic call quotas | No new default business limits; retain host cancellation, infrastructure deadlines and explicit benchmark profiles |
| `RetrievalResultProcessor` / citation validator / `Answer` | Keep domain semantics; move evidence accumulation and final validation into separate native middleware |
| `QABuilderResultProcessor`, accepted sample rules | Keep domain semantics; migrate state writes and output validation, not QA acceptance rules |
| `ChallengeResultProcessor` / `JudgeResultProcessor` | Keep schemas and evidence rules; replace their inherited runtime |
| Adversarial commitment / sampling / curriculum / artifacts | Keep; these are benchmark/domain protocols, not the generic agent executor |
| Retrieval clients and NAT function group | Keep initially; later consolidate duplicated HTTP formatting without changing the engine |
| `load_skill` / packaged retrieval instructions | Keep as a restricted Tool initially; it must not grant filesystem or shell access |
| Gateway / sandbox / independent evaluator / lineage | Preserve as host-owned boundaries, not Target middleware |
| `active_version.py` | Retain serving/promotion integrity checks; do not confuse instruction versions with full-code snapshot identities |

Temporary adapters may preserve `run` and the existing result envelope while callers migrate.
They must not retain a second model/tool loop. Remove the old executor after Retrieval QA, Builder,
challenge and judge have all migrated; do not keep two permanent runtime implementations.

## 4. Recommended target architecture

```text
NAT model + standard Tools + candidate-owned prompt/middleware composition
  -> native create_agent(...) -> compiled LangGraph agent
     messages and checkpoint: framework-owned
     evidence and QA domain state: typed native state extensions
     task dependencies and effect policy: invocation context
     before_model: context selection and newly observed evidence collection
     after_model: domain result validation and repair routing
     wrappers: sanitized errors, tool policy and observability
  -> thin legacy-result serializer -> independent host evaluation
```

The graph factory, Tools, descriptions/schemas, prompt, context strategy, middleware order, model
configuration and optional subgraphs remain candidate source. Meta may replace any of them; there
is no optimization-step checklist or Diagnose/Plan/Build workflow. Retain the configurable recursion
ceiling of 10000; it is a framework safeguard, not an experiment or model-call quota.

### Retrieval and evidence interface

Initially retain the current Tool names, Pydantic request schemas and JSON string results. Search
and section reading return `chunks` with stable IDs, text/table kind, text, document and page data.
TOC/document listings remain navigation, not evidence. Keep the current `Error:` compatibility
behavior behind a small adapter until callers adopt native ToolMessage error status or ToolException.

Only explicitly configured evidence-producing Tools may contribute chunks. Collect newly completed
ToolMessages before the next model call, ignoring failed tools and navigation. A single domain
middleware owner should merge evidence deterministically into graph state; do not let concurrent
wrappers mutate the same nested dictionary. Persist the processing cursor/IDs in checkpoint state.
An alternative later design is native Tool `Command` updates with tested associative reducers.

Preserve `Answer`, unknown-citation rejection, refusal semantics and legacy output fields. First use
an `after_model` domain hook to validate the final model message and issue repair feedback when
configured. Do not initially enable automatic `ToolStrategy` structured output: it introduces a
synthetic submission tool and can alter tool counts, model behavior and benchmark protocols.
The trusted evaluator still resolves citations against its own frozen corpus, not Target's claims.

### Effect-aware parallelism

The installed native ToolNode dispatches the entire async batch concurrently. Native scheduling
is useful but is not an effect policy. The first migrated profile should:

1. Explicitly mark approved retrieval/navigation Tools as independent, read-only operations.
2. Allow their parallel execution and merge results without arrival-order-dependent evidence.
3. Treat missing effect metadata as unknown, not read-only.
4. Reject a mixed or multi-call side-effect batch **before any tool executes**. Produce protocol-valid
   error responses for all call IDs so the model can reissue calls separately, or fail closed.
5. Execute an authorized single side-effect call only through its permission boundary. No automatic
   side-effect retries, and no promise of exactly-once effects merely because checkpoints exist.

This needs small policy middleware, not a replacement scheduler. A lock alone does not guarantee
model-requested order or correct read/write dependencies. Idempotency and explicit approval must
be designed before introducing mutating external tools.

### Model compatibility and retries

Reuse NAT's LangChain model construction and the existing credential-injecting Gateway. Keep
native request parameters candidate-controlled within host-selected model resources. No keys or
upstream credentials should enter candidate snapshots.

Two source-level compatibility risks require tests, rather than an assumption that Gateway tests
prove the whole model path:

- Installed NAT's `ThinkingMixin` documents Nemotron-specific prompt control. It is not a generic
  DeepSeek/Qwen Thinking switch; preserve the provider's working native request parameters.
- Installed `ChatOpenAI` explicitly states that nonstandard third-party fields such as
  `reasoning_content` are not extracted/preserved. Thinking request forwarding, response-field
  preservation and multi-turn tool-history serialization are separate capabilities. Investigate
  the existing selected adapter with protocol tests before considering any narrowly scoped change;
  do not redesign the Gateway or replace a working provider configuration speculatively.

The existing client/NAT retry layers must be inspected together with any new retry middleware to
avoid multiplying attempts. Stock retry middleware has retry limits and default failure messages;
those are not a mandate to add business quotas or expose provider exception text. Explicitly select
classified retryable failures, avoid unsafe replay, and sanitize terminal errors. Recovery, operator
cancellation and unlimited optimization are distinct requirements.

### Memory, checkpoint and security ownership

| Resource | Owner / isolation rule |
| --- | --- |
| Meta engineering experience and coding checkpoint | Meta session/experience roots only; never supplied to Target |
| Target conversation/evidence/checkpoint | Target session only; no implicit cross-question benchmark memory |
| QA Builder dataset state | Separate Builder session, with approved artifact destination |
| Game Solver attempts | Separate invocations; existing prohibition on shared Solver checkpoints retained |
| Corpus and trusted datasets | Host-frozen resources; reference answers/holdout not mounted in candidate |
| Credentials and model aliases | Host Gateway configuration; Target receives local placeholder and allowed aliases |
| Evaluation / approval / rollback | Host implementation; candidate may edit its own copy but cannot change the evaluator actually running |

Current Target models receive retrieval/skill Tools, not Meta's shell/file tools. However, the worker
executes candidate code under a UID that can write its candidate repository and scratch. Tool-level
least privilege is **not** an OS-enforced read-only source tree. If source-write prohibition for Target
execution is required, add an evaluation-specific read-only source boundary with separate writable
scratch in a reviewed infrastructure phase. Do not silently modify a running pool. Framework
middleware is candidate-editable and cannot replace the trusted process/network/filesystem boundary.

## 5. Compatibility risks and migration stages

| Risk | Required mitigation |
| --- | --- |
| Fake models implement only `bind_tools`/`ainvoke` | Replace executor-test doubles with LangChain `BaseChatModel` fixtures; preserve behavioral assertions |
| Tests inspect custom graph node names or compiler | Migrate tests to actual tool/evidence/permission behavior, not synthetic internals |
| New middleware changes answer/trace counters | Preserve serializer semantics; compare counts and error categories, including explicit whole-batch budget rejection |
| Domain state updates race under parallel reads | Single-owner merge or validated reducers; concurrency and duplicate-ID tests |
| Old/new checkpoint schemas differ | Version/isolate checkpoint namespaces; never silently load old checkpoints into the new graph |
| Resume reruns a side-effect tool | Interrupted-run tests plus explicit idempotency/approval; no exactly-once claim |
| Native token stream exposes invalid partial answer | Separate provisional stream events from final validated answer and sensitive trace |
| Auto structured output adds tools | Keep current JSON validation first; version benchmark changes explicitly |
| Removing generic quotas changes game arithmetic | Pin existing finite sampling profiles explicitly; game artifact calculations currently multiply Solver limits |
| Snapshot tests accidentally execute host code | Verify candidate-source import origins, frozen dependencies and separate baseline/candidate resets |

### Stage 0 — investigation and design review (this change)

Establish current regression results, installed APIs and the proposed boundaries. No runtime switch.
Review the minimal native-runtime choice, parallel effect policy, checkpoint versioning and the
Target source-write boundary before coding substantial architecture changes.

### Stage 1 — Retrieval QA native executor

Construct the native agent directly from the existing NAT-resolved model and Tools. Move only
citation/evidence, result serialization, explicit legacy limits and sanitized policy/trace adapters.
Keep current engine, tool schemas, model aliases and Gateway. Add native-model fixtures and domain
contract tests. Default new generic call/time limits to unset; keep operator deadlines separate.
Check that context injection actually reaches the model instead of preserving the current defect.

### Stage 2 — shared callers, middleware and state cleanup

Migrate QA Builder, challenge and tool-free judge to the same framework foundation while retaining
separate states and tool sets. Preserve challenge commitment, denominators and dataset rules.
Replace hooks with native middleware, remove duplicate state/registry/dispatch protocols and finally
delete the custom loop. Make effect-aware parallelism and continuation-versus-resume explicit.

### Stage 3 — protocol and isolated execution regression

Test stream updates and provider-token streaming separately; reopen SQLite checkpoints in a new
process; test interrupted-tool behavior, cancellation and cross-session isolation. Rebuild candidate
snapshots with their lockfiles/runtime identity. Evaluate baseline and candidate on fresh leases,
including a candidate source modification which changes actual behavior and reaches the trusted
host evaluator. Do not upgrade shared runtime images or mutate a running pool as a side effect.

### Stage 4 — real models and corpus acceptance

With explicit paid-call authorization, run DeepSeek and Qwen using the operator's existing model
resources. Verify native Thinking parameters, multi-turn tool calls/history, autonomous tool
selection, safe parallel read-only calls, usage and streaming. Compare baseline/candidate using the
same host-pinned development cases/corpus/runtime/Judge; record failures as well as improvements.
Only the host opens sealed holdout. No migration or improvement claim until these results exist.

## 6. Investigation validation and unverified acceptance items

Current-code regression command:

```bash
uv run --no-sync pytest -q \
  tests/robotics_meta_harness/target_agent \
  tests/robotics_meta_harness/coding/test_target_runtime.py \
  tests/robotics_meta_harness/coding/test_streaming.py \
  tests/robotics_meta_harness/coding/test_boundaries.py \
  tests/robotics_knowledge/retrieval -ra
```

Observed result: **137 passed, 1 skipped, 1 warning in 15.72 seconds**. The skip is
`test_local_sample.py`: local robotics sample data unavailable. The warning is the installed
Starlette/httpx TestClient deprecation. This is current-code regression, not a migrated Robotics
QA benchmark result. No Docker pool or real-model tests were invoked by this command.

A separate, local synthetic capability probe exercised the installed native `create_agent`:

- A local `FakeMessagesListChatModel` subclass supplies `bind_tools`; no model/provider calls.
- One model message requests two read-only fixture tools; a rendezvous proves both execute
  concurrently rather than serially.
- `AsyncSqliteSaver`, `interrupt_after=["tools"]`, `durability="sync"`: interrupt after tools,
  close/reopen the database, reconstruct the graph, then `ainvoke(None)` resumes at the model.
  The completed fixture tools were not replayed.
- A separate graph emitted `astream(..., stream_mode="updates")` events.
- Temporary private checkpoint files were removed after the probe.

These checks passed, but establish **framework feasibility only**. They do not validate provider
Thinking/token streams, crash recovery of arbitrary effects, migrated Target behavior or real RAG
quality. No new paid model calls, corpus experiment, baseline/candidate comparison, candidate
snapshot, approval or release was produced in this investigation. Those remain Stage 3/4 gates.

Documentation validation: `git diff --check` passed. A local Markdown link-target check over this
page, the boundaries page and integration index verified all 15 relative targets exist.
`uv run --no-sync make -C docs html` failed because `sphinx-build` is not installed
(shell error 127; make exit 2). HTML rendering remains unverified; link checks are not a Sphinx build.
