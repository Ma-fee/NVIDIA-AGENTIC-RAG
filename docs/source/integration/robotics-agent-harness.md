<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Robotics Retrieval QA Agent Harness design

The Retrieval QA target agent is built around the project's existing NVIDIA agent stack. NAT owns component
registration and configuration; LangChain supplies model and tool contracts; LangGraph compiles the target's explicit
AgentLoop graph; DeepAgents is available for a higher-level tool-using parent or delegated subagents; and NeMo Relay
provides request tracing. This adds no new Agent framework dependency.

The reusable contracts and Agent assembly helpers live in `src/robotics_meta_harness/harness/`. Concrete QA behavior,
prompts, retrieval tools, and evidence validation live in `target_agent/retrieval_qa/`; the QA Builder remains in
`deep_researcher_agent/agents/qa_builder/` and uses the same `compile_tool_agent` / `tool_agent_components` entry
points. Skills remain target supplied data and do not grant tools.

The Meta Controller uses DeepAgents' built-in `ls`, `read_file`, `write_file`, `edit_file`, `glob`, and `grep` tools.
Its default backend is a private filesystem root under the case artifact directory. An optional Modal/OpenShell
provider from the existing host sandbox registry adds the built-in `execute` tool inside that isolated backend. The
unrestricted `LocalShellBackend` is not used. The target repository can be mounted at `/workspace/` only after host
approval and is read only. Component variants live as ordinary files in the sandbox; the agent can create snapshots and
inspect `git diff` when an isolated shell provider is configured.

| Harness layer | Target interface | Current adapter |
| --- | --- | --- |
| Model interface | `ModelClient` | NAT resolves a LangChain chat model; the runner binds the allowlisted tools. |
| Prompt and context | `PromptContextProvider` | `prompts/agent.j2` plus `decision_instructions`; optional `request_context_template`. |
| Skills | `SkillRegistry` | Packaged `skills/*/SKILL.md`, listed in the system context and loaded on demand through `load_skill`; `DeepAgentsRuntime` exposes the same package through `SkillsMiddleware`. |
| Tools and execution | `ToolRegistry`, `ExecutionEnvironment` | NAT configured chunk-tool group plus the bounded `load_skill` tool; immutable allowlist and `ToolExecutionEnvironment`. |
| Loop and orchestration | `OrchestrationHook`, `StopCondition`, `SubagentRouter`, `GraphRuntime` | `RetrievalQARunner` compiles `model → tools → model` with LangGraph, bounded transitions and hook slots. `DeepAgentsRuntime` exposes `create_deep_agent` for a parent/delegation layer. |
| State and memory | `SessionState` | `InMemorySessionState` scoped to each invocation; durable checkpointing is an injection point. |
| Feedback and evaluation | `FeedbackValidator`, `CandidateEvaluator` | Citation membership validation runs in the loop; the reviewed-reference proxy evaluator is used by reviewed Meta Harness trials. |
| Permission and governance | `ApprovalPolicy` | Host-created tool allowlist and bounded model/tool calls. The model cannot expand it. |
| Observation and debugging | `Observer` | The NAT adapter aggregates event counts per async request into the NeMo Relay agent scope; event attributes and retrieved text are excluded. The returned full trace remains sensitive. |

The default evaluator's reviewed-reference membership metric is only a proxy. It does not establish semantic support, and
the component interface does not grant the target agent access to qrels or reference labels. Candidate experiments receive
reviewed cases only through the separately approved Meta Harness path.

## Reference articles

These sources informed the component boundaries. The Anthropic article predates the current use of “agent harness” and
focuses on agent building blocks and workflow patterns; it is included for its runtime and orchestration guidance.

- LangChain, [The Anatomy of an Agent Harness](https://www.langchain.com/blog/the-anatomy-of-an-agent-harness), March 10, 2026. Defines a harness as non-model code, configuration and execution logic, and discusses prompts, tools, infrastructure, orchestration, hooks, memory, and verification.
- OpenAI, [Harness engineering: leveraging Codex in an agent-first world](https://openai.com/index/harness-engineering/), February 11, 2026. Describes repository legibility, tools and abstractions, isolated worktrees, tests, logs, metrics and traces as ways to support agent work and verification.
- Anthropic, [Building effective agents](https://www.anthropic.com/research/building-effective-agents), December 19, 2024. Covers augmented LLMs, tools and memory, workflow patterns, evaluator-optimizer loops, and the distinction between predefined workflows and model-directed agents.

## Scope

The current Retrieval QA target runs one question at a time. The shared `HarnessComponents` contracts are implemented
and used by both QA targets, while each target keeps its own prompt and validation rules. The retrieval-evidence
LangGraph loop remains evidence sensitive; DeepAgents supplies the Meta Controller's built-in file and optional
isolated shell tools. The target has no operator approval flow for ordinary retrieval calls;
its host allowlist and call budgets govern those tools. The current LangGraph target uses packaged Skills through its
own `load_skill` tool; `SkillsMiddleware` is available to the separate DeepAgents adapter.
