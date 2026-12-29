<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Robotics Target and Meta Harness boundaries

## Meta: autonomous Coding Agent

[The Coding Harness](robotics-meta-research.md) uses stock Deep Agents for native tool calling,
filesystem/shell tools, context summarization, large-result offload, optional delegation, skills and
checkpoint-backed sessions. It has no diagnosis/research/build state machine and no default business
call/iteration budget. A full independent candidate repository is writable in a persistent Docker
worker leased through the trusted sandbox service; commands and cases do not create containers.
The Meta model, trusted Judge and Target model are independently configured.

## Target: independent domain program

`target_agent/retrieval_qa/` and `target_agent/qa_builder/` retain their domain behavior, evidence
contracts, prompts and retrieval tools. They can run without Meta. The existing evidence-sensitive
LangGraph loop is candidate source code, **not the Meta runtime**; Meta may change it along with any
other candidate implementation. The redundant alternate Target compiler was removed.

The Target loop accepts optional external call/time limits and a separate configurable recursion
ceiling. The Coding Harness candidate profile leaves call/time limits unset. It enables feedback
for recoverable tool/argument/final-answer errors. Permission denial remains terminal. Explicit
sampling profiles may still use bounded execution for comparable trials. Structured tool objects
are serialized without imposing a dictionary-only tool-result protocol.

Packaged retrieval skills are discovered and loaded by the Target's own `load_skill` tool. The Meta
uses stock Deep Agents skills/memory over its own candidate filesystem. Neither grants permissions.
QA Builder output-count limits do not set tool-call limits, and HTTP timeout is not a task deadline.

## Trusted execution and evaluation

The Meta host never imports candidate modules. Development evaluation exports the current candidate
code and runs it in isolated Target processes on an existing evaluation worker reset from a frozen
snapshot. Baseline, datasets, Judge, evaluation rules, host configuration and credentials are not mounted
in the container. All shell/file transfer operations execute inside the worker as a non-root candidate
UID, not through host-side candidate path traversal. Deep Agents talks only to the sandbox service's
private client API; it never receives Docker control.

Host-owned evaluation compares reference-citation recall, output contract and independent no-tool
semantic judgment. Candidate tests are experiments, not trusted acceptance rules. All attempts remain
in the denominator. Full redacted development traces can be read progressively; holdout is host-only.
Opening holdout permanently seals that optimization session. No full-code deployment is automatic.

Read-only historical serving snapshot validation is retained independently of the deleted legacy
optimizer, so existing serving selections cannot silently bypass their original integrity checks.

## References

- [Deep Agents sandboxes](https://docs.langchain.com/oss/python/deepagents/sandboxes)
- [Deep Agents customization](https://docs.langchain.com/oss/python/deepagents/customization)
- [Harness engineering](https://openai.com/index/harness-engineering/)
- [Building effective agents](https://www.anthropic.com/research/building-effective-agents)
