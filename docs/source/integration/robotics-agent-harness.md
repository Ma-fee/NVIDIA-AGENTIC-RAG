<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Robotics Target and Meta Harness boundaries

The [Target framework migration investigation](robotics-target-framework-migration.md) records the
historical proposal and its initial capability checks. Target now uses a native Deep Agents graph;
the investigation describes the pre-migration source layout rather than the current implementation.

## Source layout

The Python package `src/robotics_meta_harness/` separates the independent dataset builder
(`dataset/`), candidate Target (`target/`), autonomous coding agent (`meta/`), trusted host
measurement and credential gateway (`evaluation/`), and isolated worker service
(`sandbox_service/`). `common/` contains shared storage, corpus identity and prompt utilities;
`relay/` contains observability adapters. These directories describe ownership, not process
isolation: only the host-controlled sandbox, network gateway and evaluator enforce trust boundaries.

Python imports and `python -m` entry points moved with these packages. NAT workflow `_type` names
are unchanged. `robotics_meta_harness.dataset.publish` is the host-only publication command;
`robotics_meta_harness.target.cli` runs the candidate and `robotics_meta_harness.meta` is the
Meta CLI. Sandbox images must be rebuilt from `deploy/sandbox/Dockerfile` to pick up the new source
layout; never replace or mutate a running worker pool. Build wheels from a clean build directory:
setuptools may otherwise include obsolete modules left in `build/lib` from an earlier layout.

## Meta: autonomous Coding Agent

[The Coding Harness](robotics-meta-research.md) uses stock Deep Agents for native tool calling,
filesystem/shell tools, context summarization, large-result offload, optional delegation, skills and
checkpoint-backed sessions. It has no diagnosis/research/build state machine and no default business
call/iteration budget. A full independent candidate repository is writable in a persistent Docker
worker leased through the trusted sandbox service; commands and cases do not create containers.
The Meta model, trusted Judge and Target model are independently configured.

## Target: independent domain program

`target/` implements the retrieval QA Target; `dataset/` independently authors and publishes benchmark
candidates. Both use Deep Agents, but have separate model contexts and evidence contracts. Target's
`build_target_agent` composition is candidate source: Meta may change it along with any other
candidate implementation. No project-defined agent loop or redundant Target compiler remains.

Target supports an optional invocation timeout and a separate configurable recursion ceiling.
The Coding Harness candidate profile leaves the timeout unset. Failed tools return sanitized feedback;
invalid final answers and citations not observed during the invocation fail validation. The default
Target exposes only retrieval, navigation and packaged Skill tools.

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
