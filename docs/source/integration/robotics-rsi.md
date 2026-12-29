<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Historical instruction-only RSI

The former SearchEvo-style `rsi_harness` / `rsi_harness_workflow` implementation and its configuration
were removed in the Coding Harness refactor. They restricted edits to L1–L4 instruction strings,
fixed optimization rounds, and executed the host Solver instead of a full candidate project.
There is no compatibility entrypoint.

Use the [Coding Agent Harness](robotics-meta-research.md) and its
[configuration reference](robotics-meta-harness-config.md). The new Meta Agent can edit the entire
candidate project, execute shell experiments and evaluate frozen candidate code. Holdout and
acceptance remain host-owned.

Existing private RSI/game artifacts are historical audit evidence and are not rewritten. In particular,
small-sample instruction-only RSI results do not establish real-model acceptance of the new architecture.
Historical explicitly approved serving instruction snapshots retain a read-only integrity loader;
no legacy optimizer or publication API is kept for them.
