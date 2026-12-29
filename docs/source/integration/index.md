<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Integration

Connect Deep Researcher Agent to external systems and services.

- **[Agent Skills](./agent-skills.md)** — Install the Deep Researcher Agent research skill in Claude Code, OpenCode, Codex, or another Agent Skills-compatible coding harness
- **[REST API](./rest-api.md)** — Async jobs API endpoints, SSE events, request/response models
- **[MCP Server](./mcp-server.md)** — Expose Deep Researcher Agent through a standalone, stateless, no-authentication MCP server
- **[Experimental local robotics retrieval](./robotics-local-retrieval.md)** — Standalone local-only Chroma retrieval over curated robotics documents
- **[Robotics QA builder](./robotics-qa-builder.md)** — Multi-turn QA candidate generation through the controlled chunk retrieval service
- **[Robotics retrieval QA baseline](./robotics-retrieval-qa.md)** — Isolated single-question retrieval agent and trace contract
- **[Robotics Retrieval QA Agent Harness design](./robotics-agent-harness.md)** — Replaceable runtime interfaces and reference articles
- **[Robotics Meta Harness workflow](./robotics-meta-research.md)** — NAT components for local observation, approved public research, and gated planning
- **[Robotics Retrieval QA RSI](./robotics-rsi.md)** — SearchEvo-style single-layer harness evolution with locked evaluation and host-owned version boundaries
- **[NeMo Relay observability](../deployment/observability.md)** — Inspect Deep Researcher Agent agents with developer logs, ATOF, Phoenix OTEL, redaction, and cost data
