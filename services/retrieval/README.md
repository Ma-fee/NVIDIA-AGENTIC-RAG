<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Local robotics retrieval service

Thin deployment entrypoint for the local-only retrieval service. Application
logic lives in `services/robotics_knowledge/application/retrieval.py`, adapters in
`services/robotics_knowledge/infrastructure/`, and the HTTP adapter in
`services/robotics_knowledge/interfaces/retrieval_api.py`.

Setup, API, concurrency, data-handling and security information:
[documentation](../../docs/source/integration/robotics-local-retrieval.md).

It does not include the robotics corpus, automatically integrate with the main
application, or provide authentication. Never expose it directly to the
network.
