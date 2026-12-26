# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NeMo Relay adapters used by robotics agents."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from contextlib import contextmanager
from typing import Any

import nemo_relay
from nemo_relay.integrations.langchain import NemoRelayMiddleware

logger = logging.getLogger(__name__)


def deepagents_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Attach NeMo Relay's maintained DeepAgents middleware integration."""
    from nemo_relay.integrations.deepagents import add_nemo_relay_integration

    return add_nemo_relay_integration(kwargs)


def merge_langchain_middleware(middleware: Sequence[Any] | None) -> list[Any]:
    """Add Relay managed execution to an application-owned LangChain agent."""
    merged = list(middleware or ())
    if not any(isinstance(item, NemoRelayMiddleware) for item in merged):
        merged.insert(0, NemoRelayMiddleware())
    return merged


@contextmanager
def agent_scope(name: str, *, session_id: str | None = None, input_value: Any = None):
    """Create a best-effort Relay Agent scope around one application invocation."""
    metadata = {"robotics-meta-harness.component.name": name, "robotics-meta-harness.component.type": "agent"}
    if session_id:
        metadata["session_id"] = session_id
    handle = None
    try:
        try:
            handle = nemo_relay.scope.push(
                name,
                nemo_relay.ScopeType.Agent,
                metadata=metadata,
                input=input_value,
            )
        except Exception as exc:
            logger.warning("NeMo Relay scope start failed (error_type=%s)", type(exc).__name__)
        lifecycle = _ScopeLifecycle(handle)
        try:
            yield lifecycle
        except BaseException as exc:
            lifecycle.status = {"error_type": type(exc).__name__, "otel.status_code": "ERROR"}
            raise
        else:
            lifecycle.status = {"otel.status_code": "OK"}
    finally:
        if handle is not None:
            try:
                nemo_relay.scope.pop(handle, output=lifecycle.output, metadata=lifecycle.status)
            except Exception as exc:
                logger.warning("NeMo Relay scope end failed (error_type=%s)", type(exc).__name__)


class _ScopeLifecycle:
    def __init__(self, handle: Any):
        self.handle = handle
        self.output: Any = None
        self.status: dict[str, str] = {"otel.status_code": "UNSET"}
