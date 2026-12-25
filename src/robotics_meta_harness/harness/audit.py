# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sanitized audit middleware shared by LangGraph and DeepAgents paths."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from typing import Any

from langchain.agents.middleware.types import AgentMiddleware

AuditSink = Callable[[dict[str, Any]], None]


def _digest(value: Any) -> str:
    """Return a stable digest without retaining the supplied value."""
    try:
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    except (TypeError, ValueError):
        encoded = repr(type(value)).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class AuditMiddleware(AgentMiddleware):
    """Record safe model/tool lifecycle metadata for LangChain and DeepAgents agents."""

    def __init__(self, sink: AuditSink | None = None, *, agent: str = "agent", session_id: str | None = None):
        self.sink = sink or (lambda _event: None)
        self.agent = agent
        self.session_id = session_id

    def emit(self, event: str, **fields: Any) -> None:
        record = {
            "event": event,
            "agent": self.agent,
            "session_id": self.session_id,
            **{key: value for key, value in fields.items() if value is not None},
        }
        try:
            self.sink(record)
        except Exception:
            # Audit failure must not reveal payloads or change agent behavior.
            return

    async def awrap_model_call(self, request, handler):
        self.emit("model.started")
        try:
            response = await handler(request)
        except Exception as exc:
            self.emit("model.failed", error_type=type(exc).__name__)
            raise
        self.emit("model.completed", response_hash=_digest(getattr(response, "result", response)))
        return response

    async def awrap_tool_call(self, request, handler):
        tool_call = getattr(request, "tool_call", None)
        tool_name = tool_call.get("name") if isinstance(tool_call, dict) else None
        arguments = tool_call.get("args") if isinstance(tool_call, dict) else None
        self.emit("tool.started", tool=tool_name, arguments_hash=_digest(arguments))
        try:
            response = await handler(request)
        except Exception as exc:
            self.emit("tool.failed", tool=tool_name, error_type=type(exc).__name__)
            raise
        self.emit("tool.completed", tool=tool_name, result_hash=_digest(response))
        return response


class AuditHook:
    """Adapt the same audit middleware to the explicit LangGraph QA loop."""

    def __init__(self, middleware: AuditMiddleware):
        self.middleware = middleware

    async def before_model(self, call_number: int) -> None:
        self.middleware.emit("model.started", call_number=call_number)

    async def after_model(self, call_number: int, response: Any) -> None:
        self.middleware.emit("model.completed", call_number=call_number, response_hash=_digest(response))

    async def before_tool(self, name: str, arguments: dict[str, Any]) -> None:
        self.middleware.emit("tool.started", tool=name, arguments_hash=_digest(arguments))

    async def after_tool(self, name: str, output: str | None, error_type: str | None) -> None:
        event = "tool.failed" if error_type else "tool.completed"
        self.middleware.emit(event, tool=name, error_type=error_type, result_hash=_digest(output) if output else None)
