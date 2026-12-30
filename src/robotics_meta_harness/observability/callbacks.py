# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Non-intrusive Deep Agents middleware and redacted telemetry callbacks."""

from langchain.agents.middleware import AgentMiddleware
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import ToolMessage

from robotics_meta_harness.common.fs import BoundaryError
from robotics_meta_harness.common.fs import Journal


class RecoverTools(AgentMiddleware):
    """Ordinary tool failures become observations, while BoundaryError fails closed."""

    def __init__(self, journal: Journal):
        self.journal = journal

    async def awrap_tool_call(self, request, handler):
        try:
            return await handler(request)
        except BoundaryError:
            raise
        except Exception:  # noqa: BLE001
            self.journal.append("tool.recoverable_error")
            return ToolMessage(
                content="Tool failed. Check its arguments or choose another tool.",
                tool_call_id=request.tool_call["id"],
                status="error",
            )


class TraceCallback(BaseCallbackHandler):
    """Record Meta resource usage counts without persisting messages, arguments, or provider errors."""

    def __init__(self, journal: Journal):
        self.journal = journal
        self.model_calls = 0
        self.tool_calls = 0
        self.tokens: dict[str, int] = {}

    def on_chat_model_start(self, serialized, messages, **kwargs):
        self.model_calls += 1
        self.journal.append("model.request")

    def on_llm_end(self, response, **kwargs):
        for batch in response.generations:
            for generation in batch:
                message = getattr(generation, "message", None)
                if message is not None:
                    self.journal.append("model.response")
                    for key, value in (getattr(message, "usage_metadata", None) or {}).items():
                        if isinstance(value, int):
                            self.tokens[key] = self.tokens.get(key, 0) + value

    def on_tool_start(self, serialized, input_str, **kwargs):
        self.tool_calls += 1
        self.journal.append("tool.request")

    def on_tool_end(self, output, **kwargs):
        self.journal.append("tool.response")

    def on_llm_error(self, error, **kwargs):
        self.journal.append("model.error")

    def on_tool_error(self, error, **kwargs):
        self.journal.append("tool.error")
