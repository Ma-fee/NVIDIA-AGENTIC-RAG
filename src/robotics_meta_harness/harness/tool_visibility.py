# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tool visibility middleware for explicit Harness permission boundaries."""

from __future__ import annotations

from collections.abc import Awaitable
from collections.abc import Callable
from typing import Any

from langchain.agents.middleware import ModelRequest
from langchain.agents.middleware import ModelResponse
from langchain.agents.middleware.types import AgentMiddleware


class ExcludeToolsMiddleware(AgentMiddleware):
    """Remove named tools from model requests while preserving framework execution internals."""

    def __init__(self, excluded: set[str] | frozenset[str]):
        self.excluded = frozenset(excluded)

    def _filter(self, request: ModelRequest[Any]) -> ModelRequest[Any]:
        visible = [tool for tool in request.tools if getattr(tool, "name", None) not in self.excluded]
        return request.override(tools=visible)

    def wrap_model_call(self, request: ModelRequest[Any], handler: Callable[[ModelRequest[Any]], ModelResponse[Any]]):
        return handler(self._filter(request))

    async def awrap_model_call(
        self, request: ModelRequest[Any], handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]]
    ):
        return await handler(self._filter(request))
