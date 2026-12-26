# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adapters for framework supplied DeepAgents filesystem tools."""

from __future__ import annotations

from pathlib import Path

from deepagents.backends import FilesystemBackend
from deepagents.middleware.filesystem import FilesystemMiddleware
from deepagents.middleware.filesystem import FilesystemPermission
from langchain_core.tools import BaseTool


def filesystem_tools(
    root: Path,
    *,
    tools: list[str] | None = None,
    permissions: list[FilesystemPermission] | None = None,
) -> list[BaseTool]:
    """Create DeepAgents' native filesystem tools for one virtual root.

    The returned tools are produced by ``FilesystemMiddleware`` itself. This helper
    only selects the framework tools and backend; it does not implement filesystem
    operations. ``execute`` is opt-in and must be explicitly listed in ``tools``.
    """
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    backend = FilesystemBackend(root_dir=root, virtual_mode=True)
    selected = tools or ["ls", "read_file", "write_file", "edit_file", "glob", "grep"]
    middleware = FilesystemMiddleware(backend=backend, tools=selected, _permissions=permissions)
    return list(middleware.tools)
