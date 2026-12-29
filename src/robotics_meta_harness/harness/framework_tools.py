# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generic workspace tools exposed through the shared AgentLoop contract."""

from __future__ import annotations

from pathlib import Path

from deepagents.backends import FilesystemBackend
from deepagents.middleware.filesystem import FilesystemPermission
from langchain_core.tools import BaseTool
from langchain_core.tools import tool


def _error(value: object) -> str | None:
    error = getattr(value, "error", None)
    return f"Error: {error}" if error else None


def _format_entries(entries: list[dict[str, object]]) -> str:
    if not entries:
        return "No files found"
    lines = []
    for entry in entries:
        path = entry.get("path", "")
        lines.append(f"{path}/" if entry.get("is_dir") else str(path))
    return "\n".join(lines)


def filesystem_tools(
    root: Path,
    *,
    tools: list[str] | None = None,
    permissions: list[FilesystemPermission] | None = None,
) -> list[BaseTool]:
    """Create path-confined workspace tools over an explicit local virtual root.

    The backend enforces virtual path confinement. Unsupported fine-grained
    permission policies are rejected rather than silently ignored.
    """
    if permissions:
        raise ValueError("filesystem permission policies are not supported by this backend")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    backend = FilesystemBackend(root_dir=root, virtual_mode=True)
    selected = tools if tools is not None else ["ls", "read_file", "write_file", "edit_file", "glob", "grep"]
    catalog = {}

    @tool("ls")
    async def ls(path: str = "/") -> str:
        """List files and directories at a virtual workspace path."""
        result = backend.ls(path)
        return _error(result) or _format_entries(result.entries or [])

    @tool("read_file")
    async def read_file(file_path: str, offset: int = 0, limit: int = 100) -> str:
        """Read a line range from a text file in the workspace."""
        result = backend.read(file_path, offset=offset or 0, limit=limit or 2000)
        if error := _error(result):
            return error
        data = result.file_data or {}
        return str(data.get("content", ""))

    @tool("write_file")
    async def write_file(file_path: str, content: str) -> str:
        """Write or replace a file inside the workspace."""
        result = backend.write(file_path, content)
        return _error(result) or f"Updated file {result.path}"

    @tool("edit_file")
    async def edit_file(
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> str:
        """Replace an exact string in a workspace file."""
        result = backend.edit(file_path, old_string, new_string, replace_all=replace_all)
        return _error(result) or f"Updated file {result.path}"

    @tool("glob")
    async def glob(pattern: str, path: str | None = None) -> str:
        """Find workspace files matching a glob pattern."""
        result = backend.glob(pattern, path or "/")
        if error := _error(result):
            return error
        return _format_entries(result.matches or [])

    @tool("grep")
    async def grep(
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        output_mode: str = "files_with_matches",
        max_count: int | None = None,
    ) -> str:
        """Search workspace files for a literal text pattern."""
        result = backend.grep(pattern, path or "/", glob, max_count=max_count)
        if error := _error(result):
            return error
        matches = result.matches or []
        if output_mode == "content":
            return "\n".join(f"{m['path']}:{m['line']}: {m['text']}" for m in matches) or "No matches"
        if output_mode == "count":
            counts: dict[str, int] = {}
            for match in matches:
                counts[match["path"]] = counts.get(match["path"], 0) + 1
            return "\n".join(f"{path}: {count}" for path, count in sorted(counts.items())) or "No matches"
        return "\n".join(dict.fromkeys(match["path"] for match in matches)) or "No matches"

    catalog.update(
        {
            "ls": ls,
            "read_file": read_file,
            "write_file": write_file,
            "edit_file": edit_file,
            "glob": glob,
            "grep": grep,
        }
    )
    unknown = set(selected) - catalog.keys()
    if unknown:
        raise ValueError(f"unsupported filesystem tools: {', '.join(sorted(unknown))}")
    return [catalog[name] for name in selected]
