# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prompt loading helpers owned by the robotics Meta Harness package."""

from pathlib import Path
from typing import Any

import jinja2


class PromptError(Exception):
    """Raised when a bundled prompt cannot be loaded or rendered."""


def load_prompt(directory: Path, name: str) -> str:
    """Load a UTF-8 Jinja template by basename, accepting an optional .j2 suffix."""
    path = directory / name
    if not path.exists() and not name.endswith(".j2"):
        path = directory / f"{name}.j2"
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PromptError(f"prompt {name!r} is unavailable") from exc


def render_prompt_template(template: str, **values: Any) -> str:
    """Render a Jinja template with strict undefined-variable handling."""
    try:
        return jinja2.Template(template, undefined=jinja2.StrictUndefined).render(**values)
    except jinja2.TemplateError as exc:
        raise PromptError("prompt rendering failed") from exc
