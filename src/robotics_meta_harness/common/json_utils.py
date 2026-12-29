# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small JSON-object decoding helper shared by model-output parsers."""

from __future__ import annotations

import json
from typing import Any


def decode_json_object(content: Any) -> dict[str, Any] | None:
    """Decode one JSON object from plain text, a fenced block or a surrounding sentence."""
    if not isinstance(content, str):
        return None
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    candidates = [text]
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate, strict=False)
        except (TypeError, ValueError):
            continue
        if isinstance(value, dict):
            return value
    return None
