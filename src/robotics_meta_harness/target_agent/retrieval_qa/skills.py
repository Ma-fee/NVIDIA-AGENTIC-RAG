# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agent Skills discovery and loading for the retrieval QA target."""

from __future__ import annotations

from pathlib import Path

from robotics_meta_harness.harness.contracts import StaticSkillRegistry


def load_builtin_skills() -> StaticSkillRegistry:
    """Load packaged, reviewed Skills for the target AgentLoop."""
    root = Path(__file__).parent / "skills"
    entries = {}
    descriptions = {}
    for skill_file in sorted(root.glob("*/SKILL.md")):
        name = skill_file.parent.name
        content = skill_file.read_text(encoding="utf-8")
        header = content.split("---", 2)
        if len(header) < 3 or f"name: {name}" not in header[1] or "description:" not in header[1]:
            raise ValueError("packaged skill metadata is invalid")
        if len(content.encode("utf-8")) > 64 * 1024:
            raise ValueError("packaged skill exceeds the configured size limit")
        entries[name] = content
        descriptions[name] = next(
            (line.partition(":")[2].strip() for line in header[1].splitlines() if line.startswith("description:")),
            "Task guidance for retrieval QA.",
        )
    return StaticSkillRegistry(entries, descriptions)
