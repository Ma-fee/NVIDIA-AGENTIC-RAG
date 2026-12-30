# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Layer 6: Cross-session optimizer experience store, isolated from Target sandboxes and toggleable for A/B tests."""

from pathlib import Path

from deepagents.backends import FilesystemBackend

from robotics_meta_harness.common.fs import private_directory
from robotics_meta_harness.common.fs import write_new

EXPERIENCE_GUIDE = """# Cross-Session Engineering Experience

Record transferable retrieval and agent-harness findings here. Never copy benchmark questions,
reference answers, or corpus text into experience notes.

Recommended entry structure:
- **Failure Stage / Symptom**: (e.g., `retrieval_miss` on hyphenated part numbers, `observed_not_cited` on tables)
- **Hypothesis & Code Change**: What architectural or retrieval logic was modified
- **Applicability & Counterexamples**: When the change helps and when it regresses
- **Evidence**: Session ID, short snapshot ID, replication delta, and inference cost delta
"""


def mount_experience(sessions_root: Path, *, enabled: bool = True) -> FilesystemBackend | None:
    """Mount /experience/ when enabled, or omit it cleanly for zero-memory transfer controls."""
    if not enabled:
        return None
    root = private_directory(sessions_root / ".experience")
    private_directory(root / "skills")
    guide = root / "AGENTS.md"
    if not guide.exists() and not guide.is_symlink():
        write_new(guide, EXPERIENCE_GUIDE.encode("utf-8"))
    return FilesystemBackend(root_dir=root, virtual_mode=True)


__all__ = ["EXPERIENCE_GUIDE", "mount_experience"]
