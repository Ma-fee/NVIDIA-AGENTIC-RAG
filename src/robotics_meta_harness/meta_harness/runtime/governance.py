# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic capability and approval checks for the Meta Harness."""

from __future__ import annotations

from ..contracts import WorkbenchError


def require_approval(granted: bool, capability: str) -> None:
    if not granted:
        raise WorkbenchError(f"{capability} requires explicit operator approval")
