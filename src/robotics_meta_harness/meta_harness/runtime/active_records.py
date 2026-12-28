# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable host-facing records for promoted Harness versions."""

from __future__ import annotations

import os
from pathlib import Path

from ..contracts import PromotionDecision
from ..contracts import WorkbenchError


def write_promoted_record(decision: PromotionDecision, root: Path) -> Path:
    """Write one immutable promoted decision record and return its absolute path."""
    if decision.status != "promoted":
        raise WorkbenchError("only a promoted decision can create an active record")
    records = root / "active" / "promotions"
    if records.exists() and records.is_symlink():
        raise WorkbenchError("promotion record directory cannot be a symlink")
    records.mkdir(mode=0o700, parents=True, exist_ok=True)
    if records.is_symlink():
        raise WorkbenchError("promotion record directory cannot be a symlink")
    path = records / f"{decision.candidate_version_id}.json"
    payload = decision.model_dump_json(indent=2) + "\n"
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError:
        raise WorkbenchError("promotion record already exists") from None
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.write(payload)
    return path.resolve()
