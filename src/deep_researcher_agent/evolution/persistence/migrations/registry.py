# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable version registry; released migration definitions must not be edited."""

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from .versions.v0001_initial_schema import upgrade


@dataclass(frozen=True)
class Migration:
    version: int
    checksum: str
    apply: Callable


# v1's schema source is frozen along with its migration; future schemas use new files.
_V1_FILES = (
    "schema/__init__.py",
    "schema/metadata.py",
    "schema/datasets.py",
    "schema/tasks.py",
    "schema/experiments.py",
    "schema/runs.py",
    "schema/evaluations.py",
    "types.py",
    "migrations/versions/v0001_initial_schema.py",
)


def v1_source_checksum():
    base = Path(__file__).resolve().parent.parent
    digest = sha256()
    for name in _V1_FILES:
        content = (base / name).read_bytes()
        digest.update(name.encode("utf-8") + b"\0" + len(content).to_bytes(8, "big") + content)
    return "sha256:" + digest.hexdigest()


MIGRATIONS = (Migration(1, "sha256:95a60ef6e46568e208bf1040e3431274a1cac24a7b927f18f4f776cad4cacb9a", upgrade),)
