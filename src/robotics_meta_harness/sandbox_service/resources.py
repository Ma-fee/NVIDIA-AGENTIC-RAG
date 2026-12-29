# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Identity of a deliberately staged, static corpus/optional wheel bundle."""

import hashlib
import stat
from pathlib import Path

from robotics_meta_harness.meta_harness.artifacts import BoundaryError

ALLOWED_FILES = {"catalog.sqlite3", "documents.json"}
ALLOWED_DIRECTORIES = {"chroma", "objects", "wheels"}


def corpus_path(value: str) -> Path:
    path = Path(value).expanduser().absolute()
    if any(item.is_symlink() for item in (path, *path.parents)) or not path.is_dir() or "," in str(path):
        raise BoundaryError("corpus snapshot must be a dedicated directory without symlinks")
    if not (path / "catalog.sqlite3").is_file():
        raise BoundaryError("corpus snapshot is missing catalog.sqlite3")
    return path


def corpus_identity(root: Path) -> str:
    """Hash immutable regular files once at pool startup; do not use a live catalog with WAL sidecars."""
    identity = hashlib.sha256()
    for entry in sorted(root.rglob("*")):
        relative = entry.relative_to(root)
        mode = entry.lstat().st_mode
        allowed = (
            relative.parts[0] in ALLOWED_DIRECTORIES
            and (len(relative.parts) > 1 or stat.S_ISDIR(mode))
            or len(relative.parts) == 1
            and relative.name in ALLOWED_FILES
            and stat.S_ISREG(mode)
        )
        if (
            not allowed
            or not (stat.S_ISDIR(mode) or stat.S_ISREG(mode))
            or entry.name.startswith(".")
            or entry.name.endswith(("-wal", "-shm", "-journal"))
            or entry.is_mount()
        ):
            raise BoundaryError("corpus snapshot contains an unsupported entry; stage a sealed offline copy")
        if (
            relative.parts[0] == "wheels"
            and (not stat.S_ISREG(mode) or entry.suffix != ".whl")
            and len(relative.parts) > 1
        ):
            raise BoundaryError("wheel bundle must contain only reviewed wheel files")
        if stat.S_ISREG(mode):
            with entry.open("rb") as stream:
                file_digest = hashlib.file_digest(stream, "sha256").hexdigest()
            name = relative.as_posix().encode()
            identity.update(len(name).to_bytes(8, "big") + name + file_digest.encode())
    return identity.hexdigest()
