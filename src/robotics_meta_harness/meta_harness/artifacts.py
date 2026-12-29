# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private immutable code snapshots and append-only observations outside the sandbox."""

import hashlib
import io
import json
import os
import subprocess
import tarfile
import threading
from collections import deque
from pathlib import Path
from typing import Any


class BoundaryError(RuntimeError):
    """A host execution/integrity boundary could not be established."""


def private_directory(path: Path) -> Path:
    path = path.expanduser().absolute()
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise BoundaryError("private paths cannot contain symlinks")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    return path


def write_new(path: Path, data: bytes) -> None:
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def git_snapshot(repository: Path, revision: str) -> tuple[str, bytes]:
    """Export committed files only. Never copy .env, the host .git, ignored files or credentials."""
    commit = subprocess.check_output(
        ["git", "-C", str(repository), "rev-parse", "--verify", f"{revision}^{{commit}}"], text=True
    ).strip()
    return commit, subprocess.check_output(["git", "-C", str(repository), "archive", "--format=tar", commit])


def extract_snapshot(data: bytes, directory: Path, maximum: int) -> None:
    """Extract files first, then validated internal symlinks. Never follow archive links on the host."""
    if directory.is_symlink() or any(directory.iterdir()):
        raise BoundaryError("snapshot destination must be a fresh directory")
    if len(data) > maximum:
        raise BoundaryError("snapshot exceeds the configured resource ceiling")
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        members = archive.getmembers()
        names = set()
        links = {}
        total = 0
        for member in members:
            name = Path(member.name)
            if (
                name.is_absolute()
                or ".." in name.parts
                or ".git" in name.parts
                or (not name.parts and not member.isdir())
                or not (member.isfile() or member.isdir() or member.issym())
                or name in names
            ):
                raise BoundaryError("snapshot contains an unsafe or duplicate entry")
            if member.issym():
                target = Path(member.linkname)
                if not member.linkname or target.is_absolute() or ".git" in target.parts:
                    raise BoundaryError("snapshot contains an unsafe link")
                links[name] = member.linkname
            names.add(name)
            total += member.size
            if total > maximum:
                raise BoundaryError("snapshot expanded size exceeds resource ceiling")
        if any(parent in links for name in names for parent in name.parents):
            raise BoundaryError("snapshot contains entries below a link")
        # Resolve the complete link graph lexically, NOT by following paths on the host filesystem.
        for name in links:
            pending, resolved, followed = deque(name.parts), [], 0
            while pending:
                part = pending.popleft()
                if part == "..":
                    if not resolved:
                        raise BoundaryError("snapshot contains an unsafe link")
                    resolved.pop()
                    continue
                resolved.append(part)
                target = links.get(Path(*resolved))
                if target is not None:
                    followed += 1
                    if followed > 40:
                        raise BoundaryError("snapshot contains a cyclic or excessive link chain")
                    resolved.pop()
                    pending.extendleft(reversed(Path(target).parts))
        # The destination is fresh. No link exists while files/directories are extracted or chmodded.
        archive.extractall(directory, members=[m for m in members if not m.issym()], filter="data")
    os.chmod(directory, 0o700)
    for path in directory.rglob("*"):
        os.chmod(path, 0o700 if path.is_dir() or path.stat().st_mode & 0o111 else 0o600)
    for name, target in links.items():
        path = directory / name
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        path.symlink_to(target)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Journal:
    """Private public model/tool I/O, never console payload logs or transport credentials."""

    def __init__(self, path: Path, secrets: list[str] = ()):
        self.path = path
        self.secrets = tuple(secret for secret in secrets if secret)
        self.lock = threading.Lock()

    def extend_secrets(self, values) -> None:
        with self.lock:
            self.secrets = tuple(dict.fromkeys((*self.secrets, *(value for value in values if value))))

    def redact(self, value: Any) -> Any:
        def clean(item):
            if isinstance(item, dict):
                return {clean(key): clean(value) for key, value in item.items()}
            if isinstance(item, list):
                return [clean(value) for value in item]
            if isinstance(item, str):
                for secret in self.secrets:
                    item = item.replace(secret, "[REDACTED]")
                    # HTTP bodies may themselves be JSON text containing escaped secret values.
                    item = item.replace(json.dumps(secret, ensure_ascii=False)[1:-1], "[REDACTED]")
            return item

        return clean(json.loads(json.dumps(value, ensure_ascii=False, default=str)))

    def append(self, event: str, **data: Any) -> None:
        record = json.dumps(self.redact({"event": event, **data}), ensure_ascii=False) + "\n"
        with self.lock:
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as stream:
                stream.write(record)
                stream.flush()
