# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unified regular-file, digest, locking, and secret-redacted journal primitives."""

import fcntl
import json
import os
import re
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .storage import BoundaryError
from .storage import digest
from .storage import private_directory
from .storage import write_new

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def is_sha256(value: object) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def require_sha256(value: object, label: str = "digest") -> str:
    if not is_sha256(value):
        raise BoundaryError(f"invalid {label}")
    return str(value)


def ensure_no_symlink(path: Path, label: str = "path") -> Path:
    resolved = path.expanduser().absolute()
    if any(part.is_symlink() for part in (resolved, *resolved.parents)):
        raise BoundaryError(f"{label} cannot contain symlinks")
    return resolved


def read_regular_bytes(path: Path, label: str = "file") -> bytes:
    if path.is_symlink() or not path.is_file():
        raise BoundaryError(f"{label} must be an existing regular file")
    return path.read_bytes()


def read_regular_json(path: Path, label: str = "JSON file") -> Any:
    raw = read_regular_bytes(path, label)
    try:
        return json.loads(raw)
    except ValueError as exc:
        raise BoundaryError(f"{label} contains invalid JSON") from exc


def encode_json(payload: Any, *, sort_keys: bool = False) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=sort_keys) + "\n").encode()


def write_immutable_json(path: Path, payload: Any, *, sort_keys: bool = False) -> bytes:
    raw = encode_json(payload, sort_keys=sort_keys)
    write_new(path, raw)
    return raw


def write_or_verify_immutable(path: Path, data: bytes, label: str = "artifact") -> None:
    if path.is_symlink():
        raise BoundaryError(f"{label} cannot be a symlink")
    if path.exists():
        if read_regular_bytes(path, label) != data:
            raise BoundaryError(f"{label} changed; create a new session")
        return
    write_new(path, data)


def write_atomic_json(path: Path, payload: Any, *, mode: int = 0o600, sort_keys: bool = False) -> None:
    """Atomically replace a host-derived index file (never used for immutable audit records)."""
    ensure_no_symlink(path.parent, "index directory")
    if path.is_symlink():
        raise BoundaryError("index target cannot be a symlink")
    raw = encode_json(payload, sort_keys=sort_keys)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            os.fchmod(stream.fileno(), mode)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


@contextmanager
def exclusive_lock(lock_path: Path, message: str = "session is already running") -> Iterator[None]:
    if lock_path.is_symlink():
        raise BoundaryError("lock file cannot be a symlink")
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(lock_fd, "rb+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise BoundaryError(message) from exc
        yield


class Journal:
    """Append-only secret-redacted event log (0600 regular file, no console leak)."""

    def __init__(self, path: Path, secrets: list[str] | tuple[str, ...] = ()):
        self.path = path
        self.secrets = tuple(secret for secret in secrets if secret)
        self.lock = threading.Lock()

    def extend_secrets(self, values) -> None:
        with self.lock:
            self.secrets = tuple(dict.fromkeys((*self.secrets, *(value for value in values if value))))

    def redact(self, value: Any) -> Any:
        def clean(item):
            if isinstance(item, dict):
                return {clean(key): clean(val) for key, val in item.items()}
            if isinstance(item, list):
                return [clean(val) for val in item]
            if isinstance(item, str):
                for secret in self.secrets:
                    item = item.replace(secret, "[REDACTED]")
                    item = item.replace(json.dumps(secret, ensure_ascii=False)[1:-1], "[REDACTED]")
            return item

        return clean(json.loads(json.dumps(value, ensure_ascii=False, default=str)))

    def append(self, event: str, **data: Any) -> None:
        if self.path.is_symlink():
            raise BoundaryError("journal path cannot be a symlink")
        record = json.dumps(self.redact({"event": event, **data}), ensure_ascii=False) + "\n"
        with self.lock:
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as stream:
                stream.write(record)
                stream.flush()


__all__ = [
    "BoundaryError",
    "Journal",
    "digest",
    "encode_json",
    "ensure_no_symlink",
    "exclusive_lock",
    "is_sha256",
    "private_directory",
    "read_regular_bytes",
    "read_regular_json",
    "require_sha256",
    "write_atomic_json",
    "write_immutable_json",
    "write_new",
    "write_or_verify_immutable",
]
