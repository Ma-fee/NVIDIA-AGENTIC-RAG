# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Git baseline archival and safe tar snapshot extraction without host link traversal."""

import io
import os
import subprocess
import tarfile
from collections import deque
from pathlib import Path

from .storage import BoundaryError
from .storage import digest

_IGNORED_NAMES = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".cache",
        ".coverage",
        "htmlcov",
        ".DS_Store",
    }
)


def _is_ignored_seed_entry(rel_parts: tuple[str, ...]) -> bool:
    for part in rel_parts:
        if part in _IGNORED_NAMES or part.endswith((".pyc", ".pyo", ".log", ".egg-info")):
            return True
        if part == ".env" or part.startswith(".env."):
            return True
    return False


def directory_snapshot(seed_dir: Path, maximum: int = 512 * 1024 * 1024) -> tuple[str, bytes]:
    """Deterministically archive an isolated Target seed directory without host git or secrets."""
    if seed_dir.is_symlink():
        raise BoundaryError("seed directory cannot be a symlink")
    root = seed_dir.expanduser().resolve()
    if not root.is_dir():
        raise BoundaryError(f"seed directory does not exist: {seed_dir}")

    entries: list[tuple[str, Path]] = []
    for current, dirnames, filenames in os.walk(root, followlinks=False):
        current_path = Path(current)
        rel_dir = current_path.relative_to(root)
        kept_dirs = []
        for dname in sorted(dirnames):
            dpath = current_path / dname
            parts = (*rel_dir.parts, dname)
            if _is_ignored_seed_entry(parts):
                continue
            if dpath.is_symlink():
                entries.append((Path(*parts).as_posix(), dpath))
            else:
                kept_dirs.append(dname)
        dirnames[:] = kept_dirs
        for fname in sorted(filenames):
            parts = (*rel_dir.parts, fname)
            if _is_ignored_seed_entry(parts):
                continue
            entries.append((Path(*parts).as_posix(), current_path / fname))

    if not entries:
        raise BoundaryError("seed directory contains no archivable files")

    entries.sort(key=lambda pair: pair[0])
    buf = io.BytesIO()
    total = 0
    with tarfile.open(fileobj=buf, mode="w") as archive:
        for arcname, fs_path in entries:
            info = tarfile.TarInfo(arcname)
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mtime = 0
            if fs_path.is_symlink():
                target = os.readlink(fs_path)
                target_path = Path(target)
                if target_path.is_absolute() or ".git" in target_path.parts:
                    raise BoundaryError("seed directory contains an unsafe symlink")
                resolved = (fs_path.parent / target_path).resolve()
                if not resolved.is_relative_to(root):
                    raise BoundaryError("seed directory symlink escapes seed root")
                info.type = tarfile.SYMTYPE
                info.linkname = target
                info.mode = 0o777
                archive.addfile(info)
            elif fs_path.is_file():
                data = fs_path.read_bytes()
                total += len(data)
                if total > maximum:
                    raise BoundaryError("seed directory exceeds maximum snapshot bytes")
                info.type = tarfile.REGTYPE
                info.size = len(data)
                info.mode = 0o755 if (fs_path.stat().st_mode & 0o111) else 0o644
                archive.addfile(info, io.BytesIO(data))
            else:
                raise BoundaryError("seed directory contains a special non-regular file")

    raw = buf.getvalue()
    if len(raw) > maximum:
        raise BoundaryError("seed archive exceeds maximum snapshot bytes")
    return f"seed:{digest(raw)[:16]}", raw


def git_snapshot(repository: Path, revision: str) -> tuple[str, bytes]:
    """Export committed files only. Never copy .env, host .git, ignored files, or credentials."""
    commit = subprocess.check_output(
        ["git", "-C", str(repository), "rev-parse", "--verify", f"{revision}^{{commit}}"], text=True
    ).strip()
    return commit, subprocess.check_output(["git", "-C", str(repository), "archive", "--format=tar", commit])


def extract_snapshot(data: bytes, directory: Path, maximum: int, *, readonly: bool = False) -> None:
    """Extract files first, then validated internal symlinks. Never follow archive links on the host."""
    if directory.is_symlink() or any(directory.iterdir()):
        raise BoundaryError("snapshot destination must be a fresh directory")
    if len(data) > maximum:
        raise BoundaryError("snapshot exceeds the configured resource ceiling")
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        members = archive.getmembers()
        names: set[Path] = set()
        links: dict[Path, str] = {}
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
                target_link = links.get(Path(*resolved))
                if target_link is not None:
                    followed += 1
                    if followed > 40:
                        raise BoundaryError("snapshot contains a cyclic or excessive link chain")
                    resolved.pop()
                    pending.extendleft(reversed(Path(target_link).parts))
        archive.extractall(directory, members=[m for m in members if not m.issym()], filter="data")
    dir_mode = 0o500 if readonly else 0o700
    file_mode = 0o400 if readonly else 0o600
    exec_mode = 0o500 if readonly else 0o700
    all_dirs: list[Path] = []
    for path in directory.rglob("*"):
        if path.is_dir():
            os.chmod(path, 0o700)
            all_dirs.append(path)
        else:
            os.chmod(path, exec_mode if path.stat().st_mode & 0o111 else file_mode)
    for name, target in links.items():
        path = directory / name
        for parent in reversed([path.parent, *path.parent.parents]):
            if parent == directory or not parent.is_relative_to(directory):
                continue
            if not parent.exists():
                parent.mkdir(mode=0o700)
                all_dirs.append(parent)
        path.symlink_to(target)
    if readonly:
        for path in sorted(set(all_dirs), key=lambda item: len(item.parts), reverse=True):
            os.chmod(path, dir_mode)
    os.chmod(directory, dir_mode)


def dependency_identity(snapshot: bytes) -> dict[str, str]:
    names = {"uv.lock", "requirements.candidate.txt", "services/retrieval/uv.lock"}
    with tarfile.open(fileobj=io.BytesIO(snapshot)) as tar:
        return {
            str(Path(item.name)): digest(extracted.read())
            for item in tar
            if item.isfile() and str(Path(item.name)) in names and (extracted := tar.extractfile(item)) is not None
        }
