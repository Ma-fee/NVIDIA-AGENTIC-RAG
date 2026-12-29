# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only container helper, invoked ONLY by the service via Docker exec as root.

Candidate commands run as an unprivileged UID, with no-new-privileges. No host
paths, Docker socket, references or credentials enter this process. All input is
private stdin; stdout is a JSON header followed by optional binary bytes.
"""

import io
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

DATA = Path("/data")
META = DATA / "lease.json"
RUNNER = Path("/opt/robotics-runner")


def candidate_pids(uid: int | None = None) -> list[int]:
    result = []
    for path in Path("/proc").glob("[0-9]*/status"):
        try:
            status = path.read_text().splitlines()
            real_uid = int(next(line for line in status if line.startswith("Uid:")).split()[1])
            state = next(line for line in status if line.startswith("State:")).split()[1]
            if state != "Z" and real_uid >= 20000 and (uid is None or real_uid == uid):
                result.append(int(path.parent.name))
        except (OSError, StopIteration, ValueError):
            continue
    return result


def kill_candidates(uid: int | None = None) -> None:
    for _ in range(100):
        pids = candidate_pids(uid)
        if not pids:
            return
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(0.02)
    raise RuntimeError("candidate processes could not be reaped")


def clear_directory(path: Path) -> None:
    for child in path.iterdir():
        if child.is_symlink() or not child.is_dir():
            child.unlink()
        else:
            shutil.rmtree(child)


def reset() -> None:
    kill_candidates()
    # No candidate process is alive while cleanup follows paths. rmtree uses its fd-safe implementation.
    for path in (DATA, Path("/tmp"), Path("/dev/shm")):
        clear_directory(path)
    os.chmod(DATA, 0o711)
    if candidate_pids() or any(DATA.iterdir()) or any(Path("/tmp").iterdir()) or any(Path("/dev/shm").iterdir()):
        raise RuntimeError("worker reset verification failed")


def limits(max_file: int) -> None:
    resource.setrlimit(resource.RLIMIT_FSIZE, (max_file, max_file))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (1024, 1024))
    os.umask(0o077)


def workspace_size() -> int:
    total = 0
    for root in (Path("/workspace/repo"), Path("/scratch")):
        for directory, _names, files in os.walk(root, followlinks=False):
            for name in files:
                path = Path(directory) / name
                try:
                    if not path.is_symlink():
                        total += path.stat().st_size
                except OSError:
                    continue
    return total


def execute(request: dict, uid: int, payload: bytes) -> tuple[dict, bytes]:
    seconds, maximum = request["timeout"], request["max_file_bytes"]
    # Each control invocation is a separate process, so limits cannot race another command.
    limits(maximum)
    environment = {
        "PATH": "/opt/venv/bin:/usr/local/bin:/usr/bin:/bin",
        "HOME": "/scratch",
        "LANG": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": "/workspace/repo/src:/workspace/repo/services:/tmp/candidate-imports",
        # Candidate placeholder only; host gateway injects the real credential.
        "OPENAI_API_KEY": "sandbox-gateway",  # pragma: allowlist secret
        "TARGET_MODEL": "host-pinned",
        "OPENAI_BASE_URL": f"http://127.0.0.1:18080/{request.get('gateway_token', 'unattached')}/model/v1",
        "META_DOCUMENTS_URL": f"http://127.0.0.1:18080/{request.get('gateway_token', 'unattached')}/retrieval",
        "META_CORPUS_ROOT": "/corpus",
        "META_EMBEDDING_MODEL": request.get("embedding_model") or "",
    }
    command = "umask 077\npython -I /opt/robotics-runner/bootstrap.py || exit $?\n" + request["command"]
    with tempfile.TemporaryFile() as output:
        process = subprocess.Popen(
            ["/bin/bash", "-c", command],
            stdin=subprocess.PIPE,
            stdout=output,
            stderr=subprocess.STDOUT,
            cwd="/workspace/repo",
            env=environment,
            user=uid,
            group=uid,
            extra_groups=[],
            start_new_session=True,
        )
        try:
            process.communicate(input=payload, timeout=seconds)
            code = process.returncode
        except subprocess.TimeoutExpired:
            # Stop this command's process group while independent services from prior commands continue.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            code = 124
        if workspace_size() > request["max_workspace_bytes"]:
            code = 122
        output.seek(0)
        data = output.read(request["max_output_bytes"] + 1)
    truncated = len(data) > request["max_output_bytes"]
    return {"exit_code": code, "truncated": truncated}, data[: request["max_output_bytes"]]


def freeze_snapshot(uid: int, maximum: int, snapshot_timeout: int) -> bytes | None:
    stopped = set()
    try:
        for _ in range(100):
            pids = candidate_pids(uid)
            for pid in pids:
                if pid not in stopped:
                    try:
                        os.kill(pid, signal.SIGSTOP)
                        stopped.add(pid)
                    except ProcessLookupError:
                        pass
            pending = []
            for pid in candidate_pids(uid):
                try:
                    status = Path(f"/proc/{pid}/status").read_text()
                    state = next(line for line in status.splitlines() if line.startswith("State:"))
                    if state.split()[1] not in {"T", "t", "Z"}:
                        pending.append(pid)
                except (OSError, StopIteration):
                    pass
            if not pending:
                break
            time.sleep(0.01)
        else:
            raise RuntimeError("candidate could not be quiesced for snapshot")
        limits(maximum)
        with tempfile.TemporaryFile() as output:
            process = subprocess.run(
                [
                    "tar",
                    "--sort=name",
                    "--mtime=@0",
                    "--owner=0",
                    "--group=0",
                    "--numeric-owner",
                    "--hard-dereference",
                    "--exclude=./.git",
                    "--exclude=./.venv",
                    "--exclude=__pycache__",
                    "--exclude=.pytest_cache",
                    "--exclude=.ruff_cache",
                    "--exclude=.mypy_cache",
                    "--exclude=.cache",
                    "--exclude=logs",
                    "--exclude=*.log",
                    "--exclude=.coverage",
                    "--exclude=htmlcov",
                    "-C",
                    "/workspace/repo",
                    "-cf",
                    "-",
                    ".",
                ],
                stdout=output,
                stderr=subprocess.DEVNULL,
                timeout=snapshot_timeout,
                check=False,
            )
            if process.returncode or output.tell() > maximum:
                return None
            output.seek(0)
            return output.read()
    finally:
        # Include any process discovered after the first scan, and never leave services frozen on failure.
        for pid in stopped | set(candidate_pids(uid)):
            try:
                os.kill(pid, signal.SIGCONT)
            except ProcessLookupError:
                pass


def control(request: dict, payload: bytes) -> tuple[dict, bytes]:
    if os.geteuid() != 0:
        raise PermissionError("worker control requires the trusted supervisor")
    action = request["action"]
    if action == "reset":
        reset()
        return {"ok": True}, b""
    uid = request["uid"]
    if not isinstance(uid, int) or not 20000 <= uid < 2**31:
        raise ValueError("invalid candidate UID")
    if action == "initialize":
        reset()
        META.write_text(json.dumps({"uid": uid}))
        os.chmod(META, 0o600)
        for name in ("repo", "scratch"):
            path = DATA / name
            path.mkdir(mode=0o700)
        # The service already validated the complete archive, including link graph and expanded size.
        with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
            archive.extractall(DATA / "repo", filter="data")
        for path in (DATA / "repo", DATA / "scratch", *(DATA / "repo").rglob("*")):
            if not path.is_symlink():
                os.chmod(path, 0o700 if path.is_dir() or path.stat().st_mode & 0o111 else 0o600)
            os.chown(path, uid, uid, follow_symlinks=False)
        return {"ok": True}, b""
    if json.loads(META.read_text())["uid"] != uid:
        raise ValueError("stale lease UID")
    if action == "cancel":
        kill_candidates(uid)
        return {"ok": True}, b""
    if action == "execute":
        return execute(request, uid, payload)
    if action == "snapshot":
        snapshot = freeze_snapshot(uid, request["max_snapshot_bytes"], request["snapshot_timeout"])
        return ({"snapshot_unavailable": True}, b"") if snapshot is None else ({"ok": True}, snapshot)
    raise ValueError("unsupported worker action")


def main() -> None:
    if len(sys.argv) == 2 and sys.argv[1] == "idle":
        # Separate UID prevents candidate code from killing the persistent gateway listener.
        bridge = subprocess.Popen(
            ["socat", "TCP-LISTEN:18080,bind=127.0.0.1,reuseaddr,fork", "UNIX-CONNECT:/gateway/http.sock"],
            user=19999,
            group=19999,
            extra_groups=[],
        )
        raise SystemExit(bridge.wait())
    try:
        request = json.loads(sys.stdin.buffer.readline())
        header, data = control(request, sys.stdin.buffer.read())
    except Exception as exc:  # noqa: BLE001 - no command payloads or host configuration in diagnostics
        header, data = {"error": type(exc).__name__}, b""
    sys.stdout.buffer.write(json.dumps(header).encode() + b"\n" + data)


if __name__ == "__main__":
    main()
