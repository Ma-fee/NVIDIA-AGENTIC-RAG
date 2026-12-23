#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-instance watchdog for the resumable MinerU batch parser.

Run from the repository root with .venv/bin/python:
  setsid .venv/bin/python -u pipelines/robotics/parsing/mineru_watchdog.py \
      --workers 1 --max-workers 1 > robotics_library/mineru_watchdog.log 2>&1 &

The child updates mineru_batch.heartbeat.json every 10 seconds. The watchdog
restarts a dead child or one whose heartbeat is stale, with bounded backoff.
A child return code of 0 means all documents completed and stops the watchdog.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ROOT = Path(os.environ.get("ROBOTICS_DATA_ROOT", REPO / "robotics_library")).resolve()
BATCH = Path(__file__).resolve().parent / "mineru_batch_parse.py"
HEARTBEAT = ROOT / "mineru_batch.heartbeat.json"
CHILD_PID = ROOT / "mineru_batch.pid"
WATCHDOG_PID = ROOT / "mineru_watchdog.pid"
WATCHDOG_LOCK = ROOT / "mineru_watchdog.lock"
LOG = ROOT / "mineru_batch.log"


def log(message):
    print(f"[watchdog {time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def atomic_write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(str(value), encoding="utf-8")
    os.replace(tmp, path)


def stop_child(child):
    if child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=float, default=5, help="Watchdog polling interval in seconds")
    parser.add_argument("--stale-seconds", type=float, default=90, help="Restart if heartbeat is older than this")
    parser.add_argument("--initial-delay", type=float, default=30, help="Initial restart delay after failure")
    parser.add_argument("--max-delay", type=float, default=600, help="Maximum restart delay after repeated failures")
    parser.add_argument("--max-restarts", type=int, default=0, help="Stop after N restarts (0 means unlimited)")
    parser.add_argument("--source", type=Path, help="process one PDF, specified relative to pdf_originals")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--ramp-every", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.workers <= args.max_workers <= 4:
        parser.error("require 1 <= --workers <= --max-workers <= 4")
    if args.interval <= 0 or args.stale_seconds <= 0 or args.initial_delay < 0 or args.max_delay < args.initial_delay:
        parser.error("Invalid timing values")

    lock_file = WATCHDOG_LOCK.open("a")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("Another watchdog instance is already running; exiting")
        return 1
    atomic_write(WATCHDOG_PID, os.getpid())

    child = None
    stopping = False

    def handle_signal(_signum, _frame):
        nonlocal stopping
        stopping = True
        if child is not None and child.poll() is None:
            child.terminate()

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)
    log(f"Started watchdog pid={os.getpid()}")

    restart_count = 0
    delay = args.initial_delay
    try:
        while not stopping:
            HEARTBEAT.unlink(missing_ok=True)
            command = [
                sys.executable,
                "-u",
                str(BATCH),
                "--workers",
                str(args.workers),
                "--max-workers",
                str(args.max_workers),
                "--ramp-every",
                str(args.ramp_every),
            ]
            if args.source is not None:
                command.extend(["--source", str(args.source)])
            with LOG.open("ab") as output:
                child = subprocess.Popen(
                    command,
                    cwd=str(REPO),
                    env=os.environ.copy(),
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            atomic_write(CHILD_PID, child.pid)
            started = time.monotonic()
            log(f"Started batch parser pid={child.pid}")

            while child.poll() is None and not stopping:
                time.sleep(args.interval)
                try:
                    heartbeat = json.loads(HEARTBEAT.read_text(encoding="utf-8"))
                    heartbeat_time = float(heartbeat["updated_at"])
                    age = time.time() - heartbeat_time
                except (OSError, ValueError, KeyError, TypeError):
                    age = time.monotonic() - started
                if age > args.stale_seconds:
                    log(f"Heartbeat stale for {age:.1f}s; restarting batch parser")
                    stop_child(child)
                    break

            if stopping:
                stop_child(child)
                break

            return_code = child.poll()
            if return_code is None:
                return_code = child.wait()
            runtime = time.monotonic() - started
            log(f"Batch parser exited code={return_code} runtime={runtime:.1f}s")
            if return_code == 0:
                log("All documents completed; watchdog exiting")
                return 0
            if runtime >= 300:
                delay = args.initial_delay
            if restart_count > 0:
                delay = min(delay * 2, args.max_delay)
            restart_count += 1
            if args.max_restarts and restart_count > args.max_restarts:
                log("Maximum restart count reached; watchdog exiting")
                return 1
            log(f"Restarting batch parser in {delay:.1f}s (restart {restart_count})")
            deadline = time.monotonic() + delay
            while not stopping and time.monotonic() < deadline:
                time.sleep(min(args.interval, max(0.0, deadline - time.monotonic())))
        return 0
    finally:
        if child is not None:
            stop_child(child)
        WATCHDOG_PID.unlink(missing_ok=True)
        lock_file.close()


if __name__ == "__main__":
    sys.exit(main())
