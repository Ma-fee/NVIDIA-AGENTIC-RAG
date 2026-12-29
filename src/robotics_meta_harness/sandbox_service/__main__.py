# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the persistent sandbox control plane, independently of any Agent invocation."""

import argparse
import json
import signal
import threading
from pathlib import Path

import yaml

from robotics_meta_harness.meta_harness.artifacts import BoundaryError
from robotics_meta_harness.meta_harness.sandbox import ServiceClient

from .config import PoolConfig
from .config import default_socket
from .pool import WorkerPool
from .server import create_server


def serve(config: PoolConfig, *, destroy_on_exit: bool = False) -> None:
    pool = WorkerPool(config)
    server = None
    try:
        server = create_server(pool)

        def stop(_signal, _frame):
            threading.Thread(target=server.shutdown, daemon=True).start()

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        print(
            json.dumps(
                {
                    "status": "ready",
                    "socket": str(pool.root / "control.sock"),
                    "worker_count": len(pool.state["workers"]),
                }
            ),
            flush=True,
        )
        server.serve_forever()
    finally:
        if server is not None:
            server.server_close()
        (pool.root / "control.sock").unlink(missing_ok=True)
        pool.close(destroy=destroy_on_exit)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    start = sub.add_parser("serve")
    start.add_argument("--config", default="deploy/sandbox/service.yml")
    start.add_argument(
        "--root",
        default=None,
        help="Use a new persistent pool root; existing pools and worker volumes are never silently replaced",
    )
    start.add_argument(
        "--destroy-on-exit",
        action="store_true",
        help="Explicitly delete this pool's containers AND volumes on shutdown (disposable tests only)",
    )
    for action in ("status", "release"):
        command = sub.add_parser(action)
        command.add_argument("--socket", default=default_socket())
        if action == "release":
            command.add_argument("--lease", required=True)
            command.add_argument(
                "--discard",
                action="store_true",
                required=True,
                help="Explicitly authorize discarding this candidate workspace",
            )
    args = parser.parse_args()
    try:
        if args.action == "serve":
            settings = yaml.safe_load(Path(args.config).read_text()) or {}
            if args.root is not None:
                settings["root"] = args.root
            serve(PoolConfig.model_validate(settings), destroy_on_exit=args.destroy_on_exit)
        else:
            client = ServiceClient(args.socket)
            result = (
                client.request("/health")
                if args.action == "status"
                else client.request("/discard", {"lease_id": args.lease, "discard": args.discard})
            )
            print(json.dumps(result, indent=2))
    except BoundaryError as exc:
        parser.exit(2, f"Sandbox boundary unavailable: {exc}\n")


if __name__ == "__main__":
    main()
