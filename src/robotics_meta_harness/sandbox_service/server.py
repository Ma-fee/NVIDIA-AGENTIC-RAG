# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private same-user Unix HTTP API. No network listener and no arbitrary Docker API."""

import base64
import binascii
import json
import os
import socket
import socketserver
import struct
from http.server import BaseHTTPRequestHandler

from robotics_meta_harness.meta_harness.artifacts import BoundaryError

from .pool import WorkerPool


def exact_fields(data: dict, required: set[str], optional: set[str] = frozenset()) -> None:
    if not isinstance(data, dict) or not required <= data.keys() or data.keys() - required - optional:
        raise ValueError("invalid control protocol fields")


def dispatch(pool: WorkerPool, path: str, data: dict) -> dict:
    if path == "/open":
        exact_fields(data, {"key", "role", "snapshot"})
        return pool.open(data["key"], data["role"], base64.b64decode(data["snapshot"], validate=True))
    if path in {"/connect", "/detach"}:
        exact_fields(data, {"lease_id", "attachment"}, {"release"} if path == "/detach" else set())
        if path == "/connect":
            pool.connect(data["lease_id"], data["attachment"])
        else:
            if type(data.get("release", False)) is not bool:
                raise ValueError("invalid release flag")
            pool.detach(data["lease_id"], data["attachment"], data.get("release", False))
        return {"ok": True}
    if path in {"/execute", "/snapshot", "/cancel"}:
        action = path[1:]
        required = {"lease_id", "attachment"} | ({"command", "timeout"} if action == "execute" else set())
        exact_fields(data, required, {"input", "file_transfer"} if action == "execute" else set())
        values = {k: v for k, v in data.items() if k not in {"lease_id", "attachment"}}
        header, content = pool.operation(data["lease_id"], data["attachment"], action, **values)
        return {**header, "data": base64.b64encode(content).decode()}
    if path == "/discard":
        exact_fields(data, {"lease_id", "discard"})
        if data["discard"] is not True:
            raise ValueError("explicit discard authorization required")
        pool.discard(data["lease_id"])
        return {"ok": True}
    raise ValueError("unsupported control endpoint")


def create_server(pool: WorkerPool):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass  # No shell commands, payloads, paths, credentials or provider errors in service logs.

        def reply(self, code: int, data: dict):
            raw = json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, pool.status())
            else:
                self.reply(404, {"error": "unknown_endpoint"})

        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", "0"))
                ceiling = max(pool.config.max_snapshot_bytes, pool.config.max_file_bytes) * 2
                if not 0 < size <= ceiling:
                    self.reply(413, {"error": "request_resource_ceiling"})
                    return
                data = json.loads(self.rfile.read(size))
                self.reply(200, dispatch(pool, self.path, data))
            except BoundaryError as exc:
                self.reply(409, {"error": str(exc)})  # BoundaryError messages are fixed host-owned categories.
            except (ValueError, TypeError, KeyError, binascii.Error):
                self.reply(400, {"error": "invalid_control_request"})
            except Exception:  # noqa: BLE001 - never expose payload-bearing internal exceptions
                self.reply(500, {"error": "sandbox_control_failed"})

    class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = False
        block_on_close = True

        def verify_request(self, request, client_address):
            _pid, uid, _gid = struct.unpack("3i", request.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
            return uid == os.getuid()

        def get_request(self):
            connection, address = super().get_request()
            connection.settimeout(pool.config.max_command_seconds + 60)
            return connection, address

    path = pool.root / "control.sock"
    if path.exists() and (not path.is_socket() or path.stat().st_uid != os.getuid()):
        raise BoundaryError("control socket path is not an owned Unix socket")
    path.unlink(missing_ok=True)  # Pool lock prevents a second service from replacing a live socket.
    server = Server(str(path), Handler)
    path.chmod(0o600)
    return server
