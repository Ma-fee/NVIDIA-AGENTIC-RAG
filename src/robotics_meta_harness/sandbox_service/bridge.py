# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A worker sees only this socket, never the control socket or host gateway paths."""

import socketserver
import threading
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import httpx

from robotics_meta_harness.meta_harness.artifacts import BoundaryError


class Bridge:
    def __init__(self, root: Path, timeout: int):
        self.root, self.timeout = root, timeout
        self.route: Path | None = None
        self.token: str | None = None
        self.condition = threading.Condition()
        self.active = 0
        self.connections = threading.BoundedSemaphore(32)
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def finish(self):
                try:
                    super().finish()
                finally:
                    bridge.connections.release()

            def do_GET(self):
                self.forward()

            def do_POST(self):
                self.forward()

            def forward(self):
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 <= size <= 8 * 1024 * 1024:
                        raise ValueError("request too large")
                    data = self.rfile.read(size)
                    with bridge.condition:
                        route, token = bridge.route, bridge.token
                        if route is None or token is None or not self.path.startswith(f"/{token}/"):
                            raise ValueError("stale or unattached worker gateway route")
                        bridge.active += 1
                    try:
                        target = "http://gateway" + self.path.removeprefix(f"/{token}")
                        with httpx.Client(
                            transport=httpx.HTTPTransport(uds=str(route / "http.sock")),
                            timeout=bridge.timeout,
                            trust_env=False,
                        ) as client:
                            response = client.request(self.command, target, content=data)
                        body = response.content
                        self.send_response(response.status_code)
                        self.send_header("Content-Type", response.headers.get("content-type", "application/json"))
                    finally:
                        with bridge.condition:
                            bridge.active -= 1
                            bridge.condition.notify_all()
                except Exception:  # noqa: BLE001 - never emit transport paths or provider diagnostics
                    body = b'{"error":"worker_gateway_unavailable"}'
                    self.send_response(502)
                    self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
            daemon_threads = True

            def verify_request(self, request, client_address):
                return bridge.connections.acquire(blocking=False)

            def get_request(self):
                connection, address = super().get_request()
                connection.settimeout(bridge.timeout)
                return connection, address

        socket = root / "http.sock"
        socket.unlink(missing_ok=True)  # Root is trusted service state, never candidate-controlled.
        self.server = Server(str(socket), Handler)
        socket.chmod(0o666)  # Only this worker's read-only mount exposes it to its changing candidate UID.
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def connect(self, route: Path, token: str) -> None:
        with self.condition:
            if self.active or self.route is not None:
                raise BoundaryError("worker gateway is still in use")
            self.route, self.token = route, token

    def disconnect(self) -> None:
        with self.condition:
            self.route, self.token = None, None
            if not self.condition.wait_for(lambda: self.active == 0, timeout=self.timeout + 2):
                raise BoundaryError("worker gateway did not drain; worker cannot be reused")

    def close(self) -> None:
        self.disconnect()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        (self.root / "http.sock").unlink(missing_ok=True)
