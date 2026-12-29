# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Narrow Unix HTTP gateway: no network/credentials in candidate processes.

The candidate can change context, tools and native parameters, but every model
request is pinned here. No arbitrary URLs, ingestion APIs or host network proxy.
"""

import json
import re
import socketserver
import tempfile
import threading
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from .artifacts import Journal
from .artifacts import private_directory
from .config import TargetAccess


class Gateway:
    def __init__(self, access: TargetAccess, journal: Journal, *, root: Path | None = None):
        # The service assigns a short private route directory; standalone tests may use a temporary root.
        self._temporary = tempfile.TemporaryDirectory(prefix="meta-gw-") if root is None else None
        self.root = private_directory(root if root is not None else Path(self._temporary.name))
        socket = self.root / "http.sock"
        if socket.exists() and not socket.is_socket():
            raise ValueError("gateway path is not a Unix socket")
        socket.unlink(missing_ok=True)
        self.access = access
        self.journal = journal
        self.violations = 0
        self.faults = 0
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass  # Full, redacted I/O goes only to the private journal.

            def do_GET(self):
                self.forward()

            def do_POST(self):
                self.forward()

            def forward(self):
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 <= size <= 8 * 1024 * 1024:
                        gateway.violations += 1
                        raise ValueError("request size rejected")
                    data = self.rfile.read(size)
                    route, data, headers = gateway.route(self.command, self.path, data)
                    with httpx.Client(
                        timeout=access.request_timeout, trust_env=False, follow_redirects=False
                    ) as client:
                        result = client.request(self.command, route, content=data, headers=headers)
                    # Gateway consumes streaming provider responses and forwards the complete bytes.
                    # Candidate traces remain attributable to exactly this sandbox/case.
                    gateway.journal.append(
                        "gateway.response", path=self.path, status=result.status_code, body=result.text
                    )
                    if result.status_code >= 500 or self.path.startswith("/model/") and result.status_code >= 400:
                        gateway.faults += 1
                    response_body = gateway.journal.redact(result.text).encode()
                    self.send_response(result.status_code)
                    self.send_header("Content-Type", result.headers.get("content-type", "application/json"))
                    self.send_header("Content-Length", str(len(response_body)))
                    self.end_headers()
                    self.wfile.write(response_body)
                except Exception as exc:  # noqa: BLE001 - no credential-bearing transport errors to the candidate
                    if not isinstance(exc, ValueError):
                        gateway.faults += 1
                    gateway.journal.append("gateway.error", error_type=type(exc).__name__)
                    self.send_response(403 if isinstance(exc, ValueError) else 502)
                    self.end_headers()
                    self.wfile.write(b'{"error":"gateway_request_failed; see host audit"}')

        class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
            # Closing a case must drain all host-side provider requests before scoring its access faults.
            daemon_threads = False
            block_on_close = True

            def get_request(self):
                connection, address = super().get_request()
                connection.settimeout(access.request_timeout)
                return connection, address

        self.server = Server(str(self.root / "http.sock"), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def route(self, method: str, path: str, data: bytes) -> tuple[str, bytes, dict[str, str]]:
        try:
            return self._route(method, path, data)
        except ValueError:
            self.violations += 1
            raise

    def _route(self, method: str, path: str, data: bytes) -> tuple[str, bytes, dict[str, str]]:
        parts = urlsplit(path)
        if parts.scheme or parts.netloc or parts.fragment or parts.query or ".." in parts.path:
            raise ValueError("route rejected")
        headers = {"Content-Type": "application/json"}
        if method == "POST" and parts.path in {"/model/v1/chat/completions", "/model/v1/responses"}:
            body = json.loads(data)
            if not isinstance(body, dict):
                raise ValueError("model request must be an object")
            if body.get("model") not in {self.access.model, "host-pinned"}:
                raise ValueError("model version is fixed by the host")
            body["model"] = self.access.model
            # Remote model tools/background execution would add uncontrolled network capabilities.
            tools = body.get("tools", [])
            if any(tool.get("type") != "function" for tool in tools) or body.get("background"):
                raise ValueError("only local native function calling is permitted")
            if self.access.api_key:
                headers["Authorization"] = f"Bearer {self.access.api_key.get_secret_value()}"
            self.journal.append("gateway.request", path=path, body=body)
            suffix = parts.path.removeprefix("/model/v1")
            return self.access.base_url.rstrip("/") + suffix, json.dumps(body).encode(), headers
        retrieval_path = parts.path.removeprefix("/retrieval")
        if parts.path.startswith("/retrieval/") and (
            method == "POST"
            and retrieval_path in {"/chunk-search", "/section-chunks", "/chunk-sample", "/search"}
            or method == "GET"
            and (
                retrieval_path in {"/documents", "/health"}
                or re.fullmatch(r"/documents/[^/]+/sections(?:/[^/]+)?", retrieval_path)
            )
        ):
            self.journal.append("gateway.request", path=path, body=data.decode())
            return self.access.retrieval_url.rstrip("/") + retrieval_path, data, headers
        raise ValueError("route rejected")

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        (self.root / "http.sock").unlink(missing_ok=True)
        if self._temporary is not None:
            self._temporary.cleanup()
