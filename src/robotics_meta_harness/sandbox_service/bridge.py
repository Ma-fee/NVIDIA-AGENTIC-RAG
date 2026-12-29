# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A worker sees only this socket, never the control socket or host gateway paths."""

import threading
from pathlib import Path

import httpx

from robotics_meta_harness.meta_harness.artifacts import BoundaryError

from .http_proxy import REQUEST_HEADERS
from .http_proxy import ProxyHandler
from .http_proxy import ProxyServer
from .http_proxy import selected_headers


class Bridge:
    def __init__(self, root: Path, timeout: int, max_request_bytes=32 * 1024 * 1024, max_connections=64):
        self.root, self.timeout = root, timeout
        self.client: httpx.Client | None = None
        self.token: str | None = None
        self.condition = threading.Condition()
        self.active = 0
        bridge = self

        class Handler(ProxyHandler):
            def forward(self):
                try:
                    data = self.read_body(max_request_bytes)
                    with bridge.condition:
                        client, token = bridge.client, bridge.token
                        if client is None or token is None or not self.path.startswith(f"/{token}/"):
                            raise ValueError("stale or unattached worker gateway route")
                        bridge.active += 1
                    try:
                        with client.stream(
                            self.command,
                            "http://gateway" + self.path.removeprefix(f"/{token}"),
                            content=data,
                            headers=selected_headers(self.headers, REQUEST_HEADERS),
                        ) as response:
                            self.forward_response(response, bridge.attached_chunks(client, response.iter_bytes()))
                    finally:
                        with bridge.condition:
                            bridge.active -= 1
                            bridge.condition.notify_all()
                except ValueError:
                    if not self.response_started:
                        self.error_reply(403, "bridge_request_rejected")
                except (OSError, httpx.HTTPError):
                    if not self.response_started:
                        self.error_reply(502, "worker_gateway_unavailable", retryable=True)

            do_GET = do_POST = forward

        socket = root / "http.sock"
        socket.unlink(missing_ok=True)
        self.server = ProxyServer(socket, Handler, timeout, threading.BoundedSemaphore(max_connections))
        socket.chmod(0o666)  # Only this worker mounts the directory.
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def attached_chunks(self, client, chunks):
        for chunk in chunks:
            with self.condition:
                if self.client is not client:
                    raise ConnectionAbortedError("gateway detached")
            yield chunk

    def connect(self, route: Path, token: str) -> None:
        with self.condition:
            if self.active or self.client is not None:
                raise BoundaryError("worker gateway is still in use")
            self.client = httpx.Client(
                transport=httpx.HTTPTransport(uds=str(route / "http.sock")), timeout=self.timeout, trust_env=False
            )
            self.token = token

    def disconnect(self) -> None:
        with self.condition:
            client = self.client
            self.client, self.token = None, None
            if not self.condition.wait_for(lambda: self.active == 0, timeout=self.timeout + 2):
                if client:
                    client.close()
                raise BoundaryError("worker gateway did not drain; worker cannot be reused")
        if client:
            client.close()

    def close(self) -> None:
        self.disconnect()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        (self.root / "http.sock").unlink(missing_ok=True)
