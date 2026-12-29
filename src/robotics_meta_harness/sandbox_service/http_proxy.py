# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP framing shared by the bridge and the trusted resource gateway."""

import json
import socketserver
from http.server import BaseHTTPRequestHandler

REQUEST_HEADERS = ("accept", "content-type")
RESPONSE_HEADERS = ("content-type", "cache-control", "retry-after")


def selected_headers(headers, names):
    return {name: headers[name] for name in names if name in headers}


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args):
        pass

    def read_body(self, limit):
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) > 1 or self.headers.get("Transfer-Encoding"):
            raise ValueError("unsupported framing")
        size = int(lengths[0]) if lengths else 0
        if not 0 <= size <= limit:
            raise ValueError("request size rejected")
        data = self.rfile.read(size)
        if len(data) != size:
            raise ValueError("incomplete request")
        return data

    def error_reply(self, status, code, *, retryable=False):
        body = json.dumps({"error": {"code": code, "message": code, "retryable": retryable}}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        self.wfile.write(body)

    def forward_response(self, response, chunks=None, header_filter=None):
        self.response_started = True
        self.send_response(response.status_code)
        headers = selected_headers(response.headers, RESPONSE_HEADERS)
        if header_filter:
            headers = header_filter(headers)
        for key, value in headers.items():
            self.send_header(key, value)
        self.send_header("Connection", "close")
        self.close_connection = True
        if response.status_code in {204, 304}:
            self.end_headers()
            return
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for chunk in response.iter_bytes() if chunks is None else chunks:
            if chunk:
                self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")

    response_started = False


class ProxyServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = False
    block_on_close = True

    def __init__(self, path, handler, timeout, connections):
        self.timeout, self.connections = timeout, connections
        super().__init__(str(path), handler)

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(self.timeout)
        return connection, address

    def verify_request(self, request, client_address):
        return self.connections.acquire(blocking=False)

    def process_request(self, request, client_address):
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.connections.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.connections.release()

    def handle_error(self, request, client_address):
        pass  # Never emit provider errors, request URLs or request bodies to stderr.
