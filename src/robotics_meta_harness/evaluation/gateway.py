# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lease-scoped, allowlisted model and read-only document access."""

import json
import re
import tempfile
import threading
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from robotics_meta_harness.common.storage import private_directory
from robotics_meta_harness.meta.artifacts import Journal
from robotics_meta_harness.meta.config import TargetAccess
from robotics_meta_harness.sandbox_service.http_proxy import REQUEST_HEADERS
from robotics_meta_harness.sandbox_service.http_proxy import ProxyHandler
from robotics_meta_harness.sandbox_service.http_proxy import ProxyServer
from robotics_meta_harness.sandbox_service.http_proxy import selected_headers


def validate_model_input(value):
    """No provider-side file handles or remote fetches from multimodal inputs."""
    if isinstance(value, list):
        for item in value:
            validate_model_input(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            if key in {"file_id", "file_url", "previous_response_id", "conversation", "container"} and item:
                raise ValueError("provider-side resource references are not permitted")
            if key == "image_url":
                url = item.get("url") if isinstance(item, dict) else item
                if not isinstance(url, str) or not url.startswith("data:image/"):
                    raise ValueError("image input must be inline")
            validate_model_input(item)


def filtered_chunks(chunks, secrets):
    """Filter known credentials across chunk boundaries without buffering the response."""
    needles = sorted({secret for secret in secrets if secret}, key=len, reverse=True)
    pending = b""
    for chunk in chunks:
        data = pending + chunk
        for needle in needles:
            data = data.replace(needle, b"[REDACTED]")
        keep = 0
        for needle in needles:
            for size in range(min(len(data), len(needle) - 1), keep, -1):
                if data.endswith(needle[:size]):
                    keep = size
                    break
        if keep:
            yield data[:-keep]
            pending = data[-keep:]
        else:
            yield data
            pending = b""
    if pending:
        yield pending


class Gateway:
    def __init__(self, access: TargetAccess, journal: Journal, *, root: Path | None = None):
        self._temporary = tempfile.TemporaryDirectory(prefix="meta-gw-") if root is None else None
        self.root = private_directory(root if root is not None else Path(self._temporary.name))
        socket = self.root / "http.sock"
        if socket.is_symlink() or socket.exists() and not socket.is_socket():
            raise ValueError("gateway path is not a Unix socket")
        socket.unlink(missing_ok=True)
        self.access, self.journal = access, journal
        self.lock = threading.Lock()
        self.violations = self.faults = self.model_calls = 0
        self.tokens: dict[str, int] = {}
        self.usage_reports = self.priced_reports = 0
        self.token_usage_reports: dict[str, int] = {}
        self.estimated_cost_usd = 0.0
        keys = [
            resource.api_key.get_secret_value()
            for resource in (access, *access.model_resources.values())
            if resource.api_key
        ]
        secrets = set((*journal.secrets, *keys))
        if any(key not in journal.secrets for key in keys):
            journal.extend_secrets(keys)
        self.response_secrets = {
            form.encode()
            for key in secrets
            for form in (key, json.dumps(key, ensure_ascii=False)[1:-1], json.dumps(key)[1:-1])
        }
        self.client = httpx.Client(timeout=access.request_timeout, trust_env=False, follow_redirects=False)
        gateway = self

        class Handler(ProxyHandler):
            def forward(self):
                try:
                    data = self.read_body(access.max_request_bytes)
                    route, data, headers, resource = gateway._route(self.command, self.path, data)
                except (ValueError, TypeError, RecursionError, UnicodeError):
                    gateway.record("violations", "gateway.rejected")
                    self.error_reply(403, "gateway_request_rejected")
                    return
                headers = {
                    key.lower(): value
                    for key, value in {**selected_headers(self.headers, REQUEST_HEADERS), **headers}.items()
                }
                is_model = resource is not None
                if is_model:
                    with gateway.lock:
                        gateway.model_calls += 1
                try:
                    with gateway.client.stream(self.command, route, content=data, headers=headers) as result:
                        gateway.journal.append("gateway.response", status=result.status_code)
                        if not result.is_success and result.status_code != 304:
                            if result.status_code >= 500 or result.status_code == 429:
                                gateway.record("faults", "gateway.provider_failure")
                            code = result.status_code if 400 <= result.status_code < 600 else 502
                            self.error_reply(code, "upstream_request_failed", retryable=code == 429 or code >= 500)
                            return
                        chunks = filtered_chunks(result.iter_bytes(), gateway.response_secrets)
                        if is_model:
                            chunks = gateway.measure_usage(chunks, result.headers.get("content-type", ""), resource)
                        self.forward_response(result, chunks, journal.redact)
                except (BrokenPipeError, ConnectionResetError):
                    gateway.journal.append("gateway.client_disconnected")
                except (OSError, httpx.HTTPError):
                    gateway.record("faults", "gateway.transport_failure")
                    if not self.response_started:
                        self.error_reply(502, "upstream_transport_failed", retryable=True)

            do_GET = do_POST = forward

        self.server = ProxyServer(
            socket, Handler, access.request_timeout, threading.BoundedSemaphore(access.max_connections)
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def record(self, counter, event):
        with self.lock:
            setattr(self, counter, getattr(self, counter) + 1)
        self.journal.append(event)

    def measure_usage(self, chunks, content_type, resource):
        sse = "text/event-stream" in content_type
        pending = bytearray()
        latest = {}
        limit = 1024 * 1024  # Telemetry parsing limit only; forwarding is unaffected.

        def capture(data):
            try:
                payload = json.loads(data)
                usage = payload.get("usage") or (payload.get("response") or {}).get("usage")
                if isinstance(usage, dict):
                    latest.update(usage)
            except (ValueError, AttributeError, RecursionError):
                pass

        for chunk in chunks:
            if len(pending) <= limit:
                pending.extend(chunk)
                if sse:
                    lines = pending.split(b"\n")
                    pending = lines.pop()
                    for line in lines:
                        if line.startswith(b"data:"):
                            capture(line[5:].strip())
            yield chunk
        if not sse and len(pending) <= limit:
            capture(pending)
        if latest:
            details = latest.get("output_tokens_details") or latest.get("completion_tokens_details") or {}
            counts = {
                "input_tokens": latest.get("input_tokens", latest.get("prompt_tokens")),
                "output_tokens": latest.get("output_tokens", latest.get("completion_tokens")),
                "reasoning_tokens": details.get("reasoning_tokens") if isinstance(details, dict) else None,
            }
            with self.lock:
                self.usage_reports += 1
                for key, count in counts.items():
                    if type(count) is int and count >= 0:
                        self.tokens[key] = self.tokens.get(key, 0) + count
                        self.token_usage_reports[key] = self.token_usage_reports.get(key, 0) + 1
                pairs = (
                    ("input_tokens", resource.input_usd_per_million),
                    ("output_tokens", resource.output_usd_per_million),
                )
                if all(price is not None and type(counts[key]) is int and counts[key] >= 0 for key, price in pairs):
                    self.priced_reports += 1
                    self.estimated_cost_usd += sum(counts[key] * price for key, price in pairs) / 1_000_000

    def route(self, method: str, path: str, data: bytes) -> tuple[str, bytes, dict[str, str]]:
        try:
            url, body, headers, _resource = self._route(method, path, data)
            return url, body, headers
        except (ValueError, TypeError, RecursionError):
            self.record("violations", "gateway.rejected")
            raise

    def _route(self, method: str, path: str, data: bytes):
        parts = urlsplit(path)
        if parts.scheme or parts.netloc or parts.fragment or parts.query or ".." in parts.path:
            raise ValueError("route rejected")
        headers = {"Content-Type": "application/json"}
        suffix = parts.path.removeprefix("/model/v1/")
        if (
            method == "POST"
            and parts.path.startswith("/model/v1/")
            and suffix in {"chat/completions", "responses", "embeddings", "rerank"}
        ):
            body = json.loads(data)
            if not isinstance(body, dict) or not isinstance(body.get("model"), str):
                raise ValueError("model request must name a resource")
            model = body["model"]
            resource = (
                self.access if model in {self.access.model, "host-pinned"} else self.access.model_resources.get(model)
            )
            if resource is None or suffix not in resource.endpoints:
                raise ValueError("model version is fixed by the host or resource is not allowed")
            body["model"] = resource.model
            tools = body.get("tools", [])
            if not isinstance(tools, list) or any(
                not isinstance(tool, dict) or tool.get("type") != "function" for tool in tools
            ):
                raise ValueError("only local native function calling is permitted")
            if body.get("background") or body.get("prompt") or body.get("webhook"):
                raise ValueError("provider-side background execution and templates are not permitted")
            for key in ("input", "messages"):
                validate_model_input(body.get(key))
            if suffix in {"responses", "chat/completions"}:
                if body.get("store"):
                    raise ValueError("provider-side storage is not permitted")
                if suffix == "responses":
                    body["store"] = False
                    validate_model_input({k: body[k] for k in ("previous_response_id", "conversation") if k in body})
            if resource.api_key:
                headers["Authorization"] = f"Bearer {resource.api_key.get_secret_value()}"
            self.journal.append("gateway.request", resource=suffix)
            return f"{resource.base_url.rstrip('/')}/{suffix}", json.dumps(body).encode(), headers, resource
        retrieval = parts.path.removeprefix("/retrieval")
        if (
            self.access.retrieval_url
            and parts.path.startswith("/retrieval/")
            and (
                method == "POST"
                and retrieval in {"/chunk-search", "/section-chunks", "/chunk-sample", "/search"}
                or method == "GET"
                and (
                    retrieval in {"/documents", "/health"}
                    or re.fullmatch(r"/documents/[\w:.-]+/sections(?:/[\w:.-]+)?|/images/[\w:.-]+", retrieval)
                )
            )
        ):
            self.journal.append("gateway.request", resource="read_only_documents")
            return self.access.retrieval_url.rstrip("/") + retrieval, data, headers, None
        raise ValueError("route rejected")

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.client.close()
        (self.root / "http.sock").unlink(missing_ok=True)
        if self._temporary is not None:
            self._temporary.cleanup()
