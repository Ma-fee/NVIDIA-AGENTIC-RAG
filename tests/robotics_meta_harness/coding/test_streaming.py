# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import threading

import httpx
import pytest

from robotics_meta_harness.meta_harness.artifacts import Journal
from robotics_meta_harness.meta_harness.config import TargetAccess
from robotics_meta_harness.meta_harness.gateway import Gateway
from robotics_meta_harness.sandbox_service.bridge import Bridge


def test_sse_streams_through_both_hops_before_upstream_finishes(tmp_path, monkeypatch):
    release = threading.Event()
    first = b'data: {"choices":[{"delta":{"content":"first"}}]}\n\n'
    credential = "fixture-credential-value"
    real_client = httpx.Client
    observed = []

    class DelayedSSE(httpx.SyncByteStream):
        def __iter__(self):
            yield first
            assert release.wait(5), "bridge buffered the complete upstream response"
            yield b'data: {"value":"fixture-cred'
            yield b'ential-value"}\n\n'
            yield (
                b'data: {"usage":{"prompt_tokens":100,"completion_tokens":50,'
                b'"completion_tokens_details":{"reasoning_tokens":30}}}\n\n'
            )
            yield b"data: [DONE]\n\n"

    def provider(request):
        observed.append(json.loads(request.content))
        assert request.headers["authorization"] == f"Bearer {credential}"
        assert request.headers["accept"] == "text/event-stream"
        assert request.headers.get_list("content-type") == ["application/json"]
        assert "cookie" not in request.headers and "x-private" not in request.headers
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=DelayedSSE())

    def make_client(**kwargs):
        kwargs.setdefault("transport", httpx.MockTransport(provider))
        return real_client(**kwargs)

    monkeypatch.setattr("robotics_meta_harness.meta_harness.gateway.httpx.Client", make_client)
    access = TargetAccess(
        model="target-revision",
        base_url="https://provider.invalid/v1",
        api_key=credential,
        input_usd_per_million=2,
        output_usd_per_million=4,
    )
    journal = Journal(tmp_path / "gateway.jsonl", [credential])
    # Temp Unix socket paths must stay below the platform's sockaddr_un limit.
    gateway = Gateway(access, journal)
    bridge_root = tmp_path / "worker"
    bridge_root.mkdir()
    bridge = Bridge(bridge_root, timeout=6)
    bridge.connect(gateway.root, "route-token")
    try:
        with real_client(transport=httpx.HTTPTransport(uds=str(bridge_root / "http.sock")), timeout=3) as client:
            with client.stream(
                "POST",
                "http://worker/route-token/model/v1/chat/completions",
                json={
                    "model": "host-pinned",
                    "stream": True,
                    "thinking": {"type": "enabled"},
                    "reasoning_effort": "high",
                },
                headers={
                    "Accept": "text/event-stream",
                    "Authorization": "Bearer dummy",
                    "Cookie": "dummy",
                    "X-Private": "dummy",
                },
            ) as response:
                chunks = response.iter_bytes()
                assert next(chunks) == first
                assert not release.is_set()
                release.set()
                payload = b"".join(chunks)
                assert credential.encode() not in payload and b"[REDACTED]" in payload and b"[DONE]" in payload
    finally:
        release.set()
        bridge.close()
        gateway.close()
    assert observed == [
        {"model": "target-revision", "stream": True, "thinking": {"type": "enabled"}, "reasoning_effort": "high"}
    ]
    assert gateway.tokens == {"input_tokens": 100, "output_tokens": 50, "reasoning_tokens": 30}
    assert gateway.estimated_cost_usd == pytest.approx(0.0004)
    assert credential not in journal.path.read_text() and "thinking" not in journal.path.read_text()


def test_gateway_capability_aliases_are_host_selected(tmp_path):
    access = TargetAccess(
        model="target-revision",
        base_url="https://provider.invalid/v1",
        model_resources={
            "embed": {
                "model": "configured-embedding",
                "base_url": "https://embeddings.invalid/v1",
                "endpoints": ["embeddings"],
            },
            "ranking": {
                "model": "configured-reranker",
                "base_url": "https://reranking.invalid/v1",
                "endpoints": ["rerank"],
            },
        },
    )
    gateway = Gateway(access, Journal(tmp_path / "gateway.jsonl"))
    try:
        for alias, endpoint, upstream in (
            ("embed", "embeddings", "configured-embedding"),
            ("ranking", "rerank", "configured-reranker"),
        ):
            url, data, _headers = gateway.route("POST", f"/model/v1/{endpoint}", json.dumps({"model": alias}).encode())
            assert url.endswith(f"/v1/{endpoint}") and json.loads(data)["model"] == upstream
        with pytest.raises(ValueError):
            gateway.route("POST", "/model/v1/responses", b'{"model":"embed"}')
    finally:
        gateway.close()
