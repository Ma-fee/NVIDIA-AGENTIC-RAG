# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import httpx

from robotics_meta_harness.dataset.retrieval import ChunkSearchClient


async def test_toc_errors_do_not_expose_provider_body():
    client = ChunkSearchClient(
        "http://localhost", 3, 1000, httpx.MockTransport(lambda request: httpx.Response(404, text="private"))
    )
    assert "404" in await client.list_sections("unknown")
    assert "private" not in await client.list_sections("unknown")
    assert "invalid document ID" in await client.list_sections("../documents")
    assert "requires document_id" in await client.search("query", 5, section_id="s1")
