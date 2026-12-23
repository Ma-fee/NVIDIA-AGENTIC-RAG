# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the robotics knowledge search NAT source tool."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import httpx
import pytest
from robotics_knowledge_search.register import RoboticsKnowledgeSearchConfig
from robotics_knowledge_search.register import robotics_knowledge_search
from robotics_knowledge_search.search import RoboticsKnowledgeSearchClient
from robotics_knowledge_search.search import render_results


def _sample_payload():
    return {
        "results": {
            "text": [
                {
                    "id": "item-1",
                    "document_id": "doc-1",
                    "document_title": "Product manual IRB 360",
                    "source_filename": "3HAC030005-010__Product manual IRB 360.pdf",
                    "type": "text",
                    "text": "更换轴4电机前先释放制动器。",
                    "score": 0.91234,
                    "occurrences": [
                        {
                            "section_id": "sec:4.3.13",
                            "sources": [{"pdf_page": 203}, {"pdf_page": 204}],
                        }
                    ],
                },
                {
                    "id": "item-2",
                    "document_id": "doc-1",
                    "document_title": "Product manual IRB 360",
                    "source_filename": "3HAC030005-010__Product manual IRB 360.pdf",
                    "type": "table",
                    "text": "| Torque | 12 Nm |",
                    "score": 0.8,
                    "occurrences": [{"section_id": "sec:4.3.13", "sources": [{"pdf_page": 205}]}],
                },
            ]
        }
    }


def test_config_defaults():
    config = RoboticsKnowledgeSearchConfig()

    assert config.retrieval_url == "http://127.0.0.1:8765"
    assert config.top_k == 5
    assert config.modality == "text"
    assert config.timeout_seconds == 30.0
    assert config.max_content_chars == 4000


def test_render_results_uses_knowledge_citation_contract():
    output = render_results(_sample_payload()["results"]["text"], max_content_chars=4000)

    assert "Source: 3HAC030005-010__Product manual IRB 360.pdf" in output
    assert "Citation: 3HAC030005-010__Product manual IRB 360.pdf\n" in output
    assert "Pages (verify the relevant passage): 203, 204" in output
    assert "Citation: 3HAC030005-010__Product manual IRB 360.pdf, p.205" in output
    assert "Page: 205" in output
    assert "Content Type: table" in output
    assert "Section: sec:4.3.13" in output
    assert "Relevance Score: 0.9123" in output
    assert "| Torque | 12 Nm |" in output


def test_render_results_includes_linked_images_and_related_text():
    output = render_results(
        [
            {
                "document_title": "manual.pdf",
                "type": "table",
                "text": "table content",
                "occurrences": [{"sources": [{"pdf_page": 7}]}],
                "images": [{"image_url": "/images/abc", "page": 7}],
            },
            {
                "document_title": "manual.pdf",
                "type": "image",
                "text": "",
                "occurrences": [{"sources": [{"pdf_page": 7}]}],
                "linked_chunks": [{"text": "motor table"}],
            },
        ],
        max_content_chars=4000,
    )

    assert "Image: /images/abc (p.7)" in output
    assert "Related text:" in output
    assert "- motor table" in output


def test_render_results_uses_base_url_and_table_metadata():
    output = render_results(
        [
            {
                "document_title": "manual.pdf",
                "type": "table",
                "text": "table content",
                "occurrences": [{"sources": [{"pdf_page": 7}]}],
                "images": [{"image_url": "/images/abc", "page": 7}],
                "table": {
                    "row_count": 2,
                    "headers": ["Parameter", "Value"],
                    "matched_rows": [{"row_index": 1, "text": "Torque | 12 Nm"}],
                },
            }
        ],
        max_content_chars=4000,
        base_url="http://127.0.0.1:8765",
    )

    assert "Image: http://127.0.0.1:8765/images/abc (p.7)" in output
    assert "Table Rows: 2" in output
    assert "Table Column Headers: Parameter | Value" in output
    assert "Matched Table Rows:" in output
    assert "- row 1: Torque | 12 Nm" in output


@pytest.mark.parametrize("limit", [100, 4000])
def test_render_results_preserves_merged_table_html_or_omits_it_atomically(limit):
    html = (
        '<table><tr><th colspan="2">Connector A</th><th colspan="2">Connector B</th></tr>'
        "<tr><td>X</td><td>12</td><td>Y</td><td>13</td></tr></table>"
    )
    output = render_results(
        [
            {
                "source_filename": "manual.pdf",
                "type": "table",
                "text": html,
                "table": {
                    "requires_html_context": True,
                    "matched_rows": [{"row_index": 1, "text": "X | 12 | Y | 13"}],
                },
                "occurrences": [{"sources": [{"pdf_page": 7}]}],
            },
        ],
        max_content_chars=limit,
    )
    assert "Citation: manual.pdf, p.7" in output
    assert "Matched Table Rows:" not in output
    if limit >= len(html):
        assert html in output
    else:
        assert "<table" not in output
        assert "verify the cited PDF" in output


def test_render_results_truncates_content():
    output = render_results(
        [
            {
                "document_title": "manual",
                "type": "text",
                "text": "x" * 200,
                "occurrences": [],
            }
        ],
        max_content_chars=100,
    )

    assert "x" * 97 + "..." in output
    assert "x" * 100 not in output


def test_render_results_falls_back_to_document_title_with_extension():
    output = render_results(
        [{"document_title": "manual", "type": "text", "text": "content", "occurrences": []}],
        max_content_chars=4000,
    )

    assert "Source: manual.pdf" in output
    assert "Citation: manual.pdf" in output


@pytest.mark.asyncio
async def test_search_posts_query_and_formats_citations():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["method"] = request.method
        seen["payload"] = json.loads(request.content)
        return httpx.Response(200, json=_sample_payload())

    client = RoboticsKnowledgeSearchClient(
        "http://127.0.0.1:8765/",
        top_k=3,
        modality="both",
        transport=httpx.MockTransport(handler),
    )
    output = await client.search("更换轴4电机")

    assert seen == {
        "url": "http://127.0.0.1:8765/search",
        "method": "POST",
        "payload": {"query": "更换轴4电机", "top_k": 3, "modality": "both"},
    }
    assert "Found 2 relevant document(s)" in output
    assert "Pages (verify the relevant passage): 203, 204" in output
    assert "Citation: 3HAC030005-010__Product manual IRB 360.pdf, p.205" in output


@pytest.mark.asyncio
async def test_search_empty_query_does_not_call_service():
    def handler(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("service must not be called")

    client = RoboticsKnowledgeSearchClient("http://127.0.0.1:8765", transport=httpx.MockTransport(handler))
    result = await client.search("   ")

    assert "must not be empty" in result


@pytest.mark.asyncio
async def test_search_handles_timeout_and_http_errors_without_leaking_body():
    def timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout")

    client = RoboticsKnowledgeSearchClient("http://127.0.0.1:8765", transport=httpx.MockTransport(timeout_handler))
    result = await client.search("motor")
    assert result == "Error: Robotics knowledge search timed out."

    def error_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="secret internal detail")

    client = RoboticsKnowledgeSearchClient("http://127.0.0.1:8765", transport=httpx.MockTransport(error_handler))
    result = await client.search("motor")
    assert result == "Error: Robotics knowledge search failed with HTTP 500."
    assert "secret" not in result


@pytest.mark.asyncio
async def test_search_handles_invalid_response_and_no_results():
    def invalid_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": "bad"})

    client = RoboticsKnowledgeSearchClient("http://127.0.0.1:8765", transport=httpx.MockTransport(invalid_handler))
    result = await client.search("motor")
    assert "invalid response" in result

    def empty_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": {"text": [], "image": []}})

    client = RoboticsKnowledgeSearchClient("http://127.0.0.1:8765", transport=httpx.MockTransport(empty_handler))
    result = await client.search("motor")
    assert "No relevant robotics library documents found" in result


@pytest.mark.asyncio
async def test_registration_yields_citable_tool(monkeypatch):
    calls = []

    class FakeClient:
        def __init__(self, base_url, **kwargs):
            calls.append((base_url, kwargs))

        async def search(self, query):
            calls.append(query)
            return "Found 1 relevant document(s):\n\n--- Result 1 ---\nSource: manual.pdf\nCitation: manual.pdf, p.1\n"

    monkeypatch.setattr("robotics_knowledge_search.register.RoboticsKnowledgeSearchClient", FakeClient)
    config = RoboticsKnowledgeSearchConfig(retrieval_url="http://127.0.0.1:9999")

    async with robotics_knowledge_search(config, MagicMock()) as info:
        output = await info.single_fn("IRB 360")

    assert calls[0][0] == "http://127.0.0.1:9999"
    assert calls[0][1]["top_k"] == 5
    assert calls[1] == "IRB 360"
    assert "Citation: manual.pdf, p.1" in output
