# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in live providers; importing this module does not connect to them."""

from __future__ import annotations

import asyncio
import os
import re
import xml.etree.ElementTree as ET
from collections.abc import AsyncIterator
from collections.abc import Awaitable
from collections.abc import Callable
from contextlib import asynccontextmanager

from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr

from .contracts import WorkbenchError


def create_model() -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise WorkbenchError("set DEEPSEEK_API_KEY to use the live model")
    return ChatOpenAI(
        model=os.environ.get("DEEPSEEK_MODEL", "deepseek-flash"),
        base_url="https://api.deepseek.com/v1",
        api_key=SecretStr(key),
        temperature=0.2,
        max_tokens=4500,
        max_retries=0,
        timeout=45,
        extra_body={"thinking": {"type": "disabled"}},
    )


@asynccontextmanager
async def you_web() -> AsyncIterator[tuple[Callable[[str], Awaitable[str]], Callable[[str], Awaitable[str]]]]:
    from you_com.register import ContentsFormat
    from you_com.register import LivecrawlMode
    from you_com.register import YouContentsToolConfig
    from you_com.register import YouWebSearchToolConfig

    from nat.builder.workflow_builder import WorkflowBuilder

    key = os.environ.get("YDC_API_KEY")
    if not key:
        raise WorkbenchError("set YDC_API_KEY to use live web search and page reads")
    async with WorkflowBuilder() as builder:
        search = await builder.add_function(
            "evolution_web_search",
            YouWebSearchToolConfig(
                api_key=SecretStr(key), livecrawl_mode=LivecrawlMode.off, max_results=5, max_retries=1, timeout=15
            ),
        )
        contents = await builder.add_function(
            "evolution_web_contents",
            YouContentsToolConfig(
                api_key=SecretStr(key),
                formats=[ContentsFormat.markdown],
                max_retries=1,
                timeout=20,
                crawl_timeout=15,
            ),
        )

        async def search_web(query: str) -> str:
            return await search.ainvoke({"question": query})

        async def read_source(url: str) -> str:
            return await contents.ainvoke({"urls": [url]})

        yield search_web, read_source


@asynccontextmanager
async def tavily_web() -> AsyncIterator[tuple[Callable[[str], Awaitable[str]], Callable[[str], Awaitable[str]]]]:
    from langchain_tavily import TavilyExtract
    from tavily_web_search.register import TavilyWebSearchToolConfig

    from nat.builder.workflow_builder import WorkflowBuilder

    if not os.environ.get("TAVILY_API_KEY"):
        raise WorkbenchError("set TAVILY_API_KEY to use Tavily search and page extraction")
    # Let the SDK resolve the same environment credential as the NAT search tool.
    extractor = TavilyExtract(format="markdown")
    async with WorkflowBuilder() as builder:
        search = await builder.add_function(
            "evolution_tavily_search",
            TavilyWebSearchToolConfig(include_answer="false", max_results=5, max_retries=1, max_content_length=600),
        )

        async def search_web(query: str) -> str:
            try:
                return await asyncio.wait_for(search.ainvoke({"question": query}), timeout=15)
            except TimeoutError:
                return "Error: Tavily search timed out."

        async def read_source(url: str) -> str:
            try:
                result = await asyncio.wait_for(extractor.ainvoke({"urls": [url]}), timeout=20)
            except TimeoutError:
                return "Error: Tavily Extract timed out."
            if isinstance(result, dict) and re.match(r"Error (?:401|403):", str(result.get("error", ""))):
                raise WorkbenchError("Tavily Extract refused the configured credential")
            pages = result.get("results") if isinstance(result, dict) else None
            if not isinstance(pages, list):
                return "Error: Tavily Extract returned no usable result."
            documents = []
            for page in pages:
                if not isinstance(page, dict) or not isinstance(page.get("url"), str):
                    continue
                body = page.get("raw_content")
                if not isinstance(body, str) or not body.strip():
                    continue
                document = ET.Element("Document", href=page["url"])
                ET.SubElement(document, "title").tail = re.sub(
                    r"[\x00-\x08\x0B\x0C\x0E-\x1F\uD800-\uDFFF\uFFFE\uFFFF]", "", body[:7500]
                )
                documents.append(ET.tostring(document, encoding="unicode"))
            return "\n\n".join(documents)

        yield search_web, read_source
