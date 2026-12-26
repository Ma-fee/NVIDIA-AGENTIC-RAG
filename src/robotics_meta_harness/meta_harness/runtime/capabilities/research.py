# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Research capability tools for the Meta Controller."""

from __future__ import annotations

from langchain_core.tools import tool

from ...agents.researcher import run_research
from ...contracts import ResearchTicket
from ...contracts import WorkbenchError
from ...runtime.governance import require_approval


def research_tools(state_store, research_model, search, contents, web_provider, approvals):
    @tool("research_public_ticket")
    async def research_public_ticket(ticket_json: str) -> str:
        """Research only an approved public ticket; trace, qrels, local paths and manual text are not accepted."""
        try:
            require_approval(approvals.get("public_ticket", False), "public research")
            ticket = ResearchTicket.model_validate_json(ticket_json)
            if search is None or contents is None or research_model is None:
                return "Public research tools are unavailable."

            async def search_call(query: str) -> str:
                args = {"question": query} if web_provider == "tavily" else query
                return str(await search.ainvoke(args))

            async def read_call(url: str) -> str:
                args = {"urls": [url]} if web_provider == "tavily" else [url]
                return str(await contents.ainvoke(args))

            brief = await run_research(ticket, research_model, search_call, read_call, web_provider=web_provider)
            state_store.record_research(brief)
            return brief.model_dump_json(indent=2)
        except (ValueError, WorkbenchError) as exc:
            return f"Public research rejected ({type(exc).__name__})."

    return [
        research_public_ticket,
    ]
