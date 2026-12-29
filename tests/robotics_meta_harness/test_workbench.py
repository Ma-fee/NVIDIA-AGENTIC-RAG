# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from unittest.mock import AsyncMock
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage
from langchain_core.messages import ToolMessage

from robotics_meta_harness.meta_harness.agents.researcher import run_research
from robotics_meta_harness.meta_harness.contracts import ResearchTicket
from robotics_meta_harness.meta_harness.contracts import WorkbenchError

EXAMPLES = Path(__file__).parent / "fixtures"
URL = "https://docs.example.org/identifiers"
SEARCH_HIT = f'<Document href="{URL}"><title>Identifiers</title>Search snippet.</Document>'
BODY = "Exact fields preserve a complete identifier."
PAGE = f'<Document href="{URL}"><title>Identifiers</title>{BODY}</Document>'


def _tool_call(name, args, ident):
    return {"name": name, "args": args, "id": ident}


def _tool_turn(name, args, ident):
    return AIMessage(content="", tool_calls=[_tool_call(name, args, ident)])


def _findings(passage=1):
    return {
        "status": "options_found",
        "findings": [
            {
                "mechanism": "Use an exact identifier lookup before running ordinary ranked retrieval.",
                "prerequisites": "The corpus can supply identifiers without losing meaningful punctuation.",
                "limitations": "Extraction errors can hide an entry; retain a fallback.",
                "evidence": [{"source_id": "s1", "passage": passage}],
            }
        ],
        "gaps": [],
    }


class _Model:
    def __init__(self, tool_responses=(), final_responses=()):
        self.explorer = Mock(ainvoke=AsyncMock(side_effect=tool_responses))
        self.finalizer = Mock(ainvoke=AsyncMock(side_effect=final_responses))
        self.bind_tools = Mock(return_value=self.explorer)
        self.bind = Mock(return_value=self.finalizer)


def _normal_turns():
    return [
        _tool_turn("SearchWeb", {"query": "exact identifier retrieval technical tables"}, "search"),
        _tool_turn("ReadSource", {"source_id": "s1"}, "read"),
        AIMessage(content="Ready to compare the mechanism."),
    ]


def _ticket():
    return ResearchTicket.model_validate_json((EXAMPLES / "identifier_miss_ticket.json").read_bytes())


@pytest.mark.parametrize(("open_source", "passage"), [(False, 1), (True, 99)])
async def test_findings_must_select_a_passage_from_an_opened_page(open_source, passage):
    turns = _normal_turns()
    if not open_source:
        turns.pop(1)
    invalid = AIMessage(content=json.dumps(_findings(passage)))
    model = _Model(turns, [invalid, invalid])
    with pytest.raises(WorkbenchError, match="not read"):
        await run_research(_ticket(), model, AsyncMock(return_value=SEARCH_HIT), AsyncMock(return_value=PAGE))
    assert model.finalizer.ainvoke.await_count == (2 if open_source else 1)


async def test_unverified_evidence_can_be_repaired_once_without_more_web_calls():
    model = _Model(
        _normal_turns(),
        [AIMessage(content=json.dumps(_findings(99))), AIMessage(content=json.dumps(_findings()))],
    )
    search, read = AsyncMock(return_value=SEARCH_HIT), AsyncMock(return_value=PAGE)
    brief = await run_research(_ticket(), model, search, read)
    search.assert_awaited_once()
    read.assert_awaited_once()
    assert model.finalizer.ainvoke.await_count == 2
    assert brief.findings[0].evidence[0].excerpt == BODY


async def test_research_cannot_read_an_unseen_id_or_a_local_url():
    unsafe = '<Document href="https://127.0.0.1/local"><title>Not public</title>Private.</Document>'
    no_option = {"status": "no_supported_option", "findings": [], "gaps": ["No primary source read."]}
    model = _Model(
        [_normal_turns()[0], _tool_turn("ReadSource", {"source_id": "s2"}, "unknown"), AIMessage(content="done")],
        [AIMessage(content=json.dumps(no_option))],
    )
    read = AsyncMock()
    brief = await run_research(_ticket(), model, AsyncMock(return_value=f"{SEARCH_HIT}\n---\n{unsafe}"), read)
    read.assert_not_awaited()
    messages = model.finalizer.ainvoke.call_args.args[0]
    tool_messages = [message.content for message in messages if isinstance(message, ToolMessage)]
    assert any("must come from a search result" in content for content in tool_messages)
    assert brief.status == "no_supported_option"


async def test_over_budget_batch_is_rejected_before_any_search():
    calls = [_tool_call("SearchWeb", {"query": "identifier retrieval"}, f"call{i}") for i in range(9)]
    model = _Model([AIMessage(content="", tool_calls=calls)])
    search = AsyncMock()
    with pytest.raises(WorkbenchError, match="batch was rejected"):
        await run_research(_ticket(), model, search, AsyncMock())
    search.assert_not_awaited()
