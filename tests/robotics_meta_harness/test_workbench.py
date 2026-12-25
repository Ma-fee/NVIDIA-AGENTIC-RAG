# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from contextlib import asynccontextmanager
from pathlib import Path
from stat import S_IMODE
from unittest.mock import AsyncMock
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.messages import ToolMessage

from robotics_meta_harness.meta_harness import cli
from robotics_meta_harness.meta_harness.agents.builder import build_plan
from robotics_meta_harness.meta_harness.agents.researcher import run_research
from robotics_meta_harness.meta_harness.contracts import ResearchBrief
from robotics_meta_harness.meta_harness.contracts import ResearchTicket
from robotics_meta_harness.meta_harness.contracts import WorkbenchError
from robotics_meta_harness.meta_harness.providers import tavily_web
from robotics_meta_harness.meta_harness.providers import you_web
from robotics_meta_harness.meta_harness.runtime.observer import inspect_chunk_result
from robotics_meta_harness.meta_harness.runtime.observer import inspect_trace
from robotics_meta_harness.meta_harness.targets.workspace import target_context

EXAMPLES = Path("pipelines/robotics/evolution/examples")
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


def _proposal(symbol="RetrievalService.search", finding=1):
    return {
        "decision": "propose",
        "rationale": "Lexical ranking is already present but not a dedicated exact lookup.",
        "proposal": {
            "finding_number": finding,
            "target_symbols": [symbol],
            "change": "Prototype a separate exact-code lane with hybrid fallback.",
            "hypothesis": "The correct row's chunk will outrank near-neighbor identifiers.",
            "trial": {
                "surface": "chunk-search",
                "comparison": "Compare unchanged hybrid ranking and the candidate on identical rows and queries.",
                "metric": "Reference-chunk recall at fixed K for exact identifier cases.",
                "reject_if": "Recall does not improve or ordinary text cases regress.",
            },
        },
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


def test_structural_observation_does_not_confuse_runtime_error_with_abstention():
    data = json.loads((EXAMPLES / "identifier_miss_trace.json").read_text())
    case = inspect_trace(json.dumps(data).encode(), case_id="case", origin="observed", expected_ids=set())
    assert case.signal == "not_determined"
    assert case.evidence_returns == 1
    data.update(status="error", termination_reason="unobserved_citation")
    case = inspect_trace(json.dumps(data).encode(), case_id="case", origin="observed", expected_ids={"x"})
    assert case.signal == "answer_contract_error"


def test_cli_imports_a_chunk_result_without_claiming_a_qa_run(tmp_path, capsys):
    result = tmp_path / "chunk-result.json"
    result.write_text(json.dumps({"ranking": "bm25", "chunks": [{"id": "near-neighbor", "text": "private row"}]}))
    case_dir = tmp_path / "case"
    args = [
        "inspect",
        "--chunk-result",
        str(result),
        "--case-dir",
        str(case_dir),
        "--case-id",
        "probe",
        "--origin",
        "observed",
    ]
    assert cli.main(args) == 1
    assert "--expected-chunk-id" in capsys.readouterr().err
    assert not case_dir.exists()
    assert cli.main([*args, "--expected-chunk-id", "reviewed-ref"]) == 0
    local_case = json.loads((case_dir / cli.FAILURE).read_text())
    assert local_case["surface"] == "chunk-search"
    assert local_case["ranking"] == "bm25"
    assert local_case["status"] == "chunk_result"
    assert local_case["signal"] == "reference_not_observed"
    assert local_case["first_reference_rank"] is None
    assert local_case["model_calls"] == local_case["tool_calls"] == local_case["citations"] == 0
    draft = (case_dir / cli.DRAFT).read_text()
    assert "not an end-to-end QA run" in draft
    assert all(value not in draft for value in ("private row", "near-neighbor", "reviewed-ref"))


def test_chunk_result_reports_first_reference_rank():
    result = b'{"ranking":"hybrid","chunks":[{"id":"other"},{"id":"ref"},{"id":"alt"}]}'
    case = inspect_chunk_result(result, case_id="probe", origin="observed", expected_ids={"ref", "alt"})
    assert case.first_reference_rank == 2
    assert case.expected_observed == 2
    assert case.signal == "not_determined"


@pytest.mark.parametrize("web_provider", ["you", "tavily"])
def test_cli_stages_with_separate_approvals_and_no_trace_egress(tmp_path, monkeypatch, capsys, web_provider):
    raw = (EXAMPLES / "identifier_miss_trace.json").read_text().replace("SYN-42-A", "do-not-share-private-text")
    trace = tmp_path / "trace.json"
    trace.write_text(raw)
    case_dir = tmp_path / "case"
    args = ["--case-dir", str(case_dir)]
    search, read = AsyncMock(return_value=SEARCH_HIT), AsyncMock(return_value=PAGE)
    model = _Model(
        _normal_turns(),
        [AIMessage(content=json.dumps(_findings())), AIMessage(content=json.dumps(_proposal()))],
    )
    create_model = Mock(return_value=model)
    monkeypatch.setattr(cli.providers, "create_model", create_model)

    @asynccontextmanager
    async def fake_web():
        yield search, read

    monkeypatch.setattr(cli.providers, f"{web_provider}_web", fake_web)
    assert (
        cli.main(
            [
                "inspect",
                *args,
                "--trace",
                str(trace),
                "--case-id",
                "identifier-miss",
                "--origin",
                "synthetic",
                "--expected-chunk-id",
                "synthetic-reference",
            ]
        )
        == 0
    )
    failure = json.loads((case_dir / cli.FAILURE).read_text())
    assert failure["signal"] == "reference_not_observed"
    assert failure["origin"] == "synthetic"
    assert failure["expected_observed"] == 0
    for artifact in case_dir.iterdir():
        assert S_IMODE(artifact.stat().st_mode) == 0o600
        assert all(text not in artifact.read_text() for text in ("do-not-share-private-text", "synthetic-reference"))
    assert cli.main(["research", *args]) == 1
    assert "--approve-public-ticket" in capsys.readouterr().err
    create_model.assert_not_called()
    ticket = ["--ticket", str(EXAMPLES / "identifier_miss_ticket.json")]
    assert cli.main(["research", *args, *ticket, "--provider", web_provider, "--approve-public-ticket"]) == 0
    read.assert_awaited_once_with(URL)
    brief = ResearchBrief.model_validate_json((case_dir / cli.BRIEF).read_bytes())
    assert brief.sources[0].url == URL
    assert brief.web_provider == web_provider
    assert brief.findings[0].evidence[0].excerpt == BODY
    assert cli.main(["plan", *args]) == 1
    assert "--approve-share-code" in capsys.readouterr().err
    assert create_model.call_count == 1
    assert cli.main(["plan", *args, "--approve-share-code"]) == 0
    plan = json.loads((case_dir / cli.PLAN).read_text())
    assert plan["proposal"]["trial"]["surface"] == "chunk-search"
    assert all("sha256" in anchor and "code" not in anchor for anchor in plan["target_context"])
    assert any(item.symbol == "HarnessComponents" for item in target_context())
    assert any(item.symbol == "DeepAgentsRuntime" for item in target_context())
    exported = repr(model.explorer.ainvoke.call_args_list) + repr(model.finalizer.ainvoke.call_args_list)
    assert all(text not in exported for text in ("do-not-share-private-text", "synthetic-reference", "identifier-miss"))
    assert cli.main(["plan", *args, "--approve-share-code"]) == 1
    assert create_model.call_count == 2


@pytest.mark.parametrize(
    ("open_source", "passage"),
    [(False, 1), (True, 99)],
)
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
    plan = await build_plan(_ticket(), brief, [], None)
    assert plan.decision == "no_viable_change"


async def test_over_budget_batch_is_rejected_before_any_search():
    calls = [_tool_call("SearchWeb", {"query": "identifier retrieval"}, f"call{i}") for i in range(9)]
    model = _Model([AIMessage(content="", tool_calls=calls)])
    search = AsyncMock()
    with pytest.raises(WorkbenchError, match="batch was rejected"):
        await run_research(_ticket(), model, search, AsyncMock())
    search.assert_not_awaited()


@pytest.mark.parametrize(
    "proposal",
    [_proposal(symbol="not_in_snapshot"), _proposal(finding=2)],
)
async def test_builder_can_only_reference_a_known_finding_and_real_target_symbol(proposal):
    model = _Model(_normal_turns(), [AIMessage(content=json.dumps(_findings()))])
    brief = await run_research(_ticket(), model, AsyncMock(return_value=SEARCH_HIT), AsyncMock(return_value=PAGE))
    builder = _Model(final_responses=[AIMessage(content=json.dumps(proposal))])
    with pytest.raises(WorkbenchError, match="outside"):
        await build_plan(_ticket(), brief, target_context(), builder)
    builder.bind_tools.assert_not_called()


async def test_live_adapter_uses_existing_nat_tools_with_mock_sdk(monkeypatch):
    import you_com.register as registrations

    received = []

    class FakeYouTool:
        def __init__(self, **_kwargs):
            self.api_wrapper = self

        async def results_async(self, question):
            received.append(question)
            meta = {"url": URL, "title": "Identifiers", "description": "A snippet"}
            return [Document(page_content="", metadata=meta)]

        async def contents_async(self, urls, **_kwargs):
            received.extend(urls)
            return [Document(page_content=BODY, metadata={"url": URL, "title": "Identifiers"})]

    monkeypatch.setenv("YDC_API_KEY", "test-only-key")
    monkeypatch.setattr(registrations, "YouSearchTool", FakeYouTool)
    monkeypatch.setattr(registrations, "YouContentsTool", FakeYouTool)
    async with you_web() as (search, read):
        assert "A snippet" in await search("public query")
        assert BODY in await read(URL)
    assert received == ["public query", URL]


async def test_tavily_adapter_searches_then_extracts_the_opened_page(monkeypatch):
    from langchain_tavily import TavilyExtract
    from langchain_tavily import TavilySearch

    received = []
    excerpt = "A & B are <distinct> identifiers."

    async def fake_search(self, args):
        assert self.include_answer is False
        received.append(args)
        return {"results": [{"url": URL, "title": "Identifiers", "content": "Only a snippet"}]}

    async def fake_extract(self, args):
        assert self.format == "markdown"
        assert self.apiwrapper.tavily_api_key.get_secret_value() == "test-only-key"
        received.append(args)
        return {"results": [{"url": URL, "raw_content": f"{excerpt}\x00"}]}

    monkeypatch.setenv("TAVILY_API_KEY", "test-only-key")
    monkeypatch.setattr(TavilySearch, "ainvoke", fake_search)
    monkeypatch.setattr(TavilyExtract, "ainvoke", fake_extract)
    model = _Model(_normal_turns(), [AIMessage(content=json.dumps(_findings()))])
    async with tavily_web() as (search, read):
        brief = await run_research(_ticket(), model, search, read, web_provider="tavily")
    assert received == [{"query": "exact identifier retrieval technical tables"}, {"urls": [URL]}]
    assert brief.web_provider == "tavily"
    assert brief.sources[0].title == "Identifiers"
    assert brief.findings[0].evidence[0].excerpt == excerpt
