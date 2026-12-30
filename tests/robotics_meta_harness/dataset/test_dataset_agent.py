# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import shutil
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration
from langchain_core.outputs import ChatResult

from robotics_meta_harness.common.storage import BoundaryError
from robotics_meta_harness.common.storage import digest
from robotics_meta_harness.dataset.agent import DatasetAgent
from robotics_meta_harness.dataset.corpus import Corpus
from robotics_meta_harness.dataset.corpus import Draft
from robotics_meta_harness.dataset.corpus import Review
from robotics_meta_harness.dataset.corpus import encode
from robotics_meta_harness.dataset.manifest import validate_published_benchmark
from robotics_meta_harness.dataset.publish import publish
from robotics_meta_harness.evaluation.cases import load_cases


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    with closing(sqlite3.connect(root / "catalog.sqlite3")) as db, db:
        db.execute("CREATE TABLE index_status(document_id, status)")
        db.execute("CREATE TABLE items(id, document_id, kind, text, occurrences)")
        for key in ("a", "b"):
            db.execute("INSERT INTO index_status VALUES (?, 'ready')", (key,))
            db.execute("INSERT INTO items VALUES (?, ?, 'text', ?, '[]')", (key, key, f"manual {key}"))
    (root / "documents.json").write_bytes(encode({"a": {"category": "repair"}, "b": {"category": "safety"}}))
    return root


def draft(key):
    return Draft(
        question=f"Which manual {key}?",
        reference_answer=f"manual {key}",
        capability="lookup",
        family=f"topic {key}",
        quotes={key: f"manual {key}"},
    )


def verdict(passed=True):
    return Review(answerable=True, grounded=passed, complete=True, unambiguous=True, realistic=True, feedback="check")


class ScriptedModel(BaseChatModel):
    replies: list[AIMessage]
    requests: list = []

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.requests.append(messages)
        return ChatResult(generations=[ChatGeneration(message=self.replies.pop(0))])


def call(name, **args):
    return AIMessage(content="", tool_calls=[{"id": f"tool-{name}", "name": name, "args": args}])


class Search:
    async def search(self, *_args, **_kwargs):
        # Tool result text is never trusted over the frozen catalog.
        return json.dumps({"chunks": [{"id": "a", "text": "fake"}]})


def build(corpus, bank, author, reviewer):
    config = SimpleNamespace(
        corpus_snapshot=str(corpus), max_candidates=None, task_timeout_seconds=None, search_top_k=8, recursion_limit=100
    )
    return DatasetAgent(author, reviewer, Search(), config, output_directory=bank, checkpointer=None)


async def test_real_deep_agents_graph_reads_skill_retrieves_revises_and_persists(corpus, tmp_path):
    bank = tmp_path / "bank"
    bank.mkdir()
    author = ScriptedModel(
        replies=[
            call("read_file", file_path="/skills/manual-grounding/SKILL.md"),
            call("browse_library"),
            call("search_evidence", query="manual"),
            call("submit_case", draft=draft("a").model_dump()),
            call("submit_case", draft=draft("a").model_dump()),
            AIMessage(content="Done"),
        ]
    )
    reviewer = ScriptedModel(
        replies=[call("Review", **verdict(False).model_dump()), call("Review", **verdict().model_dump())]
    )
    result = await build(corpus, bank, author, reviewer).run("private author task")
    assert result["generated_candidates"] == 1
    assert len(reviewer.requests) == 2
    assert "private author task" not in str(reviewer.requests)
    assert "manual-grounding" in str(author.requests[0])
    assert "Never infer a missing header" in str(author.requests[1])
    assert "revise_or_discard" in str(author.requests[-1])
    (path,) = bank.glob("*.json")
    assert path.stem == digest(path.read_bytes()) and path.stat().st_mode & 0o777 == 0o600
    assert json.loads(path.read_bytes())["evidence"]["a"]["category"] == "repair"


async def test_unseen_and_fabricated_evidence_blocked_before_review(corpus, tmp_path):
    agent = build(corpus, tmp_path, None, None)
    agent.corpus = Corpus(str(corpus))
    tools = {item.name: item for item in agent.tools()}
    submit = tools["submit_case"]
    assert (await submit.ainvoke({"draft": draft("a").model_dump()}))["status"] == "read_evidence_and_quote_exactly"
    await tools["search_evidence"].ainvoke({"query": "manual"})
    fake = {**draft("a").model_dump(), "quotes": {"a": "fake"}}
    assert (await submit.ainvoke({"draft": fake}))["status"] == "read_evidence_and_quote_exactly"
    assert not list(tmp_path.glob("*.json"))
    assert (await tools["coverage"].ainvoke({}))["cases"] == {"repair": 0, "safety": 0}


def test_publish_reproducible_host_approved_cases_and_block_overwrite(corpus, tmp_path):
    frozen = Corpus(str(corpus))
    plan = {}
    for key, split in [("a", "development"), ("b", "holdout")]:
        raw = encode(frozen.record(draft(key), verdict()))
        (tmp_path / f"{digest(raw)}.json").write_bytes(raw)
        plan[split] = [digest(raw)]
    for version in ["v1", "repeat"]:
        publish(frozen, tmp_path, plan, tmp_path / version)
        for split in plan:
            cases, identity = load_cases(str(tmp_path / version / f"{split}.json"))
            assert len(cases) == 1
            manifest = json.loads((tmp_path / version / "manifest.json").read_bytes())
            assert identity == manifest["split_digests"][split]
            assert set(manifest) == {"schema_version", "corpus_digest", "split_digests", "approved_records"}
            assert len(manifest["approved_records"]) == 2
    assert (tmp_path / "v1/manifest.json").read_bytes() == (tmp_path / "repeat/manifest.json").read_bytes()
    with pytest.raises(FileExistsError):
        publish(frozen, tmp_path, plan, tmp_path / "v1")
    (tmp_path / f"{plan['holdout'][0]}.json").write_bytes(b"{}")
    with pytest.raises(BoundaryError, match="changed"):
        publish(frozen, tmp_path, plan, tmp_path / "bad")


def test_published_manifest_validation_reuses_publisher_fingerprints_and_fails_closed(corpus, tmp_path):
    frozen = Corpus(str(corpus))
    plan = {}
    for key, split in [("a", "development"), ("b", "holdout")]:
        raw = encode(frozen.record(draft(key), verdict()))
        (tmp_path / f"{digest(raw)}.json").write_bytes(raw)
        plan[split] = [digest(raw)]
    approved = tmp_path / "approved"
    publish(frozen, tmp_path, plan, approved)
    validated = validate_published_benchmark(approved / "manifest.json", corpus=corpus)
    assert validated["split_digests"]["development"] == load_cases(str(approved / "development.json"))[1]
    assert validated["split_digests"]["holdout"] == load_cases(str(approved / "holdout.json"))[1]
    assert validated["corpus_digest"] == frozen.identity
    assert validated["manifest_digest"]

    shutil.copytree(approved, tmp_path / "missing-approval")
    manifest_path = tmp_path / "missing-approval/manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest.pop("approved_records")
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(BoundaryError, match="missing approved records"):
        validate_published_benchmark(manifest_path, corpus=corpus)

    shutil.copytree(approved, tmp_path / "mismatched-approval")
    manifest_path = tmp_path / "mismatched-approval/manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["approved_records"].pop(next(iter(manifest["approved_records"])))
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(BoundaryError, match="approval metadata does not match cases"):
        validate_published_benchmark(manifest_path, corpus=corpus)

    shutil.copytree(approved, tmp_path / "tampered-development")
    path = tmp_path / "tampered-development/development.json"
    path.write_bytes(path.read_bytes().replace(b"manual a", b"changed"))
    with pytest.raises(BoundaryError, match="development digest mismatch"):
        validate_published_benchmark(tmp_path / "tampered-development/manifest.json", corpus=corpus)

    shutil.copytree(approved, tmp_path / "tampered-holdout")
    path = tmp_path / "tampered-holdout/holdout.json"
    path.write_bytes(path.read_bytes().replace(b"manual b", b"changed"))
    with pytest.raises(BoundaryError, match="holdout digest mismatch"):
        validate_published_benchmark(tmp_path / "tampered-holdout/manifest.json", corpus=corpus)

    shutil.copytree(approved, tmp_path / "tampered-manifest")
    manifest_path = tmp_path / "tampered-manifest/manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["split_digests"]["development"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(BoundaryError, match="development digest mismatch"):
        validate_published_benchmark(manifest_path, corpus=corpus)

    shutil.copytree(approved, tmp_path / "missing-manifest")
    (tmp_path / "missing-manifest/manifest.json").unlink()
    with pytest.raises(BoundaryError, match="missing manifest.json"):
        validate_published_benchmark(tmp_path / "missing-manifest/manifest.json", corpus=corpus)

    changed_corpus = tmp_path / "changed-corpus"
    shutil.copytree(corpus, changed_corpus)
    with sqlite3.connect(changed_corpus / "catalog.sqlite3") as database:
        database.execute("UPDATE items SET text='changed' WHERE id='a'")
    with pytest.raises(BoundaryError, match="corpus digest mismatch"):
        validate_published_benchmark(approved / "manifest.json", corpus=changed_corpus)


@pytest.mark.parametrize("same_doc", [True, False])
def test_publish_rejects_shared_document_or_family(corpus, tmp_path, same_doc):
    frozen = Corpus(str(corpus))
    first = draft("a")
    second = draft("b")
    if same_doc:
        second.quotes = first.quotes
    else:
        second.family = first.family.upper()
    plan = {}
    for item, split in [(first, "development"), (second, "holdout")]:
        data = encode(frozen.record(item, verdict()))
        (tmp_path / f"{digest(data)}.json").write_bytes(data)
        plan[split] = [digest(data)]
    with pytest.raises(BoundaryError, match="split leakage"):
        publish(frozen, tmp_path, plan, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
