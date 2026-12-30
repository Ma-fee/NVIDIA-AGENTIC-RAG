# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Session-local Deep Agents author and context-isolated evidence reviewer."""

import asyncio
import json
from collections import Counter
from pathlib import Path
from typing import Literal

from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from deepagents.backends.utils import create_file_data
from langchain.agents.middleware import AgentMiddleware
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool

from robotics_meta_harness.common.prompts import load_prompt
from robotics_meta_harness.common.storage import BoundaryError
from robotics_meta_harness.common.storage import digest
from robotics_meta_harness.common.storage import write_new
from robotics_meta_harness.evaluation.cases import normalize_question

from .corpus import Corpus
from .corpus import Draft
from .corpus import Review
from .corpus import encode

ROOT = Path(__file__).parent


def skills() -> dict:
    return {
        f"/skills/{path.parent.name}/SKILL.md": create_file_data(path.read_text())
        for path in sorted((ROOT / "skills").glob("*/SKILL.md"))
    }


class RecoverDatasetTools(AgentMiddleware):
    """Let the agent recover from tool errors without returning exception payloads."""

    async def awrap_tool_call(self, request, handler):
        try:
            return await handler(request)
        except (BoundaryError, OSError):
            raise  # Corpus/storage failures are not a reason to relax review.
        except Exception:  # noqa: BLE001 - provider/tool messages can contain private inputs
            return ToolMessage(
                content="Tool failed. Check its inputs or use another approach; no case was approved by this call.",
                status="error",
                tool_call_id=request.tool_call["id"],
            )


def research_tools(corpus, client, observed: dict, top_k: int):
    @tool
    def browse_library(category: str | None = None) -> dict:
        """Get category counts, or pass one exact category to inspect its manuals and document IDs."""
        if category is None:
            return dict(Counter(item["category"] for item in corpus.documents.values()))
        return {key: item for key, item in corpus.documents.items() if item["category"] == category}

    @tool
    async def list_sections(document_id: str) -> str:
        """Find section IDs and page ranges in a manual. Navigation metadata is not evidence."""
        if document_id not in corpus.documents:
            return "Unknown document. Inspect browse_library first."
        return await client.list_sections(document_id)

    async def ground(raw: str):
        if raw.startswith("Error:"):
            return raw
        payload = json.loads(raw)
        evidence = await asyncio.to_thread(corpus.evidence, [item["id"] for item in payload["chunks"]])
        observed.update(evidence)
        return {"evidence": evidence, "has_more": payload.get("has_more")}

    @tool
    async def search_evidence(
        query: str,
        document_id: str | None = None,
        section_id: str | None = None,
        ranking: Literal["hybrid", "bm25", "dense"] = "hybrid",
        exclude_seen: bool = False,
    ):
        """Find text/table evidence across manuals or within a scope. BM25 works without embeddings."""
        return await ground(
            await client.search(
                query,
                top_k,
                document_id,
                section_id,
                ranking=ranking,
                exclude_chunk_ids=list(observed)[-1000:] if exclude_seen else None,
            )
        )

    @tool
    async def read_section(document_id: str, section_id: str, offset: int = 0, limit: int = 8):
        """Read ordered, paginated section evidence; look for qualifications, units and adjacent warnings."""
        return await ground(await client.read_section(document_id, section_id, offset, limit))

    return [browse_library, list_sections, search_evidence, read_section]


class DatasetAgent:
    def __init__(self, model, reviewer, client, config, *, output_directory, checkpointer):
        self.model, self.reviewer, self.client = model, reviewer, client
        self.config, self.checkpointer = config, checkpointer
        self.bank = output_directory
        self.observed = {}
        self.accepted = {}
        self.lock = asyncio.Lock()

    async def review(self, draft: Draft) -> Review:
        # No author messages, working files, bank, submission tool or shared checkpoint.
        reviewer = create_deep_agent(
            model=self.reviewer,
            tools=research_tools(self.corpus, self.client, {}, self.config.search_top_k),
            system_prompt=load_prompt(ROOT / "prompts", "review"),
            middleware=[RecoverDatasetTools()],
            response_format=ToolStrategy(Review),
            backend=StateBackend(),
            name="dataset_reviewer",
        )
        packet = {"proposal": draft.model_dump(), "evidence": self.corpus.evidence(draft.quotes)}
        result = await reviewer.ainvoke(
            {"messages": [{"role": "user", "content": json.dumps(packet, ensure_ascii=False)}]},
            config={"recursion_limit": self.config.recursion_limit},
        )
        return Review.model_validate(result["structured_response"])

    def tools(self):
        @tool
        def coverage() -> dict:
            """Inspect category coverage, capabilities and questions already in this bank."""
            rows = list(self.accepted.values())
            categories = Counter(doc["category"] for doc in self.corpus.documents.values())
            covered = Counter(
                category for row in rows for category in {e["category"] for e in row["evidence"].values()}
            )
            return {
                "documents": dict(categories),
                "cases": {key: covered[key] for key in categories},
                "capabilities": dict(Counter(row["case"]["group"] for row in rows)),
                "questions": [row["case"]["question"] for row in rows],
            }

        @tool
        async def submit_case(draft: Draft) -> dict:
            """Submit one proposal with exact observed quotes for independent review. Revise on feedback."""
            async with self.lock:
                key = normalize_question(draft.question)
                if key in self.accepted:
                    return {"status": "duplicate"}
                if self.config.max_candidates is not None and len(self.accepted) >= self.config.max_candidates:
                    return {"status": "requested_size_reached"}
                for source, quote in draft.quotes.items():
                    if source not in self.observed or quote not in self.observed[source]["text"]:
                        return {"status": "read_evidence_and_quote_exactly"}
                review = await self.review(draft)
                if not review.passed:
                    return {"status": "revise_or_discard", "review": review.model_dump()}
                row = self.corpus.record(draft, review)
                data = encode(row)
                record_id = digest(data)
                write_new(self.bank / f"{record_id}.json", data)
                self.accepted[key] = row
                return {"status": "pending_review", "record_id": record_id}

        return [
            *research_tools(self.corpus, self.client, self.observed, self.config.search_top_k),
            coverage,
            submit_case,
        ]

    async def run(self, question, *, session_id=None):
        self.corpus = await asyncio.to_thread(Corpus, self.config.corpus_snapshot)
        for path in self.bank.glob("*.json"):
            if path.is_symlink() or not path.is_file():
                raise BoundaryError("invalid bank entry")
            data = path.read_bytes()
            row = json.loads(data)
            if digest(data) != path.stem or row["corpus_digest"] != self.corpus.identity:
                raise BoundaryError("bank or corpus changed; use a new session")
            self.accepted[normalize_question(row["case"]["question"])] = row
        before = len(self.accepted)
        agent = create_deep_agent(
            model=self.model,
            tools=self.tools(),
            backend=StateBackend(),
            skills=["/skills/"],
            system_prompt=load_prompt(ROOT / "prompts", "author"),
            middleware=[RecoverDatasetTools()],
            checkpointer=self.checkpointer,
            name="domain_dataset_author",
        )
        config = {"recursion_limit": self.config.recursion_limit}
        if session_id:
            thread = digest(encode([session_id, str(self.bank), self.corpus.identity]))
            config["configurable"] = {"thread_id": thread}
        task = {"task": question, "bank_size_limit": self.config.max_candidates}
        async with asyncio.timeout(self.config.task_timeout_seconds):
            await agent.ainvoke(
                {"messages": [{"role": "user", "content": json.dumps(task, ensure_ascii=False)}], "files": skills()},
                config=config,
            )
        return {
            "status": "pending_review" if self.accepted else "no_verified_cases",
            "generated_candidates": len(self.accepted) - before,
            "bank_size": len(self.accepted),
            "corpus_digest": self.corpus.identity,
            "bank": str(self.bank),
        }
