# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""QA Builder adapter over the shared generic AgentLoop."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from robotics_meta_harness.harness.agent_loop import AgentLoop
from robotics_meta_harness.harness.contracts import DefaultToolResultProcessor
from robotics_meta_harness.harness.contracts import HarnessComponents
from robotics_meta_harness.harness.contracts import StaticToolRegistry

from .artifacts import write_dataset
from .contracts import QASample


class QABuilderResultProcessor(DefaultToolResultProcessor):
    """Keep observed chunks and accepted QA candidates in LangGraph state."""

    def __init__(self, max_candidates: int = 10):
        self.max_candidates = max_candidates

    def process(self, name: str, output: str, state: dict[str, Any]) -> str | None:
        try:
            payload = json.loads(output)
        except (TypeError, json.JSONDecodeError):
            return None
        chunks = payload.get("chunks") if isinstance(payload, dict) else None
        observed = state.setdefault("observed_chunks", {})
        if isinstance(chunks, list):
            for chunk in chunks:
                if isinstance(chunk, dict) and isinstance(chunk.get("id"), str):
                    observed[chunk["id"]] = chunk
        return None

    def parse_answer(self, content: Any, state: dict[str, Any]) -> dict[str, Any] | str:
        raw_samples = parse_samples(content) if isinstance(content, str) else []
        if not raw_samples:
            return "invalid_answer"
        observed = state.get("observed_chunks", {})
        questions = state.setdefault("qa_questions", [])
        accepted = []
        for sample in raw_samples:
            try:
                row = self._accept(sample, observed, questions)
            except (KeyError, TypeError, ValueError):
                continue
            questions.append(row)
            accepted.append(
                {
                    "qid": row["qid"],
                    "question": row["question"],
                    "answer": row["answer"],
                    "evidence_chunk_ids": row["evidence_chunk_ids"],
                }
            )
        return {"samples": accepted}

    def _accept(self, sample: Any, observed: dict[str, Any], questions: list[dict[str, Any]]) -> dict[str, Any]:
        if not isinstance(sample, dict):
            raise TypeError("sample must be an object")
        question = str(sample["question"]).strip()
        answer = str(sample["answer"]).strip()
        evidence_chunk_ids = list(
            dict.fromkeys(
                item.strip() for item in sample["evidence_chunk_ids"] if isinstance(item, str) and item.strip()
            )
        )
        if not question or not answer:
            raise ValueError("question and answer must not be blank")
        if not evidence_chunk_ids:
            raise ValueError("at least one evidence chunk ID is required")
        missing = sorted(set(evidence_chunk_ids) - observed.keys())
        if missing:
            raise ValueError(f"evidence chunk IDs were not returned during this run: {', '.join(missing)}")
        normalized = re.sub(r"\s+", " ", question).casefold()
        if any(item.get("_normalized_question") == normalized for item in questions):
            raise ValueError("an equivalent question was already submitted")
        if len(questions) >= self.max_candidates:
            raise ValueError(f"the configured candidate limit ({self.max_candidates}) has been reached")
        sample_model = QASample(
            qid=f"qa-{len(questions) + 1:06d}",
            question=question,
            answer=answer,
        )
        return {
            **sample_model.model_dump(),
            "evidence_chunk_ids": evidence_chunk_ids,
            "_normalized_question": normalized,
        }


class QABuilderRunner(AgentLoop):
    """Run registered chunk tools and persist candidates stored in graph state."""

    def __init__(
        self,
        model: Any,
        tools: list[Any],
        prompt: str,
        *,
        components: HarnessComponents,
        max_candidates: int = 10,
        output_directory: str | Path | None = None,
        **kwargs: Any,
    ):
        # Dataset creation uses a per-run candidate cap; retrieval/navigation calls do not consume it.
        components = HarnessComponents(
            **{
                **components.__dict__,
                "tool_registry": StaticToolRegistry(
                    tuple(components.tool_registry.tools()),
                    classes={item.name: "tool" for item in components.tool_registry.tools()},
                    budgeted_names=frozenset(),
                ),
                "tool_result_processor": QABuilderResultProcessor(max_candidates=max_candidates),
            }
        )
        self.max_candidates = max_candidates
        self.output_directory = Path(output_directory).expanduser() if output_directory is not None else None
        super().__init__(model, tools, prompt, components=components, **kwargs)

    async def run(self, question: str, *, session_id: str | None = None) -> dict[str, Any]:
        result = await super().run(question, session_id=session_id)
        domain_state = result.get("domain_state", {})
        questions = domain_state.get("qa_questions", []) if isinstance(domain_state, dict) else []
        if not isinstance(questions, list):
            questions = []
        if result.get("status") == "completed" and self.output_directory is not None:
            write_dataset(self.output_directory, questions)
        result["generated_candidates"] = len(questions)
        return result


def parse_samples(content: str) -> list[dict[str, object]]:
    """Decode the model's structured candidate response."""
    try:
        payload = json.loads(content)
    except (TypeError, json.JSONDecodeError):
        return []
    if not isinstance(payload, dict) or not isinstance(payload.get("samples"), list):
        return []
    return [sample for sample in payload["samples"] if isinstance(sample, dict)]
