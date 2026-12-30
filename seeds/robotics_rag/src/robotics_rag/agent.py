# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transparent async tool-calling RAG agent loop and strict output contract validator."""

import json
import time
from dataclasses import dataclass
from typing import Any

import httpx

from .config import TargetSettings
from .prompts import SYSTEM_PROMPT
from .retriever import CorpusRetriever
from .tools import EVIDENCE_TOOLS
from .tools import TOOL_SCHEMAS
from .tools import dispatch_tool

ALLOWED_STATUSES = frozenset({"answered", "insufficient_evidence"})
MAX_CITATIONS = 20
MAX_CITATION_ID_LENGTH = 256
MAX_ANSWER_LENGTH = 30000
MAX_TRACE_EVENTS = 64


@dataclass(frozen=True)
class Answer:
    status: str
    answer: str
    citations: list[str]


def _extract_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = "\n".join(lines[1:-1]).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("expected a JSON object")


def parse_answer(content: str) -> Answer:
    payload = _extract_json_object(content)
    status = payload.get("status")
    if status is None and "citations" in payload and "answer" in payload:
        status = "answered" if payload.get("citations") else "insufficient_evidence"
    if not isinstance(status, str) or status not in ALLOWED_STATUSES:
        raise ValueError("status must be 'answered' or 'insufficient_evidence'")
    answer_text = payload.get("answer")
    if not isinstance(answer_text, str) or not 0 < len(answer_text.strip()) <= MAX_ANSWER_LENGTH:
        raise ValueError("answer must be a non-empty string within length limits")
    citations = payload.get("citations")
    if not isinstance(citations, list) or len(citations) > MAX_CITATIONS:
        raise ValueError("citations must be a list of at most 20 unique chunk IDs")
    if any(not isinstance(cid, str) or not cid.strip() or len(cid) > MAX_CITATION_ID_LENGTH for cid in citations):
        raise ValueError("each citation must be a bounded non-empty string")
    if len(set(citations)) != len(citations):
        raise ValueError("citations must be unique")
    if status == "answered" and not citations:
        raise ValueError("answered status requires at least one supporting citation")
    return Answer(status=status, answer=answer_text.strip(), citations=list(citations))


class RAGAgent:
    """Zero-ceremony OpenAI-compatible tool-calling loop over an in-process CorpusRetriever."""

    def __init__(
        self,
        settings: TargetSettings,
        retriever: CorpusRetriever,
        *,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.settings = settings
        self.retriever = retriever
        self.http_transport = http_transport

    async def _chat(self, client: httpx.AsyncClient, messages: list[dict[str, Any]]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        resp = await client.post(
            f"{self.settings.base_url}/chat/completions",
            headers=headers,
            json={
                "model": self.settings.model,
                "messages": messages,
                "tools": TOOL_SCHEMAS,
            },
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]

    async def run(self, question: str) -> dict[str, Any]:
        started = time.monotonic()
        observed: set[str] = set()
        trace: list[dict[str, str]] = []
        model_calls = 0
        retrieval_calls = 0
        correction_used = False

        if not isinstance(question, str) or not question.strip() or len(question) > 10000:
            return self._outcome(question, None, "invalid_input", trace, observed, 0, 0, started)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question.strip()},
        ]
        headers_timeout = httpx.Timeout(self.settings.request_timeout)
        try:
            async with httpx.AsyncClient(
                timeout=headers_timeout,
                trust_env=False,
                follow_redirects=False,
                transport=self.http_transport,
            ) as client:
                for _step in range(self.settings.max_steps):
                    model_calls += 1
                    assistant_msg = await self._chat(client, messages)
                    tool_calls = assistant_msg.get("tool_calls") or []
                    if tool_calls:
                        messages.append(
                            {
                                "role": "assistant",
                                "content": assistant_msg.get("content") or "",
                                "tool_calls": tool_calls,
                            }
                        )
                        for call in tool_calls:
                            fn = call.get("function") or {}
                            name = str(fn.get("name") or "unavailable")
                            event = {"type": "tool", "name": name, "status": "error"}
                            trace.append(event)
                            try:
                                args = json.loads(fn.get("arguments") or "{}")
                                if not isinstance(args, dict):
                                    raise ValueError("tool arguments must be an object")
                                content, new_ids = await dispatch_tool(self.retriever, self.settings, name, args)
                                if name in EVIDENCE_TOOLS or name == "list_sections":
                                    retrieval_calls += 1
                                observed.update(new_ids)
                                event["status"] = "ok"
                            except Exception as exc:  # noqa: BLE001
                                content = f"Error: {type(exc).__name__}"
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": call.get("id", name),
                                    "content": content,
                                }
                            )
                        continue

                    raw_content = str(assistant_msg.get("content") or "")
                    try:
                        parsed = parse_answer(raw_content)
                        unobserved = set(parsed.citations) - observed
                        if unobserved:
                            if not correction_used:
                                correction_used = True
                                messages.append({"role": "assistant", "content": raw_content})
                                messages.append(
                                    {
                                        "role": "user",
                                        "content": (
                                            f"Citations {sorted(unobserved)} were not returned by retrieval tools. "
                                            "Cite only observed chunk IDs or retrieve supporting chunks first."
                                        ),
                                    }
                                )
                                continue
                            return self._outcome(
                                question,
                                None,
                                "unobserved_citation",
                                trace,
                                observed,
                                model_calls,
                                retrieval_calls,
                                started,
                            )
                        return self._outcome(
                            question, parsed, "submitted", trace, observed, model_calls, retrieval_calls, started
                        )
                    except ValueError as exc:
                        if not correction_used:
                            correction_used = True
                            messages.append({"role": "assistant", "content": raw_content})
                            messages.append(
                                {
                                    "role": "user",
                                    "content": (
                                        f"Invalid JSON answer format ({exc}). Return ONLY valid JSON with "
                                        'keys "status", "answer", and "citations".'
                                    ),
                                }
                            )
                            continue
                        return self._outcome(
                            question, None, "invalid_answer", trace, observed, model_calls, retrieval_calls, started
                        )
        except httpx.TimeoutException:
            return self._outcome(question, None, "timeout", trace, observed, model_calls, retrieval_calls, started)
        except Exception:  # noqa: BLE001
            return self._outcome(
                question, None, "runtime_error", trace, observed, model_calls, retrieval_calls, started
            )

        return self._outcome(question, None, "recursion_limit", trace, observed, model_calls, retrieval_calls, started)

    @staticmethod
    def _outcome(
        question: str,
        answer: Answer | None,
        reason: str,
        trace: list[dict[str, str]],
        observed: set[str],
        model_calls: int,
        retrieval_calls: int,
        started: float,
    ) -> dict[str, Any]:
        return {
            "status": answer.status if answer else "error",
            "question": question,
            "answer": answer.answer if answer else "",
            "citations": answer.citations if answer else [],
            "termination_reason": reason,
            "trace": trace[:MAX_TRACE_EVENTS],
            "observed_chunk_ids": sorted(observed),
            "tool_calls": len(trace),
            "retrieval_calls": retrieval_calls,
            "model_calls": model_calls,
            "elapsed_seconds": round(time.monotonic() - started, 6),
        }
