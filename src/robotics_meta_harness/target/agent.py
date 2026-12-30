# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deep Agents composition and the Robotics QA evidence/output contract."""

import asyncio
import json
import time
from hashlib import sha256

from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from deepagents.middleware.filesystem import FilesystemMiddleware
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage
from langchain_core.messages import ToolMessage
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import model_validator

from robotics_meta_harness.common import decode_json_object
from robotics_meta_harness.common.protocol import MAX_ANSWER_LENGTH
from robotics_meta_harness.common.protocol import MAX_CITATION_ID_LENGTH
from robotics_meta_harness.common.protocol import MAX_CITATIONS
from robotics_meta_harness.common.protocol import MAX_DIAGNOSTIC_EVENTS
from robotics_meta_harness.common.protocol import TargetStatus
from robotics_meta_harness.common.protocol import validate_answer_payload


class Answer(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    status: TargetStatus
    answer: str = Field(min_length=1, max_length=MAX_ANSWER_LENGTH)
    citations: list[str] = Field(max_length=MAX_CITATIONS)

    @model_validator(mode="after")
    def validate_citations(self):
        if self.status == "answered" and not self.citations:
            raise ValueError("answered requires at least one citation")
        if any(
            not isinstance(item, str) or not item.strip() or len(item) > MAX_CITATION_ID_LENGTH
            for item in self.citations
        ):
            raise ValueError("citations must be bounded nonempty strings")
        if len(set(self.citations)) != len(self.citations):
            raise ValueError("citations must be nonempty and unique")
        return self


def parse_answer(content) -> Answer:
    payload = decode_json_object(content)
    if payload is None:
        raise ValueError("expected an answer object")
    return Answer.model_validate(validate_answer_payload(payload))


class RetrievalEvidence(AgentMiddleware):
    """Restrict tools and attest evidence for this invocation, not prior checkpoint turns."""

    def __init__(self, tools, evidence_tools):
        self.allowed = frozenset(tool.name for tool in tools)
        self.evidence_tools = frozenset(evidence_tools)
        self.observed = set()
        self.attempts = []
        self.model_calls = 0

    async def awrap_model_call(self, request, handler):
        self.model_calls += 1
        # Deep Agents adds virtual filesystem and delegation by default. Do not bind them.
        return await handler(
            request.override(tools=[tool for tool in request.tools if getattr(tool, "name", None) in self.allowed])
        )

    async def awrap_tool_call(self, request, handler):
        call = request.tool_call
        name = call["name"]
        allowed = name in self.allowed
        event = {"type": "tool", "name": name if allowed else "unavailable", "status": "error"}
        self.attempts.append(event)
        if allowed:
            try:
                result = await handler(request)
                if isinstance(result, ToolMessage) and result.status == "success":
                    if isinstance(result.content, str) and result.content.startswith("Error:"):
                        raise ValueError("retrieval failed")
                    if name in self.evidence_tools:
                        self.record_evidence(result.content)
                    event["status"] = "ok"
                    return result
            except Exception:  # noqa: BLE001 - never echo provider/tool exception payloads
                pass
        return ToolMessage(content="Tool unavailable or failed.", status="error", tool_call_id=call["id"])

    def record_evidence(self, content):
        payload = json.loads(content)
        if not isinstance(payload, dict) or not isinstance(payload.get("chunks"), list):
            raise ValueError("invalid evidence result")
        self.observed.update(
            chunk["id"]
            for chunk in payload["chunks"]
            if isinstance(chunk, dict)
            and isinstance(chunk.get("id"), str)
            and chunk["id"].strip()
            and chunk.get("kind") in {"text", "table"}
            and isinstance(chunk.get("text"), str)
            and chunk["text"].strip()
        )


def build_target_agent(*, model, tools, prompt, middleware, checkpointer):
    """Candidate-owned composition point; no extra runtime or workflow requirements."""
    backend = StateBackend()
    # Keep retrieval results inline: the Target is not allowed to read offloaded files.
    filesystem = FilesystemMiddleware(
        backend=backend,
        tools=["read_file"],
        tool_token_limit_before_evict=None,
        human_message_token_limit_before_evict=None,
    )
    return create_deep_agent(
        model=model,
        tools=tools,
        system_prompt=prompt,
        middleware=[filesystem, *middleware],
        backend=backend,
        checkpointer=checkpointer,
        name="robotics_retrieval_qa",
    )


class RetrievalQARunner:
    def __init__(
        self,
        model,
        tools,
        prompt,
        *,
        evidence_tools,
        context_builder=None,
        timeout_seconds=None,
        recursion_limit=10000,
        checkpointer=None,
    ):
        self.model, self.tools, self.prompt = model, tools, prompt
        self.evidence_tools, self.context_builder = evidence_tools, context_builder
        self.timeout_seconds, self.recursion_limit = timeout_seconds, recursion_limit
        self.checkpointer = checkpointer

    async def run(self, question: str, *, session_id: str | None = None) -> dict:
        started = time.monotonic()
        evidence = RetrievalEvidence(self.tools, self.evidence_tools)
        answer = None
        reason = "invalid_input"
        if isinstance(question, str) and question.strip() and len(question) <= 10000:
            reason = "session_id_required"
            if self.checkpointer is None or session_id:
                agent = build_target_agent(
                    model=self.model,
                    tools=self.tools,
                    prompt=self.prompt,
                    middleware=[evidence],
                    checkpointer=self.checkpointer,
                )
                config = {"recursion_limit": self.recursion_limit}
                if self.checkpointer is not None:
                    identity = json.dumps([self.prompt, sorted(evidence.allowed), session_id])
                    config["configurable"] = {
                        "thread_id": "robotics-qa-deepagents-v1-" + sha256(identity.encode()).hexdigest()
                    }
                context = self.context_builder(question) if self.context_builder else None
                text = f"{question}\n\nRequest context:\n{context}" if context else question
                try:
                    async with asyncio.timeout(self.timeout_seconds):
                        final = await agent.ainvoke({"messages": [{"role": "user", "content": text}]}, config=config)
                except TimeoutError:
                    reason = "timeout"
                except GraphRecursionError:
                    reason = "recursion_limit"
                except Exception:  # noqa: BLE001 - return a fixed category, not private model/graph payloads
                    reason = "runtime_error"
                else:
                    answer, reason = validate_final(final, evidence.observed)
        return {
            "status": answer.status if answer else "error",
            "question": question,
            "answer": answer.answer if answer else "",
            "citations": answer.citations if answer else [],
            "termination_reason": reason,
            "trace": evidence.attempts[:MAX_DIAGNOSTIC_EVENTS],
            "observed_chunk_ids": sorted(evidence.observed),
            "tool_calls": len(evidence.attempts),
            "retrieval_calls": sum(item["name"] in evidence.allowed - {"load_skill"} for item in evidence.attempts),
            "skill_calls": sum(item["name"] == "load_skill" for item in evidence.attempts),
            "model_calls": evidence.model_calls,
            "elapsed_seconds": time.monotonic() - started,
        }


def validate_final(final, observed):
    message = final["messages"][-1]
    if not isinstance(message, AIMessage) or message.tool_calls or message.invalid_tool_calls:
        return None, "invalid_answer"
    try:
        answer = parse_answer(message.content)
    except ValueError:
        return None, "invalid_answer"
    if set(answer.citations) - observed:
        return None, "unobserved_citation"
    return answer, "submitted"
