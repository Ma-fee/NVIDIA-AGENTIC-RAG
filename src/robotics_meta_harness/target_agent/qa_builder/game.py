"""Adversarial interaction between the QA Builder and Retrieval QA agents."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field

from robotics_meta_harness.harness.agent_loop import AgentLoop
from robotics_meta_harness.harness.contracts import DefaultToolResultProcessor
from robotics_meta_harness.harness.contracts import HarnessComponents

from .artifacts import write_dataset


class QuestionChallenge(BaseModel):
    """A Builder question grounded in chunks observed before the challenge."""

    model_config = ConfigDict(extra="forbid", strict=True)

    question: str = Field(min_length=1, max_length=10000)
    expected_answerability: bool = True
    reference_chunk_ids: list[str] = Field(min_length=1, max_length=20)
    challenge: str = Field(min_length=1, max_length=2000)


class ChallengeJudge(BaseModel):
    """Builder's review of one Retrieval QA response."""

    model_config = ConfigDict(extra="forbid", strict=True)

    accepted: bool
    reason: str = Field(min_length=1, max_length=2000)
    needs_follow_up: bool = False


class GameTurn(BaseModel):
    """Sanitized record of one question, answer, and Builder judgment."""

    turn_id: int = Field(ge=1)
    challenge: QuestionChallenge
    retrieval_status: str
    answer: str
    citations: list[str]
    observed_chunk_ids: list[str]
    retrieval_calls: int = Field(ge=0)
    model_calls: int = Field(ge=0)
    judge: ChallengeJudge


class AdversarialGameResult(BaseModel):
    """Reviewable QA samples and all sanitized game turns."""

    status: str
    turns: list[GameTurn]
    accepted_samples: list[dict[str, Any]]
    rejected_attempts: list[str] = Field(default_factory=list, max_length=100)
    rejected_questions: list[dict[str, Any]] = Field(default_factory=list, max_length=100)
    rounds: int = Field(ge=0)


def _normalize_challenge_payload(payload: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(payload)
    nested = normalized.get("challenge")
    if isinstance(nested, dict):
        normalized = {**nested, **{key: value for key, value in normalized.items() if key != "challenge"}}
    if "question" not in normalized and isinstance(normalized.get("query"), str):
        normalized["question"] = normalized["query"]
    references = normalized.get(
        "reference_chunk_ids",
        normalized.get("evidence_chunk_ids", normalized.get("reference_chunk_id")),
    )
    if isinstance(references, str):
        normalized["reference_chunk_ids"] = [references]
    elif isinstance(references, list):
        normalized["reference_chunk_ids"] = [
            item.get("id") if isinstance(item, dict) else item
            for item in references
            if (isinstance(item, str) or isinstance(item, dict) and isinstance(item.get("id"), str))
        ]
    if "challenge" not in normalized:
        normalized["challenge"] = "Answer using the declared supporting evidence."
    if isinstance(normalized.get("expected_answerability"), str):
        normalized["expected_answerability"] = normalized["expected_answerability"].strip().lower() in {
            "true",
            "yes",
            "1",
        }
    return normalized


def _decode_object(content: Any) -> dict[str, Any] | None:
    if not isinstance(content, str):
        return None
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            value = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, dict) else None


class ChallengeResultProcessor(DefaultToolResultProcessor):
    """Validate Builder questions against chunks observed in its own tool loop."""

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
        payload = _decode_object(content)
        if payload is None:
            return "invalid_challenge"
        try:
            challenge = QuestionChallenge.model_validate(_normalize_challenge_payload(payload))
        except (TypeError, ValueError):
            return "invalid_challenge"
        observed = set(state.get("observed_chunks", {}))
        if not set(challenge.reference_chunk_ids) <= observed:
            return "challenge_reference_not_observed"
        return challenge.model_dump(mode="json")


class GameBuilderResultProcessor(ChallengeResultProcessor):
    """Parse either a challenge or a judgment from the same QA Builder Agent."""

    def parse_answer(self, content: Any, state: dict[str, Any]) -> dict[str, Any] | str:
        payload = _decode_object(content)
        if payload is None:
            return "invalid_builder_game_output"
        if isinstance(payload, dict) and (
            ("question" in payload or "query" in payload or isinstance(payload.get("challenge"), dict))
            and (
                "reference_chunk_ids" in payload
                or "evidence_chunk_ids" in payload
                or "reference_chunk_id" in payload
                or isinstance(payload.get("challenge"), dict)
            )
        ):
            return super().parse_answer(content, state)
        try:
            return ChallengeJudge.model_validate(payload).model_dump(mode="json")
        except (TypeError, ValueError):
            return "invalid_challenge_judgment"


def build_game_builder(
    model: Any,
    tools: list[Any],
    prompt: str,
    *,
    components: HarnessComponents | None = None,
    max_tool_calls: int = 8,
    max_model_calls: int = 12,
    timeout_seconds: float = 180,
) -> AgentLoop:
    """Build the single QA Builder loop used for both challenge and judgment turns."""
    base = components or HarnessComponents.defaults(model=model, prompt=prompt, tools=tools)
    game_components = HarnessComponents(
        **{
            **base.__dict__,
            "tool_result_processor": GameBuilderResultProcessor(),
        }
    )
    return AgentLoop(
        model,
        tools,
        prompt,
        components=game_components,
        max_tool_calls=max_tool_calls,
        max_model_calls=max_model_calls,
        timeout_seconds=timeout_seconds,
    )


class AdversarialQAGame:
    """Run a bounded Builder versus Retrieval QA interaction.

    The Builder sees its own retrieved chunks while creating a challenge. Retrieval QA
    receives only the question. During judging, the Builder receives a sanitized answer
    record and the IDs it originally declared, never the full retrieved chunk text.
    """

    def __init__(
        self,
        qa_builder: AgentLoop,
        retrieval_qa: Any,
        *,
        output_directory: str | Path | None = None,
        max_rounds: int = 10,
        target_samples: int = 5,
        max_follow_ups: int = 2,
    ):
        if max_rounds < 1 or target_samples < 1 or max_follow_ups < 0:
            raise ValueError("game limits must be positive, and follow-ups cannot be negative")
        self.qa_builder = qa_builder
        self.retrieval_qa = retrieval_qa
        self.output_directory = output_directory
        self.max_rounds = max_rounds
        self.target_samples = target_samples
        self.max_follow_ups = max_follow_ups

    async def run(self, topic: str, *, session_id: str | None = None) -> AdversarialGameResult:
        turns: list[GameTurn] = []
        accepted: list[dict[str, Any]] = []
        rejected_attempts: list[str] = []
        rejected_questions: list[dict[str, Any]] = []
        follow_ups = 0
        follow_up = None
        for turn_id in range(1, self.max_rounds + 1):
            challenge_result = await self.qa_builder.run(
                self._challenge_request(topic, follow_up),
                session_id=f"{session_id}-challenge-{turn_id}" if session_id else None,
            )
            follow_up = None
            challenge = self._parse_challenge(challenge_result)
            if challenge is None:
                result_payload = challenge_result.get("result")
                result_keys = sorted(result_payload) if isinstance(result_payload, dict) else []
                trace_types = [
                    f"{item.get('type')}:{item.get('error_type', '')}" for item in challenge_result.get("trace", [])
                ]
                rejected_attempts.append(
                    f"round {turn_id}: challenge {challenge_result.get('termination_reason', 'invalid_output')} "
                    f"result_keys={result_keys} trace={trace_types}"
                )
                continue
            response = await self.retrieval_qa.run(challenge.question)
            judge_result = await self.qa_builder.run(
                self._judge_request(challenge, response),
                session_id=f"{session_id}-judge-{turn_id}" if session_id else None,
            )
            judge = self._parse_judge(judge_result)
            if judge is None:
                rejected_attempts.append(
                    f"round {turn_id}: judgment {judge_result.get('termination_reason', 'invalid_output')}"
                )
                rejected_questions.append(
                    {
                        "round": turn_id,
                        "question": challenge.question,
                        "reference_chunk_ids": challenge.reference_chunk_ids,
                        "reason": "invalid_judgment",
                    }
                )
                continue
            turn = GameTurn(
                turn_id=turn_id,
                challenge=challenge,
                retrieval_status=str(response.get("status", "error")),
                answer=str(response.get("answer", "")),
                citations=[item for item in response.get("citations", []) if isinstance(item, str)],
                observed_chunk_ids=[item for item in response.get("observed_chunk_ids", []) if isinstance(item, str)],
                retrieval_calls=int(response.get("retrieval_calls", 0)),
                model_calls=int(response.get("model_calls", 0)),
                judge=judge,
            )
            turns.append(turn)
            observed_ids = set(turn.observed_chunk_ids)
            cited_ids = set(turn.citations)
            reference_ids = sorted(set(challenge.reference_chunk_ids) & observed_ids & cited_ids)
            if turn.retrieval_status != "answered":
                reason = "not_answered"
            elif not cited_ids <= observed_ids:
                reason = "unobserved_citation"
            elif not reference_ids:
                reason = (
                    "reference_not_cited"
                    if set(challenge.reference_chunk_ids) & observed_ids
                    else "reference_not_observed"
                )
            elif not judge.accepted:
                reason = "judge_rejected"
            else:
                reason = None
            if reason is None:
                accepted.append(
                    {
                        "qid": f"qa-{len(accepted) + 1:06d}",
                        "question": challenge.question,
                        "answer": turn.answer,
                        "evidence_chunk_ids": reference_ids,
                    }
                )
            else:
                rejected_questions.append(
                    {
                        "round": turn_id,
                        "question": challenge.question,
                        "reference_chunk_ids": challenge.reference_chunk_ids,
                        "reason": reason,
                    }
                )
                if judge.needs_follow_up and follow_ups < self.max_follow_ups and turn_id < self.max_rounds:
                    follow_ups += 1
                    follow_up = {"question": challenge.question, "reason": reason, "judge_feedback": judge.reason}
            if len(accepted) >= self.target_samples:
                break
        if self.output_directory is not None:
            write_dataset(Path(self.output_directory), accepted, rejected_questions)
        return AdversarialGameResult(
            status="target_reached" if len(accepted) >= self.target_samples else "review_incomplete",
            turns=turns,
            accepted_samples=accepted,
            rejected_attempts=rejected_attempts,
            rejected_questions=rejected_questions,
            rounds=len(turns) + len(rejected_attempts),
        )

    @staticmethod
    def _challenge_request(topic: str, follow_up: dict[str, str] | None) -> str:
        return json.dumps(
            {
                "mode": "challenge",
                "topic": topic,
                "follow_up": follow_up,
                "instructions": (
                    "Search the curated document store first. Produce one difficult but answerable question. "
                    "Declare the chunk IDs that should support the answer before Retrieval QA sees the question. "
                    "When follow_up is present, revise the previous question in light of the failure without "
                    "giving away its answer. Do not copy chunk text into the JSON response."
                ),
            },
            ensure_ascii=False,
        )

    @staticmethod
    def _judge_request(challenge: QuestionChallenge, response: dict[str, Any]) -> str:
        sanitized = {
            "mode": "judge",
            "challenge": challenge.model_dump(mode="json"),
            "retrieval_response": {
                "status": response.get("status"),
                "answer": str(response.get("answer", ""))[:30000],
                "citations": response.get("citations", []),
                "observed_chunk_ids": response.get("observed_chunk_ids", []),
                "tool_calls": response.get("tool_calls", 0),
                "model_calls": response.get("model_calls", 0),
            },
            "instructions": (
                "Accept only if the answer addresses the question, citations are present and belong to observed "
                "chunks, and the declared reference chunks support the interaction. Reject unsupported or fabricated "
                "answers. Return only the judgment JSON."
            ),
        }
        return json.dumps(sanitized, ensure_ascii=False)

    @staticmethod
    def _parse_challenge(result: dict[str, Any]) -> QuestionChallenge | None:
        if result.get("status") != "completed":
            return None
        payload = result.get("result", {})
        if not payload and isinstance(result.get("output"), str):
            try:
                payload = json.loads(result["output"])
            except json.JSONDecodeError:
                return None
        try:
            return QuestionChallenge.model_validate(payload)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _parse_judge(result: dict[str, Any]) -> ChallengeJudge | None:
        if result.get("status") != "completed":
            return None
        payload = result.get("result", {})
        if not payload and isinstance(result.get("output"), str):
            try:
                payload = json.loads(result["output"])
            except json.JSONDecodeError:
                return None
        try:
            return ChallengeJudge.model_validate(payload)
        except (TypeError, ValueError):
            return None


__all__ = [
    "AdversarialGameResult",
    "AdversarialQAGame",
    "ChallengeJudge",
    "ChallengeResultProcessor",
    "build_game_builder",
    "GameTurn",
    "GameBuilderResultProcessor",
    "QuestionChallenge",
]
