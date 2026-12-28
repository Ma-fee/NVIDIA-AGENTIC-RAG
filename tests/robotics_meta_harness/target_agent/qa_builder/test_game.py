import json

import pytest

from robotics_meta_harness.target_agent.qa_builder.game import AdversarialQAGame


class FakeAgent:
    def __init__(self, results):
        self.results = iter(results)
        self.requests = []

    async def run(self, request, *, session_id=None):
        parsed = json.loads(request) if isinstance(request, str) and request.startswith("{") else request
        self.requests.append((parsed, session_id))
        return next(self.results)


@pytest.mark.asyncio
async def test_game_accepts_only_cited_builder_reference(tmp_path):
    builder = FakeAgent(
        [
            {
                "status": "completed",
                "result": {
                    "question": "What is the maintenance interval?",
                    "expected_answerability": True,
                    "reference_chunk_ids": ["chunk-1"],
                    "challenge": "Require a table value and its unit.",
                },
            },
            {
                "status": "completed",
                "result": {"accepted": True, "reason": "The answer is supported.", "needs_follow_up": False},
            },
        ]
    )
    retrieval = FakeAgent(
        [
            {
                "status": "answered",
                "answer": "Every 12 months.",
                "citations": ["chunk-1"],
                "observed_chunk_ids": ["chunk-1", "chunk-2"],
                "retrieval_calls": 1,
                "model_calls": 2,
            }
        ]
    )

    result = await AdversarialQAGame(builder, retrieval, output_directory=tmp_path, max_rounds=1, target_samples=1).run(
        "robot maintenance"
    )

    assert result.status == "target_reached"
    assert result.accepted_samples[0]["evidence_chunk_ids"] == ["chunk-1"]
    assert (tmp_path / "qrels.txt").read_text() == "qa-000001 Q0 chunk-1 1\n"
    assert builder.requests[0][0]["mode"] == "challenge"
    assert builder.requests[1][0]["mode"] == "judge"
    assert "text" not in json.dumps(builder.requests[1][0])


@pytest.mark.asyncio
async def test_game_rejects_fabricated_or_uncited_references(tmp_path):
    builder = FakeAgent(
        [
            {
                "status": "completed",
                "result": {
                    "question": "Which value is specified?",
                    "reference_chunk_ids": ["chunk-1"],
                    "challenge": "Find the value.",
                },
            },
            {
                "status": "completed",
                "result": {"accepted": True, "reason": "Looks plausible.", "needs_follow_up": False},
            },
        ]
    )
    retrieval = FakeAgent(
        [
            {
                "status": "answered",
                "answer": "A value.",
                "citations": ["chunk-not-observed"],
                "observed_chunk_ids": ["chunk-1"],
                "retrieval_calls": 1,
                "model_calls": 2,
            }
        ]
    )

    result = await AdversarialQAGame(builder, retrieval, output_directory=tmp_path, max_rounds=1, target_samples=1).run(
        "robot specifications"
    )

    assert result.status == "review_incomplete"
    assert result.accepted_samples == []
    assert (tmp_path / "qrels.txt").read_text() == ""
    [failure] = json.loads((tmp_path / "rejected_questions.json").read_text())
    assert failure == {
        "round": 1,
        "question": "Which value is specified?",
        "reference_chunk_ids": ["chunk-1"],
        "reason": "unobserved_citation",
    }
    with pytest.raises(FileExistsError):
        from robotics_meta_harness.target_agent.qa_builder.artifacts import write_dataset

        write_dataset(tmp_path, [], [])


@pytest.mark.parametrize("follow_ups", [0, 1])
async def test_follow_up_context_only_reaches_builder(follow_ups):
    challenge = {
        "status": "completed",
        "result": {
            "question": "Which value is specified?",
            "reference_chunk_ids": ["chunk-1"],
            "challenge": "Find the value.",
        },
    }
    judge = {
        "status": "completed",
        "result": {
            "accepted": False,
            "reason": "The prior answer did not cite evidence.",
            "needs_follow_up": True,
        },
    }
    builder = FakeAgent([challenge, judge, challenge, judge])
    qa = FakeAgent([{"status": "insufficient_evidence"}] * 2)
    await AdversarialQAGame(builder, qa, max_rounds=2, max_follow_ups=follow_ups).run("test topic")
    feedback = builder.requests[2][0]["follow_up"]
    if follow_ups:
        assert feedback["reason"] == "not_answered"
        assert feedback["judge_feedback"] == judge["result"]["reason"]
    else:
        assert feedback is None
    assert qa.requests == [(challenge["result"]["question"], None)] * 2
