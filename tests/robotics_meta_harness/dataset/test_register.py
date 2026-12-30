# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise real AgentLoops and the formal QA factory with only model/retrieval I/O stubbed."""

import json

import pytest

from robotics_meta_harness.dataset import register as qa_register


class FakeBuilder:
    async def get_llm(self, reference, **kwargs):
        return object()


@pytest.mark.parametrize("checkpoint_enabled", [False, True])
async def test_builder_session_directory_does_not_require_checkpoint(tmp_path, monkeypatch, checkpoint_enabled):
    calls = []

    class FakeRunner:
        def __init__(self, *_args, output_directory, checkpointer, **_kwargs):
            self.directory = output_directory
            self.checkpointer = checkpointer

        async def run(self, _question, *, session_id=None):
            calls.append((self.directory, self.checkpointer, session_id))
            return {"generated_candidates": 0}

    monkeypatch.setattr(qa_register, "DatasetAgent", FakeRunner)
    cfg = qa_register.QABuilderAgentConfig(
        llm="builder_model",
        reviewer_llm="reviewer_model",
        corpus_snapshot=str(tmp_path / "corpus"),
        output_directory=str(tmp_path / "output"),
        checkpoint_path=str(tmp_path / "checkpoint.sqlite") if checkpoint_enabled else None,
    )
    registration = qa_register.qa_builder_agent.__wrapped__(cfg, FakeBuilder())
    try:
        fn = (await anext(registration)).single_fn
        await fn(json.dumps({"question": "Find evidence.", "session_id": "builder-session"}))
    finally:
        await registration.aclose()
    directory, checkpointer, session_id = calls[0]
    assert directory.parent == tmp_path / "output"
    assert directory.name.startswith("session-")
    assert (checkpointer is not None) == checkpoint_enabled
    assert session_id == ("builder-session" if checkpoint_enabled else None)
