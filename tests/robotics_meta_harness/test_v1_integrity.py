# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from robotics_meta_harness.meta_harness.memory.case_store import StateStore
from robotics_meta_harness.meta_harness.runtime.capabilities.diagnosis import diagnosis_tools
from robotics_meta_harness.meta_harness.runtime.capabilities.memory import memory_tools


@pytest.mark.asyncio
async def test_diagnosis_preserves_case_and_failure_bindings(tmp_path):
    store = StateStore(tmp_path, "case-1")
    (diagnose_case,) = diagnosis_tools(store)
    case = {
        "case_id": "case-1",
        "session_id": "session-1",
        "qa_case_id": "qa-1",
        "origin": "observed",
        "signal": "reference_not_cited",
        "status": "answered",
        "model_calls": 1,
        "tool_calls": 1,
        "evidence_returns": 1,
        "observed_chunks": 1,
        "citations": 1,
        "expected_chunks": 1,
        "expected_observed": 1,
        "expected_cited": 0,
    }
    report = json.loads(await diagnose_case.ainvoke({"case_json": json.dumps(case)}))
    assert report["evolution_hypotheses"]
    for hypothesis in report["evolution_hypotheses"]:
        assert hypothesis["failure_event_id"] != "unbound"
        assert hypothesis["session_id"] == "session-1"
        assert hypothesis["primary_metric"] == "reference_citation_rate"
        assert hypothesis["required_cases"] == ["qa-1"]
    events = store._events()
    assert len(events) == 2
    case["case_id"] = "case-2"
    assert "rejected" in await diagnose_case.ainvoke({"case_json": json.dumps(case)})
    assert len(store._events()) == 2


@pytest.mark.asyncio
async def test_memory_record_rejects_invalid_decision_before_append(tmp_path):
    store = StateStore(tmp_path, "case-1")
    (memory_record,) = memory_tools(store)[1:]
    result = await memory_record.ainvoke(
        {
            "event_type": "decision_recorded",
            "summary": "invalid",
            "artifact_id": "bad",
            "payload_json": json.dumps({}),
        }
    )
    assert "rejected" in result
    assert store._events() == []


@pytest.mark.asyncio
async def test_memory_record_rejects_cross_case_payload(tmp_path):
    store = StateStore(tmp_path, "case-1")
    (memory_record,) = memory_tools(store)[1:]
    payload = {
        "case_id": "case-2",
        "action": "stop",
        "rationale": "stop",
        "expected_information_gain": "none",
        "budget_request": {},
    }
    result = await memory_record.ainvoke(
        {
            "event_type": "decision_recorded",
            "summary": "cross case",
            "artifact_id": "bad",
            "payload_json": json.dumps(payload),
        }
    )
    assert "case_id" in result
    assert store._events() == []
