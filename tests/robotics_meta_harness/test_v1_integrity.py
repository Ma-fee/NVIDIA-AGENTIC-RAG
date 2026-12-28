# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from robotics_meta_harness.meta_harness.memory.case_store import StateStore
from robotics_meta_harness.meta_harness.runtime.capabilities.memory import memory_tools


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
