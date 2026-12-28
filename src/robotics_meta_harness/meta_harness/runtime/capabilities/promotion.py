# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Promotion and rollback capability tools."""

from __future__ import annotations

import json

from langchain_core.tools import tool

from ...contracts import CandidateTrialReport
from ...contracts import PromotionDecision
from ...contracts import WorkbenchError
from ...memory.case_store import StateStore
from ...runtime.active_records import write_promoted_record
from ...runtime.promotion import approve_promotion
from ...runtime.promotion import evaluate_promotion
from ...runtime.promotion import mark_promoted
from ...runtime.promotion import rollback_promotion


def promotion_tools(state_store: StateStore, approvals: dict[str, bool], active_root=None):
    @tool("evaluate_candidate_promotion")
    async def evaluate_candidate_promotion(report_json: str) -> str:
        """Evaluate deterministic promotion gates; this action never grants approval."""
        try:
            report = CandidateTrialReport.model_validate_json(report_json)
            decision = evaluate_promotion(report)
            state_store.record_promotion(decision)
            return decision.model_dump_json(indent=2)
        except (ValueError, WorkbenchError) as exc:
            return f"Promotion evaluation rejected ({type(exc).__name__})."

    @tool("mark_candidate_promoted")
    async def mark_candidate_promoted(decision_json: str) -> str:
        """Mark a host approved candidate as promoted; the target adapter performs any runtime switch."""
        try:
            decision = PromotionDecision.model_validate_json(decision_json)
            updated = mark_promoted(decision, approved=approvals.get("publish_candidate", False))
            if active_root is None:
                raise WorkbenchError("promotion requires an active record root")
            record_path = write_promoted_record(updated, active_root)
            state_store.record_promotion(updated, artifact_id="promotion_published")
            return json.dumps(
                {"promotion": updated.model_dump(mode="json"), "promotion_record_path": str(record_path)},
                ensure_ascii=False,
                indent=2,
            )
        except (ValueError, WorkbenchError) as exc:
            return f"Promotion publish rejected ({type(exc).__name__})."

    @tool("rollback_candidate_promotion")
    async def rollback_candidate_promotion(decision_json: str, reason: str) -> str:
        """Record rollback to the immutable parent version after a promoted candidate regresses."""
        try:
            decision = PromotionDecision.model_validate_json(decision_json)
            updated = rollback_promotion(decision, reason=reason)
            state_store.record_promotion(updated, artifact_id="promotion_rollback")
            return updated.model_dump_json(indent=2)
        except (ValueError, WorkbenchError) as exc:
            return f"Promotion rollback rejected ({type(exc).__name__})."

    @tool("approve_candidate_promotion")
    async def approve_candidate_promotion(decision_json: str) -> str:
        """Apply the host injected publish approval bit to a promotable decision."""
        try:
            decision = PromotionDecision.model_validate_json(decision_json)
            updated = approve_promotion(decision, approved=approvals.get("publish_candidate", False))
            state_store.record_promotion(updated, artifact_id="promotion_approval")
            return updated.model_dump_json(indent=2)
        except (ValueError, WorkbenchError) as exc:
            return f"Promotion approval rejected ({type(exc).__name__})."

    return [
        evaluate_candidate_promotion,
        approve_candidate_promotion,
        mark_candidate_promoted,
        rollback_candidate_promotion,
    ]
