# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Layer 7: Host-only holdout sealing, single/batch blind evaluation, and release audit records."""

from collections.abc import Callable
from typing import Any

from robotics_meta_harness.common.fs import BoundaryError
from robotics_meta_harness.common.fs import write_immutable_json
from robotics_meta_harness.evaluation.evaluator import Evaluator
from robotics_meta_harness.store.session import SessionStore


async def review_holdout(
    store: SessionStore,
    build_evaluator: Callable[[bytes], Evaluator],
    snapshot_ids: list[str],
    *,
    approve: bool = False,
    baseline_bytes: bytes,
) -> dict[str, Any]:
    """Irreversibly seal the session and evaluate one or multiple frozen snapshots on Holdout."""
    if not snapshot_ids:
        raise BoundaryError("at least one snapshot ID is required for holdout review")
    with store.lock():
        loaded = [(snapshot_id, store.load_snapshot(snapshot_id)) for snapshot_id in snapshot_ids]
        evaluator = build_evaluator(baseline_bytes)
        # Seal BEFORE running any holdout case so holdout results can never feed back into search.
        store.seal([snapshot_id for snapshot_id, _ in loaded])
        if len(loaded) == 1:
            _, snapshot = loaded[0]
            return await evaluator.host_holdout(snapshot, approve=approve)

        baseline_report, batch_dir = await evaluator.run(baseline_bytes, sealed=True)
        decisions: list[dict[str, Any]] = []
        for snapshot_id, snapshot in loaded:
            candidate_report, cand_dir = await evaluator.run(snapshot, sealed=True)
            comparison = evaluator.compare(baseline_report, candidate_report)
            decision = {
                **comparison,
                "snapshot_id": snapshot_id,
                "host_approved": approve is True and comparison["verdict"] == "eligible_for_host_review",
                "release_status": "not_released",
            }
            write_immutable_json(cand_dir / "host_review.json", decision)
            decisions.append(decision)
        batch_result = {
            "mode": "batch_holdout",
            "session_id": store.session_id,
            "baseline": baseline_report["metrics"],
            "results": decisions,
            "release_status": "not_released",
        }
        write_immutable_json(batch_dir / "batch_host_review.json", batch_result)
        return batch_result


__all__ = ["review_holdout"]
