# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Layer 5: Read-only experiment viewer and dual (offline search vs. online inference) cost ledger."""

import json
from typing import Any

from robotics_meta_harness.common.fs import read_regular_json
from robotics_meta_harness.store.session import SessionStore


def inspect_session(store: SessionStore) -> dict[str, Any]:
    """Read-only aggregation of lineage, frontier, win/loss table, and dual cost ledger."""
    meta = (
        read_regular_json(store.root / "meta.json", "session metadata") if (store.root / "meta.json").exists() else {}
    )
    history = (
        read_regular_json(store.index_dir / "history.json", "history index")
        if (store.index_dir / "history.json").exists()
        else []
    )
    frontier = (
        read_regular_json(store.index_dir / "frontier.json", "frontier index")
        if (store.index_dir / "frontier.json").exists()
        else {}
    )
    baseline_summary = (
        read_regular_json(store.index_dir / "baseline/summary.json", "baseline summary")
        if (store.index_dir / "baseline/summary.json").exists()
        else None
    )

    meta_model_calls = 0
    meta_tool_calls = 0
    meta_elapsed = 0.0
    meta_tokens: dict[str, int] = {}
    eval_runs = 0
    rep_runs = 0
    if store.journal.path.exists() and not store.journal.path.is_symlink():
        for line in store.journal.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            kind = event.get("event")
            if kind == "session.usage":
                meta_model_calls += int(event.get("model_calls") or 0)
                meta_tool_calls += int(event.get("tool_calls") or 0)
                meta_elapsed += float(event.get("elapsed_seconds") or 0.0)
                for key, val in (event.get("tokens") or {}).items():
                    if isinstance(val, int):
                        meta_tokens[key] = meta_tokens.get(key, 0) + val
            elif kind == "development.evaluated":
                eval_runs += 1
            elif kind == "development.replicated":
                rep_runs += 1

    best_id = (frontier.get("global_best_replicated") or {}).get("short_id") or (
        frontier.get("global_best_single") or {}
    ).get("short_id")
    best_entry = next((item for item in history if item.get("short_id") == best_id), None)
    baseline_metrics = (baseline_summary or {}).get("metrics") or {}
    online_ledger = {
        "baseline_per_split": {
            key: baseline_metrics.get(key)
            for key in ("model_calls", "input_tokens", "output_tokens", "latency_seconds", "estimated_cost_usd")
        }
        if baseline_metrics
        else None,
        "best_candidate_per_split": best_entry.get("cost") if best_entry else None,
    }
    offline_ledger = {
        "meta_model_calls": meta_model_calls,
        "meta_tool_calls": meta_tool_calls,
        "meta_tokens": meta_tokens,
        "meta_elapsed_seconds": round(meta_elapsed, 3),
        "development_evaluations": eval_runs,
        "development_replications": rep_runs,
    }

    deliveries = [read_regular_json(path, "delivery manifest") for path in sorted(store.deliveries.glob("*.json"))]
    return {
        "session_id": store.session_id,
        "sealed": store.is_sealed,
        "meta": meta,
        "frontier": frontier,
        "candidates": history,
        "cost_ledger": {
            "offline_search": offline_ledger,
            "online_inference": online_ledger,
        },
        "deliveries": deliveries,
    }


def format_inspection_markdown(report: dict[str, Any]) -> str:
    """Format a concise human-readable Markdown summary of a session."""
    frontier = report.get("frontier") or {}
    offline = report["cost_ledger"]["offline_search"]
    lines = [
        f"# Session `{report['session_id']}` ({'SEALED' if report['sealed'] else 'OPEN'})",
        "",
        f"- **Primary Metric**: `{frontier.get('primary_metric')}` ({frontier.get('direction')})",
        f"- **Measured Candidates**: {frontier.get('candidate_count', 0)}",
        f"- **Best Single-Run**: `{frontier.get('global_best_single')}`",
        f"- **Best Replicated**: `{frontier.get('global_best_replicated')}`",
        f"- **Offline Search Cost**: {offline['meta_model_calls']} Meta LLM calls, "
        f"{offline['development_evaluations']} evals, {offline['development_replications']} replications, "
        f"{offline['meta_elapsed_seconds']}s elapsed",
        "",
        "## Candidate Lineage",
        "",
        "| Short ID | Best Score | Verdict | Replicated Mean | Wins / Losses | Model Calls | Note |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for item in report.get("candidates") or []:
        rep = item.get("validated_replication") or {}
        outcomes = item.get("case_outcomes") or {}
        wl = f"+{outcomes.get('win_count', 0)} / -{outcomes.get('loss_count', 0)}" if outcomes else "n/a"
        cost = item.get("cost") or {}
        lines.append(
            f"| `{item.get('short_id')}` | {item.get('best_single_score')} | `{item.get('latest_verdict')}` | "
            f"{rep.get('mean', 'n/a')} | {wl} | {cost.get('model_calls', 'n/a')} | {item.get('note', '')} |"
        )
    return "\n".join(lines) + "\n"
