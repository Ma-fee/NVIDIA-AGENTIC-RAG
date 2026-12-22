# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from sqlalchemy import BigInteger
from sqlalchemy import Boolean
from sqlalchemy import CheckConstraint
from sqlalchemy import Column
from sqlalchemy import ForeignKeyConstraint
from sqlalchemy import Index
from sqlalchemy import String
from sqlalchemy import Table
from sqlalchemy import Text
from sqlalchemy import UniqueConstraint

from .metadata import json_type
from .metadata import metadata
from .metadata import utc_type
from .metadata import uuid_type

experiments = Table(
    "evolution_experiments",
    metadata,
    Column("experiment_id", uuid_type, primary_key=True),
    Column("scope_id", uuid_type, nullable=False),
    Column("name", String(128), nullable=False),
    Column("description", Text),
    Column("dataset_id", uuid_type),
    Column("agent_version", String(128)),
    Column("git_commit", String(128)),
    Column("dirty_tree", Boolean),
    *[
        Column(name, json_type)
        for name in (
            "model_snapshot",
            "prompt_snapshot",
            "retrieval_snapshot",
            "tool_snapshot",
            "dataset_snapshot",
            "evaluator_snapshot",
        )
    ],
    Column("request_key", uuid_type, nullable=False),
    Column("status", String(24), nullable=False),
    Column("plan_manifest_ref", json_type),
    Column("planned_run_count", BigInteger),
    Column("plan_closed_at", utc_type),
    *[
        Column(name, BigInteger, nullable=False)
        for name in (
            "total_run_count",
            "succeeded_run_count",
            "failed_run_count",
            "cancelled_run_count",
            "timed_out_run_count",
            "evaluation_completed_count",
            "stats_version",
        )
    ],
    Column("created_at", utc_type, nullable=False),
    Column("started_at", utc_type),
    Column("finished_at", utc_type),
    UniqueConstraint("scope_id", "experiment_id", name="scope_experiment"),
    UniqueConstraint("scope_id", "request_key", name="scope_request"),
    ForeignKeyConstraint(
        ["scope_id", "dataset_id"],
        ["evolution_datasets.scope_id", "evolution_datasets.dataset_id"],
        name="dataset",
        ondelete="RESTRICT",
        onupdate="RESTRICT",
    ),
    CheckConstraint("status IN ('DRAFT','RUNNING','COMPLETED','FAILED','CANCELLED','TIMED_OUT')", name="status"),
    CheckConstraint(
        "total_run_count >= 0 AND succeeded_run_count >= 0 AND failed_run_count >= 0 "
        "AND cancelled_run_count >= 0 AND timed_out_run_count >= 0 "
        "AND evaluation_completed_count >= 0 AND stats_version >= 0",
        name="counts_nonnegative",
    ),
    CheckConstraint(
        "succeeded_run_count + failed_run_count + cancelled_run_count + timed_out_run_count <= total_run_count",
        name="terminal_counts",
    ),
    CheckConstraint(
        "(plan_manifest_ref IS NULL AND planned_run_count IS NULL AND plan_closed_at IS NULL) "
        "OR (plan_manifest_ref IS NOT NULL AND planned_run_count IS NOT NULL AND planned_run_count > 0 "
        "AND plan_closed_at IS NOT NULL AND total_run_count <= planned_run_count AND plan_closed_at >= created_at "
        "AND (started_at IS NULL OR started_at >= plan_closed_at))",
        name="plan",
    ),
    CheckConstraint(
        "(status = 'DRAFT' AND plan_closed_at IS NULL AND started_at IS NULL) "
        "OR (status IN ('RUNNING','COMPLETED','FAILED','TIMED_OUT') AND plan_closed_at IS NOT NULL "
        "AND started_at IS NOT NULL) OR (status = 'CANCELLED' AND ((plan_closed_at IS NULL AND started_at IS NULL) "
        "OR (plan_closed_at IS NOT NULL AND started_at IS NOT NULL)))",
        name="plan_status",
    ),
    CheckConstraint(
        "status <> 'COMPLETED' OR (planned_run_count IS NOT NULL AND total_run_count = planned_run_count "
        "AND succeeded_run_count + failed_run_count + cancelled_run_count + timed_out_run_count = total_run_count)",
        name="completed_counts",
    ),
    CheckConstraint(
        "(started_at IS NULL OR started_at >= created_at) AND ((status IN ('DRAFT','RUNNING') AND finished_at IS NULL) "
        "OR (status IN ('COMPLETED','FAILED','CANCELLED','TIMED_OUT') AND finished_at IS NOT NULL "
        "AND finished_at >= COALESCE(started_at, created_at)))",
        name="lifecycle",
    ),
    Index("ix_evolution_experiments_dataset", "dataset_id"),
    Index("ix_evolution_experiments_scope_dataset", "scope_id", "dataset_id"),
    Index("ix_evolution_experiments_scope_status_created", "scope_id", "status", "created_at"),
)
