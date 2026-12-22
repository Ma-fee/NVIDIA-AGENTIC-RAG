# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from sqlalchemy import Boolean
from sqlalchemy import CheckConstraint
from sqlalchemy import Column
from sqlalchemy import Double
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

evaluations = Table(
    "evolution_evaluations",
    metadata,
    Column("evaluation_id", uuid_type, primary_key=True),
    Column("scope_id", uuid_type, nullable=False),
    Column("run_id", uuid_type, nullable=False),
    Column("evaluator_name", String(128), nullable=False),
    Column("evaluator_version", String(128)),
    Column("evaluator_snapshot", json_type, nullable=False),
    Column("judge_model", json_type),
    Column("metric_details", json_type, nullable=False),
    Column("overall_score", Double),
    Column("passed", Boolean),
    Column("status", String(24), nullable=False),
    Column("reasoning", Text),
    Column("error_type", String(128)),
    Column("error_message", Text),
    Column("evidence_refs", json_type, nullable=False),
    Column("result_ref", json_type),
    Column("request_key", uuid_type, nullable=False),
    Column("created_at", utc_type, nullable=False),
    Column("started_at", utc_type),
    Column("finished_at", utc_type),
    UniqueConstraint("run_id", "request_key", name="run_request"),
    ForeignKeyConstraint(
        ["scope_id", "run_id"],
        ["evolution_runs.scope_id", "evolution_runs.run_id"],
        name="run",
        ondelete="RESTRICT",
        onupdate="RESTRICT",
    ),
    CheckConstraint("status IN ('PENDING','RUNNING','SUCCEEDED','FAILED','CANCELLED','TIMED_OUT')", name="status"),
    CheckConstraint("status = 'SUCCEEDED' OR (overall_score IS NULL AND passed IS NULL)", name="overall_result"),
    CheckConstraint("status <> 'FAILED' OR error_type IS NOT NULL", name="error_type"),
    CheckConstraint(
        "(status <> 'PENDING' OR started_at IS NULL) AND (status NOT IN ('RUNNING','SUCCEEDED') "
        "OR started_at IS NOT NULL) AND (started_at IS NULL OR started_at >= created_at) "
        "AND ((status IN ('PENDING','RUNNING') AND finished_at IS NULL) "
        "OR (status IN ('SUCCEEDED','FAILED','CANCELLED','TIMED_OUT') AND finished_at IS NOT NULL "
        "AND finished_at >= COALESCE(started_at, created_at)))",
        name="lifecycle",
    ),
    Index("ix_evolution_evaluations_scope_run", "scope_id", "run_id"),
    Index("ix_evolution_evaluations_run_evaluator", "run_id", "evaluator_name", "evaluator_version"),
    Index("ix_evolution_evaluations_scope_status_created", "scope_id", "status", "created_at"),
)
