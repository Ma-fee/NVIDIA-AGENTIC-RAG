# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from sqlalchemy import BigInteger
from sqlalchemy import CheckConstraint
from sqlalchemy import Column
from sqlalchemy import ForeignKeyConstraint
from sqlalchemy import Index
from sqlalchemy import Integer
from sqlalchemy import String
from sqlalchemy import Table
from sqlalchemy import Text
from sqlalchemy import UniqueConstraint

from .metadata import json_type
from .metadata import metadata
from .metadata import utc_type
from .metadata import uuid_type

runs = Table(
    "evolution_runs",
    metadata,
    Column("run_id", uuid_type, primary_key=True),
    Column("scope_id", uuid_type, nullable=False),
    Column("task_id", uuid_type, nullable=False),
    Column("experiment_id", uuid_type),
    Column("series_id", uuid_type, nullable=False),
    Column("retry_of_run_id", uuid_type),
    Column("attempt", Integer, nullable=False),
    Column("request_key", uuid_type, nullable=False),
    Column("execution_mode", String(24), nullable=False),
    Column("job_system", String(64)),
    *[Column(name, String(512)) for name in ("job_id", "thread_id", "workflow_run_id", "relay_root_uuid")],
    Column("nat_trace_id", String(32)),
    Column("status", String(24), nullable=False),
    Column("dispatch_status", String(24)),
    Column("dispatch_updated_at", utc_type),
    Column("version_counter", BigInteger, nullable=False),
    Column("created_at", utc_type, nullable=False),
    Column("started_at", utc_type),
    Column("finished_at", utc_type),
    Column("error_type", String(128)),
    Column("error_message", Text),
    Column("input_ref", json_type),
    Column("output_ref", json_type),
    Column("artifact_refs", json_type, nullable=False),
    Column("effective_snapshot", json_type),
    Column("trace_id", String(512)),
    Column("trace_format", String(24)),
    Column("trace_uri", String(2048)),
    Column("root_link_status", String(24), nullable=False),
    Column("event_completeness", String(24), nullable=False),
    Column("atof_export_status", String(24), nullable=False),
    Column("event_count", BigInteger),
    Column("trace_started_at", utc_type),
    Column("trace_finished_at", utc_type),
    Column("trace_exported_at", utc_type),
    UniqueConstraint("scope_id", "run_id", "task_id", "series_id", name="scope_run_task_series"),
    UniqueConstraint("scope_id", "run_id", name="scope_run"),
    UniqueConstraint("scope_id", "request_key", name="scope_request"),
    UniqueConstraint("scope_id", "series_id", "attempt", name="scope_series_attempt"),
    ForeignKeyConstraint(
        ["scope_id", "task_id"],
        ["evolution_tasks.scope_id", "evolution_tasks.task_id"],
        name="task",
        ondelete="RESTRICT",
        onupdate="RESTRICT",
    ),
    ForeignKeyConstraint(
        ["scope_id", "experiment_id"],
        ["evolution_experiments.scope_id", "evolution_experiments.experiment_id"],
        name="experiment",
        ondelete="RESTRICT",
        onupdate="RESTRICT",
    ),
    ForeignKeyConstraint(
        ["scope_id", "retry_of_run_id", "task_id", "series_id"],
        ["evolution_runs.scope_id", "evolution_runs.run_id", "evolution_runs.task_id", "evolution_runs.series_id"],
        name="retry",
        ondelete="RESTRICT",
        onupdate="RESTRICT",
    ),
    CheckConstraint(
        "(attempt = 1 AND retry_of_run_id IS NULL AND series_id = run_id) "
        "OR (attempt > 1 AND retry_of_run_id IS NOT NULL AND retry_of_run_id <> run_id)",
        name="attempt",
    ),
    CheckConstraint("version_counter >= 0 AND (event_count IS NULL OR event_count >= 0)", name="counters"),
    CheckConstraint("status IN ('PENDING','RUNNING','SUCCEEDED','FAILED','CANCELLED','TIMED_OUT')", name="status"),
    CheckConstraint("execution_mode IN ('SYNC','ASYNC_JOB')", name="execution_mode"),
    CheckConstraint(
        "dispatch_status IS NULL OR dispatch_status IN ('PENDING','ENQUEUED','NOT_APPLIED')", name="dispatch_status"
    ),
    CheckConstraint("trace_format IS NULL OR trace_format IN ('ATOF_JSONL','OTLP')", name="trace_format"),
    CheckConstraint(
        "root_link_status IN ('UNKNOWN','LINKED','CONFLICT') "
        "AND event_completeness IN ('UNKNOWN','PARTIAL','COMPLETE') "
        "AND atof_export_status IN ('NOT_CONFIGURED','UNKNOWN','PENDING','EXPORTED','FAILED')",
        name="trace_statuses",
    ),
    CheckConstraint("status <> 'SUCCEEDED' OR output_ref IS NOT NULL", name="output"),
    CheckConstraint(
        "(execution_mode = 'SYNC' AND dispatch_status IS NULL AND dispatch_updated_at IS NULL "
        "AND job_system IS NULL AND job_id IS NULL) OR (execution_mode = 'ASYNC_JOB' AND dispatch_status IS NOT NULL "
        "AND dispatch_updated_at IS NOT NULL AND ((job_system IS NULL AND job_id IS NULL) "
        "OR (job_system IS NOT NULL AND job_id IS NOT NULL)))",
        name="dispatch_job",
    ),
    CheckConstraint(
        "(status <> 'PENDING' OR started_at IS NULL) AND (status NOT IN ('RUNNING','SUCCEEDED') "
        "OR started_at IS NOT NULL) AND (started_at IS NULL OR started_at >= created_at) "
        "AND ((status IN ('PENDING','RUNNING') AND finished_at IS NULL) "
        "OR (status IN ('SUCCEEDED','FAILED','CANCELLED','TIMED_OUT') AND finished_at IS NOT NULL "
        "AND finished_at >= COALESCE(started_at, created_at)))",
        name="lifecycle",
    ),
    CheckConstraint("status NOT IN ('FAILED','TIMED_OUT') OR error_type IS NOT NULL", name="error_type"),
    CheckConstraint(
        "(root_link_status = 'UNKNOWN' AND relay_root_uuid IS NULL) "
        "OR (root_link_status IN ('LINKED','CONFLICT') AND relay_root_uuid IS NOT NULL)",
        name="root_link",
    ),
    CheckConstraint(
        "atof_export_status <> 'EXPORTED' OR (trace_format IS NOT NULL AND trace_format = 'ATOF_JSONL' "
        "AND trace_uri IS NOT NULL AND relay_root_uuid IS NOT NULL AND trace_exported_at IS NOT NULL)",
        name="atof_export",
    ),
    CheckConstraint(
        "(trace_started_at IS NULL OR trace_finished_at IS NULL OR trace_finished_at >= trace_started_at) "
        "AND (trace_started_at IS NULL OR trace_exported_at IS NULL OR trace_exported_at >= trace_started_at) "
        "AND (trace_finished_at IS NULL OR trace_exported_at IS NULL OR trace_exported_at >= trace_finished_at)",
        name="trace_times",
    ),
    Index("ix_evolution_runs_scope_task", "scope_id", "task_id"),
    Index("ix_evolution_runs_scope_experiment", "scope_id", "experiment_id"),
    Index("ix_evolution_runs_scope_retry_task_series", "scope_id", "retry_of_run_id", "task_id", "series_id"),
    Index("ix_evolution_runs_task_created", "task_id", "created_at"),
    Index("ix_evolution_runs_experiment_status_created", "experiment_id", "status", "created_at"),
    Index("ix_evolution_runs_scope_job", "scope_id", "job_system", "job_id"),
    Index("ix_evolution_runs_scope_root", "scope_id", "relay_root_uuid"),
    Index("ix_evolution_runs_status_dispatch_updated", "status", "dispatch_status", "dispatch_updated_at"),
)
