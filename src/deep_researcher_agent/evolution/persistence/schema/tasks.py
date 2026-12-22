# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from sqlalchemy import CheckConstraint
from sqlalchemy import Column
from sqlalchemy import ForeignKeyConstraint
from sqlalchemy import Index
from sqlalchemy import String
from sqlalchemy import Table
from sqlalchemy import UniqueConstraint

from .metadata import json_type
from .metadata import metadata
from .metadata import utc_type
from .metadata import uuid_type

tasks = Table(
    "evolution_tasks",
    metadata,
    Column("task_id", uuid_type, primary_key=True),
    Column("scope_id", uuid_type, nullable=False),
    Column("dataset_id", uuid_type),
    Column("source_item_id", String(512)),
    Column("task_type", String(32), nullable=False),
    Column("input", json_type, nullable=False),
    Column("expected_output", json_type),
    Column("evidence_refs", json_type, nullable=False),
    Column("metadata", json_type, nullable=False),
    Column("request_key", uuid_type),
    Column("created_at", utc_type, nullable=False),
    UniqueConstraint("scope_id", "task_id", name="scope_task"),
    UniqueConstraint("dataset_id", "source_item_id", name="dataset_source"),
    UniqueConstraint("scope_id", "request_key", name="scope_request"),
    ForeignKeyConstraint(
        ["scope_id", "dataset_id"],
        ["evolution_datasets.scope_id", "evolution_datasets.dataset_id"],
        name="dataset",
        ondelete="RESTRICT",
        onupdate="RESTRICT",
    ),
    CheckConstraint("task_type IN ('PDF_QA','QA','INTERACTIVE','OTHER')", name="task_type"),
    CheckConstraint(
        "(dataset_id IS NULL AND source_item_id IS NULL AND request_key IS NOT NULL) "
        "OR (dataset_id IS NOT NULL AND source_item_id IS NOT NULL AND request_key IS NULL)",
        name="source_request",
    ),
    CheckConstraint("task_type <> 'INTERACTIVE' OR dataset_id IS NULL", name="interactive_dataset"),
    Index("ix_evolution_tasks_scope_created", "scope_id", "created_at"),
    Index("ix_evolution_tasks_scope_dataset", "scope_id", "dataset_id"),
)
