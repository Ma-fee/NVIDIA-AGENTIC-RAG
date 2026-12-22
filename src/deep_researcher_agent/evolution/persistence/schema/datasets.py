# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from sqlalchemy import BigInteger
from sqlalchemy import CheckConstraint
from sqlalchemy import Column
from sqlalchemy import Index
from sqlalchemy import String
from sqlalchemy import Table
from sqlalchemy import UniqueConstraint

from .metadata import json_type
from .metadata import metadata
from .metadata import utc_type
from .metadata import uuid_type

datasets = Table(
    "evolution_datasets",
    metadata,
    Column("dataset_id", uuid_type, primary_key=True),
    Column("scope_id", uuid_type, nullable=False),
    Column("name", String(128), nullable=False),
    Column("version", String(128), nullable=False),
    Column("schema_version", String(32), nullable=False),
    Column("source_type", String(24), nullable=False),
    Column("manifest_ref", json_type, nullable=False),
    Column("sample_count", BigInteger, nullable=False),
    Column("metadata", json_type, nullable=False),
    Column("provenance", json_type),
    Column("status", String(24), nullable=False),
    Column("created_at", utc_type, nullable=False),
    Column("retired_at", utc_type),
    UniqueConstraint("scope_id", "dataset_id", name="scope_dataset"),
    UniqueConstraint("scope_id", "name", "version", name="scope_name_version"),
    CheckConstraint("sample_count >= 0", name="sample_count"),
    CheckConstraint("source_type IN ('PDF','JSONL','CSV','JSON','FACTORY')", name="source_type"),
    CheckConstraint("status IN ('ACTIVE','RETIRED')", name="status"),
    CheckConstraint(
        "(status = 'RETIRED' AND retired_at IS NOT NULL) OR (status <> 'RETIRED' AND retired_at IS NULL)",
        name="retired_at",
    ),
    Index("ix_evolution_datasets_scope_status_created", "scope_id", "status", "created_at"),
)
