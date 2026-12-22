# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit typed mapping at the Core/Domain boundary."""

import json
from datetime import datetime
from typing import TypedDict
from uuid import UUID

from pydantic import JsonValue
from pydantic import ValidationError
from sqlalchemy.engine import Row

from ...schemas.dataset import Dataset
from ...schemas.task import Task
from .base import InvalidStoredRecord


class DatasetColumns(TypedDict):
    dataset_id: UUID
    scope_id: UUID
    name: str
    version: str
    schema_version: str
    source_type: str
    manifest_ref: JsonValue
    sample_count: int
    metadata: JsonValue
    provenance: JsonValue
    status: str
    created_at: datetime
    retired_at: datetime | None


class TaskColumns(TypedDict):
    task_id: UUID
    scope_id: UUID
    dataset_id: UUID | None
    source_item_id: str | None
    task_type: str
    input: JsonValue
    expected_output: JsonValue
    evidence_refs: JsonValue
    metadata: JsonValue
    request_key: UUID | None
    created_at: datetime


def dataset_to_columns(record: Dataset) -> DatasetColumns:
    return {
        "dataset_id": record.dataset_id,
        "scope_id": record.scope_id,
        "name": record.name,
        "version": record.version,
        "schema_version": record.schema_version,
        "source_type": record.source_type.value,
        "manifest_ref": record.manifest_ref.model_dump(mode="json"),
        "sample_count": record.sample_count,
        "metadata": record.metadata.model_dump(mode="json"),
        "provenance": record.provenance.model_dump(mode="json") if record.provenance is not None else None,
        "status": record.status.value,
        "created_at": record.created_at,
        "retired_at": record.retired_at,
    }


def task_to_columns(record: Task) -> TaskColumns:
    return {
        "task_id": record.task_id,
        "scope_id": record.scope_id,
        "dataset_id": record.dataset_id,
        "source_item_id": record.source_item_id,
        "task_type": record.task_type.value,
        "input": record.input.model_dump(mode="json"),
        "expected_output": record.expected_output.model_dump(mode="json")
        if record.expected_output is not None
        else None,
        "evidence_refs": [item.model_dump(mode="json") for item in record.evidence_refs],
        "metadata": record.metadata.model_dump(mode="json"),
        "request_key": record.request_key,
        "created_at": record.created_at,
    }


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(_value: str) -> None:
    raise ValueError("non-finite JSON value")


def _decode_json(raw: str | None) -> object:
    if raw is None:
        return None  # SQL NULL, not JSON null
    result = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    if result is None:
        raise ValueError("top-level JSON null is not a valid record field")
    return result


def dataset_from_row(row: Row) -> Dataset:
    values = row._mapping
    try:
        data: dict[str, object] = {key: values[key] for key in Dataset.model_fields}
        for key in ("manifest_ref", "metadata", "provenance"):
            data[key] = _decode_json(values[key])
        return Dataset.model_validate(data)
    except (ValidationError, ValueError, TypeError, KeyError, RecursionError):
        raise InvalidStoredRecord("stored dataset failed validation") from None


def task_from_row(row: Row) -> Task:
    values = row._mapping
    try:
        data: dict[str, object] = {key: values[key] for key in Task.model_fields}
        for key in ("input", "expected_output", "evidence_refs", "metadata"):
            data[key] = _decode_json(values[key])
        return Task.model_validate(data)
    except (ValidationError, ValueError, TypeError, KeyError, RecursionError):
        raise InvalidStoredRecord("stored task failed validation") from None
