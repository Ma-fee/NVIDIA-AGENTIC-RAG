# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task records and shared payload/evidence structures."""

import json
import math
from typing import Annotated
from typing import Literal
from typing import Self

from pydantic import BeforeValidator
from pydantic import Field
from pydantic import JsonValue
from pydantic import StrictInt
from pydantic import StringConstraints
from pydantic import model_validator

from ..domain.enums import TaskType
from .common import ArtifactRef
from .common import EvolutionID
from .common import Record
from .common import ScopeID
from .common import TaskMetadata
from .common import Timestamp

MAX_JSON_BYTES = 64 * 1024
MAX_JSON_DEPTH = 16
MAX_JSON_NODES = 4096
Identifier = Annotated[str, StringConstraints(strict=True, min_length=1, max_length=512)]
SafeText = Annotated[str, StringConstraints(strict=True, max_length=4096)]


def _validate_json(value: object) -> object:
    pending = [(value, 0)]
    count = 0
    while pending:
        item, depth = pending.pop()
        count += 1
        if depth > MAX_JSON_DEPTH or count > MAX_JSON_NODES:
            raise ValueError("JSON exceeds depth or item limit")
        if type(item) is dict:
            if len(item) > MAX_JSON_NODES or any(type(key) is not str for key in item):
                raise ValueError("invalid JSON object")
            pending.extend((part, depth + 1) for pair in item.items() for part in pair)
        elif type(item) is list:
            if len(item) > MAX_JSON_NODES:
                raise ValueError("JSON array exceeds item limit")
            pending.extend((element, depth + 1) for element in item)
        elif item is not None and type(item) not in (bool, str, int, float):
            raise ValueError("expected a JSON value")
        elif type(item) is float and not math.isfinite(item):
            raise ValueError("JSON number must be finite")
    if len(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()) > MAX_JSON_BYTES:
        raise ValueError("JSON exceeds byte limit")
    return value


BoundedJSON = Annotated[JsonValue, BeforeValidator(_validate_json)]


class InlinePayload(Record):
    kind: Literal["inline"]
    value: BoundedJSON


class ReferencePayload(Record):
    kind: Literal["ref"]
    artifact_ref: ArtifactRef


Payload = Annotated[InlinePayload | ReferencePayload, Field(discriminator="kind")]
Page = Annotated[StrictInt, Field(ge=1)]


class EvidenceRef(Record):
    document_id: Identifier
    document_version: Identifier | None = None
    artifact_ref: ArtifactRef | None = None
    page_start: Page | None = None
    page_end: Page | None = None
    locator: Identifier | None = None

    @model_validator(mode="after")
    def check_locator(self) -> Self:
        if self.locator is not None and self.document_version is None and self.artifact_ref is None:
            raise ValueError("locator requires a version binding")
        if self.page_end is not None and (self.page_start is None or self.page_end < self.page_start):
            raise ValueError("invalid evidence page range")
        return self


class Task(Record):
    task_id: EvolutionID
    scope_id: ScopeID
    dataset_id: EvolutionID | None = None
    source_item_id: Identifier | None = None
    task_type: TaskType
    input: Payload
    expected_output: Payload | None = None
    evidence_refs: tuple[EvidenceRef, ...] = ()
    metadata: TaskMetadata = Field(default_factory=TaskMetadata)
    request_key: EvolutionID | None = None
    created_at: Timestamp

    @model_validator(mode="after")
    def check_source(self) -> Self:
        if self.task_type == TaskType.INTERACTIVE and self.dataset_id is not None:
            raise ValueError("interactive tasks cannot belong to a dataset")
        if (self.dataset_id is None) != (self.source_item_id is None):
            raise ValueError("dataset_id and source_item_id must be provided together")
        if (self.dataset_id is None) != (self.request_key is not None):
            raise ValueError("request_key is required only for tasks without a dataset")
        return self
