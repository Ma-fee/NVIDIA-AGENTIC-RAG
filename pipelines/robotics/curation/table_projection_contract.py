# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Versioned, parser-independent records for the offline table staging boundary."""

from __future__ import annotations

from collections import Counter
from typing import Annotated
from typing import Literal

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import model_validator

_SHA256 = r"^[0-9a-f]{64}$"


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Source(Contract):
    document_id: str = Field(pattern=_SHA256)
    pdf_page: int = Field(gt=0)


class Cell(Contract):
    column: int = Field(gt=0)
    row_span: int = Field(gt=0)
    column_span: int = Field(gt=0)
    text: str


class Row(Contract):
    number: int = Field(gt=0)
    role: Literal["header", "data"]
    cells: list[Cell]


class Table(Contract):
    kind: Literal["table"] = "table"
    record_id: str = Field(pattern=_SHA256)
    source: Source
    rows: list[Row] = Field(min_length=1)


class Notice(Contract):
    kind: Literal["notice"] = "notice"
    record_id: str = Field(pattern=_SHA256)
    source: Source
    text: str = Field(min_length=1)


class StagingBundle(Contract):
    projection_version: Literal[1]
    staging_only: Literal[True]
    source_cases: int = Field(gt=0)
    counts: dict[Literal["table", "notice"], int]
    records: list[Annotated[Table | Notice, Field(discriminator="kind")]] = Field(min_length=1)

    @model_validator(mode="after")
    def check_inventory(self) -> StagingBundle:
        if len({record.record_id for record in self.records}) != len(self.records):
            raise ValueError("Duplicate projected record IDs")
        if self.counts != dict(Counter(record.kind for record in self.records)):
            raise ValueError("Projection inventory does not match record counts")
        return self
