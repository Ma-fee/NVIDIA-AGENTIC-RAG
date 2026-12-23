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
ASSET_ID = r"^img:[0-9a-f]{20}$"
CONTENT_ID = r"^c:[0-9a-f]{20}$"
RecordKind = Literal["table", "notice", "prose"]
ReviewReason = Literal[
    "image_unresolved",
    "unsupported_media",
    "ambiguous_occurrence",
    "crossing_span",
    "missing_source_structure",
    "source_image_misaligned",
]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Source(Contract):
    document_id: str = Field(pattern=_SHA256)
    pdf_page: int = Field(gt=0)


class ImageRef(Contract):
    asset_id: str = Field(pattern=ASSET_ID)
    offset: int = Field(ge=0)
    alt: str = ""


class RichText(Contract):
    text: str
    images: list[ImageRef] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_image_offsets(self) -> RichText:
        offsets = [image.offset for image in self.images]
        if offsets != sorted(offsets) or any(offset > len(self.text) for offset in offsets):
            raise ValueError("Image offsets must be ordered Unicode positions within the text")
        return self


class Cell(RichText):
    column: int = Field(gt=0)
    row_span: int = Field(gt=0)
    column_span: int = Field(gt=0)


class Row(Contract):
    number: int = Field(gt=0)
    role: Literal["header", "data"]
    cells: list[Cell]


class Table(Contract):
    kind: Literal["table"] = "table"
    record_id: str = Field(pattern=_SHA256)
    source: Source
    rows: list[Row] = Field(min_length=1)


class TextRecord(RichText):
    record_id: str = Field(pattern=_SHA256)
    source: Source
    text: str = Field(min_length=1)


class Notice(TextRecord):
    kind: Literal["notice"] = "notice"


class Prose(TextRecord):
    kind: Literal["prose"] = "prose"


ProjectionRecord = Annotated[Table | Notice | Prose, Field(discriminator="kind")]


class PendingReview(Source):
    content_id: str = Field(pattern=CONTENT_ID)
    reason: ReviewReason


class StagingBundle(Contract):
    projection_version: Literal[2]
    staging_only: Literal[True]
    source_cases: int = Field(gt=0)
    counts: dict[RecordKind, int]
    records: list[ProjectionRecord]
    pending_reviews: list[PendingReview]

    @model_validator(mode="after")
    def check_inventory(self) -> StagingBundle:
        if len({record.record_id for record in self.records}) != len(self.records):
            raise ValueError("Duplicate projected record IDs")
        if self.counts != dict(Counter(record.kind for record in self.records)):
            raise ValueError("Projection inventory does not match record counts")
        return self
