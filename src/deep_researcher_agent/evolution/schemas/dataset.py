# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dataset version records and selection plans."""

from typing import Annotated
from typing import Self

from pydantic import Field
from pydantic import StrictInt
from pydantic import StringConstraints
from pydantic import model_validator

from ..domain.enums import DatasetStatus
from ..domain.enums import SelectionMode
from ..domain.enums import SourceType
from .common import ArtifactRef
from .common import DatasetMetadata
from .common import EvolutionID
from .common import Record
from .common import ScopeID
from .common import ShortText
from .common import Timestamp


class DatasetProvenance(Record):
    factory_id: ShortText | None = None
    generator_version: ShortText | None = None


class Dataset(Record):
    dataset_id: EvolutionID
    scope_id: ScopeID
    name: ShortText
    version: ShortText
    schema_version: Annotated[str, StringConstraints(strict=True, min_length=1, max_length=32)]
    source_type: SourceType
    manifest_ref: ArtifactRef
    sample_count: Annotated[StrictInt, Field(ge=0)]
    metadata: DatasetMetadata = Field(default_factory=DatasetMetadata)
    provenance: DatasetProvenance | None = None
    status: DatasetStatus
    created_at: Timestamp
    retired_at: Timestamp | None = None

    @model_validator(mode="after")
    def check_retirement(self) -> Self:
        if (self.retired_at is not None) != (self.status == DatasetStatus.RETIRED):
            raise ValueError("retired_at is required exactly for RETIRED datasets")
        return self


class DatasetSnapshot(Record):
    selection_mode: SelectionMode
    filter_ref: ArtifactRef | None = None
    sample_size: Annotated[StrictInt, Field(gt=0)] | None = None
    random_seed: StrictInt | None = None
    selected_item_ids_ref: ArtifactRef | None = None

    @model_validator(mode="after")
    def check_selection(self) -> Self:
        fields = {
            "filter_ref": self.filter_ref,
            "sample_size": self.sample_size,
            "random_seed": self.random_seed,
            "selected_item_ids_ref": self.selected_item_ids_ref,
        }
        required = {
            SelectionMode.ALL: set(),
            SelectionMode.FILTER: {"filter_ref"},
            SelectionMode.SAMPLE: {"sample_size", "random_seed"},
            SelectionMode.EXPLICIT: {"selected_item_ids_ref"},
        }
        if {field for field, value in fields.items() if value is not None} != required[self.selection_mode]:
            raise ValueError("selection fields do not match selection_mode")
        return self
