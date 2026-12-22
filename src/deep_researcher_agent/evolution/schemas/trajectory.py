# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Projection of trace references, not raw trace events."""

from typing import Annotated
from typing import Self

from pydantic import Field
from pydantic import StrictInt
from pydantic import StringConstraints
from pydantic import model_validator

from ..domain.enums import AtofExportStatus
from ..domain.enums import EventCompleteness
from ..domain.enums import RootLinkStatus
from ..domain.enums import TraceFormat
from .common import EvolutionID
from .common import Record
from .common import SafeURI
from .common import Timestamp

TraceID = Annotated[str, StringConstraints(strict=True, min_length=1, max_length=512)]


class Trajectory(Record):
    run_id: EvolutionID
    trace_id: TraceID | None = None
    relay_root_uuid: TraceID | None = None
    trace_format: TraceFormat | None = None
    trace_uri: SafeURI | None = None
    root_link_status: RootLinkStatus = RootLinkStatus.UNKNOWN
    event_completeness: EventCompleteness = EventCompleteness.UNKNOWN
    atof_export_status: AtofExportStatus = AtofExportStatus.UNKNOWN
    event_count: Annotated[StrictInt, Field(ge=0)] | None = None
    started_at: Timestamp | None = None
    finished_at: Timestamp | None = None
    exported_at: Timestamp | None = None

    @model_validator(mode="after")
    def check_observations(self) -> Self:
        if (self.root_link_status == RootLinkStatus.UNKNOWN) != (self.relay_root_uuid is None):
            raise ValueError("root reference does not match root_link_status")
        if self.atof_export_status == AtofExportStatus.EXPORTED and (
            self.trace_format != TraceFormat.ATOF_JSONL
            or self.trace_uri is None
            or self.relay_root_uuid is None
            or self.exported_at is None
        ):
            raise ValueError("EXPORTED requires an ATOF reference, root and export timestamp")
        times = tuple(t for t in (self.started_at, self.finished_at, self.exported_at) if t is not None)
        if times != tuple(sorted(times)):
            raise ValueError("trajectory times are out of order")
        return self
