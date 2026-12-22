# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evolution Core metadata and common column types."""

from sqlalchemy import JSON
from sqlalchemy import MetaData
from sqlalchemy import Uuid
from sqlalchemy.dialects.postgresql import JSONB

from ..types import UTCDateTime

metadata = MetaData(
    naming_convention={
        "pk": "pk_%(table_name)s",
        "fk": "fk_%(table_name)s_%(constraint_name)s",
        "uq": "uq_%(table_name)s_%(constraint_name)s",
        "ck": "ck_%(table_name)s_%(constraint_name)s",
        "ix": "ix_%(table_name)s_%(column_0_name)s",
    }
)
uuid_type = Uuid(as_uuid=True)
json_type = JSON(none_as_null=True).with_variant(JSONB(none_as_null=True), "postgresql")
utc_type = UTCDateTime()
