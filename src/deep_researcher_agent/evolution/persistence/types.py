# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cross-dialect UTC timestamp type for SQLAlchemy Core."""

from datetime import UTC
from datetime import datetime

from sqlalchemy import DateTime
from sqlalchemy.types import TypeDecorator


class UTCDateTime(TypeDecorator[datetime]):
    """Persist aware instants; SQLite stores normalized naive UTC, PostgreSQL uses timestamptz.

    SQLite's naive values must originate from this type; raw legacy/local-time data is not safe to interpret.
    """

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        if not isinstance(value, datetime) or value.utcoffset() is None:
            raise ValueError("timestamp must be an aware datetime")
        normalized = value.astimezone(UTC)
        return normalized.replace(tzinfo=None) if dialect.name == "sqlite" else normalized

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        if value.utcoffset() is None:
            if dialect.name != "sqlite":
                raise ValueError("database returned a naive timestamp")
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)
