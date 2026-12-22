# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public infrastructure errors; callers must not log chained driver exceptions."""


class DatabaseConfigurationError(ValueError):
    """Invalid connection or pool configuration."""


class UnsupportedDialectError(DatabaseConfigurationError):
    """Requested database or driver is not supported."""


class DatabaseConnectionError(RuntimeError):
    """Connection checkout or connection lifecycle failed."""


class DatabaseTransactionError(RuntimeError):
    """Transaction lifecycle failed or was misused."""
