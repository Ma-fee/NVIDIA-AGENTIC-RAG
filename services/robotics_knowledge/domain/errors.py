# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations


class LibraryError(Exception):
    """Base error for robotics knowledge services."""


class NotFoundError(LibraryError):
    """Requested resource does not exist."""


class ConflictError(LibraryError):
    """Requested operation conflicts with current state."""


class ValidationError(LibraryError):
    """Request parameters are invalid."""


class EmbeddingNotConfiguredError(LibraryError):
    """Embedding provider credentials are missing."""


class EmbeddingProviderError(LibraryError):
    """Embedding provider request failed."""
