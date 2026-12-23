# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact pixel identity for curated image occurrences."""

from hashlib import sha256

from PIL.Image import Image


def pixel_digest(rgb: Image) -> str:
    """Hash dimensions and pixels of an image already converted to RGB."""
    return sha256(f"{rgb.width}x{rgb.height}:".encode() + rgb.tobytes()).hexdigest()
