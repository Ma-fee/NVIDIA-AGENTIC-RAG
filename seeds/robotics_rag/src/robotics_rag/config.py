# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Centralized settings for the Robotics RAG Target Seed."""

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TargetSettings:
    corpus_root: Path = Path("/corpus")
    scratch_root: Path = Path("/scratch/retrieval")
    model: str = "host-pinned"
    base_url: str = "http://127.0.0.1:18080/unattached/model/v1"
    api_key: str = "sandbox-gateway"  # pragma: allowlist secret
    embedding_model: str = ""
    request_timeout: float = 300.0
    max_steps: int = 12
    default_top_k: int = 8
    section_page_size: int = 12
    max_chunk_chars: int = 12000

    @classmethod
    def from_env(cls) -> "TargetSettings":
        return cls(
            corpus_root=Path(os.environ.get("META_CORPUS_ROOT", "/corpus")),
            scratch_root=Path(os.environ.get("META_RETRIEVAL_SCRATCH", "/scratch/retrieval")),
            model=os.environ.get("TARGET_MODEL", "host-pinned"),
            base_url=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:18080/unattached/model/v1").rstrip("/"),
            api_key=os.environ.get("OPENAI_API_KEY", "sandbox-gateway"),
            embedding_model=os.environ.get("META_EMBEDDING_MODEL", "").strip(),
            request_timeout=float(os.environ.get("TARGET_REQUEST_TIMEOUT", "300")),
        )
