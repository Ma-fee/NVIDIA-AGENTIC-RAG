# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = "Qwen/Qwen3-VL-Embedding-8B"


@dataclass(frozen=True)
class Settings:
    repo_root: Path
    data_root: Path
    database_url: str
    s3_endpoint: str
    s3_region: str
    s3_bucket: str
    s3_access_key: str
    s3_secret_key: str
    index_dir: Path
    siliconflow_key: str
    siliconflow_base_url: str
    embed_model: str
    embed_concurrency: int
    queue_size: int
    api_timeout: float
    public_base_url: str = ""
    local_catalog: bool = False
    vector_dir: Path | None = None

    @property
    def embedding_configured(self) -> bool:
        return bool(self.siliconflow_key)

    @classmethod
    def from_env(cls) -> Settings:
        local_catalog = os.environ.get("ROBOTICS_LOCAL_CATALOG", "false").casefold() == "true"
        if not local_catalog:
            load_dotenv(REPO_ROOT / "deploy" / ".env", override=False)
        data_root = Path(os.environ.get("ROBOTICS_DATA_ROOT", REPO_ROOT / "robotics_library")).resolve()
        settings = cls(
            repo_root=REPO_ROOT,
            data_root=data_root,
            database_url=os.environ.get("ROBOTICS_DATABASE_URL", ""),
            s3_endpoint=os.environ.get("ROBOTICS_S3_ENDPOINT", ""),
            s3_region=os.environ.get("ROBOTICS_S3_REGION", "us-east-1"),
            s3_bucket=os.environ.get("ROBOTICS_S3_BUCKET", "robotics-library"),
            s3_access_key=os.environ.get("ROBOTICS_S3_ACCESS_KEY", ""),
            s3_secret_key=os.environ.get("ROBOTICS_S3_SECRET_KEY", ""),
            index_dir=Path(os.environ.get("ROBOTICS_INDEX_DIR", data_root / "retrieval_index")).resolve(),
            siliconflow_key=os.environ.get("SILICONFLOW_API_KEY", ""),
            siliconflow_base_url=os.environ.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").rstrip("/"),
            embed_model=os.environ.get("ROBOTICS_EMBED_MODEL", DEFAULT_MODEL),
            embed_concurrency=int(os.environ.get("ROBOTICS_EMBED_CONCURRENCY", "2")),
            queue_size=int(os.environ.get("ROBOTICS_QUEUE_SIZE", "16")),
            api_timeout=float(os.environ.get("ROBOTICS_API_TIMEOUT", "90")),
            public_base_url=os.environ.get("ROBOTICS_PUBLIC_BASE_URL", "").strip().rstrip("/"),
            local_catalog=local_catalog,
            vector_dir=Path(os.environ["ROBOTICS_VECTOR_DIR"]).resolve()
            if os.environ.get("ROBOTICS_VECTOR_DIR")
            else None,
        )
        if not 1 <= settings.embed_concurrency <= 8:
            raise ValueError("ROBOTICS_EMBED_CONCURRENCY must be between 1 and 8")
        if not 1 <= settings.queue_size <= 256:
            raise ValueError("ROBOTICS_QUEUE_SIZE must be between 1 and 256")
        if settings.api_timeout <= 0:
            raise ValueError("ROBOTICS_API_TIMEOUT must be positive")
        if not settings.siliconflow_base_url.startswith("https://") and not (
            local_catalog and settings.siliconflow_base_url.startswith("http://127.0.0.1:")
        ):
            raise ValueError("embedding must use HTTPS or the offline loopback gateway")
        if settings.public_base_url and not settings.public_base_url.startswith(("http://", "https://")):
            raise ValueError("ROBOTICS_PUBLIC_BASE_URL must use http:// or https://")
        return settings
