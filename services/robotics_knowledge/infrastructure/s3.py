# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import mimetypes
from pathlib import Path

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError

from robotics_knowledge.infrastructure.config import Settings


class S3ObjectStore:
    """S3-compatible implementation of the object store port."""

    def __init__(self, settings: Settings):
        if not settings.s3_endpoint:
            raise RuntimeError("ROBOTICS_S3_ENDPOINT is not configured")
        self.bucket = settings.s3_bucket
        self.client = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint,
            aws_access_key_id=settings.s3_access_key,
            aws_secret_access_key=settings.s3_secret_key,
            region_name=settings.s3_region,
            config=BotoConfig(
                signature_version="s3v4",
                s3={"addressing_style": "path"},
                retries={"max_attempts": 5},
            ),
        )

    @staticmethod
    def _not_found(exc: ClientError) -> bool:
        code = exc.response.get("Error", {}).get("Code", "")
        return code in {"404", "NoSuchKey", "NotFound"}

    def ensure_bucket(self) -> None:
        try:
            self.client.head_bucket(Bucket=self.bucket)
        except ClientError as exc:
            if not self._not_found(exc):
                raise
            self.client.create_bucket(Bucket=self.bucket)

    def has_object_with_size(self, key: str, size: int) -> bool:
        try:
            head = self.client.head_object(Bucket=self.bucket, Key=key)
        except ClientError as exc:
            if self._not_found(exc):
                return False
            raise
        return head.get("ContentLength") == size

    def upload_file(self, key: str, path: Path, content_type: str) -> None:
        with path.open("rb") as source:
            self.client.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=source,
                ContentType=content_type,
                ContentLength=path.stat().st_size,
            )

    def object_identity(self, key: str) -> str:
        try:
            head = self.client.head_object(Bucket=self.bucket, Key=key)
        except ClientError as exc:
            raise RuntimeError("Image object is unavailable") from exc
        return f"{head.get('ETag', '')}:{head.get('ContentLength', '')}"

    def read_bytes(self, key: str) -> bytes:
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=key)
        except ClientError as exc:
            raise RuntimeError("Image object is unavailable") from exc
        return response["Body"].read()

    def content_type(self, key: str) -> str:
        return mimetypes.guess_type(key)[0] or "application/octet-stream"
