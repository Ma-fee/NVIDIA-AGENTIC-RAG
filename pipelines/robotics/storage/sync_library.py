#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Archive local robotics library files to S3 and import curated tables into PostgreSQL."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from robotics_knowledge.application.library_sync import sync_library
from robotics_knowledge.infrastructure.config import Settings
from robotics_knowledge.infrastructure.postgres import PostgresCatalog
from robotics_knowledge.infrastructure.s3 import S3ObjectStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--document-id", help="Only sync one document SHA-256 (incremental parser sync)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="Limit uploaded file candidates (for testing)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = Settings.from_env()
    catalog = None if args.dry_run else PostgresCatalog(settings.database_url)
    objects = None if args.dry_run else S3ObjectStore(settings)
    stats = sync_library(
        catalog=catalog,
        objects=objects,
        root=args.source_root,
        document_id=args.document_id,
        dry_run=args.dry_run,
        workers=args.workers,
        limit=args.limit,
    )
    if args.dry_run:
        print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
