-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

CREATE SCHEMA IF NOT EXISTS robotics;

SET search_path TO robotics;

CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY CHECK (id ~ '^[0-9a-f]{64}$'),
    code TEXT,
    title TEXT NOT NULL,
    category TEXT NOT NULL,
    language TEXT,
    page_count INTEGER CHECK (page_count IS NULL OR page_count > 0),
    revision TEXT,
    source_filename TEXT NOT NULL,
    source_object_key TEXT NOT NULL UNIQUE,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    parse_status TEXT NOT NULL DEFAULT 'not_started',
    curation_status TEXT NOT NULL DEFAULT 'not_curated',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS sections (
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    section_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    number TEXT,
    title TEXT NOT NULL,
    parent_id TEXT,
    pages JSONB NOT NULL DEFAULT '[]'::jsonb,
    subheadings JSONB NOT NULL DEFAULT '[]'::jsonb,
    PRIMARY KEY (document_id, section_id)
);
CREATE INDEX IF NOT EXISTS sections_parent_idx ON sections (document_id, parent_id);

CREATE TABLE IF NOT EXISTS blocks (
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    block_id TEXT NOT NULL,
    block_type TEXT NOT NULL,
    text TEXT NOT NULL,
    occurrences JSONB NOT NULL DEFAULT '[]'::jsonb,
    PRIMARY KEY (document_id, block_id)
);

CREATE TABLE IF NOT EXISTS chunks (
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    content_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    occurrences JSONB NOT NULL DEFAULT '[]'::jsonb,
    PRIMARY KEY (document_id, content_id)
);
CREATE INDEX IF NOT EXISTS chunks_kind_idx ON chunks (document_id, kind);

CREATE TABLE IF NOT EXISTS image_assets (
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    asset_id TEXT NOT NULL,
    size JSONB NOT NULL DEFAULT '[]'::jsonb,
    source_object_key TEXT NOT NULL,
    occurrences JSONB NOT NULL DEFAULT '[]'::jsonb,
    PRIMARY KEY (document_id, asset_id)
);

CREATE TABLE IF NOT EXISTS image_groups (
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    group_id TEXT NOT NULL,
    representative_object_key TEXT NOT NULL,
    member_asset_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    occurrences JSONB NOT NULL DEFAULT '[]'::jsonb,
    PRIMARY KEY (document_id, group_id)
);
