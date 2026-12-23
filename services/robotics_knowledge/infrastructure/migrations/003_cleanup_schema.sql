-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Curated report JSON is archived with the curated objects; it is not a DB table.
DROP TABLE IF EXISTS robotics.curation_reports;

-- The document id already is the source PDF SHA-256.
ALTER TABLE robotics.documents DROP COLUMN IF EXISTS source_sha256;
CREATE UNIQUE INDEX IF NOT EXISTS documents_source_object_key_idx
    ON robotics.documents (source_object_key);

ALTER TABLE robotics.image_assets ALTER COLUMN source_object_key SET NOT NULL;
ALTER TABLE robotics.image_groups ALTER COLUMN representative_object_key SET NOT NULL;
