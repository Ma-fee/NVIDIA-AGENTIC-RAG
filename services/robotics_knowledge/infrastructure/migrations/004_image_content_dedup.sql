-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Store content hashes so identical images across documents share one canonical S3 object.
ALTER TABLE robotics.image_assets ADD COLUMN IF NOT EXISTS content_sha256 TEXT;
CREATE INDEX IF NOT EXISTS image_assets_content_sha256_idx
    ON robotics.image_assets (content_sha256);
