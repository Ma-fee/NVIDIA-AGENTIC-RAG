-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Preserve the original MinerU image filename so chunk HTML/Markdown references
-- can still be linked after source_object_key is canonicalized by content hash.
ALTER TABLE robotics.image_assets ADD COLUMN IF NOT EXISTS source_name TEXT;
