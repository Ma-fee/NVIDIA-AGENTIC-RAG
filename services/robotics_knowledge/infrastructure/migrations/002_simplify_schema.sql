-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Raw MinerU files and parser/sync bookkeeping live in object storage or local
-- staging only. PostgreSQL keeps document metadata and curated structures.
DROP TABLE IF EXISTS robotics.artifacts;
DROP TABLE IF EXISTS robotics.parse_parts;
DROP TABLE IF EXISTS robotics.import_runs;
