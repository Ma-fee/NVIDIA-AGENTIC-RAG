-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Disposable cluster only. Not a migration or a production catalog.
CREATE SCHEMA projection_rehearsal;
CREATE ROLE projection_sample_reader NOLOGIN;

CREATE TABLE projection_rehearsal.documents (
    document_id text PRIMARY KEY CHECK (document_id ~ '^[0-9a-f]{64}$'),
    active_version text,
    generation bigint NOT NULL DEFAULT 0 CHECK (generation >= 0)
);

CREATE TABLE projection_rehearsal.versions (
    document_id text REFERENCES projection_rehearsal.documents,
    version_id text CHECK (version_id ~ '^[0-9a-f]{64}$'),
    state text NOT NULL CHECK (state IN ('staged', 'review_required', 'validated')),
    record_count integer NOT NULL CHECK (record_count >= 0),
    pending_reviews jsonb NOT NULL CHECK (jsonb_typeof(pending_reviews) = 'array'),
    PRIMARY KEY (document_id, version_id),
    UNIQUE (document_id, version_id, state),
    CHECK ((state = 'review_required') = (pending_reviews <> '[]'::jsonb)),
    CHECK (record_count > 0 OR state = 'review_required')
);

CREATE TABLE projection_rehearsal.records (
    document_id text,
    version_id text,
    ordinal integer NOT NULL CHECK (ordinal > 0),
    pdf_page integer NOT NULL CHECK (pdf_page > 0),
    record_id text NOT NULL CHECK (record_id ~ '^[0-9a-f]{64}$'),
    payload jsonb NOT NULL CHECK (jsonb_typeof(payload) = 'object'),
    PRIMARY KEY (document_id, version_id, ordinal),
    UNIQUE (document_id, version_id, record_id),
    FOREIGN KEY (document_id, version_id) REFERENCES projection_rehearsal.versions
);
CREATE INDEX records_by_page ON projection_rehearsal.records (document_id, version_id, pdf_page, ordinal);

-- A head can only point to a version that was activated, and only validated versions can be activated.
CREATE TABLE projection_rehearsal.publications (
    document_id text,
    version_id text,
    state text GENERATED ALWAYS AS ('validated'::text) STORED,
    PRIMARY KEY (document_id, version_id),
    FOREIGN KEY (document_id, version_id, state) REFERENCES projection_rehearsal.versions (document_id, version_id, state)
);
ALTER TABLE projection_rehearsal.documents ADD FOREIGN KEY (document_id, active_version)
    REFERENCES projection_rehearsal.publications (document_id, version_id);

CREATE VIEW projection_rehearsal.published_page_records AS
SELECT record.document_id, record.version_id, record.pdf_page, record.ordinal, record.payload
FROM projection_rehearsal.documents AS doc
JOIN projection_rehearsal.records AS record
  ON record.document_id = doc.document_id AND record.version_id = doc.active_version;

GRANT USAGE ON SCHEMA projection_rehearsal TO projection_sample_reader;
GRANT SELECT ON projection_rehearsal.published_page_records TO projection_sample_reader;
