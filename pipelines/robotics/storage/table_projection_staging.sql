-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Session-local only. This is not a migration for the robotics schema.
CREATE TEMP TABLE projection_records (
    record_id text PRIMARY KEY CHECK (record_id ~ '^[0-9a-f]{64}$'),
    document_id text NOT NULL CHECK (document_id ~ '^[0-9a-f]{64}$'),
    pdf_page integer NOT NULL CHECK (pdf_page > 0),
    kind text NOT NULL CHECK (kind IN ('table', 'notice')),
    notice_text text,
    UNIQUE (record_id, kind),
    CHECK ((kind = 'table' AND notice_text IS NULL) OR
           (kind = 'notice' AND notice_text IS NOT NULL AND length(btrim(notice_text)) > 0))
) ON COMMIT DROP;

CREATE INDEX projection_records_source_page ON pg_temp.projection_records (document_id, pdf_page);

CREATE TEMP TABLE projection_rows (
    record_id text NOT NULL,
    kind text GENERATED ALWAYS AS ('table'::text) STORED,
    row_number integer NOT NULL CHECK (row_number > 0),
    role text NOT NULL CHECK (role IN ('header', 'data')),
    PRIMARY KEY (record_id, row_number),
    FOREIGN KEY (record_id, kind) REFERENCES pg_temp.projection_records (record_id, kind)
) ON COMMIT DROP;

CREATE TEMP TABLE projection_cells (
    record_id text NOT NULL,
    row_number integer NOT NULL,
    column_number integer NOT NULL CHECK (column_number > 0),
    row_span integer NOT NULL CHECK (row_span > 0),
    column_span integer NOT NULL CHECK (column_span > 0),
    cell_text text NOT NULL,
    PRIMARY KEY (record_id, row_number, column_number),
    FOREIGN KEY (record_id, row_number) REFERENCES pg_temp.projection_rows (record_id, row_number)
) ON COMMIT DROP;

CREATE TEMP VIEW projection_page_records AS
SELECT
    record.document_id,
    record.pdf_page,
    record.record_id,
    jsonb_build_object(
        'record_id', record.record_id,
        'kind', record.kind,
        'source', jsonb_build_object('document_id', record.document_id, 'pdf_page', record.pdf_page)
    ) || CASE record.kind
        WHEN 'notice' THEN jsonb_build_object('text', record.notice_text)
        ELSE jsonb_build_object('rows', (
            SELECT jsonb_agg(jsonb_build_object(
                'number', projected_row.row_number,
                'role', projected_row.role,
                'cells', coalesce((
                    SELECT jsonb_agg(jsonb_build_object(
                        'column', cell.column_number,
                        'row_span', cell.row_span,
                        'column_span', cell.column_span,
                        'text', cell.cell_text
                    ) ORDER BY cell.column_number)
                    FROM pg_temp.projection_cells AS cell
                    WHERE cell.record_id = projected_row.record_id AND cell.row_number = projected_row.row_number
                ), '[]'::jsonb)
            ) ORDER BY projected_row.row_number)
            FROM pg_temp.projection_rows AS projected_row
            WHERE projected_row.record_id = record.record_id
        ))
    END AS payload
FROM pg_temp.projection_records AS record;
