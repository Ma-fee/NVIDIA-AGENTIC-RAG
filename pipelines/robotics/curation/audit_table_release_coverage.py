# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Audit full-PDF table review coverage against local source, parser and curated inventories."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections import defaultdict
from hashlib import file_digest
from pathlib import Path
from typing import Annotated
from typing import NamedTuple

from pydantic import Field
from pydantic import PositiveInt
from pydantic import TypeAdapter
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from pipelines.robotics.curation.audit_curated_quality import Report
from pipelines.robotics.curation.stage_table_projection import ReviewCase
from pipelines.robotics.curation.stage_table_projection import stage
from pipelines.robotics.curation.table_projection_contract import CONTENT_ID
from pipelines.robotics.curation.table_projection_contract import Contract
from pipelines.robotics.curation.table_projection_contract import StagingBundle


class IndexedPDF(Contract, extra="ignore"):
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    pages: PositiveInt
    pdf_path: str = Field(min_length=1)


class Location(NamedTuple):
    pdf_page: int
    part: str
    element_index: int
    bbox: tuple[int, ...]


_CID = TypeAdapter(Annotated[str, Field(pattern=CONTENT_ID)])


def _json(path: Path):
    return json.loads(path.read_bytes())


def _location(page, part, index, bbox, pages: int) -> Location:
    if (
        type(page) is not int
        or not 1 <= page <= pages
        or type(index) is not int
        or index < 0
        or not isinstance(part, str)
        or not isinstance(bbox, list)
        or len(bbox) != 4
        or any(type(value) is not int for value in bbox)
    ):
        raise ValueError("Invalid table occurrence coordinates")
    return Location(page, part, index, tuple(bbox))


def _raw_locations(parts: Path, doc: str, pages: int) -> dict[Location, bool]:
    locations = {}
    expected = 1
    # Sort numerically after checking canonical names; do not assume PDFs have <10,000 pages.
    ranges = []
    for part in parts.glob("pages_*"):
        state = _json(part / "state.json")
        start, end = state["page_start"], state["page_end"]
        if (
            state["status"] != "complete"
            or state["source_sha256"] != doc
            or type(start) is not int
            or type(end) is not int
            or not 1 <= start <= end <= pages
            or part.name != f"pages_{start:04d}_{end:04d}"
        ):
            raise ValueError("Part state does not match the source PDF")
        ranges.append((start, end, part))
    for start, end, part in sorted(ranges):
        artifacts = list((part / "output").glob("*_content_list.json"))
        if start != expected or len(artifacts) != 1:
            raise ValueError("Expected complete, non-overlapping parts with exactly one content list each")
        elements = _json(artifacts[0])
        if not isinstance(elements, list):
            raise ValueError("Expected a MinerU content list")
        for i, element in enumerate(elements):
            offset = element["page_idx"]
            if type(offset) is not int or not 0 <= offset <= end - start:
                raise ValueError("MinerU element falls outside its part")
            if element["type"] == "table":
                body = element.get("table_body")
                locations[_location(start + offset, part.name, i, element["bbox"], pages)] = bool(
                    isinstance(body, str) and body.strip()
                )
        expected = end + 1
    if expected != pages + 1:
        raise ValueError("Parts do not cover every PDF page")
    return locations


def _curated_locations(directory: Path, report: Report) -> dict[Location, list[str]]:
    table_locations = defaultdict(list)
    ids = set()
    with (directory / "chunks.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            chunk = json.loads(line)
            cid = _CID.validate_python(chunk["content_id"], strict=True)
            if cid in ids:
                raise ValueError("Duplicate curated chunk identifier")
            ids.add(cid)
            if chunk["kind"] != "table":
                continue
            occurrences = chunk["occurrences"]
            if not occurrences or any(not occurrence["sources"] for occurrence in occurrences):
                raise ValueError("Missing curated table source")
            for occurrence in occurrences:
                for loc in occurrence["sources"]:
                    key = _location(loc["pdf_page"], loc["part"], loc["element_index"], loc["bbox"], report.pdf_pages)
                    table_locations[key].append(cid)
    if len(ids) != report.counts.get("unique_exact_chunks"):
        raise ValueError("Curated chunk count differs from the report")
    return table_locations


def _compare(
    raw: dict[Location, bool],
    curated: dict[Location, list[str]],
    planned: set[tuple[int, str]],
    pending: set[tuple[int, str]],
) -> dict:
    # A review-plan key names a page and content ID, not an element index. It can
    # only clear an occurrence if it uniquely identifies one curated source on that page.
    keys = Counter((loc.pdf_page, cid) for loc, ids in curated.items() for cid in ids)
    dispositions = Counter()
    missing = []
    for loc in sorted(raw):
        ids = curated.get(loc, [])
        if not ids:
            dispositions["missing_curated_source"] += 1
            missing.append({**loc._asdict(), "has_table_body": raw[loc]})
        elif len(ids) != 1:
            dispositions["duplicate_curated_source"] += 1
        else:
            key = (loc.pdf_page, ids[0])
            if key in pending:
                dispositions["pending_review"] += 1
            elif keys[key] != 1:
                dispositions["ambiguous_review_key"] += 1
            elif key in planned:
                dispositions["accepted_review"] += 1
            else:
                dispositions["unreviewed"] += 1
    unmatched = planned - {(loc.pdf_page, cid) for loc in raw for cid in curated.get(loc, [])}
    orphan_count = len(curated.keys() - raw.keys())
    return {
        "raw_table_regions": len(raw),
        "curated_table_regions": len(curated),
        "dispositions": dict(sorted(dispositions.items())),
        "curated_regions_without_raw_match": orphan_count,
        "review_cases_without_raw_match": len(unmatched),
        "missing_curated_regions": missing,
        "local_table_review_complete": dispositions["accepted_review"] == len(raw) and not (orphan_count or unmatched),
    }


def _audit_document(
    root: Path, pdf: Path, entry: IndexedPDF, directory: Path, report: Report, planned, pending
) -> dict:
    relative = pdf.resolve().relative_to((root / "pdf_originals").resolve())
    with pdf.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != entry.sha256:
            raise ValueError("PDF hash differs from the index")
    with pdf.open("rb") as stream:
        pages = len(PdfReader(stream).pages)
    if pages != entry.pages or pages != report.pdf_pages:
        raise ValueError("PDF, index and curation report page counts disagree")
    parts = root / "parsed" / relative.parent / relative.stem / "mineru_vlm_parts"
    raw = _raw_locations(parts, entry.sha256, pages)
    curated = _curated_locations(directory, report)
    return {"pdf_pages": pages, **_compare(raw, curated, planned, pending)}


def audit(root: Path, cases: list[ReviewCase]) -> dict:
    index = TypeAdapter(list[IndexedPDF]).validate_json((root / "metadata/document_index.json").read_bytes())
    indexed = {entry.sha256 for entry in index}
    if not index or len(indexed) != len(index):
        raise ValueError("Expected a nonempty PDF index with unique documents")
    reports = {}
    curator_root = root / "curator_trials"
    for path in sorted(curator_root.glob("*/report.json")):
        report = Report.model_validate_json(path.read_bytes())
        if report.pdf_sha256 in reports or report.pdf_sha256 not in indexed:
            raise ValueError("Unexpected or duplicate curation report")
        reports[report.pdf_sha256] = (path.parent, report)
    planned = defaultdict(set)
    for case in cases:
        if case.document_id not in indexed:
            raise ValueError("Review case does not match the PDF index")
        planned[case.document_id].add((case.pdf_page, case.content_id))
    reviews = StagingBundle.model_validate(stage(curator_root, cases)).pending_reviews if cases else []
    pending = defaultdict(set)
    for review in reviews:
        pending[review.document_id].add((review.pdf_page, review.content_id))
    pdfs = defaultdict(list)
    for pdf in (root / "pdf_originals").rglob("*.pdf"):
        pdfs[pdf.name].append(pdf)
    documents = []
    for entry in index:
        doc = entry.sha256
        try:
            directory, report = reports[doc]
            # The reorganized local tree can differ from the acquisition path. Require
            # a single basename match and bind it to the index with the PDF digest.
            matches = pdfs[Path(entry.pdf_path).name]
            if len(matches) != 1:
                raise ValueError("Expected one local PDF with the indexed filename")
            result = _audit_document(root, matches[0], entry, directory, report, planned[doc], pending[doc])
        except (OSError, ValueError, TypeError, KeyError, PyPdfError) as exc:
            result = {"local_table_review_complete": False, "error_type": type(exc).__name__}
        documents.append({"document_id": doc, **result})
    dispositions: Counter[str] = Counter()
    for document in documents:
        dispositions.update(document.get("dispositions", {}))
    return {
        "scope": "local table-source coverage only; not full-document approval or proof of PDF fidelity",
        "documents_checked": len(documents),
        "documents_complete_for_detected_tables": sum(d["local_table_review_complete"] for d in documents),
        "document_inventory_errors": sum("error_type" in d for d in documents),
        "review_cases": len(cases),
        "pending_review_cases": len(reviews),
        "raw_table_regions": sum(d.get("raw_table_regions", 0) for d in documents),
        "curated_table_regions": sum(d.get("curated_table_regions", 0) for d in documents),
        "dispositions": dict(sorted(dispositions.items())),
        "curated_regions_without_raw_match": sum(d.get("curated_regions_without_raw_match", 0) for d in documents),
        "missing_curated_regions_with_body": sum(
            loc["has_table_body"] for d in documents for loc in d.get("missing_curated_regions", [])
        ),
        "review_cases_without_raw_match": sum(d.get("review_cases_without_raw_match", 0) for d in documents),
        "documents": documents,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("review_plan", type=Path)
    args = parser.parse_args()
    try:
        cases = TypeAdapter(list[ReviewCase]).validate_json(args.review_plan.read_bytes())
        result = audit(args.data_root, cases)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"error_type": type(exc).__name__}))
        return 2
    print(json.dumps(result, indent=2))
    return int(result["documents_complete_for_detected_tables"] != result["documents_checked"])


if __name__ == "__main__":
    raise SystemExit(main())
