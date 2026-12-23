# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the Curator TOC filter with a PDF-evidence rule without writing corpus data."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from collections import defaultdict
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic import TypeAdapter
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from pipelines.robotics.curation.audit_table_release_coverage import IndexedPDF
from pipelines.robotics.curation.table_projection_contract import Source
from pipelines.robotics.parsing.mineru_local_parts import iter_verified_parts

_LEGACY = {"目录", "Contents", "Table of contents"}
_LABELS = {"目录", "contents", "table of contents", "içindekiler"}
_IGNORED = {"header", "footer", "page_number"}
_ENTRY = re.compile(r"^(?:\S.*?\s+([0-9]+)|(?i:index|索引)\s+([0-9]+))$")
_MIN_ENTRIES = 2
Decision = Literal["retain", "exclude_toc", "pending_review"]


class ReviewPoint(Source):
    element_index: int = Field(ge=0)
    expected: Decision
    finding: str = Field(min_length=1)


@dataclass(frozen=True)
class Window:
    first: int
    end: int  # the next top-level bookmark starts here; end is excluded

    def includes(self, page: int) -> bool:
        return self.first <= page < self.end


def _label(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).casefold().replace("i\u0307", "i")
    return " ".join(folded.split())


def outline_window(reader: PdfReader) -> Window | None:
    # Nested bookmarks cannot establish a document-level TOC boundary.
    top = [entry for entry in reader.outline if not isinstance(entry, list)]
    hits = [i for i, entry in enumerate(top) if _label(entry.title) in _LABELS]
    if len(hits) != 1 or hits[0] == 0 or hits[0] + 1 == len(top):
        return None
    start = hits[0]
    before, first, end = (reader.get_destination_page_number(entry) + 1 for entry in top[start - 1 : start + 2])
    return Window(first, end) if 1 <= before < first < end <= len(reader.pages) else None


def link_centers(page) -> set[tuple[float, float]]:
    """Read internal PDF link rectangles in MinerU's normalized top-origin coordinates."""
    if page.rotation or tuple(page.cropbox) != tuple(page.mediabox):
        # No assumption about which transform an upstream parser used for these pages.
        return set()
    left, bottom, right, top = map(float, page.mediabox)
    if right <= left or top <= bottom:
        return set()
    centers = set()
    for ref in page.get("/Annots", []):
        link = ref.get_object()
        if link.get("/Subtype") != "/Link" or not link.get("/Rect"):
            continue
        action = link.get("/A")
        if "/Dest" not in link and (action is None or action.get_object().get("/S") != "/GoTo"):
            continue
        x1, y1, x2, y2 = map(float, link["/Rect"])
        x, y = (x1 + x2) / 2, (y1 + y2) / 2
        if left <= x <= right and bottom <= y <= top:
            centers.add(((x - left) / (right - left) * 1000, (top - y) / (top - bottom) * 1000))
    return centers


def _linked_entry_block(text: str, bbox, centers: set[tuple[float, float]], pages: int) -> bool:
    if not isinstance(bbox, list) or len(bbox) != 4 or any(type(value) is not int for value in bbox):
        return False
    left, top, right, bottom = bbox
    if not (0 <= left < right <= 1000 and 0 <= top < bottom <= 1000):
        return False
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < _MIN_ENTRIES or any(
        (match := _ENTRY.fullmatch(line)) is None or not 1 <= int(match[1] or match[2]) <= pages for line in lines
    ):
        return False
    # Publishers can add several overlapping links to one entry. Count bands, not rectangles.
    rows = 0
    last_y = -10.0
    for y in sorted(y for x, y in centers if left <= x <= right and top <= y <= bottom):
        if y - last_y >= 2:
            rows += 1
            last_y = y
    return rows >= max(_MIN_ENTRIES, (len(lines) + 1) // 2)


def classify_page(
    pdf_page: int,
    elements: list[dict],
    window: Window | None,
    centers: set[tuple[float, float]],
    pages: int,
    legacy: set[int],
    toc_confirmed: bool = False,
) -> dict[int, Decision]:
    """Classify only substantive elements; unresolved evidence never becomes exclusion."""
    labels = {
        i
        for i, e in enumerate(elements)
        if _label(e.get("text", "")) in _LABELS and (e["type"] == "header" or e.get("text_level"))
    }
    body = {i for i, e in enumerate(elements) if e["type"] not in _IGNORED}
    if window is None:
        return {i: "pending_review" if labels or i in legacy else "retain" for i in body}
    running_label = any(elements[i]["type"] == "header" for i in labels)
    if not window.includes(pdf_page):
        return {i: "pending_review" if running_label else "retain" for i in body}
    linked_entries = {
        i
        for i in body - labels
        if elements[i]["type"] == "text"
        and not elements[i].get("text_level")
        and _linked_entry_block(elements[i]["text"], elements[i].get("bbox"), centers, pages)
    }
    confirmed_heading = bool(labels and linked_entries)
    if toc_confirmed:
        return dict.fromkeys(body, "exclude_toc")
    decisions = {}
    for index in body:
        if index in linked_entries or (confirmed_heading and index in labels):
            decisions[index] = "exclude_toc"
        else:
            decisions[index] = "pending_review"
    return decisions


def _parts(parts: Path, doc: str, pages: int):
    # Keep source element order: a legacy TOC marker can affect all later elements.
    for part_name, start, end, elements in iter_verified_parts(parts, doc, pages):
        groups = defaultdict(list)
        previous = -1
        for index, element in enumerate(elements):
            offset = element["page_idx"]
            if type(offset) is not int or not 0 <= offset <= end - start or offset < previous:
                raise ValueError("Invalid or unordered MinerU element page")
            groups[start + offset].append((index, element))
            previous = offset
        yield from sorted(groups.items())


def _legacy_page(elements: list[dict], normalize, in_toc: bool) -> tuple[set[int], bool]:
    suppressed = set()
    for i, e in enumerate(elements):
        kind = e["type"]
        if kind in _IGNORED:
            continue
        raw = e.get({"text": "text", "aside_text": "text", "table": "table_body"}.get(kind, "content"), "")
        if raw:
            text = normalize(raw)
            if not text:
                continue
        else:
            text = ""
        if kind == "text" and e.get("text_level"):
            in_toc = text in _LEGACY
        if in_toc:
            suppressed.add(i)
    return suppressed, in_toc


def _audit_pdf(reader, parts: Path, doc: str, pages: int, points: list[ReviewPoint], normalize) -> dict:
    window = outline_window(reader)
    reviewed = {(point.pdf_page, point.element_index): point for point in points}
    outcomes = []
    changes: dict[str, Counter[str]] = defaultdict(Counter)
    nonempty_tables_recovered = 0
    changed_elements = []
    in_toc = False
    toc_confirmed = False
    for page, indexed in _parts(parts, doc, pages):
        elements = [element for _, element in indexed]
        legacy, in_toc = _legacy_page(elements, normalize, in_toc)
        centers = link_centers(reader.pages[page - 1]) if window and window.includes(page) else set()
        outcomes_for_page = classify_page(page, elements, window, centers, pages, legacy, toc_confirmed)
        toc_confirmed = toc_confirmed or any(decision == "exclude_toc" for decision in outcomes_for_page.values())
        for i, decision in outcomes_for_page.items():
            baseline = "exclude_toc" if i in legacy else "retain"
            kind = elements[i]["type"]
            changes[kind][f"{baseline}->{decision}"] += 1
            if baseline != decision:
                changed_elements.append(
                    {
                        "pdf_page": page,
                        "element_index": indexed[i][0],
                        "kind": kind,
                        "bbox": elements[i].get("bbox"),
                        "baseline": baseline,
                        "candidate": decision,
                    }
                )
            if i in legacy and decision == "retain" and kind == "table" and elements[i].get("table_body", "").strip():
                nonempty_tables_recovered += 1
            point = reviewed.pop((page, indexed[i][0]), None)
            if point:
                outcomes.append({**point.model_dump(), "baseline": baseline, "candidate": decision})
    outcomes.extend({**point.model_dump(), "baseline": None, "candidate": None} for point in reviewed.values())
    return {
        "outline_window": [window.first, window.end] if window else None,
        "changes_by_kind": dict(changes),
        "nonempty_table_regions_retained_after_legacy_exclusion": nonempty_tables_recovered,
        "changed_elements": changed_elements,
        "reviewed_points": outcomes,
    }


def audit(root: Path, points: list[ReviewPoint], normalize) -> dict:
    index = TypeAdapter(list[IndexedPDF]).validate_json((root / "metadata/document_index.json").read_bytes())
    docs = {entry.sha256 for entry in index}
    keys = {(point.document_id, point.pdf_page, point.element_index) for point in points}
    if (
        not index
        or len(docs) != len(index)
        or not points
        or len(keys) != len(points)
        or any(k[0] not in docs for k in keys)
    ):
        raise ValueError("Expected unique indexed documents and review points")
    grouped = defaultdict(list)
    for point in points:
        grouped[point.document_id].append(point)
    pdf_root = (root / "pdf_originals").resolve()
    pdfs = defaultdict(list)
    for pdf in pdf_root.rglob("*.pdf"):
        pdfs[pdf.name].append(pdf)
    documents = []
    for entry in index:
        doc = entry.sha256
        try:
            matches = pdfs[Path(entry.pdf_path).name]
            if len(matches) != 1:
                raise ValueError("Expected one local PDF with the indexed filename")
            pdf = matches[0].resolve()
            rel = pdf.relative_to(pdf_root)
            with pdf.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != doc:
                    raise ValueError("PDF digest differs from the index")
                stream.seek(0)
                reader = PdfReader(stream)
                if len(reader.pages) != entry.pages:
                    raise ValueError("PDF page count differs from the index")
                parts = root / "parsed" / rel.parent / rel.stem / "mineru_vlm_parts"
                result = _audit_pdf(reader, parts, doc, entry.pages, grouped[doc], normalize)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, PyPdfError) as exc:
            result = {"error_type": type(exc).__name__}
        documents.append({"document_id": doc, **result})
    changes: dict[str, Counter[str]] = defaultdict(Counter)
    for document in documents:
        for kind, counts in document.get("changes_by_kind", {}).items():
            changes[kind].update(counts)
    return {
        "scope": "offline exclusions and review signals only; no curated corpus was generated",
        "documents_checked": len(index),
        "document_errors": sum("error_type" in d for d in documents),
        "documents_with_outline_window": sum(bool(d.get("outline_window")) for d in documents),
        "review_points": len(points),
        "review_matches": sum(p["expected"] == p["candidate"] for d in documents for p in d.get("reviewed_points", [])),
        "changes_by_kind": dict(changes),
        "nonempty_table_regions_retained_after_legacy_exclusion": sum(
            d.get("nonempty_table_regions_retained_after_legacy_exclusion", 0) for d in documents
        ),
        "documents": documents,
        "changed_elements": [
            {"document_id": d["document_id"], **item} for d in documents for item in d.get("changed_elements", [])
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("review_points", type=Path)
    args = parser.parse_args()
    try:
        from pipelines.robotics.curation.curate_mineru_document import load_curator_modifiers

        points = TypeAdapter(list[ReviewPoint]).validate_json(args.review_points.read_bytes())
        line_remover, newline, unicode_fix = load_curator_modifiers()

        def normalize(value):
            return newline.modify_document(line_remover.modify_document(unicode_fix.modify_document(value))).strip()

        result = audit(args.data_root, points, normalize)
    except (OSError, RuntimeError, ValueError, TypeError, ImportError) as exc:
        print(json.dumps({"error_type": type(exc).__name__}))
        return 2
    print(json.dumps(result, indent=2))
    return int(bool(result["document_errors"] or result["review_matches"] != result["review_points"]))


if __name__ == "__main__":
    raise SystemExit(main())
