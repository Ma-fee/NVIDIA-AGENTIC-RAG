# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import hashlib
import json
import time
from threading import Event

import httpx
import pytest
from fastapi.testclient import TestClient
from robotics_knowledge.domain.models import Chunk
from robotics_knowledge.domain.models import Document
from robotics_knowledge.domain.models import ImageAsset
from robotics_knowledge.domain.models import Section
from robotics_knowledge.interfaces.retrieval_api import create_app

MODEL = "Qwen/Qwen3-VL-Embedding-8B"


class FakeCatalog:
    def __init__(self, docs, sections, chunks, images):
        self._docs = docs
        self._sections = sections
        self._chunks = chunks
        self._images = images

    def documents(self, curated_only=True):
        return list(self._docs)

    def document(self, document_id, curated_only=True):
        return next((d for d in self._docs if d.id == document_id), None)

    def sections(self, document_id):
        return list(self._sections.get(document_id, []))

    def chunks(self, document_id):
        return list(self._chunks.get(document_id, []))

    def image_assets(self, document_id):
        return list(self._images.get(document_id, []))


class FakeObjects:
    def __init__(self, objects):
        self.objects = objects
        self.fail_keys = set()

    def object_identity(self, key):
        if key in self.fail_keys or key not in self.objects:
            raise RuntimeError("Image object is unavailable")
        raw = self.objects[key]
        return f"{len(raw)}:{hashlib.sha256(raw).hexdigest()}"

    def read_bytes(self, key):
        if key in self.fail_keys or key not in self.objects:
            raise RuntimeError("Image object is unavailable")
        return self.objects[key]

    def content_type(self, key):
        return "image/png"


@pytest.fixture
def setup(tmp_path, monkeypatch):
    document_id = "a" * 64
    docs = [
        Document(
            id=document_id,
            code="DOC-1",
            title="Manual",
            category="Maintenance",
            language="zh",
            page_count=2,
            revision="A",
            source_filename="manual.pdf",
            source_object_key="source/manual.pdf",
        )
    ]
    sections = {
        document_id: [
            Section("s1", 0, None, "Root", None, [1], []),
            Section("s2", 1, None, "Child", "s1", [1], []),
            Section("s3", 2, None, "Other", None, [2], []),
        ]
    }
    chunks = {
        document_id: [
            Chunk("1", "text", "motor", [{"section_id": "s2", "sources": [{"pdf_page": 1}]}]),
            Chunk("2", "table", "<table>torque</table>", [{"section_id": "s3", "sources": [{"pdf_page": 2}]}]),
        ]
    }
    images = {
        document_id: [
            ImageAsset(
                "img1",
                [10, 10],
                "images/diagram.png",
                [{"section_id": "s2", "pdf_page": 1, "role": "image"}],
            )
        ]
    }
    catalog = FakeCatalog(docs, sections, chunks, images)
    objects = FakeObjects({"images/diagram.png": b"fake-png"})
    monkeypatch.setenv("ROBOTICS_INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("SILICONFLOW_API_KEY", "test-key")
    monkeypatch.setenv("ROBOTICS_EMBED_CONCURRENCY", "2")
    monkeypatch.setenv("ROBOTICS_QUEUE_SIZE", "1")
    return document_id, catalog, objects


class FakeAPI:
    def __init__(self):
        self.calls = 0
        self.current = 0
        self.peak = 0
        self.fail = False

    async def __call__(self, request):
        self.calls += 1
        self.current += 1
        self.peak = max(self.peak, self.current)
        await asyncio.sleep(0.03)
        self.current -= 1
        if self.fail:
            return httpx.Response(401, json={"message": "must not leak"})
        payload = json.loads(request.content)
        assert payload["model"] == MODEL
        return httpx.Response(200, json={"data": [{"embedding": [1.0, 0.5, 0.25]}]})


def wait_for_job(client, job_id):
    for _ in range(200):
        job = client.get(f"/ingestions/{job_id}").json()
        if job["status"] not in ("queued", "running"):
            return job
        time.sleep(0.03)
    pytest.fail("Ingestion timed out")


def ingest(client, doc_id):
    response = client.post("/ingestions", json={"document_id": doc_id})
    assert response.status_code == 202
    return wait_for_job(client, response.json()["job_id"])


def test_end_to_end_concurrency_resume_navigation_and_search(setup):
    doc_id, catalog, objects = setup
    fake = FakeAPI()
    app = create_app(transport=httpx.MockTransport(fake), catalog=catalog, objects=objects)
    with TestClient(app) as client:
        assert client.get("/health").json()["embedding_configured"]
        assert client.get("/documents").json()[0]["status"] == "not_indexed"
        assert client.get(f"/documents/{doc_id}/sections/s1").json()["children"][0]["id"] == "s2"
        job = ingest(client, doc_id)
        assert (job["status"], job["processed"], job["embedded"], job["failed"]) == ("complete", 3, 3, 0)
        assert fake.peak == 2
        assert fake.calls == 3
        job = ingest(client, doc_id)
        assert (job["status"], job["skipped"]) == ("complete", 3)
        assert fake.calls == 3
        response = client.post("/search", json={"query": "motor", "document_id": doc_id, "section_id": "s1"})
        assert response.status_code == 200, response.text
        result = response.json()["results"]
        assert [x["text"] for x in result["text"]] == ["motor"]
        assert result["text"][0]["source_filename"] == "manual.pdf"
        assert len(result["image"]) == 1
        assert client.get(result["image"][0]["image_url"]).content == b"fake-png"
        result = client.post(
            "/search", json={"query": "motor", "document_id": doc_id, "section_id": "s1", "include_descendants": False}
        ).json()["results"]
        assert result == {"text": [], "image": []}
        assert client.get("/images/not-a-real-id").status_code == 404
        assert client.post("/search", json={"query": " ", "section_id": "s1"}).status_code == 422


def test_chunk_search_scopes_to_section_and_descendants(setup):
    doc_id, catalog, objects = setup
    app = create_app(transport=httpx.MockTransport(FakeAPI()), catalog=catalog, objects=objects)
    with TestClient(app) as client:
        assert ingest(client, doc_id)["status"] == "complete"
        assert client.get("/documents").json()[0]["status"] == "ready"
        assert [section["id"] for section in client.get(f"/documents/{doc_id}/sections").json()] == ["s1", "s2", "s3"]
        request = {"query": "motor", "document_id": doc_id, "section_id": "s1"}
        response = client.post("/chunk-search", json=request)
        assert response.status_code == 200
        (chunk,) = response.json()["chunks"]
        assert chunk["id"] == hashlib.sha256(f"{doc_id}:text:1".encode()).hexdigest()
        assert chunk["text"] == "motor"
        assert chunk["pages"] == [1]
        response = client.post("/chunk-search", json={**request, "include_descendants": False})
        assert response.status_code == 200 and response.json()["chunks"] == []
        assert client.post("/chunk-search", json={"query": "motor", "section_id": "s1"}).status_code == 422
        assert client.post("/chunk-search", json={**request, "section_id": "missing"}).status_code == 404


def test_chunk_search_supports_independent_rankers_and_exclusion(setup):
    doc_id, catalog, objects = setup
    app = create_app(transport=httpx.MockTransport(FakeAPI()), catalog=catalog, objects=objects)
    with TestClient(app) as client:
        assert ingest(client, doc_id)["status"] == "complete"
        chunk_id = hashlib.sha256(f"{doc_id}:text:1".encode()).hexdigest()
        bm25 = client.post("/chunk-search", json={"query": "motor", "ranking": "bm25"})
        assert bm25.status_code == 200, bm25.text
        assert bm25.json()["ranking"] == "bm25"
        assert [row["id"] for row in bm25.json()["chunks"]] == [chunk_id]
        dense = client.post("/chunk-search", json={"query": "motor", "ranking": "dense"})
        assert dense.status_code == 200, dense.text
        assert dense.json()["ranking"] == "dense"
        excluded = client.post(
            "/chunk-search", json={"query": "motor", "ranking": "hybrid", "exclude_chunk_ids": [chunk_id]}
        )
        assert excluded.status_code == 200, excluded.text
        assert chunk_id not in {row["id"] for row in excluded.json()["chunks"]}
        assert client.post("/chunk-search", json={"query": "motor", "ranking": "bad"}).status_code == 422


def test_section_chunks_reads_toc_scope_in_order_without_search(setup):
    doc_id, catalog, objects = setup
    catalog._sections[doc_id].append(Section("s4", 3, None, "More", "s2", [2], []))
    catalog._chunks[doc_id].append(Chunk("3", "text", "speed", [{"section_id": "s4", "sources": [{"pdf_page": 2}]}]))
    fake = FakeAPI()
    app = create_app(transport=httpx.MockTransport(fake), catalog=catalog, objects=objects)
    with TestClient(app) as client:
        assert ingest(client, doc_id)["status"] == "complete"
        calls_after_ingestion = fake.calls
        request = {"document_id": doc_id, "section_id": "s1", "limit": 1, "include_descendants": True}
        payload = client.post("/section-chunks", json=request).json()
        assert payload["total"] == 2 and payload["has_more"] is True
        assert payload["chunks"][0]["text"] == "motor"
        payload = client.post("/section-chunks", json={**request, "offset": 1}).json()
        assert payload["chunks"][0]["text"] == "speed"
        assert payload["has_more"] is False
        assert fake.calls == calls_after_ingestion


def test_index_identity_and_scoped_search_contract(setup):
    doc_id, catalog, objects = setup
    app = create_app(transport=httpx.MockTransport(FakeAPI()), catalog=catalog, objects=objects)
    text_id = hashlib.sha256(f"{doc_id}:text:1".encode()).hexdigest()
    image_id = hashlib.sha256(f"{doc_id}:image:img1".encode()).hexdigest()
    text_occurrences = [{"section_id": "s2", "sources": [{"pdf_page": 1}]}]
    image_occurrences = [{"section_id": "s2", "pdf_page": 1, "role": "image"}]
    with TestClient(app) as client:
        assert ingest(client, doc_id)["status"] == "complete"
        index = app.state.service.index
        assert index.item_fingerprint(text_id) == hashlib.sha256(f"{MODEL}\0motor".encode()).hexdigest()
        identity = objects.object_identity("images/diagram.png")
        assert index.item_fingerprint(image_id) == hashlib.sha256(f"{MODEL}\0{identity}".encode()).hexdigest()

        response = client.post("/search", json={"query": "motor", "document_id": doc_id, "section_id": "s2"})
        assert response.status_code == 200
        payload = response.json()
        assert set(payload) == {"model", "results"} and payload["model"] == MODEL
        (text,) = payload["results"]["text"]
        (image,) = payload["results"]["image"]
        common = {"document_id": doc_id, "document_title": "Manual", "source_filename": "manual.pdf"}
        assert text.pop("lexical_score") > 0
        assert text == {
            **common,
            "id": text_id,
            "type": "text",
            "text": "motor",
            "score": pytest.approx(2.5 / 61),
            "occurrences": text_occurrences,
            "image_url": None,
            "dense_score": pytest.approx(1.0),
            "images": [],
        }
        assert image == {
            **common,
            "id": image_id,
            "type": "image",
            "text": "",
            "score": pytest.approx(1.0),
            "dense_score": pytest.approx(1.0),
            "occurrences": image_occurrences,
            "image_url": f"/images/{image_id}",
            "linked_chunks": [
                {"content_id": "1", "type": "text", "text": "motor", "pages": [1], "section_ids": ["s2"]}
            ],
        }


def test_retrieval_service_shutdown_closes_owned_resources():
    import asyncio

    class Resource:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    from robotics_knowledge.application.retrieval.service import RetrievalOptions
    from robotics_knowledge.application.retrieval.service import RetrievalService

    resources = [Resource() for _ in range(3)]
    service = RetrievalService(
        options=RetrievalOptions(model=MODEL, workers=1, queue_size=1, embedding_configured=False),
        catalog=resources[0],
        objects=Resource(),
        embedder=Resource(),
        index=resources[1],
        vectors=resources[2],
    )
    asyncio.run(service.shutdown())
    assert all(resource.closed for resource in (*resources, service.objects, service.embedder))


def test_missing_key_and_api_errors_do_not_leak(setup, monkeypatch):
    doc_id, catalog, objects = setup
    monkeypatch.setenv("SILICONFLOW_API_KEY", "")
    app = create_app(transport=httpx.MockTransport(FakeAPI()), catalog=catalog, objects=objects)
    with TestClient(app) as client:
        assert not client.get("/health").json()["embedding_configured"]
        assert client.post("/ingestions", json={"document_id": doc_id}).status_code == 503
        assert client.post("/search", json={"query": "motor"}).status_code == 503
        assert client.post("/chunk-search", json={"query": "motor", "ranking": "bm25"}).status_code == 200
        assert client.post("/chunk-search", json={"query": "motor", "ranking": "dense"}).status_code == 503
    monkeypatch.setenv("SILICONFLOW_API_KEY", "test-key")
    fake = FakeAPI()
    fake.fail = True
    app = create_app(transport=httpx.MockTransport(fake), catalog=catalog, objects=objects)
    with TestClient(app) as client:
        job = ingest(client, doc_id)
        assert job["status"] == "failed" and job["failed"] == 3
        assert "must not leak" not in json.dumps(job)
        assert client.post("/search", json={"query": "motor"}).status_code == 502


def test_shutdown_marks_running_ingestion_interrupted_and_retryable(setup):
    doc_id, catalog, objects = setup
    started = Event()

    async def waiting_provider(_request):
        started.set()
        await asyncio.Event().wait()

    app = create_app(transport=httpx.MockTransport(waiting_provider), catalog=catalog, objects=objects)
    with TestClient(app) as client:
        response = client.post("/ingestions", json={"document_id": doc_id})
        assert response.status_code == 202
        job_id = response.json()["job_id"]
        assert started.wait(timeout=5), "ingestion never reached the mock embedder"
        assert client.get("/health").json()["active_ingestion"] is True
        assert client.get(f"/ingestions/{job_id}").json()["status"] == "running"
        assert client.post("/ingestions", json={"document_id": doc_id}).status_code == 409

    job = app.state.service.index.job(job_id)
    assert job["status"] == "interrupted" and job["error"] == "Service stopped"
    assert app.state.service.index.index_status(doc_id) == "partial"

    retry_app = create_app(transport=httpx.MockTransport(FakeAPI()), catalog=catalog, objects=objects)
    with TestClient(retry_app) as client:
        assert ingest(client, doc_id)["status"] == "complete"
        assert client.get("/documents").json()[0]["status"] == "ready"


def test_retry_repairs_missing_vector_and_missing_object_errors(setup):
    doc_id, catalog, objects = setup
    fake = FakeAPI()
    app = create_app(transport=httpx.MockTransport(fake), catalog=catalog, objects=objects)
    with TestClient(app) as client:
        assert ingest(client, doc_id)["status"] == "complete"
        service = app.state.service
        item = service.index.all("SELECT id FROM items WHERE kind='text'")[0]
        service.vectors.delete("text", [item["id"]])
        job = ingest(client, doc_id)
        assert (job["embedded"], job["reused"]) == (0, 1)
        assert fake.calls == 3
        objects.fail_keys.add("images/diagram.png")
        assert ingest(client, doc_id)["status"] == "failed"
        assert client.post("/search", json={"query": "motor", "document_id": doc_id}).status_code == 409


@pytest.mark.parametrize(
    ("image_pages", "expected_pages", "expected_page"),
    [([2, 7], [7], 7), ([2, 6, 7], [6, 7], None), ([2], [], None)],
)
def test_search_links_text_images_bidirectionally(tmp_path, monkeypatch, image_pages, expected_pages, expected_page):
    document_id = "b" * 64
    docs = [
        Document(
            id=document_id,
            code="DOC-2",
            title="Motor manual",
            category="Maintenance",
            language="en",
            page_count=7,
            revision="A",
            source_filename="motor-manual.pdf",
            source_object_key="source/motor-manual.pdf",
        )
    ]
    sections = {document_id: [Section("s1", 0, "1", "Motor", None, [6, 7], [])]}
    table_text = '<table><tr><td><img src="images/diagram.png"/></td><td>motor</td></tr></table>'
    occurrences = [{"section_id": "s1", "sources": [{"pdf_page": 6}, {"pdf_page": 7}]}]
    chunks = {
        document_id: [
            Chunk("nav1", "navigation", "Contents\n![diagram](images/diagram.png)", occurrences),
            Chunk("t1", "table", table_text, occurrences),
        ]
    }
    images = {
        document_id: [
            ImageAsset(
                "img1",
                [10, 10],
                "images/diagram.png",
                [{"section_id": "s1", "pdf_page": page, "role": "image"} for page in image_pages],
            )
        ]
    }
    catalog = FakeCatalog(docs, sections, chunks, images)
    objects = FakeObjects({"images/diagram.png": b"fake-png"})
    monkeypatch.setenv("ROBOTICS_INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("SILICONFLOW_API_KEY", "test-key")
    app = create_app(transport=httpx.MockTransport(FakeAPI()), catalog=catalog, objects=objects)
    with TestClient(app) as client:
        assert ingest(client, document_id)["status"] == "complete"

        text_result = client.post("/search", json={"query": "motor", "document_id": document_id, "top_k": 5}).json()[
            "results"
        ]["text"][0]
        assert text_result["type"] == "table"
        assert len(text_result["images"]) == 1
        linked_image = text_result["images"][0]
        assert linked_image["asset_id"] == "img1"
        assert linked_image["ref"] == "diagram.png"
        assert linked_image["page"] == expected_page
        assert linked_image["pages"] == expected_pages
        assert [o["pdf_page"] for o in linked_image["occurrences"]] == image_pages
        assert client.get(linked_image["image_url"]).content == b"fake-png"

        image_result = client.post(
            "/search",
            json={"query": "diagram", "document_id": document_id, "modality": "image", "top_k": 5},
        ).json()["results"]["image"][0]
        assert len(image_result["linked_chunks"]) == 1
        assert image_result["linked_chunks"][0]["content_id"] == "t1"
        assert image_result["linked_chunks"][0]["pages"] == [6, 7]
        assert image_result["linked_chunks"][0]["section_ids"] == ["s1"]


def test_search_rewrites_table_image_refs_and_adds_table_metadata(tmp_path, monkeypatch):
    document_id = "c" * 64
    docs = [
        Document(
            id=document_id,
            code="DOC-3",
            title="Table manual",
            category="Maintenance",
            language="en",
            page_count=7,
            revision="A",
            source_filename="table-manual.pdf",
            source_object_key="source/table-manual.pdf",
        )
    ]
    sections = {document_id: [Section("s1", 0, "1", "Motor", None, [7], [])]}
    table_text = (
        "<table><tr><th>Model</th><th>Code</th></tr>"
        "<tr><td>IRB 360</td><td>3HAC030005-010</td></tr>"
        '<tr><td><img src="images/diagram.png"/></td><td>motor</td></tr></table>'
    )
    chunks = {document_id: [Chunk("t1", "table", table_text, [{"section_id": "s1", "sources": [{"pdf_page": 7}]}])]}
    images = {
        document_id: [
            ImageAsset(
                "img1",
                [10, 10],
                "library/images/" + "a" * 64 + ".jpg",
                [{"section_id": "s1", "pdf_page": 7, "role": "image"}],
                content_sha256="a" * 64,
                source_name="diagram.png",
            )
        ]
    }
    catalog = FakeCatalog(docs, sections, chunks, images)
    objects = FakeObjects({"library/images/" + "a" * 64 + ".jpg": b"fake-png"})
    monkeypatch.setenv("ROBOTICS_INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("SILICONFLOW_API_KEY", "test-key")
    app = create_app(transport=httpx.MockTransport(FakeAPI()), catalog=catalog, objects=objects)
    with TestClient(app) as client:
        assert ingest(client, document_id)["status"] == "complete"
        response = client.post("/search", json={"query": "3HAC030005-010", "document_id": document_id, "top_k": 5})
        assert response.status_code == 200, response.text
        entry = response.json()["results"]["text"][0]
        assert entry["type"] == "table"
        assert entry["lexical_score"] > 0
        assert entry["table"]["row_count"] == 3
        assert entry["table"]["headers"] == ["Model", "Code"]
        assert entry["table"]["requires_html_context"] is False
        assert entry["table"]["matched_rows"][0]["row_index"] == 1
        assert "3HAC030005-010" in entry["table"]["matched_rows"][0]["text"]
        assert len(entry["images"]) == 1
        assert '<img src="/images/' in entry["text"]


def test_cross_document_image_reuse_and_public_base_url(tmp_path, monkeypatch):
    first_doc = "d" * 64
    second_doc = "e" * 64
    docs = [
        Document(
            id=first_doc,
            code="DOC-4",
            title="First manual",
            category="Maintenance",
            language="en",
            page_count=1,
            revision="A",
            source_filename="first.pdf",
            source_object_key="source/first.pdf",
        ),
        Document(
            id=second_doc,
            code="DOC-5",
            title="Second manual",
            category="Maintenance",
            language="en",
            page_count=1,
            revision="A",
            source_filename="second.pdf",
            source_object_key="source/second.pdf",
        ),
    ]
    sections = {doc_id: [Section("s1", 0, "1", "Root", None, [1], [])] for doc_id in (first_doc, second_doc)}
    images = {
        first_doc: [ImageAsset("img1", [1, 1], "images/first.png", [{"section_id": "s1", "pdf_page": 1}])],
        second_doc: [ImageAsset("img2", [1, 1], "images/second.png", [{"section_id": "s1", "pdf_page": 1}])],
    }
    catalog = FakeCatalog(docs, sections, {first_doc: [], second_doc: []}, images)
    objects = FakeObjects({"images/first.png": b"same-image", "images/second.png": b"same-image"})
    monkeypatch.setenv("ROBOTICS_INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("SILICONFLOW_API_KEY", "test-key")
    monkeypatch.setenv("ROBOTICS_PUBLIC_BASE_URL", "http://public.test")
    fake = FakeAPI()
    app = create_app(transport=httpx.MockTransport(fake), catalog=catalog, objects=objects)
    with TestClient(app) as client:
        assert ingest(client, first_doc)["embedded"] == 1
        second_job = ingest(client, second_doc)
        assert (second_job["embedded"], second_job["reused"]) == (0, 1)
        assert fake.calls == 1
        result = client.post("/search", json={"query": "image", "document_id": first_doc, "modality": "image"}).json()[
            "results"
        ]["image"]
        assert result[0]["image_url"].startswith("http://public.test/images/")
