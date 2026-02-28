from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from lightrag.api.routers import document_routes


class FakeRAG:
    def __init__(self) -> None:
        self.enqueued_docs = []
        self.enqueued_errors = []

    async def apipeline_enqueue_documents(self, content, file_paths=None, track_id=None):
        self.enqueued_docs.append(
            {"content": content, "file_paths": file_paths, "track_id": track_id}
        )

    async def apipeline_enqueue_error_documents(self, error_files, track_id):
        self.enqueued_errors.append({"error_files": error_files, "track_id": track_id})


def _set_global_args(**kwargs):
    # Provide required defaults referenced by document_routes
    defaults = dict(
        document_loading_engine="DEFAULT",
        pdf_decrypt_password=None,
        llm_binding_host="http://example/v1",
        llm_binding_api_key=None,
        timeout=2400,
        # OCR defaults
        ocr_enable=False,
        ocr_model="vision-vlm",
        ocr_base_url="http://example/v1",
        ocr_api_key=None,
        ocr_max_pages=2,
        ocr_dpi=100,
        ocr_concurrency=1,
        ocr_min_chars=5,
    )
    defaults.update(kwargs)
    document_routes.global_args = SimpleNamespace(**defaults)


@pytest.mark.asyncio
async def test_pdf_empty_extraction_uses_ocr_and_enqueues(tmp_path: Path, monkeypatch):
    _set_global_args(ocr_enable=True)

    # Create a dummy PDF file
    pdf_path = tmp_path / "scan.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 dummy")

    rag = FakeRAG()

    # Force pypdf extractor to return empty
    monkeypatch.setattr(document_routes, "_extract_pdf_pypdf", lambda *args, **kw: "")
    # Pretend OCR deps exist
    monkeypatch.setattr(document_routes, "is_ocr_deps_available", lambda: True)
    # Mock OCR result
    monkeypatch.setattr(document_routes, "ocr_pdf", lambda *args, **kw: asyncio.sleep(0, result="HELLO OCR"))

    ok, _track = await document_routes.pipeline_enqueue_file(rag, pdf_path)

    assert ok is True
    assert len(rag.enqueued_docs) == 1
    assert rag.enqueued_docs[0]["content"] == "HELLO OCR"
    assert len(rag.enqueued_errors) == 0


@pytest.mark.asyncio
async def test_pdf_whitespace_extraction_uses_ocr_and_enqueues(tmp_path: Path, monkeypatch):
    _set_global_args(ocr_enable=True)

    pdf_path = tmp_path / "scan2.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 dummy")

    rag = FakeRAG()

    # Whitespace extraction
    monkeypatch.setattr(document_routes, "_extract_pdf_pypdf", lambda *args, **kw: "   \n\t")
    monkeypatch.setattr(document_routes, "is_ocr_deps_available", lambda: True)
    monkeypatch.setattr(document_routes, "ocr_pdf", lambda *args, **kw: asyncio.sleep(0, result="TEXT FROM OCR"))

    ok, _track = await document_routes.pipeline_enqueue_file(rag, pdf_path)

    assert ok is True
    assert len(rag.enqueued_docs) == 1
    assert rag.enqueued_docs[0]["content"] == "TEXT FROM OCR"
    assert len(rag.enqueued_errors) == 0


@pytest.mark.asyncio
async def test_image_upload_requires_ocr_enabled(tmp_path: Path, monkeypatch):
    _set_global_args(ocr_enable=False)

    img_path = tmp_path / "page.png"
    img_path.write_bytes(b"\x89PNG\r\n\x1a\n dummy")

    rag = FakeRAG()

    ok, _track = await document_routes.pipeline_enqueue_file(rag, img_path)

    assert ok is False
    assert len(rag.enqueued_docs) == 0
    assert len(rag.enqueued_errors) == 1
    err = rag.enqueued_errors[0]["error_files"][0]
    assert "requires OCR" in err["original_error"]


@pytest.mark.asyncio
async def test_image_upload_with_ocr_enabled_enqueues(tmp_path: Path, monkeypatch):
    _set_global_args(ocr_enable=True)

    img_path = tmp_path / "page2.jpg"
    img_path.write_bytes(b"\xff\xd8\xff dummy jpg")

    rag = FakeRAG()

    monkeypatch.setattr(document_routes, "ocr_image_file", lambda *args, **kw: asyncio.sleep(0, result="IMG OCR"))

    ok, _track = await document_routes.pipeline_enqueue_file(rag, img_path)

    assert ok is True
    assert len(rag.enqueued_docs) == 1
    assert rag.enqueued_docs[0]["content"] == "IMG OCR"
    assert len(rag.enqueued_errors) == 0