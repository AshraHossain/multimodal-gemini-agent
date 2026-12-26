"""Tests for pymupdf PDF/SVG rendering and VisualAssetStore persistence."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.main import app, reset_rate_limiter
from app.services import atlas, visual_store


def _make_real_pdf(num_pages: int) -> bytes:
    """Create a genuine multi-page PDF in memory using pymupdf."""
    doc = pymupdf.open()
    for idx in range(1, num_pages + 1):
        page = doc.new_page(width=300, height=200)
        page.insert_text((36, 72), f"Page {idx}: Q{idx} Revenue ${idx * 2}M", fontsize=14)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_MOCK", "1")
    monkeypatch.setenv("ATLAS_MOCK", "1")
    monkeypatch.delenv("VISUAL_STORE_DIR", raising=False)
    monkeypatch.delenv("API_AUTH_TOKEN", raising=False)
    reset_rate_limiter()
    atlas.reset_memory_store()
    visual_store.reset_visual_store()


@pytest.mark.unit
def test_render_real_multipage_pdf_produces_png_pages():
    pdf_bytes = _make_real_pdf(3)
    pages = visual_store.render_visual_pages(pdf_bytes, mime_type="application/pdf")
    assert len(pages) == 3
    for chunk_bytes, chunk_mime in pages:
        assert chunk_mime == "image/png"
        assert chunk_bytes.startswith(b"\x89PNG")


@pytest.mark.unit
def test_render_pdf_exceeding_max_pages_raises_limit_error():
    pdf_bytes = _make_real_pdf(visual_store.MAX_PDF_PAGES + 1)
    with pytest.raises(visual_store.PDFPageLimitError):
        visual_store.render_visual_pages(pdf_bytes, mime_type="application/pdf")


@pytest.mark.unit
def test_render_synthetic_pdf_falls_back_to_page_marker_split():
    synthetic = (
        b"%PDF-1.7\n"
        b"1 0 obj << /Type /Page /Contents (ARR $18M) >> endobj\n"
        b"2 0 obj << /Type /Page /Contents (NRR 124%) >> endobj\n"
    )
    pages = visual_store.render_visual_pages(synthetic, mime_type="application/pdf")
    assert len(pages) == 2
    assert all(mime == "application/pdf" for _, mime in pages)


@pytest.mark.unit
def test_render_synthetic_pdf_enforces_max_pdf_pages_cap():
    bomb = b"%PDF-1.7\n" + (b"/Type /Page\n" * (visual_store.MAX_PDF_PAGES + 1))
    with pytest.raises(visual_store.PDFPageLimitError):
        visual_store.render_visual_pages(bomb, mime_type="application/pdf")


@pytest.mark.unit
def test_render_svg_rasterizes_when_requested():
    svg = (
        b'<svg xmlns="http://www.w3.org/2000/svg" width="64" height="32">'
        b'<text x="5" y="20">ARR</text></svg>'
    )
    raw = visual_store.render_visual_pages(svg, mime_type="image/svg+xml", rasterize_svg=False)
    assert raw == [(svg, "image/svg+xml")]

    raster = visual_store.render_visual_pages(svg, mime_type="image/svg+xml", rasterize_svg=True)
    assert len(raster) == 1
    assert raster[0][1] == "image/png"
    assert raster[0][0].startswith(b"\x89PNG")


@pytest.mark.unit
def test_render_empty_payload_raises_value_error():
    with pytest.raises(ValueError):
        visual_store.render_visual_pages(b"", mime_type="image/png")


@pytest.mark.unit
def test_visual_store_memory_roundtrip_and_reset():
    assert visual_store.get_visual_store_mode() == "in-memory"
    visual_store.store_visual_asset("chart-1", b"\x89PNGdata", "image/png")
    assert visual_store.get_visual_asset("chart-1") == (b"\x89PNGdata", "image/png")
    assert visual_store.get_visual_asset("missing") is None
    visual_store.reset_visual_store()
    assert visual_store.get_visual_asset("chart-1") is None


@pytest.mark.unit
def test_visual_store_disk_mode_prevents_path_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("ATLAS_MOCK", "0")
    monkeypatch.setenv("VISUAL_STORE_DIR", str(tmp_path))
    assert visual_store.get_visual_store_mode() == "disk"

    malicious_id = "../../etc/passwd#page-1"
    visual_store.store_visual_asset(malicious_id, b"\x89PNGsafe", "image/png")

    stored_files = list(tmp_path.iterdir())
    assert len(stored_files) == 2
    for f in stored_files:
        assert f.resolve().parent == tmp_path.resolve()
    assert visual_store.get_visual_asset(malicious_id) == (b"\x89PNGsafe", "image/png")


@pytest.mark.integration
def test_ingest_rejects_pdf_over_max_pages_with_400():
    client = TestClient(app)
    pdf_bytes = _make_real_pdf(visual_store.MAX_PDF_PAGES + 1)
    resp = client.post(
        "/ingest",
        files={"file": ("bomb.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 400
    assert str(visual_store.MAX_PDF_PAGES) in resp.json()["detail"]


@pytest.mark.integration
def test_ingest_persists_visual_assets_for_each_page():
    client = TestClient(app)
    pdf_bytes = _make_real_pdf(2)
    resp = client.post(
        "/ingest",
        files={"file": ("deck.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 200
    assert resp.json()["chunks"] == 2
    page1 = visual_store.get_visual_asset("deck.pdf#page-1")
    page2 = visual_store.get_visual_asset("deck.pdf#page-2")
    assert page1 is not None and page1[1] == "image/png" and page1[0].startswith(b"\x89PNG")
    assert page2 is not None and page2[1] == "image/png" and page2[0].startswith(b"\x89PNG")
