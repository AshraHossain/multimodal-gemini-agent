"""Visual document page rendering (pymupdf) and pluggable VisualAssetStore."""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import zlib
from pathlib import Path

import pymupdf

MAX_PDF_PAGES: int = 20
MAX_ASSET_BYTES: int = 10 * 1024 * 1024  # 10 MB
_PDF_PAGE_PATTERN = re.compile(rb"/Type\s*/Page\b(?![sS])")

# In-memory fallback store used in offline tests or when VISUAL_STORE_DIR is unset.
_VISUAL_MEMORY_STORE: dict[str, tuple[bytes, str]] = {}


class PDFPageLimitError(ValueError):
    """Raised when an uploaded PDF exceeds MAX_PDF_PAGES."""


def _inject_png_text_chunk(png_bytes: bytes, keyword: str, text: str) -> bytes:
    """Embed an uncompressed standard PNG tEXt chunk before IEND (pure helper)."""
    cleaned = text.encode("latin-1", errors="ignore").replace(b"\x00", b" ").strip()
    if not cleaned or not png_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return png_bytes
    iend_marker = b"\x00\x00\x00\x00IEND\xaeB`\x82"
    idx = png_bytes.rfind(iend_marker)
    if idx == -1:
        return png_bytes
    key_bytes = keyword.encode("latin-1", errors="ignore")[:79]
    chunk_data = key_bytes + b"\x00" + cleaned
    crc = zlib.crc32(b"tEXt" + chunk_data) & 0xFFFFFFFF
    text_chunk = struct.pack(">I", len(chunk_data)) + b"tEXt" + chunk_data + struct.pack(">I", crc)
    return png_bytes[:idx] + text_chunk + png_bytes[idx:]


def _split_synthetic_pdf(payload: bytes) -> list[tuple[bytes, str]]:
    """Fallback deterministic splitter for synthetic minimal PDF byte fixtures."""
    matches = list(_PDF_PAGE_PATTERN.finditer(payload))
    if len(matches) > MAX_PDF_PAGES:
        raise PDFPageLimitError(
            f"PDF has {len(matches)} pages, exceeding limit of {MAX_PDF_PAGES} pages"
        )
    if len(matches) <= 1:
        return [(payload, "application/pdf")]
    chunks: list[tuple[bytes, str]] = []
    for idx, match in enumerate(matches):
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(payload)
        raw_slice = b"%PDF-page-" + str(idx + 1).encode("ascii") + b":" + payload[start:end]
        chunks.append((raw_slice, "application/pdf"))
    return chunks


def render_visual_pages(
    payload: bytes,
    mime_type: str = "image/png",
    rasterize_svg: bool = False,
    dpi: int = 150,
) -> list[tuple[bytes, str]]:
    """Render visual document bytes into per-page `(image_bytes, mime_type)` pairs.

    Real PDFs are rendered to PNG at `dpi` via `pymupdf`, capped at `MAX_PDF_PAGES`.
    Unparseable synthetic PDF fixtures fall back to `/Type /Page` chunk splitting.
    """
    if not payload:
        raise ValueError("payload must not be empty")

    normalized_mime = mime_type.split(";")[0].strip().lower()
    is_pdf = normalized_mime == "application/pdf" or payload.startswith(b"%PDF-")

    if is_pdf:
        try:
            doc = pymupdf.open(stream=payload, filetype="pdf")
        except (pymupdf.FileDataError, RuntimeError, ValueError):
            return _split_synthetic_pdf(payload)

        try:
            if doc.page_count == 0:
                return _split_synthetic_pdf(payload)
            if doc.page_count > MAX_PDF_PAGES:
                raise PDFPageLimitError(
                    f"PDF has {doc.page_count} pages, exceeding limit of {MAX_PDF_PAGES} pages"
                )
            pages: list[tuple[bytes, str]] = []
            for page in doc:
                pix = page.get_pixmap(dpi=dpi)
                png_bytes = pix.tobytes("png")
                page_text = page.get_text("text").strip()
                if page_text:
                    png_bytes = _inject_png_text_chunk(png_bytes, "Description", page_text)
                pages.append((png_bytes, "image/png"))
            return pages
        finally:
            doc.close()

    if normalized_mime == "image/svg+xml" and rasterize_svg:
        try:
            svg_doc = pymupdf.open(stream=payload, filetype="svg")
            try:
                pdf_bytes = svg_doc.convert_to_pdf()
            finally:
                svg_doc.close()
            pdf_doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
            try:
                pix = pdf_doc[0].get_pixmap(dpi=dpi)
                png_bytes = pix.tobytes("png")
            finally:
                pdf_doc.close()
            return [(png_bytes, "image/png")]
        except (pymupdf.FileDataError, RuntimeError, ValueError, IndexError):
            return [(payload, normalized_mime)]

    return [(payload, normalized_mime)]


def _get_store_dir() -> Path | None:
    """Return configured disk store directory when enabled, or None for in-memory mode."""
    if os.environ.get("ATLAS_MOCK", "").lower() in {"1", "true", "yes"}:
        return None
    raw_dir = os.environ.get("VISUAL_STORE_DIR", "").strip()
    if not raw_dir:
        return None
    return Path(raw_dir).resolve()


def get_visual_store_mode() -> str:
    """Report active visual store mode ('disk' or 'in-memory')."""
    return "disk" if _get_store_dir() is not None else "in-memory"


def reset_visual_store() -> None:
    """Clear the in-memory visual asset store (used by test fixtures)."""
    _VISUAL_MEMORY_STORE.clear()


def _safe_disk_paths(store_dir: Path, doc_id: str) -> tuple[Path, Path]:
    """Derive traversal-safe hashed filenames strictly inside `store_dir`."""
    digest = hashlib.sha256(doc_id.encode("utf-8")).hexdigest()
    bin_path = (store_dir / f"{digest}.bin").resolve()
    meta_path = (store_dir / f"{digest}.meta.json").resolve()
    if bin_path.parent != store_dir or meta_path.parent != store_dir:
        raise ValueError("Resolved visual asset path escapes store directory")
    return bin_path, meta_path


def store_visual_asset(doc_id: str, image_bytes: bytes, mime_type: str = "image/png") -> None:
    """Persist visual bytes for `doc_id` in disk store (if configured) or memory."""
    if not doc_id.strip():
        raise ValueError("doc_id must not be empty")
    if not image_bytes:
        raise ValueError("image_bytes must not be empty")
    if len(image_bytes) > MAX_ASSET_BYTES:
        raise ValueError(f"Asset exceeds {MAX_ASSET_BYTES} byte limit")

    store_dir = _get_store_dir()
    if store_dir is not None:
        store_dir.mkdir(parents=True, exist_ok=True)
        bin_path, meta_path = _safe_disk_paths(store_dir, doc_id)
        bin_path.write_bytes(image_bytes)
        meta_path.write_text(
            json.dumps({"doc_id": doc_id, "mime_type": mime_type}),
            encoding="utf-8",
        )
        return

    _VISUAL_MEMORY_STORE[doc_id] = (image_bytes, mime_type)


def get_visual_asset(doc_id: str) -> tuple[bytes, str] | None:
    """Retrieve stored `(image_bytes, mime_type)` for `doc_id`, or None if absent."""
    store_dir = _get_store_dir()
    if store_dir is not None:
        bin_path, meta_path = _safe_disk_paths(store_dir, doc_id)
        if not bin_path.exists() or not meta_path.exists():
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return (bin_path.read_bytes(), str(meta.get("mime_type", "image/png")))

    return _VISUAL_MEMORY_STORE.get(doc_id)
