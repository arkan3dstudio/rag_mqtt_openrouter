from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import logging
import re
from typing import Any

import fitz  # PyMuPDF

from app.config import settings
from app.document_manifest import DocumentManifest, normalize_document_metadata


logger = logging.getLogger("pdf_loader")


@dataclass
class DocumentPage:
    page_number: int
    text: str


@dataclass
class Document:
    source: str
    text: str
    markdown_path: str
    pages: list[DocumentPage] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PDFDeduplicationResult:
    unique_files: list[Path]
    content_hashes: dict[Path, str]
    duplicates: list[dict[str, str]] = field(default_factory=list)


@dataclass
class DocumentLoadResult:
    documents: list[Document]
    total_pdf_files: int
    duplicate_files: list[dict[str, str]] = field(default_factory=list)
    low_text_files: list[dict[str, Any]] = field(default_factory=list)


def list_pdf_files(pdf_dir: Path | None = None) -> list[Path]:
    """Return all PDF files stored inside the project PDF folder."""
    target_dir = pdf_dir or settings.pdf_dir
    return sorted(target_dir.rglob("*.pdf"))


def pdf_content_sha256(pdf_path: Path, block_size: int = 1024 * 1024) -> str:
    """Hash file content so differently named copies count as one document."""
    digest = hashlib.sha256()
    with pdf_path.open("rb") as file:
        while block := file.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def deduplicate_pdf_files(pdf_files: list[Path]) -> PDFDeduplicationResult:
    """Keep the first sorted path for each unique PDF content hash."""
    unique_files: list[Path] = []
    content_hashes: dict[Path, str] = {}
    canonical_by_hash: dict[str, Path] = {}
    duplicates: list[dict[str, str]] = []

    for pdf_path in sorted(pdf_files):
        content_hash = pdf_content_sha256(pdf_path)
        canonical_path = canonical_by_hash.get(content_hash)
        if canonical_path is not None:
            duplicates.append({
                "duplicate": str(pdf_path),
                "canonical": str(canonical_path),
                "sha256": content_hash,
            })
            continue

        canonical_by_hash[content_hash] = pdf_path
        content_hashes[pdf_path] = content_hash
        unique_files.append(pdf_path)

    return PDFDeduplicationResult(
        unique_files=unique_files,
        content_hashes=content_hashes,
        duplicates=duplicates,
    )


def _safe_cache_name(pdf_path: Path) -> str:
    """Create a stable markdown filename without collisions across subfolders."""
    try:
        rel = str(pdf_path.relative_to(settings.project_root))
    except ValueError:
        rel = str(pdf_path)
    # Path di-normalkan ke "/" agar nama cache sama di Windows dan Linux;
    # tanpa ini cache OCR dari laptop tidak dikenali di VPS (hash berbeda).
    rel = rel.replace("\\", "/")
    digest = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:10]
    safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", pdf_path.stem).strip("_") or "document"
    return f"{safe_stem}_{digest}.md"


def _markdown_cache_path(pdf_path: Path) -> Path:
    return settings.markdown_dir / _safe_cache_name(pdf_path)


# Status OCR per proses. Bila Tesseract tidak tersedia, OCR dimatikan setelah
# percobaan pertama agar indexing tidak mencoba ulang di setiap halaman.
_ocr_state: dict[str, Any] = {"available": None, "language": None}


def _normalize_page_text(text: str) -> str:
    # Normalisasi whitespace ringan agar retrieval lebih stabil, tanpa merusak isi.
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _ocr_page_text(page: Any) -> str:
    """OCR one page with Tesseract via PyMuPDF. Returns "" when OCR is unavailable."""
    if not settings.ocr_enabled or _ocr_state["available"] is False:
        return ""

    languages = [_ocr_state["language"]] if _ocr_state["language"] else []
    if not languages:
        languages = [settings.ocr_language]
        if settings.ocr_language != "eng":
            languages.append("eng")  # fallback bila data bahasa Indonesia belum terpasang

    last_error: Exception | None = None
    for language in languages:
        try:
            kwargs: dict[str, Any] = {"language": language, "dpi": settings.ocr_dpi, "full": True}
            if settings.ocr_tessdata:
                kwargs["tessdata"] = settings.ocr_tessdata
            textpage = page.get_textpage_ocr(**kwargs)
            text = page.get_text("text", textpage=textpage).strip()
        except Exception as error:  # Tesseract/tessdata tidak ditemukan, bahasa tidak ada, dsb.
            last_error = error
            continue
        if _ocr_state["language"] != language:
            if language != settings.ocr_language:
                logger.warning(
                    "OCR bahasa '%s' tidak tersedia, memakai '%s'. Pasang data bahasa 'ind' agar OCR lebih akurat.",
                    settings.ocr_language,
                    language,
                )
            _ocr_state["language"] = language
        _ocr_state["available"] = True
        return text

    _ocr_state["available"] = False
    logger.warning(
        "OCR dilewati: Tesseract tidak tersedia atau gagal (%s). "
        "Halaman PDF hasil scan tidak akan terindeks. Lihat README bagian OCR.",
        last_error,
    )
    return ""


def _extract_pages(pdf_path: Path) -> list[DocumentPage]:
    pages: list[DocumentPage] = []
    ocr_pages = 0
    with fitz.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if len(text) < settings.ocr_min_chars_per_page:
                ocr_text = _ocr_page_text(page)
                if len(ocr_text) > len(text):
                    text = ocr_text
                    ocr_pages += 1
            if text:
                pages.append(DocumentPage(page_number=page_number, text=_normalize_page_text(text)))
    if ocr_pages:
        logger.info("OCR dipakai untuk %s halaman pada %s", ocr_pages, pdf_path.name)
    return pages


def page_text_chars(pages: list[DocumentPage]) -> int:
    return sum(len(page.text) for page in pages)


def is_low_text_pdf(pdf_path: Path, pages: list[DocumentPage]) -> bool:
    """Heuristic: a large PDF whose extracted text is almost empty is likely scanned."""
    try:
        size = pdf_path.stat().st_size
    except OSError:
        return False
    if size < settings.low_text_min_pdf_bytes:
        return False
    page_count = max(len(pages), 1)
    return page_text_chars(pages) / page_count < settings.ocr_min_chars_per_page or page_text_chars(pages) < 2_000


def _cache_needs_ocr_retry(pdf_path: Path, markdown_path: Path) -> bool:
    """Re-extract a near-empty cache of a large PDF when OCR may now be available."""
    if not settings.ocr_enabled or _ocr_state["available"] is False:
        return False
    try:
        return (
            pdf_path.stat().st_size >= settings.low_text_min_pdf_bytes
            and markdown_path.stat().st_size < 2_000
        )
    except OSError:
        return False


def extract_pdf_to_markdown(pdf_path: Path, force: bool = False) -> Path:
    """Extract a PDF to markdown cache with explicit page markers.

    Catatan: PyMuPDF cukup untuk PDF teks biasa. Untuk PDF tabel kompleks,
    file ini tetap menyimpan marker halaman agar chunk bisa dilacak ke sumber.
    """
    settings.markdown_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = _markdown_cache_path(pdf_path)

    if (
        markdown_path.exists()
        and not force
        and markdown_path.stat().st_mtime >= pdf_path.stat().st_mtime
        and not _cache_needs_ocr_retry(pdf_path, markdown_path)
    ):
        return markdown_path

    pages = _extract_pages(pdf_path)
    page_blocks = [f"## Halaman {page.page_number}\n\n{page.text}" for page in pages]
    markdown_text = f"# {pdf_path.name}\n\n" + "\n\n---\n\n".join(page_blocks)
    markdown_path.write_text(markdown_text.strip() + "\n", encoding="utf-8")
    return markdown_path


def _load_pages_from_markdown(markdown_path: Path) -> list[DocumentPage]:
    text = markdown_path.read_text(encoding="utf-8")
    matches = list(re.finditer(r"^##\s+Halaman\s+(\d+)\s*$", text, flags=re.MULTILINE | re.IGNORECASE))
    if not matches:
        stripped = text.strip()
        return [DocumentPage(page_number=1, text=stripped)] if stripped else []

    pages: list[DocumentPage] = []
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        page_number = int(match.group(1))
        body = text[start:end]
        body = re.sub(r"\n?---\n?", "\n", body).strip()
        if body:
            pages.append(DocumentPage(page_number=page_number, text=body))
    return pages


def load_documents_with_report(force_extract: bool = False) -> DocumentLoadResult:
    """Load unique PDFs and report byte-identical files skipped during indexing."""
    pdf_files = list_pdf_files()

    if not pdf_files:
        raise FileNotFoundError(
            f"Tidak ada PDF di folder: {settings.pdf_dir}. "
            "Masukkan file .pdf ke folder data/pdfs terlebih dahulu."
        )

    deduplication = deduplicate_pdf_files(pdf_files)
    if deduplication.duplicates:
        logger.warning(
            "Skipping %s byte-identical PDF duplicate(s) while building the RAG index.",
            len(deduplication.duplicates),
        )

    manifest = DocumentManifest()
    documents: list[Document] = []
    low_text_files: list[dict[str, Any]] = []

    for pdf_path in deduplication.unique_files:
        markdown_path = extract_pdf_to_markdown(pdf_path, force=force_extract)
        text = markdown_path.read_text(encoding="utf-8").strip()
        pages = _load_pages_from_markdown(markdown_path)

        if is_low_text_pdf(pdf_path, pages):
            low_text_files.append({
                "file": pdf_path.name,
                "pdf_bytes": pdf_path.stat().st_size,
                "text_chars": page_text_chars(pages),
            })
            logger.warning(
                "PDF %s kemungkinan hasil scan: teks terekstrak hanya %s karakter.",
                pdf_path.name,
                page_text_chars(pages),
            )

        if not text:
            continue

        try:
            source = str(pdf_path.relative_to(settings.project_root))
        except ValueError:
            source = str(pdf_path)

        metadata = manifest.metadata_for(pdf_path, project_root=settings.project_root)
        metadata = normalize_document_metadata({
            **metadata,
            "source": source,
            "document_title": metadata.get("document_title") or pdf_path.stem.replace("_", " "),
            "content_sha256": deduplication.content_hashes[pdf_path],
        })

        documents.append(
            Document(
                source=source,
                text=text,
                markdown_path=str(markdown_path.relative_to(settings.project_root)),
                pages=pages,
                metadata=metadata,
            )
        )

    if not documents:
        raise ValueError("PDF ditemukan, tetapi tidak ada teks yang berhasil diekstrak.")

    return DocumentLoadResult(
        documents=documents,
        total_pdf_files=len(pdf_files),
        duplicate_files=deduplication.duplicates,
        low_text_files=low_text_files,
    )


def load_documents(force_extract: bool = False) -> list[Document]:
    """Backward-compatible document loader returning only unique documents."""
    return load_documents_with_report(force_extract=force_extract).documents
