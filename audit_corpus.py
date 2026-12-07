"""Audit kesehatan korpus PDF RAG.

Melaporkan:
- PDF yang hampir tanpa teks (hasil scan; perlu OCR/Tesseract);
- pasangan dokumen yang isinya tumpang tindih besar (edisi ganda);
- file cache markdown yatim di storage/markdown (tidak lagi dipakai loader).

Contoh:
    python audit_corpus.py
    python audit_corpus.py --delete-orphan-cache
"""

from __future__ import annotations

import argparse
import itertools
import re
import sys
from collections import defaultdict

import joblib

from app.config import settings
from app.pdf_loader import _load_pages_from_markdown, _markdown_cache_path, is_low_text_pdf, list_pdf_files, page_text_chars

OVERLAP_REPORT_THRESHOLD = 0.5


def low_text_pdfs() -> list[tuple[str, int, int]]:
    rows = []
    for pdf in list_pdf_files():
        cache = _markdown_cache_path(pdf)
        pages = _load_pages_from_markdown(cache) if cache.exists() else []
        if not cache.exists() or is_low_text_pdf(pdf, pages):
            rows.append((str(pdf.relative_to(settings.project_root)), pdf.stat().st_size, page_text_chars(pages)))
    return rows


def overlapping_documents() -> list[tuple[float, str, str]]:
    if not settings.index_file.exists():
        return []
    chunks = joblib.load(settings.index_file).get("chunks", [])
    shingles: dict[str, set[int]] = defaultdict(set)
    for chunk in chunks:
        body = re.sub(r"(?im)^(Dokumen|Sumber|Halaman|Bagian):[^\n]*\n?", "", chunk.get("text", ""))
        words = re.findall(r"\w+", body.lower())
        shingles[chunk.get("source", "")].update(hash(" ".join(words[i:i + 8])) for i in range(len(words) - 7))
    rows = []
    for a, b in itertools.combinations(shingles, 2):
        if shingles[a] and shingles[b]:
            containment = len(shingles[a] & shingles[b]) / min(len(shingles[a]), len(shingles[b]))
            if containment >= OVERLAP_REPORT_THRESHOLD:
                rows.append((containment, a, b))
    return sorted(rows, reverse=True)


def orphan_markdown_files() -> list:
    expected = {_markdown_cache_path(pdf).name for pdf in list_pdf_files()}
    return sorted(p for p in settings.markdown_dir.glob("*.md") if p.name not in expected)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--delete-orphan-cache", action="store_true", help="Hapus cache markdown yatim.")
    args = parser.parse_args()

    print("PDF hampir tanpa teks (kemungkinan hasil scan, perlu OCR):")
    rows = low_text_pdfs()
    for path, size, chars in rows:
        print(f"  {size / 1e6:6.1f} MB -> {chars:6d} karakter  {path}")
    if not rows:
        print("  (tidak ada)")

    print(f"\nDokumen tumpang tindih (containment >= {OVERLAP_REPORT_THRESHOLD:.0%}):")
    overlaps = overlapping_documents()
    for containment, a, b in overlaps:
        print(f"  {containment:.0%}  {a}\n        <-> {b}")
    if not overlaps:
        print("  (tidak ada)")

    orphans = orphan_markdown_files()
    total = sum(p.stat().st_size for p in orphans)
    print(f"\nCache markdown yatim: {len(orphans)} file, {total / 1e6:.1f} MB")
    if args.delete_orphan_cache:
        for path in orphans:
            path.unlink()
        print(f"  Dihapus {len(orphans)} file.")
    elif orphans:
        print("  Jalankan dengan --delete-orphan-cache untuk menghapus.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
