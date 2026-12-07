import argparse

from app.rag_service import RAGService


def main() -> None:
    parser = argparse.ArgumentParser(description="Bangun ulang index RAG dari data/pdfs.")
    parser.add_argument(
        "--reuse-cache",
        action="store_true",
        help="Pakai ulang teks/OCR di storage/markdown (cepat; untuk upgrade kode tanpa perubahan PDF). "
        "PDF yang cache-nya hampir kosong tetap dicoba OCR ulang.",
    )
    args = parser.parse_args()

    service = RAGService()
    result = service.build_index(force_extract=not args.reuse_cache)

    print("Index berhasil dibuat.")
    print(f"Total file PDF : {result['total_pdf_files']}")
    print(f"Total dokumen : {result['total_documents']}")
    print(f"Duplikat skip : {result['duplicate_documents_skipped']}")
    print(f"Total chunk   : {result['total_chunks']}")
    print(f"Index file    : {result['index_file']}")

    low_text_files = result.get("low_text_files") or []
    if low_text_files:
        print()
        print(f"PERINGATAN: {len(low_text_files)} PDF hampir tanpa teks (kemungkinan hasil scan).")
        print("Dokumen ini tidak akan banyak membantu RAG sampai OCR berhasil:")
        for item in low_text_files:
            size_mb = item["pdf_bytes"] / (1024 * 1024)
            print(f"  - {item['file']} ({size_mb:.1f} MB PDF -> {item['text_chars']} karakter teks)")
        print("Pasang Tesseract + data bahasa 'ind' lalu jalankan ulang build_index.py. Lihat README bagian OCR.")


if __name__ == "__main__":
    main()
