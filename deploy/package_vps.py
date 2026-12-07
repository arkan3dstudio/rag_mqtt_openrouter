"""Package the current working tree and PDF corpus for a private VPS upload."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "deploy_artifacts"
TEXT_SUFFIXES = {".py", ".sh", ".yml", ".yaml", ".json", ".md", ".txt", ".example", ".dockerignore", ".gitattributes", ".mqtt", ".vps"}

ROOT_FILES = (
    ".dockerignore",
    ".gitattributes",
    ".env.example",
    ".env.docker.example",
    ".env.vps.example",
    "Dockerfile.mqtt",
    "docker-compose.mqtt.yml",
    "docker-compose.vps.yml",
    "requirements.txt",
    "build_index.py",
    "main.py",
    "mqtt_main.py",
    "mqtt_handler.py",
    "mqtt_processor.py",
    "mqtt_config.py",
    "logging_setup.py",
    "offline_eval.py",
    "eval_retrieval.py",
    "audit_corpus.py",
    "data/eval/retrieval_eval.json",
    "data/eval/padi_holdout.json",
    "data/eval/padi_holdout_v2.json",
    "data/eval/padi_unanswerable.json",
    "eval_answers.py",
    "README.md",
    "README_DOCKER.md",
    "README_IMPROVEMENT.md",
    "data/document_manifest.json",
    "data/document_manifest.example.json",
    "deploy/start_vps.sh",
    "deploy/upgrade_vps.sh",
    "deploy/rollback_vps.sh",
    "deploy/UPGRADE_VPS.md",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def archive_metadata(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mode = 0o644
    return info


def create_archive(name: str, files: list[Path]) -> dict:
    target = OUTPUT / name
    temporary = target.with_name(target.name + ".tmp")
    try:
        with tarfile.open(temporary, "w:gz", compresslevel=6) as archive:
            for path in files:
                relative = path.relative_to(ROOT).as_posix()
                if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
                    raise ValueError(f"File di luar project tidak dipaketkan: {relative}")
                if path.suffix.lower() in TEXT_SUFFIXES or path.name in {".dockerignore", ".gitattributes"}:
                    # File diedit di Windows bisa ber-CRLF; skrip shell CRLF gagal di
                    # Linux ("set: illegal option -"). Normalkan ke LF di dalam arsip.
                    data = path.read_bytes().replace(b"\r\n", b"\n")
                    info = archive_metadata(archive.gettarinfo(str(path), arcname=relative))
                    info.size = len(data)
                    archive.addfile(info, io.BytesIO(data))
                else:
                    archive.add(path, arcname=relative, recursive=False, filter=archive_metadata)
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {
        "file": name,
        "files": len(files),
        "bytes": target.stat().st_size,
        "sha256": sha256(target),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Paketkan kode (dan opsional corpus PDF) untuk VPS.")
    parser.add_argument("--code-only", action="store_true",
                        help="Hanya paket kode; untuk upgrade VPS yang sudah memiliki data/pdfs.")
    parser.add_argument("--with-cache", action="store_true",
                        help="Sertakan storage/markdown (teks + hasil OCR) agar VPS tidak perlu OCR ulang.")
    args = parser.parse_args()

    code_files = [ROOT / name for name in ROOT_FILES]
    for directory in ("app", "tests", "deploy"):
        code_files.extend(sorted((ROOT / directory).rglob("*.py")))
    missing = [path.relative_to(ROOT).as_posix() for path in code_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"File deployment tidak tersedia: {', '.join(missing)}")

    pdf_files = [] if args.code_only else sorted((ROOT / "data" / "pdfs").rglob("*.pdf"))
    if not args.code_only and not pdf_files:
        raise FileNotFoundError("Corpus PDF belum tersedia di data/pdfs.")

    if OUTPUT.is_symlink() or not OUTPUT.resolve().is_relative_to(ROOT):
        raise ValueError("Folder output harus berada di dalam project.")
    OUTPUT.mkdir(exist_ok=True)
    print("Membuat paket kode dari file lokal saat ini...", flush=True)
    code_archive = create_archive("rag-mqtt-code.tar.gz", code_files)
    archives = [code_archive]
    if pdf_files:
        print(f"Membuat paket corpus: {len(pdf_files)} PDF...", flush=True)
        archives.append(create_archive("rag-mqtt-pdfs.tar.gz", pdf_files))
    if args.with_cache:
        cache_files = sorted((ROOT / "storage" / "markdown").glob("*.md"))
        if not cache_files:
            raise FileNotFoundError("storage/markdown kosong; jalankan build_index.py dulu.")
        print(f"Membuat paket cache teks/OCR: {len(cache_files)} file...", flush=True)
        archives.append(create_archive("rag-mqtt-cache.tar.gz", cache_files))
    manifest = {
        "project": ROOT.name,
        "code_source": "current_working_tree",
        "environment_file": "created_manually_on_vps",
        "index": "rebuilt_on_vps",
        "archives": archives,
    }
    manifest_path = OUTPUT / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for item in manifest["archives"]:
        print(f"{item['file']}: {item['files']} file, {item['bytes'] / 1024**2:.1f} MiB", flush=True)
    print(f"Paket siap: {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
