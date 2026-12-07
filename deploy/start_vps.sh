#!/bin/sh
set -eu

project_dir=$(CDPATH= cd -P "$(dirname "$0")/.." && pwd)
cd "$project_dir"

if [ "$#" -ne 0 ]; then
    echo "Penggunaan: sh deploy/start_vps.sh" >&2
    exit 1
fi

compose() {
    docker compose -f docker-compose.vps.yml "$@"
}

if [ ! -f .env ]; then
    echo "Buat dan isi .env dari .env.vps.example terlebih dahulu." >&2
    exit 1
fi
if [ ! -f data/document_manifest.json ]; then
    echo "data/document_manifest.json belum tersedia." >&2
    exit 1
fi
if [ ! -d data/pdfs ] || [ -z "$(find data/pdfs -type f -name '*.pdf' -print -quit)" ]; then
    echo "Ekstrak paket PDF ke data/pdfs terlebih dahulu." >&2
    exit 1
fi

chmod 600 .env
mkdir -p storage/index storage/markdown web_data
docker info >/dev/null
compose config --quiet
compose build rag_mqtt
compose stop rag_mqtt
# Pakai cache teks/OCR bila tersedia (paket rag-mqtt-cache.tar.gz); tanpa cache,
# semua PDF diekstrak ulang dan halaman scan di-OCR (bisa beberapa menit).
if [ -n "$(find storage/markdown -type f -name '*.md' -print -quit 2>/dev/null)" ]; then
    compose run --rm --no-deps rag_mqtt python build_index.py --reuse-cache
else
    compose run --rm --no-deps rag_mqtt python build_index.py
fi
compose run --rm --no-deps rag_mqtt python -m unittest discover -s tests -v
compose run --rm --no-deps rag_mqtt python offline_eval.py
# Laporan kualitas korpus & retrieval (informasi; tidak menggagalkan deploy).
compose run --rm --no-deps rag_mqtt python audit_corpus.py || true
compose run --rm --no-deps rag_mqtt python eval_retrieval.py || true
compose run --rm --no-deps rag_mqtt python eval_retrieval.py --eval-file data/eval/padi_holdout.json || true
compose up -d rag_mqtt
compose ps
compose logs --tail=80 rag_mqtt
