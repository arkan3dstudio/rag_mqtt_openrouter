#!/bin/sh
# Kembalikan deployment ke kondisi sebelum upgrade.
#   sh deploy/rollback_vps.sh backups/<waktu>
# Memulihkan kode, .env, index, dan image Docker dari backup upgrade_vps.sh.
set -eu

if [ "$#" -ne 1 ] || [ ! -d "$1" ]; then
    echo "Pemakaian: sh deploy/rollback_vps.sh backups/<waktu>" >&2
    ls -1d backups/*/ 2>/dev/null | tail -n 5 >&2 || true
    exit 1
fi
BACKUP_DIR=${1%/}
SERVICE=rag_mqtt
IMAGE=sultani-rag-mqtt

if docker compose version >/dev/null 2>&1; then DC="docker compose"; else DC="docker-compose"; fi
COMPOSE_FILE=$(cat "$BACKUP_DIR/compose_file.txt" 2>/dev/null || echo docker-compose.vps.yml)
compose() { $DC -f "$COMPOSE_FILE" "$@"; }

echo "==> Memulihkan kode dari $BACKUP_DIR"
tar -xzf "$BACKUP_DIR/code-before.tar.gz" -C .

echo "==> Memulihkan .env"
cp -p "$BACKUP_DIR/env.before" .env
chmod 600 .env

if [ -d "$BACKUP_DIR/index" ]; then
    echo "==> Memulihkan index"
    mkdir -p storage
    rm -rf storage/index.rollback-tmp
    cp -a "$BACKUP_DIR/index" storage/index.rollback-tmp
    rm -rf storage/index
    mv storage/index.rollback-tmp storage/index
fi

if [ -f "$BACKUP_DIR/image.txt" ]; then
    OLD_IMAGE=$(cat "$BACKUP_DIR/image.txt")
    if docker image inspect "$OLD_IMAGE" >/dev/null 2>&1; then
        echo "==> Memakai kembali image $OLD_IMAGE"
        docker tag "$OLD_IMAGE" "$IMAGE:latest"
    fi
fi

echo "==> Menjalankan ulang container versi lama"
compose up -d --force-recreate --no-build "$SERVICE"
compose ps
echo "Rollback selesai. Pantau: $DC -f $COMPOSE_FILE logs -f $SERVICE"
