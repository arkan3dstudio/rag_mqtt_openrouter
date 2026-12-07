#!/bin/sh
# Upgrade deployment RAG MQTT yang SUDAH berjalan di VPS ke paket kode baru.
#
# Pemakaian (dijalankan di folder project VPS, tempat .env & data/pdfs berada):
#   sh deploy/upgrade_vps.sh /path/ke/rag-mqtt-code.tar.gz
#
# Yang dilakukan:
#   1. Backup kode, .env, index, dan image Docker lama ke backups/<waktu>/
#   2. Ekstrak kode baru (tidak menyentuh .env, data/pdfs, storage, web_data)
#   3. Tambah/perbarui setting baru di .env tanpa mengubah API key/password
#   4. Build image baru & jalankan test SAAT worker lama masih berjalan
#   5. Bangun ulang index (pakai ulang cache OCR) SAAT worker lama masih berjalan
#   6. Ganti container lama dengan yang baru, tunggu sampai siap
# Bila langkah 4-6 gagal, rollback otomatis ke versi sebelumnya.
set -eu

if [ "$#" -ne 1 ]; then
    echo "Pemakaian: sh deploy/upgrade_vps.sh /path/ke/rag-mqtt-code.tar.gz" >&2
    exit 1
fi
CODE_TGZ=$1
SERVICE=rag_mqtt
IMAGE=sultani-rag-mqtt
STAMP=$(date +%Y%m%d-%H%M%S)
BACKUP_DIR="backups/$STAMP"

say() { printf '\n==> %s\n' "$*"; }
fail() { printf '\nGAGAL: %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- pemeriksaan
[ -f .env ] || fail "Jalankan dari folder project VPS (file .env tidak ditemukan di $(pwd))."
[ -f "$CODE_TGZ" ] || fail "Paket kode tidak ditemukan: $CODE_TGZ"
tar -tzf "$CODE_TGZ" >/dev/null 2>&1 || fail "Paket kode rusak/tidak bisa dibaca: $CODE_TGZ"
tar -tzf "$CODE_TGZ" | grep -qx 'mqtt_processor.py' || fail "Paket bukan paket kode RAG MQTT: $CODE_TGZ"
if [ -z "$(find data/pdfs -type f -name '*.pdf' -print -quit 2>/dev/null)" ]; then
    fail "data/pdfs kosong. Upgrade ini memakai PDF yang sudah ada di VPS."
fi
docker info >/dev/null 2>&1 || fail "Docker tidak berjalan atau user ini tidak punya akses Docker."

if docker compose version >/dev/null 2>&1; then
    DC="docker compose"
elif command -v docker-compose >/dev/null 2>&1; then
    DC="docker-compose"
else
    fail "docker compose tidak ditemukan."
fi

# Pakai file compose yang sama dengan container yang sedang berjalan agar nama
# container tidak bentrok (versi lama bisa memakai docker-compose.mqtt.yml).
COMPOSE_FILE=""
RUNNING_CFG=$(docker ps -a --filter "label=com.docker.compose.service=$SERVICE" \
    --format '{{.Label "com.docker.compose.project.config_files"}}' 2>/dev/null | head -n1 || true)
if [ -n "$RUNNING_CFG" ]; then
    CANDIDATE=$(basename "$(printf '%s' "$RUNNING_CFG" | cut -d, -f1)")
    [ -f "$CANDIDATE" ] && COMPOSE_FILE=$CANDIDATE
fi
if [ -z "$COMPOSE_FILE" ]; then
    if [ -f docker-compose.vps.yml ]; then COMPOSE_FILE=docker-compose.vps.yml; else COMPOSE_FILE=docker-compose.mqtt.yml; fi
fi
compose() { $DC -f "$COMPOSE_FILE" "$@"; }
say "Memakai $DC dengan $COMPOSE_FILE"

# ---------------------------------------------------------------- 1. backup
say "1/6 Backup ke $BACKUP_DIR"
mkdir -p "$BACKUP_DIR"
tar -czf "$BACKUP_DIR/code-before.tar.gz" \
    --exclude=./data/pdfs --exclude=./storage --exclude=./web_data \
    --exclude=./backups --exclude=./.git --exclude=./deploy_artifacts --exclude='*.tar.gz' .
cp -p .env "$BACKUP_DIR/env.before"
if [ -d storage/index ]; then cp -a storage/index "$BACKUP_DIR/index"; fi
if docker image inspect "$IMAGE:latest" >/dev/null 2>&1; then
    docker tag "$IMAGE:latest" "$IMAGE:rollback-$STAMP"
    echo "$IMAGE:rollback-$STAMP" > "$BACKUP_DIR/image.txt"
fi
echo "$COMPOSE_FILE" > "$BACKUP_DIR/compose_file.txt"
echo "   Rollback manual kapan saja: sh deploy/rollback_vps.sh $BACKUP_DIR"

rollback() {
    printf '\n!!! %s\n!!! Rollback otomatis ke versi sebelumnya...\n' "$1" >&2
    sh deploy/rollback_vps.sh "$BACKUP_DIR" || true
    exit 1
}

# ---------------------------------------------------------------- 2. kode baru
say "2/6 Ekstrak kode baru"
tar -xzf "$CODE_TGZ" -C .
chmod +x deploy/*.sh 2>/dev/null || true

# ---------------------------------------------------------------- 3. .env
say "3/6 Perbarui setting di .env (API key & password tidak diubah)"
env_get() { grep -E "^$1=" .env | tail -n1 | cut -d= -f2- | tr -d '\r' || true; }
env_set() {
    if grep -qE "^$1=" .env; then
        sed -i "s|^$1=.*|$1=$2|" .env
    else
        printf '%s=%s\n' "$1" "$2" >> .env
    fi
    echo "   $1=$2"
}
env_default() { [ -n "$(env_get "$1")" ] || env_set "$1" "$2"; }
env_min_int() {
    current=$(env_get "$1")
    case "$current" in ''|*[!0-9]*) env_set "$1" "$2" ;; *) [ "$current" -ge "$2" ] || env_set "$1" "$2" ;; esac
}
# Model reasoning memakai jatah token yang sama untuk berpikir; plafon lama
# (550/350) memotong JSON sehingga jawaban selalu jatuh ke fallback.
env_min_int RAG_MAX_ANSWER_TOKENS 2000
env_min_int CHAT_MAX_ANSWER_TOKENS 2000
env_default CHAT_MIN_SCORE 0.10
env_default OPENROUTER_MAX_RETRIES 1
env_default RETRIEVAL_MODE hybrid
env_default AUDIT_LOG_MAX_BYTES 5000000
chmod 600 .env
compose config --quiet || rollback "File compose/.env tidak valid."

# ---------------------------------------------------------------- 4. build + test
say "4/6 Build image baru dan jalankan test (worker lama tetap berjalan)"
compose build "$SERVICE" || rollback "Build image gagal."
compose run --rm --no-deps "$SERVICE" python -m unittest discover -s tests \
    || rollback "Test gagal pada image baru."
if ! compose run --rm --no-deps "$SERVICE" python -c \
    "import sys; from app.config import settings, is_invalid_api_key; sys.exit(1 if is_invalid_api_key(settings.openrouter_api_key) else 0)"; then
    echo "   PERINGATAN: OPENROUTER_API_KEY di .env kosong/placeholder; jawaban akan memakai fallback rule engine."
fi

# ---------------------------------------------------------------- 5. index
say "5/6 Bangun ulang index (pakai ulang cache OCR; worker lama tetap berjalan)"
compose run --rm --no-deps "$SERVICE" python build_index.py --reuse-cache \
    || rollback "Pembangunan index gagal."
compose run --rm --no-deps "$SERVICE" python audit_corpus.py || true
compose run --rm --no-deps "$SERVICE" python eval_retrieval.py --eval-file data/eval/padi_holdout_v2.json || true

# ---------------------------------------------------------------- 6. ganti container
say "6/6 Ganti container lama dengan versi baru"
SINCE=$(date -u +%Y-%m-%dT%H:%M:%SZ)
compose up -d --force-recreate "$SERVICE" || rollback "Container baru gagal dijalankan."

TIMEOUT=$(env_get RAG_STARTUP_TIMEOUT_SECONDS); case "$TIMEOUT" in ''|*[!0-9]*) TIMEOUT=300 ;; esac
DEADLINE=$(( $(date +%s) + TIMEOUT + 60 ))
echo "   Menunggu worker siap (maks $((TIMEOUT + 60)) detik)..."
while :; do
    LOGS=$(compose logs --no-color --since "$SINCE" "$SERVICE" 2>&1 || true)
    if printf '%s' "$LOGS" | grep -q "RAG index preload completed"; then
        break
    fi
    if printf '%s' "$LOGS" | grep -qE "Startup dibatalkan|RAG index preload failed"         || [ -n "$(compose ps -q --status exited "$SERVICE" 2>/dev/null)" ]; then
        printf '%s\n' "$LOGS" | tail -n 40
        rollback "Worker baru gagal start."
    fi
    if [ "$(date +%s)" -ge "$DEADLINE" ]; then
        printf '%s\n' "$LOGS" | tail -n 40
        rollback "Worker baru tidak siap dalam batas waktu."
    fi
    sleep 5
done

compose ps
compose logs --no-color --since "$SINCE" "$SERVICE" | grep -E "Connected|Subscribe|preload|PERINGATAN|WARNING" | tail -n 15 || true
cat <<EOF

UPGRADE BERHASIL ($STAMP)
- Backup versi lama : $BACKUP_DIR
- Rollback          : sh deploy/rollback_vps.sh $BACKUP_DIR
- Pantau log        : $DC -f $COMPOSE_FILE logs -f $SERVICE
- Cek jawaban LLM   : $DC -f $COMPOSE_FILE run --rm --no-deps $SERVICE python eval_answers.py
  (memakai kredit OpenRouter; laporan di data/eval/ di dalam container)
EOF
