# Deploy Docker SULTANI RAG MQTT

Panduan ini menjalankan service MQTT worker:

```text
telemetry MQTT -> rule engine -> RAG -> OpenRouter -> result/feedback/chat-result
```

## 1. Siapkan environment

Salin template:

```bash
copy .env.docker.example .env
```

Lalu isi minimal:

```text
OPENROUTER_API_KEY=...
MQTT_BROKER=...
MQTT_PORT=...
MQTT_USERNAME=...
MQTT_PASSWORD=...
```

Catatan: jangan commit `.env` karena berisi secret.

## 2. Pastikan data tersedia

Folder berikut dipakai sebagai volume:

```text
data/pdfs/                  # PDF referensi RAG
data/document_manifest.json # metadata dokumen
storage/                    # markdown dan index
web_data/                   # latest result, pipeline status, request audit
```

`data/pdfs` dan `data/document_manifest.json` dimount read-only di container.

## 3. Build image

```bash
docker compose -f docker-compose.mqtt.yml build
```

Image yang dibuat:

```text
sultani-rag-mqtt:latest
```

## 4. Bangun index RAG

Jalankan sekali sebelum worker MQTT dinaikkan, terutama pada server baru:

```bash
docker compose -f docker-compose.mqtt.yml run --rm rag_mqtt python build_index.py
```

Jika index sudah ada di `storage/index`, langkah ini bisa dilewati.

## 5. Jalankan MQTT worker

```bash
docker compose -f docker-compose.mqtt.yml up -d
```

Lihat log:

```bash
docker compose -f docker-compose.mqtt.yml logs -f rag_mqtt
```

Stop service:

```bash
docker compose -f docker-compose.mqtt.yml down
```

## 6. Cek evaluasi offline di container

```bash
docker compose -f docker-compose.mqtt.yml run --rm rag_mqtt python offline_eval.py
```

Ekspektasi saat ini:

```text
Total: 15 / 15 passed
```

## 7. File output runtime

Saat worker berjalan, folder `web_data` akan berisi:

```text
latest_{device_id}.json       # result terakhir per device
pipeline_{device_id}.json     # status pipeline per device
request_audit.jsonl           # audit event JSON lines
```

Ini berguna untuk WebView/debug:

```text
telemetry_received -> analyzing -> rag_retrieval -> llm_generation -> result_success -> chat_ready
```

## 8. Update image setelah perubahan kode

```bash
docker compose -f docker-compose.mqtt.yml build
docker compose -f docker-compose.mqtt.yml up -d
```

Jika PDF/manifest berubah, rebuild index:

```bash
docker compose -f docker-compose.mqtt.yml run --rm rag_mqtt python build_index.py
docker compose -f docker-compose.mqtt.yml restart rag_mqtt
```

## 9. Paket untuk VPS dari kode lokal

Jika perubahan terbaru belum di-commit, buat paket langsung dari working tree:

```bash
python deploy/package_vps.py
```

Hasilnya ada di `deploy_artifacts/`:

```text
rag-mqtt-code.tar.gz  # kode, Docker, template environment, manifest, dan tests
rag-mqtt-pdfs.tar.gz  # corpus PDF lokal
manifest.json        # ukuran dan SHA-256 kedua paket
```

Paket memakai daftar file yang diizinkan. `.env`, profil editor, riwayat Git,
hasil sensor di `web_data`, dan index lokal tidak disertakan. Isi `.env` sendiri
di VPS. Index dibangun ulang menggunakan dependency container VPS.

Ekstrak kedua paket ke folder project yang sama di VPS:

```bash
mkdir -p ~/rag_mqtt_openrouter_v3
tar -xzf rag-mqtt-code.tar.gz -C ~/rag_mqtt_openrouter_v3
tar -xzf rag-mqtt-pdfs.tar.gz -C ~/rag_mqtt_openrouter_v3
cd ~/rag_mqtt_openrouter_v3
mkdir -p storage/index storage/markdown web_data
```

Siapkan `.env` secara manual menggunakan `.env.docker.example` sebagai acuan.
Gunakan `MQTT_CLIENT_ID` yang berbeda untuk worker VPS. Saat pengalihan, hentikan
worker lama yang berlangganan topic yang sama agar telemetry tidak dianalisis
oleh dua worker terpisah.

Setelah `.env` selesai, jalankan:

```bash
chmod 600 .env
docker compose -f docker-compose.mqtt.yml config --quiet
docker compose -f docker-compose.mqtt.yml build
docker compose -f docker-compose.mqtt.yml run --rm --no-deps rag_mqtt python build_index.py
docker compose -f docker-compose.mqtt.yml run --rm --no-deps rag_mqtt python -m unittest discover -s tests -v
docker compose -f docker-compose.mqtt.yml run --rm --no-deps rag_mqtt python offline_eval.py
docker compose -f docker-compose.mqtt.yml up -d
docker compose -f docker-compose.mqtt.yml ps
docker compose -f docker-compose.mqtt.yml logs --tail=100 rag_mqtt
```

MQTT worker memakai koneksi keluar ke broker. Compose MQTT ini tidak membuka
port web di VPS. Koneksi berhasil ditandai oleh log `MQTT Connected`, konfirmasi
subscribe, dan `RAG index preload completed`.

## 10. Worker RAG Python di VPS dengan EMQX

Gunakan `docker-compose.vps.yml` untuk menjalankan satu service `rag_mqtt`.
Service ini menjalankan `python mqtt_main.py` dan terhubung ke broker EMQX
Anda yang sudah ada. Versi kode RAG tetap sama.

Folder project di VPS:

```text
/opt/rag_mqtt_openrouter_v3/
```

Setelah kedua paket diekstrak ke folder tersebut, buat `.env` sendiri dari
`.env.vps.example`. Isi `OPENROUTER_API_KEY`, `MQTT_BROKER`, `MQTT_PORT`,
`MQTT_USERNAME`, dan `MQTT_PASSWORD` sesuai EMQX yang Anda gunakan.
`MQTT_BROKER` berisi IP/domain EMQX yang dapat diakses dari container.
Contoh `MQTT_PORT=1884` pada template harus disesuaikan dengan listener EMQX.
Sesuaikan `MQTT_TLS_ENABLED` dengan koneksi EMQX Anda.

Perangkat/aplikasi tetap memakai broker dan topic EMQX yang sama. Compose VPS
ini tidak memasang broker, tidak menjalankan Streamlit, dan tidak membuka
port HTTP atau MQTT pada host VPS. Folder `web_data` tetap dipakai worker
untuk hasil sensor terakhir, konteks chat MQTT, dan audit proses.

Docker Engine dan plugin Compose harus sudah terpasang. Panduan resmi:
[Ubuntu](https://docs.docker.com/engine/install/ubuntu/) atau
[Debian](https://docs.docker.com/engine/install/debian/).

Jalankan dari folder project:

```bash
sh deploy/start_vps.sh
```

Script membangun image, menghentikan worker RAG dari Compose VPS ini jika
sudah berjalan, membangun index, menjalankan unit test dan evaluasi offline,
kemudian menyalakan worker. Script berhenti jika salah satu langkah gagal.

Pemeriksaan dan restart:

```bash
docker compose -f docker-compose.vps.yml ps
docker compose -f docker-compose.vps.yml logs --tail=100 rag_mqtt
docker compose -f docker-compose.vps.yml restart rag_mqtt
```

Ketika PDF/manifest berubah, bangun ulang index dan restart worker agar index
terbaru dimuat ke memori. Gunakan client ID VPS yang berbeda dari worker lokal.
Saat pengalihan, hentikan worker lokal agar telemetry tidak diproses dua kali.
