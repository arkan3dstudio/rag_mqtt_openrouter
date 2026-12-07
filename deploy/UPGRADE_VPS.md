# Deploy ke VPS

Ada dua cara:

- **A. Instalasi bersih (ganti total folder)** — semua file VPS diganti dengan versi laptop.
  Paling pasti tidak ada yang tertinggal. Folder lama disimpan (di-rename), bukan dihapus.
- **B. Upgrade di tempat** — hanya kode yang diganti; PDF, cache, dan `.env` VPS dipakai ulang.

## A. Instalasi bersih

### Di laptop (PowerShell)

```powershell
cd "C:\Users\<user>\Documents\Project_Domain\rag_mqtt_openrouter_v3"
python -m unittest discover -s tests
python deploy\package_vps.py --with-cache
scp deploy_artifacts\rag-mqtt-code.tar.gz deploy_artifacts\rag-mqtt-pdfs.tar.gz deploy_artifacts\rag-mqtt-cache.tar.gz <user>@<ip-vps>:~/
scp .env <user>@<ip-vps>:~/rag.env
```

Hentikan worker di laptop (`Ctrl+C`) sebelum menyalakan VPS — dua worker akan berebut pesan broker.

### Di VPS

```sh
cd ~
sha256sum rag-mqtt-*.tar.gz            # samakan dengan deploy_artifacts/manifest.json

# 1. Matikan container lama dari folder lama (pakai file compose yang dulu dipakai)
cd /path/ke/rag_mqtt_openrouter_v3
docker compose -f docker-compose.vps.yml down || docker compose -f docker-compose.mqtt.yml down
cd ..

# 2. Simpan folder lama (bukan dihapus) supaya bisa kembali bila perlu
mv rag_mqtt_openrouter_v3 rag_mqtt_openrouter_v3.old-$(date +%Y%m%d)

# 3. Folder baru dari paket laptop
mkdir rag_mqtt_openrouter_v3 && cd rag_mqtt_openrouter_v3
tar -xzf ~/rag-mqtt-code.tar.gz
tar -xzf ~/rag-mqtt-pdfs.tar.gz
tar -xzf ~/rag-mqtt-cache.tar.gz
mv ~/rag.env .env && chmod 600 .env

# 4. Build image, bangun index dari cache, jalankan test, nyalakan worker
sh deploy/start_vps.sh
```

Pastikan di akhir log muncul `RAG index preload completed`.
Bila `docker compose down` gagal karena nama file compose berbeda, cari container dengan
`docker ps` lalu `docker stop <nama>`.

### Kembali ke versi lama (bila perlu)

```sh
cd /path/ke/rag_mqtt_openrouter_v3 && docker compose -f docker-compose.vps.yml down
cd .. && mv rag_mqtt_openrouter_v3 rag_mqtt_openrouter_v3.gagal
mv rag_mqtt_openrouter_v3.old-<tanggal> rag_mqtt_openrouter_v3
cd rag_mqtt_openrouter_v3 && docker compose -f docker-compose.vps.yml up -d --build
```

Hapus folder `.old-<tanggal>` setelah versi baru terbukti berjalan beberapa hari.

## B. Upgrade di tempat

Panduan ini untuk VPS yang **sudah menjalankan** worker RAG MQTT versi lama.
PDF di `data/pdfs` dan `.env` di VPS dipakai ulang; yang dikirim hanya kode (~0,1 MB).

## Di laptop (Windows)

```powershell
cd "C:\Users\<user>\Documents\Project_Domain\rag_mqtt_openrouter_v3"
python -m unittest discover -s tests
python deploy\package_vps.py --code-only
scp deploy_artifacts\rag-mqtt-code.tar.gz <user>@<ip-vps>:~/
```

Opsional: cocokkan checksum dengan `deploy_artifacts/manifest.json`.

## Di VPS

```sh
ssh <user>@<ip-vps>
cd /path/ke/folder/project          # folder yang berisi .env dan data/pdfs
sha256sum ~/rag-mqtt-code.tar.gz     # samakan dengan manifest.json

# Ambil skrip upgrade dari paket baru (versi lama belum memilikinya)
tar -xzf ~/rag-mqtt-code.tar.gz deploy/upgrade_vps.sh deploy/rollback_vps.sh

sh deploy/upgrade_vps.sh ~/rag-mqtt-code.tar.gz
```

Bila Docker perlu root, jalankan dengan `sudo sh deploy/upgrade_vps.sh ...`.

Skrip akan:

1. Backup kode, `.env`, index, dan image Docker lama ke `backups/<waktu>/`.
2. Ekstrak kode baru (tidak menyentuh `.env`, `data/pdfs`, `storage`, `web_data`).
3. Memperbarui `.env` tanpa mengubah API key/password:
   - `RAG_MAX_ANSWER_TOKENS` dan `CHAT_MAX_ANSWER_TOKENS` dinaikkan ke minimal 2000;
   - `CHAT_MIN_SCORE=0.10`, `OPENROUTER_MAX_RETRIES=1`, `RETRIEVAL_MODE=hybrid`,
     `AUDIT_LOG_MAX_BYTES=5000000` hanya ditambahkan bila belum ada.
4. Build image baru dan menjalankan test — **worker lama tetap melayani device**.
5. Membangun ulang index dengan cache OCR yang sudah ada (`build_index.py --reuse-cache`).
6. Mengganti container dan menunggu log `RAG index preload completed`.

Jika langkah 4–6 gagal, skrip otomatis rollback ke versi sebelumnya.
Downtime hanya saat container diganti (±30–60 detik untuk memuat index).

## Verifikasi setelah upgrade

```sh
docker compose -f docker-compose.vps.yml logs -f rag_mqtt
```

Kirim satu telemetry dari device, lalu cek result di aplikasi/MQTT:

- `meta.status` = `success`
- `rag.rag_grounded` = `true`
- `source.fallback_used` = `false`

Uji kualitas jawaban chatbot padi (memakai kredit OpenRouter, ±10 menit):

```sh
docker compose -f docker-compose.vps.yml run --rm --no-deps rag_mqtt python eval_answers.py
```

## Rollback manual

```sh
ls backups/
sh deploy/rollback_vps.sh backups/<waktu>
```

## Masalah yang mungkin muncul

| Gejala di log | Tindakan |
|---|---|
| `OPENROUTER_API_KEY belum diisi atau masih placeholder` | Isi key OpenRouter yang valid di `.env`, lalu `docker compose -f docker-compose.vps.yml up -d --force-recreate rag_mqtt` |
| `Jawaban LLM terpotong (finish_reason=length` | Naikkan `RAG_MAX_ANSWER_TOKENS`/`CHAT_MAX_ANSWER_TOKENS` |
| Sering `LLM timeout` | Naikkan `LLM_TIMEOUT_SECONDS=75` (tetap di bawah `MQTT_PROCESSING_TIMEOUT_SECONDS=120`) atau pakai model yang lebih cepat |
| Container restart terus | `docker compose -f docker-compose.vps.yml logs --tail=100 rag_mqtt`, lalu rollback bila perlu |
