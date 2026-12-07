# RAG PDF OpenRouter — Versi Modular VS Code

Project ini adalah versi modular dari notebook RAG kamu.

Yang dipertahankan:
- PDF dibaca dari folder project.
- Dokumen diekstrak menjadi teks/markdown.
- Teks dipecah menjadi chunk.
- Retrieval menggunakan TF-IDF seperti notebook awal.
- Jawaban dibuat dengan RAG OpenRouter.

Yang dihapus:
- Model QA lokal/manual.
- Google Colab.
- Google Drive.
- Cell notebook interaktif.
- Path `/content/...`.

## Struktur Folder

```text
rag_openrouter_modular/
├── app/
│   ├── config.py
│   ├── pdf_loader.py
│   ├── chunker.py
│   ├── retriever.py
│   ├── openrouter_client.py
│   └── rag_service.py
├── data/
│   └── pdfs/
│       └── taruh_file_pdf_di_sini.pdf
├── storage/
│   ├── markdown/
│   └── index/
├── build_index.py
├── main.py
├── mqtt_main.py
├── mqtt_handler.py
├── mqtt_processor.py
├── mqtt_config.py
├── requirements.txt
├── .env.example
├── Dockerfile.mqtt
└── README.md
```

## Cara Menjalankan di VS Code

### 1. Buka folder project

Buka folder ini di VS Code.

### 2. Masukkan PDF

Masukkan file PDF ke folder:

```text
data/pdfs/
```

Contoh:

```text
data/pdfs/jurnal_penelitian.pdf
```

### 3. Buat virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Mac/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 4. Install dependency

```bash
pip install -r requirements.txt
```

### 5. Buat file `.env`

Salin `.env.example` menjadi `.env`, lalu isi:

```text
OPENROUTER_API_KEY=api_key_kamu
OPENROUTER_MODEL=openrouter/free
```

### 6. Bangun index

```bash
python build_index.py
```

### 7. Jalankan mode terminal

```bash
python main.py
```

Atau rebuild index langsung saat menjalankan:

```bash
python main.py --rebuild
```

### 8. Jalankan worker MQTT

```bash
python mqtt_main.py
```

## Cara Kerja Sistem

```text
PDF di data/pdfs
        ↓
PyMuPDF mengekstrak teks
        ↓
Markdown disimpan ke storage/markdown
        ↓
Teks dipecah menjadi chunk
        ↓
TF-IDF membuat index retrieval
        ↓
Pertanyaan mencari chunk relevan
        ↓
Konteks dikirim ke OpenRouter
        ↓
Jawaban dikembalikan beserta sumber
```

## Catatan Penting

Default extractor memakai PyMuPDF agar mudah dijalankan di VS Code dan deploy. Pada notebook awal kamu memakai MinerU. Kalau nanti ingin kembali memakai MinerU untuk PDF kompleks, cukup ubah fungsi `extract_pdf_to_markdown()` di:

```text
app/pdf_loader.py
```

Bagian RAG lain tidak perlu diubah.

## Setting Operasional Tambahan

| Variabel | Default | Fungsi |
|---|---|---|
| `OPENROUTER_MAX_RETRIES` | `1` | Retry SDK openai. Retry tersembunyi membuat thread LLM tetap berjalan setelah `LLM_TIMEOUT_SECONDS` habis. |
| `RAG_ANSWER_CACHE_MAX_ITEMS` | `500` | Jumlah maksimum cache jawaban RAG telemetry (per device + status rule engine). |
| `CHAT_ANSWER_CACHE_MAX_ITEMS` | `300` | Jumlah maksimum cache jawaban chat. Jawaban fallback tidak di-cache. |
| `AUDIT_LOG_MAX_BYTES` | `5000000` | `web_data/request_audit.jsonl` dirotasi ke `.1` saat melewati batas ini. `0` = tanpa batas. |
| `RETRIEVAL_MODE` | `hybrid` | `hybrid` = TF-IDF kata + n-gram karakter + BM25 untuk pengurutan; `tfidf` = perilaku lama. Komponen hybrid dibangun di memori saat start (~15 detik, ~70 MB RAM), tidak menambah ukuran file index. |
| `CHAR_NGRAM_MAX_FEATURES` | `50000` | Jumlah fitur n-gram karakter pada mode hybrid. |

## Jawaban, Kekurangan Dokumen, dan Dosis Acuan

Prinsip: semua isi jawaban harus berasal dari dokumen RAG; bila dokumen kurang, sistem menyatakannya.

- **Panjang jawaban**: chat 3-6 kalimat, analisis telemetry 3-5 kalimat (kondisi, penjelasan dokumen,
  tindakan, batasan). Diatur lewat `CHAT_ANSWER_MAX_CHARS`, `CHAT_ANSWER_MAX_SENTENCES`,
  `RAG_ANSWER_MAX_CHARS`, `RAG_ANSWER_MAX_SENTENCES`, `RAG_NOTES_MAX_ITEMS`.
- **`document_gap`**: field baru di chat-result (`document_gap`) dan result telemetry (`rag.document_gap`)
  yang menyebut bagian pertanyaan/isu yang tidak dibahas dokumen.
- **Pemeriksaan angka**: setiap angka di jawaban chat dan telemetry harus ada di dokumen, pertanyaan,
  atau data sensor/rule engine. Jawaban dengan angka karangan diganti hasil rule engine.
- **Dosis acuan**: dosis per hektar boleh dijabarkan bila tertulis di dokumen (mis. tabel SP-36 per status P,
  tabel BWD untuk urea), disebut sebagai "dosis acuan dokumen" beserta syarat dan ID sumbernya.
  Daftar data yang belum tersedia untuk dosis final per petak dihitung dari payload dan `.env`
  (`ASSUME_DEVICE_SENSOR_CALIBRATED`, `ASSUME_SOIL_TEST_VALIDATED`, `variety`, `area_m2`, `planting_date`).
  Sistem juga menyatakan bahwa status hara sensor berbeda metode dengan status uji tanah pada tabel dokumen.
- **Data sensor** hanya dikirim ke LLM bila pertanyaan chat menyangkut kondisi lahan saat ini atau
  meminta saran, agar jawaban umum tidak diselipi komentar sensor.

Field payload telemetry opsional yang sudah dikenali: `request_id`, `message_id`, `timestamp`, `variety`,
`area_m2`, `planting_date`, `soil_type`, `region`, `device_type`, `is_calibrated`, `calibration_id`/`calibration_date`,
`soil_test_id`/`soil_test_date`/`lab_report_id`/`has_soil_test`. Field lain diterima tetapi diabaikan.

## Evaluasi Retrieval dan Audit Korpus

Test set ada di `data/eval/retrieval_eval.json` (39 kasus: pertanyaan chat bergaya petani + kasus telemetry). Skrip memakai jalur produksi yang sama dengan worker MQTT dan tidak memanggil LLM.

```bash
python eval_retrieval.py                          # skor mode aktif
python eval_retrieval.py --mode tfidf --save data/eval/baseline.json
python eval_retrieval.py --compare data/eval/baseline.json
python eval_retrieval.py --check-answerable       # pastikan tiap kasus punya jawaban di korpus
python audit_corpus.py                            # PDF scan, dokumen kembar, cache yatim
python audit_corpus.py --delete-orphan-cache
```

Hasil pada korpus lokal (dengan OCR, 12.199 chunk):

| Metrik | TF-IDF lama | Hybrid + pembersihan |
|---|---|---|
| Hit@1 | 0,41 | 0,54 |
| Hit@3 | 0,56 | 0,74 |
| Hit@5 | 0,64 | 0,79 |
| Hit@10 | 0,72 | 0,85 |
| MRR@10 | 0,50 | 0,63 |
| Lolos gerbang `MIN_SCORE` | 0,82 | 0,82 |

### Fokus padi

- `data/eval/padi_holdout.json` (22 kasus) adalah set uji yang **tidak boleh** dipakai untuk menyusun kamus istilah/tuning; gunakan untuk mengukur apakah perubahan benar-benar menggeneralisasi.
- `data/eval/padi_unanswerable.json` (12 kasus) berisi pertanyaan padi yang jawabannya tidak ada di korpus (harga, kebijakan, layanan).
- `python eval_answers.py` menguji jawaban chatbot end-to-end dengan LLM sungguhan (memakai kredit OpenRouter) dan menulis laporan ke `data/eval/laporan_jawaban_padi.md`. Tambahkan `--min-score 0` untuk melihat perilaku LLM tanpa gerbang `MIN_SCORE`.

Catatan kalibrasi: skor cosine pada gerbang `MIN_SCORE` tidak memisahkan pertanyaan yang bisa dijawab dari yang tidak (distribusinya tumpang tindih), sehingga ketepatan menolak bergantung pada LLM.

Hasil `eval_answers.py` terakhir (model `nvidia/nemotron-3-ultra-550b-a55b:free`, dibaca manual):

| Set | Benar | Sebagian | Jujur "tidak ada di dokumen" | Keliru | Timeout/fallback |
|---|---|---|---|---|---|
| Dev padi (34) | 31 | 0 | 1 | 0 | 2 |
| Held-out v2 (18, belum pernah dipakai menyetel) | 9 | 4 | 3 | 1 | 1 |
| Di luar korpus (14) | 14 menolak, 0 dikarang | | | | |

Sisa kegagalan terutama karena chunk jawaban tidak terambil (retrieval berbasis kata) atau isinya memang tidak ada di korpus (rendemen, defisiensi Zn, musuh alami). Chat memakai `CHAT_MIN_SCORE=0.10`; gerbang telemetry tetap `MIN_SCORE`.

Model reasoning memakai jatah `max_tokens` yang sama untuk berpikir: pertanyaan dosis pupuk butuh ~1.350 token dan ~34 detik. Plafon `RAG_MAX_ANSWER_TOKENS`/`CHAT_MAX_ANSWER_TOKENS` di bawah ~1.500 memotong JSON (log: `finish_reason=length`).

Embedding semantik (`baai/bge-m3` via OpenRouter) sudah diuji sebagai sinyal ke-4: di held-out v2 Hit@5 naik 0,61 → 0,72 (2 dari 18 kasus) tetapi Hit@1 tetap dan MRR dev turun. Karena menambah panggilan API pada setiap pencarian (titik gagal baru untuk worker MQTT), embedding **tidak** diaktifkan.

Set uji: `padi_holdout.json` sudah dipakai untuk diagnosis (kini berstatus dev); `padi_holdout_v2.json` adalah held-out yang berlaku. Buat held-out baru bila v2 ikut dipakai untuk menyetel sistem.

Tambahkan kasus baru ke test set setiap kali menemukan pertanyaan petani yang dijawab buruk, lalu bandingkan dengan `--compare` sebelum mengubah retriever.

Fase tanam (`growth_stage`) boleh dikirim sebagai label UI seperti `"Awal Tanam"` atau `"awal-tanam"`; server menormalkannya ke `awal_tanam`, `vegetatif`, `pembungaan`, `pembuahan`, atau `pematangan`.

## OCR untuk PDF Hasil Scan

Beberapa PDF (misalnya manual cabai merah/rawit dan SOP padi) berupa gambar
hasil scan, sehingga PyMuPDF tidak menemukan teks. `app/pdf_loader.py` sekarang
otomatis menjalankan OCR Tesseract untuk halaman yang teksnya kosong.

Windows:

1. Pasang Tesseract (tanpa admin, masuk ke folder user):
   `winget install --id UB-Mannheim.TesseractOCR --exact --silent`
   Lokasi hasil: `%LOCALAPPDATA%\Programs\Tesseract-OCR` (~240 MB).
2. Instalasi silent hanya membawa bahasa Inggris. Unduh data bahasa Indonesia
   `https://github.com/tesseract-ocr/tessdata_fast/raw/main/ind.traineddata`
   ke folder `tessdata` di lokasi tersebut.
3. Tambahkan ke `.env` (PATH tidak perlu diubah; PyMuPDF memakai mesin OCR bawaannya):
   `OCR_TESSDATA=C:/Users/<nama-user>/AppData/Local/Programs/Tesseract-OCR/tessdata`
4. Jalankan `python build_index.py`, lalu `python audit_corpus.py`: bagian
   "PDF hampir tanpa teks" harus kosong.

Jika Tesseract belum terpasang, indexing tetap berjalan dan `build_index.py`
menampilkan daftar PDF yang hampir tanpa teks. Image `Dockerfile.mqtt` sudah
menyertakan Tesseract beserta data bahasa Indonesia.

OCR cukup lambat (bisa beberapa menit untuk PDF ratusan halaman), tetapi hanya
terjadi saat index dibangun. Hasilnya disimpan di `storage/markdown`.

## Deploy dengan Docker

Untuk service MQTT worker SULTANI (`Dockerfile.mqtt` + `docker-compose.mqtt.yml`), gunakan panduan:

```text
README_DOCKER.md
```

## Tips Akurasi

- Untuk dokumen pendek, `TOP_K=3` biasanya cukup.
- Untuk dokumen panjang, gunakan `TOP_K=5` sampai `8`.
- Jika sistem terlalu mudah menjawab pertanyaan tidak relevan, naikkan `MIN_SCORE`, misalnya `0.08`.
- Jika sistem sering menolak padahal pertanyaan relevan, turunkan `MIN_SCORE`, misalnya `0.03`.
