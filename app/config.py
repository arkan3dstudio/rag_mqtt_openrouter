from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or str(value).strip() == "":
        return default
    return int(value)


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or str(value).strip() == "":
        return default
    return float(value)


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None or str(value).strip() == "":
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables.

    Settings ini tetap kompatibel dengan versi lama, tetapi menambahkan parameter
    penting untuk MQTT processor, debounce LLM, metadata dokumen, dan retrieval.
    """

    project_root: Path = ROOT_DIR
    pdf_dir: Path = ROOT_DIR / "data" / "pdfs"
    markdown_dir: Path = ROOT_DIR / "storage" / "markdown"
    index_dir: Path = ROOT_DIR / "storage" / "index"
    index_file: Path = ROOT_DIR / "storage" / "index" / "tfidf_index.joblib"
    index_manifest_file: Path = ROOT_DIR / "storage" / "index" / "tfidf_index_manifest.json"
    document_manifest_file: Path = ROOT_DIR / "data" / "document_manifest.json"

    # Di-strip: spasi di ujung nilai .env membuat header Authorization ilegal.
    openrouter_api_key: str = os.getenv("OPENROUTER_API_KEY", "").strip().strip('"').strip("'")
    openrouter_base_url: str = os.getenv(
        "OPENROUTER_BASE_URL",
        "https://openrouter.ai/api/v1",
    )
    openrouter_model: str = os.getenv("OPENROUTER_MODEL", "openai/gpt-4.1-mini")
    openrouter_timeout_seconds: int = _env_int("OPENROUTER_TIMEOUT_SECONDS", 60)
    # SDK openai default retry 2x. Retry tersembunyi membuat thread LLM tetap
    # berjalan jauh setelah LLM_TIMEOUT_SECONDS habis, jadi default dibuat 1.
    openrouter_max_retries: int = _env_int("OPENROUTER_MAX_RETRIES", 1)

    site_url: str = os.getenv("SITE_URL", "http://localhost:8501")
    site_name: str = os.getenv("SITE_NAME", "RAG PDF OpenRouter")

    # RAG / retrieval
    chunk_size: int = _env_int("CHUNK_SIZE", 700)
    chunk_overlap: int = _env_int("CHUNK_OVERLAP", 100)
    top_k: int = _env_int("TOP_K", 3)
    min_score: float = _env_float("MIN_SCORE", 0.15)
    # Gerbang relevansi khusus chat. Default = MIN_SCORE. Uji eval_answers.py: 0.15
    # menolak jawaban padi yang benar, sementara pertanyaan di luar korpus sudah
    # ditolak jujur oleh LLM; lihat README bagian "Fokus padi".
    chat_min_score: float = _env_float("CHAT_MIN_SCORE", _env_float("MIN_SCORE", 0.15))
    tfidf_max_features: int = _env_int("TFIDF_MAX_FEATURES", 100_000)
    tfidf_ngram_max: int = _env_int("TFIDF_NGRAM_MAX", 2)
    enable_query_expansion: bool = _env_bool("ENABLE_QUERY_EXPANSION", True)
    # hybrid = TF-IDF kata + n-gram karakter + BM25 untuk pengurutan (lihat
    # eval_retrieval.py). tfidf = perilaku lama. Skor relevansi (MIN_SCORE)
    # tetap cosine TF-IDF kata pada kedua mode.
    retrieval_mode: str = os.getenv("RETRIEVAL_MODE", "hybrid").strip().lower()
    char_ngram_max_features: int = _env_int("CHAR_NGRAM_MAX_FEATURES", 50_000)
    auto_rebuild_index: bool = _env_bool("AUTO_REBUILD_INDEX", True)
    rag_preload_on_startup: bool = _env_bool("RAG_PRELOAD_ON_STARTUP", True)
    rag_startup_timeout_seconds: int = _env_int("RAG_STARTUP_TIMEOUT_SECONDS", 300)
    rag_preload_required: bool = _env_bool("RAG_PRELOAD_REQUIRED", True)

    # MQTT processor reads these with getattr(settings, ...). Keep names stable.
    rag_output_mode: str = os.getenv("RAG_OUTPUT_MODE", "hybrid")
    # Plafon token output. Model reasoning (mis. nemotron) memakai jatah yang sama
    # untuk "berpikir"; plafon kecil memotong JSON di tengah (finish_reason=length).
    rag_max_answer_tokens: int = _env_int("RAG_MAX_ANSWER_TOKENS", 2000)
    rag_temperature: float = _env_float("RAG_TEMPERATURE", 0.1)
    rag_language: str = os.getenv("RAG_LANGUAGE", "id")
    rag_answer_style: str = os.getenv("RAG_ANSWER_STYLE", "detail_terstruktur")
    llm_timeout_seconds: int = _env_int("LLM_TIMEOUT_SECONDS", 45)
    llm_min_interval_seconds: int = _env_int("LLM_MIN_INTERVAL_SECONDS", 300)
    rag_confidence_reference_score: float = _env_float("RAG_CONFIDENCE_REFERENCE_SCORE", 0.65)
    nutrient_threshold_tolerance_percent: float = _env_float("NUTRIENT_THRESHOLD_TOLERANCE_PERCENT", 5.0)

    # Strict mode: result MQTT hanya dikirim bila retrieval RAG relevan DAN LLM
    # mengembalikan JSON valid. Jika gagal, worker hanya publish feedback failed.
    rag_require_llm_success: bool = _env_bool("RAG_REQUIRE_LLM_SUCCESS", False)
    rag_require_relevant_sources: bool = _env_bool("RAG_REQUIRE_RELEVANT_SOURCES", True)
    rag_fallback_on_llm_timeout: bool = _env_bool("RAG_FALLBACK_ON_LLM_TIMEOUT", True)
    chat_max_sensor_age_seconds: int = _env_int("CHAT_MAX_SENSOR_AGE_SECONDS", 1800)
    chat_top_k: int = _env_int("CHAT_TOP_K", 6)
    chat_max_answer_tokens: int = _env_int("CHAT_MAX_ANSWER_TOKENS", 2000)
    # Sebelumnya dibaca lewat getattr() tetapi tidak pernah didefinisikan di sini,
    # sehingga nilai di .env diabaikan dan default hard-coded selalu dipakai.
    # Panjang jawaban yang dikirim ke aplikasi. Sebelumnya dikunci 2-3 kalimat
    # (360 karakter) sehingga jawaban terasa padat dan template.
    chat_answer_max_chars: int = _env_int("CHAT_ANSWER_MAX_CHARS", 1000)
    chat_answer_max_sentences: int = _env_int("CHAT_ANSWER_MAX_SENTENCES", 6)
    rag_answer_max_chars: int = _env_int("RAG_ANSWER_MAX_CHARS", 1000)
    rag_answer_max_sentences: int = _env_int("RAG_ANSWER_MAX_SENTENCES", 5)
    rag_notes_max_items: int = _env_int("RAG_NOTES_MAX_ITEMS", 4)
    rag_answer_cache_max_items: int = _env_int("RAG_ANSWER_CACHE_MAX_ITEMS", 500)
    chat_answer_cache_max_items: int = _env_int("CHAT_ANSWER_CACHE_MAX_ITEMS", 300)
    # web_data/request_audit.jsonl dirotasi ke .1 saat melewati batas ini (0 = tanpa batas).
    audit_log_max_bytes: int = _env_int("AUDIT_LOG_MAX_BYTES", 5_000_000)

    # Prompt / response control
    openrouter_json_mode: bool = _env_bool("OPENROUTER_JSON_MODE", True)

    # Field validation defaults. Use these when calibration/soil-test evidence is
    # handled outside MQTT payloads, for example directly on the sensor device.
    assume_device_sensor_calibrated: bool = _env_bool("ASSUME_DEVICE_SENSOR_CALIBRATED", False)
    assume_soil_test_validated: bool = _env_bool("ASSUME_SOIL_TEST_VALIDATED", False)
    field_validation_note: str = os.getenv("FIELD_VALIDATION_NOTE", "")

    # MQTT crop context default. Dibaca juga oleh mqtt_config agar satu sumber.
    default_crop: str = os.getenv("DEFAULT_CROP", "padi")
    default_growth_stage: str = os.getenv("DEFAULT_GROWTH_STAGE", "vegetatif")

    # OCR fallback untuk halaman PDF hasil scan (tanpa lapisan teks).
    # Membutuhkan Tesseract terpasang; jika tidak ada, OCR dilewati dengan warning.
    ocr_enabled: bool = _env_bool("OCR_ENABLED", True)
    ocr_language: str = os.getenv("OCR_LANGUAGE", "ind+eng")
    ocr_dpi: int = _env_int("OCR_DPI", 200)
    ocr_tessdata: str = os.getenv("OCR_TESSDATA", "")
    # PDF dianggap "teks hampir kosong" bila ukuran file >= batas ini dan
    # rata-rata karakter per halaman di bawah OCR_MIN_CHARS_PER_PAGE.
    low_text_min_pdf_bytes: int = _env_int("LOW_TEXT_MIN_PDF_BYTES", 500_000)
    ocr_min_chars_per_page: int = _env_int("OCR_MIN_CHARS_PER_PAGE", 40)


settings = Settings()


PLACEHOLDER_VALUES = {
    "",
    "masukan_token_openrouter_kamu",
    "isi_broker_mqtt",
    "isi_username_mqtt",
    "isi_password_mqtt",
}


def is_placeholder(value: str | None) -> bool:
    """True bila nilai env kosong atau masih berisi teks contoh dari .env.example."""
    return str(value or "").strip().strip('"').strip("'") in PLACEHOLDER_VALUES


def is_invalid_api_key(value: str | None) -> bool:
    """True bila API key kosong/placeholder atau jelas bukan token (mis. 'API KAMU').

    Token OpenRouter tidak pernah mengandung spasi dan panjangnya puluhan karakter.
    Tanpa cek ini worker berjalan normal tetapi setiap panggilan LLM gagal diam-diam.
    """
    key = str(value or "").strip().strip('"').strip("'")
    return is_placeholder(key) or any(ch.isspace() for ch in key) or len(key) < 20


def ensure_directories() -> None:
    """Create required project folders if they do not exist."""
    settings.pdf_dir.mkdir(parents=True, exist_ok=True)
    settings.markdown_dir.mkdir(parents=True, exist_ok=True)
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    settings.document_manifest_file.parent.mkdir(parents=True, exist_ok=True)
