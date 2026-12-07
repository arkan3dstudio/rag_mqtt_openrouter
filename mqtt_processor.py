from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import math
import re
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, Optional
from uuid import uuid4

from app.config import settings
from app.openrouter_client import OpenRouterClient
from app.rag_service import RAGService
from app.retriever import suppress_near_duplicates
from mqtt_config import (
    DEFAULT_CROP,
    DEFAULT_GROWTH_STAGE,
    RAG_ANSWER_STYLE,
    RAG_LANGUAGE,
    RAG_MAX_ANSWER_TOKENS,
    RAG_TEMPERATURE,
)

logger = logging.getLogger("mqtt_processor")
WIB = timezone(timedelta(hours=7))

_rag_service: Optional[RAGService] = None
_rag_lock = asyncio.Lock()

# Debounce state in-memory. Untuk deployment multi-worker, pindahkan ke Redis/cache bersama.
_last_llm_state: dict[str, dict[str, Any]] = {}
_last_llm_lock = asyncio.Lock()

# Cache ringkas RAG/LLM per device + fingerprint status rule engine.
# Tujuan: ketika debounce aktif, response tidak kembali kosong/template;
# sistem memakai rag_answer dan sources terakhir selama status rule engine sama.
_rag_answer_cache: dict[str, dict[str, Any]] = {}
_rag_answer_cache_lock = asyncio.Lock()

# Runtime status ringan per device. File ini berguna untuk WebView/debug:
# sample/telemetry -> analyzing -> result_success -> chat_ready.
_pipeline_state: dict[str, dict[str, Any]] = {}

# Cache chat ringan per device + latest_result_timestamp + question fingerprint.
_chat_answer_cache: dict[str, dict[str, Any]] = {}
_chat_answer_cache_lock = asyncio.Lock()


def _runtime_output_dir() -> Path:
    try:
        from mqtt_config import WEB_OUTPUT_DIR

        output_dir = str(WEB_OUTPUT_DIR or "web_data")
    except Exception:
        output_dir = "web_data"
    return settings.project_root / output_dir


def _safe_runtime_device_id(device_id: Any) -> str:
    value = str(device_id or "unknown").strip()
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value):
        return value
    return "unknown"


def record_request_event(
    *,
    device_id: Any,
    request_id: Any = None,
    event: str,
    status: str = "info",
    stage: str | None = None,
    detail: Dict[str, Any] | None = None,
) -> None:
    """Append audit event JSONL. Failure here must never break MQTT processing."""
    try:
        output_dir = _runtime_output_dir()
        output_dir.mkdir(parents=True, exist_ok=True)
        item = {
            "timestamp": now_wib_iso(),
            "device_id": _safe_runtime_device_id(device_id),
            "request_id": request_id,
            "event": event,
            "status": status,
            "stage": stage,
            "detail": detail or {},
        }
        audit_path = output_dir / "request_audit.jsonl"
        max_bytes = int(_setting_value("audit_log_max_bytes", 5_000_000) or 0)
        if max_bytes > 0:
            try:
                if audit_path.stat().st_size >= max_bytes:
                    # Satu generasi cadangan cukup untuk debug tanpa memenuhi disk VPS.
                    audit_path.replace(audit_path.with_name(audit_path.name + ".1"))
            except FileNotFoundError:
                pass
        with audit_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    except Exception as exc:
        logger.debug("Failed writing request audit event: %s", exc)


def update_pipeline_status(
    *,
    device_id: Any,
    stage: str,
    status: str,
    request_id: Any = None,
    message: str = "",
    progress: int | None = None,
    detail: Dict[str, Any] | None = None,
) -> None:
    """Persist small per-device pipeline state for debugging/UI guards."""
    safe_device_id = _safe_runtime_device_id(device_id)
    item: Dict[str, Any] = {
        "version": "1.0",
        "device_id": safe_device_id,
        "request_id": request_id,
        "stage": stage,
        "status": status,
        "message": message,
        "progress": progress,
        "timestamp": now_wib_iso(),
        "detail": detail or {},
    }
    _pipeline_state[safe_device_id] = item
    record_request_event(
        device_id=safe_device_id,
        request_id=request_id,
        event="pipeline_status",
        status=status,
        stage=stage,
        detail={"message": message, "progress": progress, **(detail or {})},
    )

    try:
        output_dir = _runtime_output_dir()
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"pipeline_{safe_device_id}.json"
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(item, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(path)
    except Exception as exc:
        logger.debug("Failed writing pipeline status device_id=%s err=%s", safe_device_id, exc)

# ==========================================================
# Payload locked final MVP:
# {
#   "id":"SS8IN12462",
#   "t":23.9, "h":45.0, "ec":1362, "ph":7.5,
#   "n":68, "p":96, "k":215, "f":748,
#   "lat":3.60645, "lon":98.71109,
#   "crop":"padi",
#   "growth_stage":"vegetatif"
# }
#
# Sistem internal tetap memakai nama panjang agar schema response
# dan prompt RAG mudah dibaca.
# ==========================================================

FIELD_ALIASES = {
    "device_id": ("id", "device_id"),
    "temperature": ("t", "temperature"),
    "humidity": ("h", "humidity"),
    "ec": ("ec",),
    "ph": ("ph",),
    "nitrogen": ("n", "nitrogen"),
    "phosphorus": ("p", "phosphorus"),
    "potassium": ("k", "potassium"),
    "fertility": ("f", "fertility"),
    "latitude": ("lat", "latitude"),
    "longitude": ("lon", "longitude"),
}

REQUIRED_CANONICAL_SENSOR_FIELDS = [
    "temperature",
    "humidity",
    "ec",
    "ph",
    "nitrogen",
    "phosphorus",
    "potassium",
    "fertility",
]

# Field sensor yang dipakai untuk fingerprint cache RAG/LLM.
# Harus selalu sinkron dengan field canonical pada normalize_sensor_payload().
# Tanpa konstanta ini proses strict RAG+LLM bisa gagal setelah OpenRouter sukses,
# karena cache tidak bisa membentuk fingerprint angka sensor terbaru.
SENSOR_CACHE_KEYS = (
    "temperature",
    "humidity",
    "ec",
    "ph",
    "nitrogen",
    "phosphorus",
    "potassium",
    "fertility",
    "latitude",
    "longitude",
)

SENSOR_UNITS = {
    "temperature": "C",
    "humidity": "%",
    "ec": "uS/cm",
    "ph": "pH",
    "nitrogen": "mg/kg",
    "phosphorus": "mg/kg",
    "potassium": "mg/kg",
    "fertility": "index",
    "latitude": "degree",
    "longitude": "degree",
}

PRIORITY_WEIGHT = {"low": 1, "medium": 2, "high": 3}

ALLOWED_CROPS = {
    "padi",
    "jagung",
    "cabai",          # kategori umum; gunakan cabai_merah/cabai_rawit bila ingin lebih spesifik
    "cabai_merah",
    "cabai_rawit",
    "tomat",
    "bawang",         # kategori umum; default agronomi mengikuti bawang_merah
    "bawang_merah",
    "kedelai",
    "kentang",
    "terong",
    "timun",          # nama internal untuk mentimun/ketimun
}

CROP_ALIASES = {
    "padi_sawah": "padi",
    "oryza_sativa": "padi",
    "jagung_manis": "jagung",
    "zea_mays": "jagung",
    "cabai": "cabai",
    "cabe": "cabai",
    "cabe_merah": "cabai_merah",
    "cabai_merah": "cabai_merah",
    "cabai_besar": "cabai_merah",
    "cabai_rawit": "cabai_rawit",
    "cabe_rawit": "cabai_rawit",
    "tomat": "tomat",
    "bawang": "bawang",
    "bawang_merah": "bawang_merah",
    "kedelai": "kedelai",
    "kentang": "kentang",
    "terong": "terong",
    "terung": "terong",
    "timun": "timun",
    "ketimun": "timun",
    "mentimun": "timun",
}

ALLOWED_GROWTH_STAGES = {
    "awal_tanam",
    "vegetatif",
    "pembungaan",
    "pembuahan",
    "pematangan",
}

# UI/Kodular sering mengirim label tampilan ("Awal Tanam", "awal-tanam").
# Tanpa normalisasi, fase dianggap tidak dikenal sehingga multiplier hara,
# fokus fase, dan aturan kelembapan padi fase awal tidak berlaku.
GROWTH_STAGE_ALIASES = {
    "awal": "awal_tanam",
    "tanam": "awal_tanam",
    "persiapan_tanam": "awal_tanam",
    "semai": "awal_tanam",
    "persemaian": "awal_tanam",
    "pertumbuhan_daun_batang": "vegetatif",
    "pertumbuhan_daun/batang": "vegetatif",
    "vegetative": "vegetatif",
    "anakan": "vegetatif",
    "bunga": "pembungaan",
    "berbunga": "pembungaan",
    "flowering": "pembungaan",
    "buah": "pembuahan",
    "berbuah": "pembuahan",
    "pengisian_bulir": "pembuahan",
    "pembentukan_buah/bulir/umbi": "pembuahan",
    "pembentukan_buah_bulir_umbi": "pembuahan",
    "matang": "pematangan",
    "panen": "pematangan",
    "menjelang_panen": "pematangan",
    "pematangan_/_menjelang_panen": "pematangan",
    "pematangan_menjelang_panen": "pematangan",
}

# Nilai ini tetap rule awal. Threshold produksi harus dikalibrasi dengan:
# 1) vendor sensor 8-in-1,
# 2) hasil uji tanah lokal,
# 3) komoditas,
# 4) fase tanaman,
# 5) satuan aktual NPK sensor.
# Struktur dibuat per crop supaya mudah diubah tanpa mengubah logic.
GLOBAL_RULE_DEFAULTS: dict[str, Any] = {
    "ph_optimal": (5.8, 7.2),
    "ec": {"very_low": 200, "low": 800, "medium": 1500, "high": 3000},
    "nitrogen": {"low": 40, "adequate": 80, "high": 150},
    "phosphorus": {"low": 15, "adequate": 40, "high": 80},
    "potassium": {"low": 100, "adequate": 200, "high": 300},
    "fertility": {"low": 300, "medium": 600, "good": 900},
}

CROP_STAGE_RULES: dict[str, dict[str, Any]] = {
    "padi": {
        "ph_optimal": (5.5, 7.0),
        "ec": {"very_low": 200, "low": 800, "medium": 1800, "high": 3500},
        "nitrogen": {"low": 40, "adequate": 85, "high": 160},
        "phosphorus": {"low": 15, "adequate": 45, "high": 85},
        "potassium": {"low": 90, "adequate": 190, "high": 300},
    },
    "jagung": {
        "ph_optimal": (5.8, 7.2),
        "ec": {"very_low": 200, "low": 900, "medium": 1800, "high": 3500},
        "nitrogen": {"low": 45, "adequate": 95, "high": 170},
        "phosphorus": {"low": 15, "adequate": 45, "high": 85},
        "potassium": {"low": 100, "adequate": 220, "high": 330},
    },
    "cabai": {
        "ph_optimal": (6.0, 7.0),
        "ec": {"very_low": 250, "low": 1000, "medium": 2000, "high": 3500},
        "nitrogen": {"low": 40, "adequate": 90, "high": 160},
        "phosphorus": {"low": 15, "adequate": 45, "high": 85},
        "potassium": {"low": 120, "adequate": 240, "high": 360},
    },
    "cabai_merah": {
        "ph_optimal": (6.0, 7.0),
        "ec": {"very_low": 250, "low": 1000, "medium": 2000, "high": 3500},
        "nitrogen": {"low": 40, "adequate": 90, "high": 160},
        "phosphorus": {"low": 15, "adequate": 45, "high": 85},
        "potassium": {"low": 120, "adequate": 240, "high": 360},
    },
    "cabai_rawit": {
        "ph_optimal": (6.0, 7.0),
        "ec": {"very_low": 250, "low": 1000, "medium": 2000, "high": 3500},
        "nitrogen": {"low": 40, "adequate": 90, "high": 160},
        "phosphorus": {"low": 15, "adequate": 45, "high": 85},
        "potassium": {"low": 120, "adequate": 240, "high": 360},
    },
    "tomat": {
        "ph_optimal": (6.0, 7.0),
        "ec": {"very_low": 250, "low": 1200, "medium": 2500, "high": 4000},
        "nitrogen": {"low": 40, "adequate": 90, "high": 160},
        "phosphorus": {"low": 15, "adequate": 45, "high": 85},
        "potassium": {"low": 120, "adequate": 250, "high": 380},
    },
    "bawang": {
        "ph_optimal": (6.0, 7.0),
        "ec": {"very_low": 200, "low": 900, "medium": 1800, "high": 3200},
        "nitrogen": {"low": 35, "adequate": 80, "high": 150},
        "phosphorus": {"low": 15, "adequate": 45, "high": 85},
        "potassium": {"low": 110, "adequate": 230, "high": 350},
    },
    "bawang_merah": {
        "ph_optimal": (6.0, 7.0),
        "ec": {"very_low": 200, "low": 900, "medium": 1800, "high": 3200},
        "nitrogen": {"low": 35, "adequate": 80, "high": 150},
        "phosphorus": {"low": 15, "adequate": 45, "high": 85},
        "potassium": {"low": 110, "adequate": 230, "high": 350},
    },
    "kedelai": {
        "ph_optimal": (5.8, 7.0),
        "ec": {"very_low": 200, "low": 900, "medium": 1800, "high": 3200},
        "nitrogen": {"low": 30, "adequate": 70, "high": 130},
        "phosphorus": {"low": 15, "adequate": 45, "high": 85},
        "potassium": {"low": 90, "adequate": 200, "high": 320},
    },
    "kentang": {
        "ph_optimal": (5.5, 6.5),
        "ec": {"very_low": 250, "low": 1000, "medium": 2000, "high": 3500},
        "nitrogen": {"low": 45, "adequate": 95, "high": 170},
        "phosphorus": {"low": 20, "adequate": 55, "high": 95},
        "potassium": {"low": 130, "adequate": 260, "high": 390},
    },
    "terong": {
        "ph_optimal": (5.8, 7.0),
        "ec": {"very_low": 250, "low": 1100, "medium": 2200, "high": 3800},
        "nitrogen": {"low": 40, "adequate": 90, "high": 160},
        "phosphorus": {"low": 15, "adequate": 45, "high": 85},
        "potassium": {"low": 120, "adequate": 250, "high": 380},
    },
    "timun": {
        "ph_optimal": (5.8, 7.0),
        "ec": {"very_low": 250, "low": 1100, "medium": 2200, "high": 3800},
        "nitrogen": {"low": 40, "adequate": 90, "high": 160},
        "phosphorus": {"low": 15, "adequate": 45, "high": 85},
        "potassium": {"low": 120, "adequate": 250, "high": 380},
    },
}

# Faktor kecil berbasis fase. Ini bukan rekomendasi dosis; hanya tuning klasifikasi awal.
STAGE_NUTRIENT_MULTIPLIERS: dict[str, dict[str, float]] = {
    "awal_tanam": {"nitrogen": 1.00, "phosphorus": 1.00, "potassium": 1.00},
    "vegetatif": {"nitrogen": 1.08, "phosphorus": 1.00, "potassium": 1.00},
    "pembungaan": {"nitrogen": 0.95, "phosphorus": 1.05, "potassium": 1.08},
    "pembuahan": {"nitrogen": 0.90, "phosphorus": 1.05, "potassium": 1.12},
    "pematangan": {"nitrogen": 0.85, "phosphorus": 1.00, "potassium": 1.05},
}

CROP_TERMS = {
    "padi": "padi sawah Oryza sativa tanaman padi pemupukan padi",
    "jagung": "jagung Zea mays pemupukan jagung",
    "cabai": "cabai Capsicum annuum Capsicum frutescens pemupukan cabai merah cabai rawit",
    "cabai_merah": "cabai merah Capsicum annuum pemupukan cabai merah",
    "cabai_rawit": "cabai rawit Capsicum frutescens pemupukan cabai rawit",
    "tomat": "tomat Solanum lycopersicum pemupukan tomat",
    "bawang": "bawang merah Allium cepa Allium ascalonicum pemupukan bawang",
    "bawang_merah": "bawang merah Allium cepa Allium ascalonicum pemupukan bawang merah",
    "kedelai": "kedelai Glycine max pemupukan kedelai",
    "kentang": "kentang Solanum tuberosum pemupukan kentang pembumbunan umbi",
    "terong": "terong terung Solanum melongena pemupukan terong",
    "timun": "timun mentimun ketimun Cucumis sativus pemupukan mentimun irigasi",
}

STAGE_TERMS = {
    "awal_tanam": "awal tanam persiapan lahan pemupukan dasar",
    "vegetatif": "fase vegetatif pertumbuhan daun batang anakan",
    "pembungaan": "fase pembungaan pembentukan bunga",
    "pembuahan": "fase pembuahan pembentukan buah bulir umbi polong",
    "pematangan": "fase pematangan menjelang panen",
}

ISSUE_TERMS = {
    ("phosphorus", "tinggi"): "fosfor tinggi pupuk P SP-36 TSP pemupukan fosfat berlebih",
    ("phosphorus", "sangat_tinggi"): "fosfor sangat tinggi hindari pupuk P SP-36 TSP fosfat berlebih",
    ("potassium", "tinggi"): "kalium tinggi pupuk K KCl berlebih keseimbangan hara",
    ("potassium", "sangat_tinggi"): "kalium sangat tinggi hindari KCl pemupukan K berlebih",
    ("nitrogen", "rendah"): "nitrogen rendah urea pemupukan N bertahap fase vegetatif bagan warna daun BWD takaran urea kg/ha",
    ("phosphorus", "rendah"): "fosfor rendah pupuk SP-36 rekomendasi status hara P takaran kg/ha",
    ("potassium", "rendah"): "kalium rendah pupuk KCl rekomendasi status hara K takaran kg/ha",
    ("nitrogen", "tinggi"): "nitrogen tinggi urea berlebih pertumbuhan vegetatif berlebihan",
    ("ph", "sangat_asam"): "pH tanah sangat asam pengapuran dolomit toksisitas aluminium",
    ("ph", "asam"): "pH tanah asam pengapuran dolomit ketersediaan hara",
    ("ph", "agak_basa"): "pH agak basa unsur mikro ketersediaan hara tanah basa",
    ("ph", "basa_kuat"): "pH tanah basa kuat unsur mikro ketersediaan hara",
    ("ec", "tinggi"): "EC tinggi salinitas garam terlarut drainase pencucian tanah",
    ("ec", "sangat_tinggi"): "EC sangat tinggi salinitas garam terlarut cek kualitas air drainase",
}


# Preferensi dokumen untuk jawaban praktis.
# Manual/SOP diprioritaskan untuk rekomendasi budidaya ke petani;
# paper tetap dipakai sebagai evidence pendukung, bukan konteks utama bila manual tersedia.
PRACTICAL_DOC_TYPE_WEIGHT = {
    "sop_manual": 0.18,
    "petunjuk_teknis": 0.17,
    "manual_book": 0.16,
    "modul_pelatihan": 0.13,
    "ebook_manual_resmi": 0.13,
    "paper_riset_asli": 0.06,
    "paper": 0.06,
    "jurnal": 0.05,
    "unknown": 0.00,
}

MANUAL_SOURCE_KEYWORDS = {
    "manual",
    "sop",
    "standard_operational_procedure",
    "petunjuk",
    "teknis",
    "juknis",
    "teknologi_budidaya",
    "budidaya",
    "gap",
    "pht",
    "modul",
    "buku",
    "ebook",
    "pedoman",
    "panduan",
}

RESEARCH_SOURCE_KEYWORDS = {
    "penelitian",
    "paper",
    "riset",
    "jurnal",
    "journal",
    "prosiding",
    "skripsi",
    "thesis",
    "tesis",
}

CROP_SOURCE_KEYWORDS = {
    "padi": {"padi", "oryza", "rice"},
    "jagung": {"jagung", "zea", "maize", "corn"},
    "cabai": {"cabai", "cabe", "capsicum", "chili", "chilli"},
    "cabai_merah": {"cabai_merah", "cabe_merah", "cabai-besar", "capsicum_annuum"},
    "cabai_rawit": {"cabai_rawit", "cabe_rawit", "capsicum_frutescens"},
    "tomat": {"tomat", "tomato", "lycopersicum"},
    "bawang": {"bawang", "onion", "allium"},
    "bawang_merah": {"bawang_merah", "shallot", "allium_ascalonicum", "allium_cepa"},
    "kedelai": {"kedelai", "soybean", "glycine"},
    "kentang": {"kentang", "potato", "tuberosum"},
    "terong": {"terong", "terung", "eggplant", "melongena"},
    "timun": {"timun", "mentimun", "ketimun", "cucumber", "cucumis"},
}

DEFAULT_RAG_CONFIDENCE_REFERENCE_SCORE = 0.65

SIGNIFICANT_STATUSES = {
    "rendah",
    "tinggi",
    "sangat_tinggi",
    "sangat_asam",
    "asam",
    "basa_kuat",
    "perlu_validasi",
}

DEFAULT_LLM_TIMEOUT_SECONDS = 20
DEFAULT_LLM_MIN_INTERVAL_SECONDS = 300


# ==========================================================
# Agronomic decision layer
# ==========================================================
# Layer ini sengaja deterministik. Tujuannya agar output tidak hanya berupa
# ringkasan LLM, tetapi benar-benar memuat diagnosis agronomi: faktor pembatas,
# arah intervensi, dan rencana monitoring. Nilai ambang tetap perlu dikalibrasi
# dengan vendor sensor 8-in-1 dan hasil uji tanah lokal.

AGRONOMIC_STATUS_SEVERITY: dict[str, int] = {
    "normal": 0,
    "optimal_awal": 0,
    "baik": 0,
    "cukup": 0,
    "sedang": 0,
    "cukup_rendah": 1,
    "cukup_lembap": 0,
    "agak_asam": 1,
    "agak_basa": 2,
    "rendah": 2,
    "asam": 2,
    "tinggi": 2,
    "sangat_asam": 3,
    "basa_kuat": 3,
    "sangat_tinggi": 3,
    "sangat_lembap": 2,
    "perlu_validasi": 3,
}

STAGE_AGRONOMIC_FOCUS: dict[str, dict[str, list[str]]] = {
    "awal_tanam": {
        "focus": ["validasi pH", "kesiapan lahan", "ketersediaan P awal", "bahan organik"],
        "avoid": ["pemupukan tinggi sebelum data tanah valid", "aplikasi pupuk saat tanah terlalu basah"],
    },
    "vegetatif": {
        "focus": ["pertumbuhan akar dan daun", "nitrogen bertahap", "kelembapan tanah stabil", "pH mendukung serapan hara"],
        "avoid": ["kelebihan nitrogen", "penambahan P/K saat sudah tinggi", "salinitas akibat pemupukan rapat"],
    },
    "pembungaan": {
        "focus": ["keseimbangan N-P-K", "dukungan K untuk pembungaan", "air stabil", "hindari stres salinitas"],
        "avoid": ["N berlebih yang mendorong vegetatif", "kekeringan atau genangan", "pemupukan tanpa cek EC"],
    },
    "pembuahan": {
        "focus": ["kalium proporsional", "air cukup", "serapan hara stabil", "hindari pH ekstrem"],
        "avoid": ["penambahan N berlebih", "K berlebih saat sensor sudah tinggi", "drainase buruk"],
    },
    "pematangan": {
        "focus": ["stabilitas kelembapan", "hindari pemupukan agresif", "monitor stres tanaman"],
        "avoid": ["pupuk N tinggi menjelang panen", "akumulasi garam", "intervensi korektif tanpa validasi"],
    },
}

PARAMETER_ACTION_DIRECTIONS: dict[str, dict[str, str]] = {
    "temperature": {
        "perlu_validasi": "ulang pembacaan suhu setelah sensor stabil; jangan jadikan suhu ekstrem sebagai dasar pemupukan",
        "rendah": "pantau ulang pada waktu berbeda karena aktivitas akar dan mikroba dapat melambat",
        "tinggi": "pastikan ketersediaan air dan kurangi stres panas",
        "sangat_tinggi": "validasi sensor dan mitigasi stres panas/air",
    },
    "humidity": {
        "rendah": "cek kebutuhan pengairan di zona akar dan ulang pembacaan soil moisture",
        "sangat_lembap": "cek genangan, struktur tanah, dan drainase sebelum pemupukan",
    },
    "ec": {
        "rendah": "korelasikan dengan NPK; jangan langsung menaikkan semua pupuk tanpa melihat unsur pembatas",
        "tinggi": "tunda pemupukan pekat, cek kualitas air, dan pantau drainase",
        "sangat_tinggi": "prioritaskan validasi EC, kualitas air, dan risiko salinitas sebelum rekomendasi pupuk",
    },
    "ph": {
        "sangat_asam": "evaluasi pengapuran/dolomit berbasis uji tanah dan target pH komoditas",
        "asam": "rencanakan koreksi pH bertahap agar serapan NPK lebih efektif",
        "agak_basa": "hindari perlakuan yang menaikkan pH; pantau potensi hambatan unsur mikro",
        "basa_kuat": "validasi pH dan susun koreksi berbasis rekomendasi lokal sebelum pemupukan lanjutan",
    },
    "nitrogen": {
        "rendah": "prioritaskan N bertahap sesuai fase dan gejala tanaman, bukan aplikasi sekaligus",
        "tinggi": "hindari tambahan N agar tanaman tidak terlalu vegetatif",
        "sangat_tinggi": "tahan pupuk N dan validasi dengan gejala lapang/riwayat pemupukan",
    },
    "phosphorus": {
        "rendah": "evaluasi P terutama pada awal tanam dan perakaran, dengan mempertimbangkan pH",
        "tinggi": "batasi pupuk P seperti SP-36/TSP sampai ada dasar kebutuhan baru",
        "sangat_tinggi": "hindari pupuk P sementara; validasi kemungkinan akumulasi P",
    },
    "potassium": {
        "rendah": "evaluasi K terutama pada pembungaan/pembuahan dan kondisi stres air",
        "tinggi": "batasi pupuk K/KCl dan jaga keseimbangan hara lain",
        "sangat_tinggi": "hindari tambahan K; validasi potensi antagonisme hara dan akumulasi garam",
    },
    "fertility": {
        "rendah": "evaluasi bahan organik, pH, EC, dan NPK secara terpadu",
        "sangat_tinggi": "pastikan tidak terjadi akumulasi hara/garam akibat pemupukan berlebih",
    },
}


def _agronomic_severity(status: Any) -> int:
    return AGRONOMIC_STATUS_SEVERITY.get(str(status or "").strip().lower(), 1)


def _agronomic_effect(parameter: str, item: Dict[str, Any], crop: str, growth_stage: str) -> str:
    status = str(item.get("status") or "").strip().lower()
    value = item.get("value")
    unit = item.get("unit") or ""
    prefix = f"{parameter}={value} {unit}".strip()

    effects = {
        ("ph", "asam"): f"{prefix}: pH asam dapat menghambat perkembangan akar dan efisiensi serapan hara pada {crop}.",
        ("ph", "sangat_asam"): f"{prefix}: pH sangat asam berisiko menekan ketersediaan hara dan meningkatkan toksisitas unsur tertentu.",
        ("ph", "agak_basa"): f"{prefix}: pH agak basa dapat menurunkan ketersediaan beberapa unsur mikro.",
        ("ph", "basa_kuat"): f"{prefix}: pH basa kuat berisiko mengganggu ketersediaan hara dan perlu validasi lapang.",
        ("ec", "tinggi"): f"{prefix}: EC tinggi menunjukkan akumulasi ion/garam terlarut yang dapat menekan serapan air dan hara.",
        ("ec", "sangat_tinggi"): f"{prefix}: EC sangat tinggi perlu diperlakukan sebagai risiko salinitas sampai terbukti sebaliknya.",
        ("humidity", "rendah"): f"{prefix}: kelembapan tanah rendah dapat menghambat serapan hara di zona akar.",
        ("humidity", "sangat_lembap"): f"{prefix}: kelembapan tanah sangat tinggi dapat memperbesar risiko drainase buruk dan gangguan akar.",
        ("nitrogen", "rendah"): f"{prefix}: N rendah dapat membatasi pertumbuhan vegetatif, terutama pada fase {growth_stage}.",
        ("nitrogen", "tinggi"): f"{prefix}: N tinggi dapat mendorong vegetatif berlebih dan menurunkan efisiensi pemupukan.",
        ("nitrogen", "sangat_tinggi"): f"{prefix}: N sangat tinggi perlu divalidasi karena berisiko menyebabkan ketidakseimbangan pertumbuhan.",
        ("phosphorus", "rendah"): f"{prefix}: P rendah dapat mengganggu perakaran dan energi pertumbuhan awal.",
        ("phosphorus", "tinggi"): f"{prefix}: P tinggi menunjukkan pupuk fosfat perlu dibatasi sampai ada dasar kebutuhan baru.",
        ("phosphorus", "sangat_tinggi"): f"{prefix}: P sangat tinggi mengarah pada risiko akumulasi fosfat dan pemborosan input.",
        ("potassium", "rendah"): f"{prefix}: K rendah dapat membatasi regulasi air dan pembentukan hasil pada fase generatif.",
        ("potassium", "tinggi"): f"{prefix}: K tinggi membuat tambahan K/KCl tidak disarankan tanpa validasi.",
        ("potassium", "sangat_tinggi"): f"{prefix}: K sangat tinggi dapat berkontribusi pada ketidakseimbangan hara dan salinitas.",
        ("fertility", "rendah"): f"{prefix}: indeks kesuburan rendah perlu dibaca bersama pH, EC, bahan organik, dan NPK.",
        ("fertility", "sangat_tinggi"): f"{prefix}: indeks kesuburan sangat tinggi perlu dicek agar tidak mencerminkan akumulasi hara/garam.",
        ("temperature", "perlu_validasi"): f"{prefix}: suhu tidak wajar untuk lahan tropis sehingga perlu validasi sensor sebelum tindakan agronomi.",
    }
    return effects.get((parameter, status), f"{prefix}: status {status or 'tidak diketahui'} perlu dibaca bersama komoditas, fase, dan kondisi lapang.")


def _action_direction(parameter: str, item: Dict[str, Any]) -> str:
    status = str(item.get("status") or "").strip().lower()
    return PARAMETER_ACTION_DIRECTIONS.get(parameter, {}).get(
        status,
        str(item.get("recommendation") or "Pantau ulang parameter ini bersama kondisi lapang."),
    )


def build_dose_policy(rag_request: Dict[str, Any]) -> Dict[str, Any]:
    """Kebijakan dosis yang jujur dan bergantung pada data yang benar-benar tersedia.

    Dosis ACUAN per hektar boleh dijabarkan bila tertulis di dokumen sumber.
    Dosis FINAL per petak tetap butuh data yang belum dikirim payload. Daftar
    kekurangan dihitung dari payload & .env, bukan teks tetap: sensor yang sudah
    dikalibrasi tidak lagi disebut sebagai kekurangan.
    """
    context = rag_request.get("crop_context") or {}
    validation = (rag_request.get("data_quality") or {}).get("validation_status") or {}
    missing: list[str] = []
    if not validation.get("sensor_validation_confirmed"):
        missing.append("konfirmasi kalibrasi sensor")
    if not validation.get("soil_test_confirmed"):
        missing.append("hasil uji tanah PUTS/laboratorium")
    if not context.get("area_m2"):
        missing.append("luas lahan")
    if not context.get("variety"):
        missing.append("varietas")
    if not context.get("planting_date"):
        missing.append("tanggal tanam/umur tanaman")
    basis_note = (
        "Status hara pada sistem ini berasal dari pembacaan sensor yang diklasifikasikan rule internal, "
        "sedangkan tabel dosis di dokumen umumnya disusun berdasarkan status hasil uji tanah (PUTS/lab); "
        "karena itu dosis dokumen dipakai sebagai acuan pendekatan."
    )
    if missing:
        text = (
            "Dosis acuan per hektar boleh disebut bila tertulis di dokumen sumber. "
            f"Dosis final per petak belum dapat ditetapkan karena belum tersedia: {', '.join(missing)}. "
            + basis_note
        )
    else:
        text = "Dosis acuan per hektar dari dokumen dapat dipakai bersama data lahan yang sudah lengkap. " + basis_note
    return {"text": text, "missing": missing, "basis_note": basis_note}


def _telemetry_unsupported_numbers(llm_obj: Dict[str, Any], selected_context: str, llm_question: str) -> list[str]:
    """Angka di jawaban telemetry yang tidak ada di dokumen konteks maupun prompt (sensor/rule engine)."""
    rag_answer = llm_obj.get("rag_answer") if isinstance(llm_obj.get("rag_answer"), dict) else {}
    claimed = " ".join(
        [str(rag_answer.get("human_readable_answer") or "")]
        + [str(item) for item in (rag_answer.get("reference_based_notes") or [])]
        + [str(item) for item in (llm_obj.get("recommendation_notes") or [])]
    )
    return _chat_unsupported_numeric_claims(claimed, f"{selected_context}\n{llm_question}")


def build_agronomic_diagnosis(rag_request: Dict[str, Any], rule_analysis: Dict[str, Any]) -> Dict[str, Any]:
    """Diagnosis deterministik agar sistem lebih fokus pada agronomi, bukan sekadar template RAG."""
    crop = rag_request.get("crop_context", {}).get("crop", "unknown")
    growth_stage = rag_request.get("crop_context", {}).get("growth_stage", "unknown")
    pa = rule_analysis.get("parameter_analysis", {})
    npk = rule_analysis.get("npk_analysis", {})
    stage_focus = STAGE_AGRONOMIC_FOCUS.get(growth_stage, {"focus": [], "avoid": []})

    limiting_factors: list[Dict[str, Any]] = []
    for parameter, item in pa.items():
        status = item.get("status")
        priority = item.get("priority", "low")
        severity = _agronomic_severity(status)
        if priority in {"medium", "high"} or severity >= 2:
            limiting_factors.append({
                "parameter": parameter,
                "value": item.get("value"),
                "unit": item.get("unit"),
                "status": status,
                "priority": priority,
                "severity_score": severity,
                "agronomic_effect": _agronomic_effect(parameter, item, crop, growth_stage),
                "action_direction": _action_direction(parameter, item),
            })

    limiting_factors.sort(
        key=lambda x: (PRIORITY_WEIGHT.get(str(x.get("priority")), 1), int(x.get("severity_score", 0))),
        reverse=True,
    )

    nutrient_direction: list[str] = []
    n_status = npk.get("nitrogen_status")
    p_status = npk.get("phosphorus_status")
    k_status = npk.get("potassium_status")
    high_status = {"tinggi", "sangat_tinggi"}

    if n_status == "rendah":
        nutrient_direction.append("N menjadi kandidat faktor pembatas; koreksi sebaiknya bertahap dan disesuaikan fase.")
    elif n_status in high_status:
        nutrient_direction.append("N sudah tinggi; hindari tambahan urea/pupuk N tanpa validasi gejala lapang.")

    if p_status == "rendah":
        nutrient_direction.append("P perlu dievaluasi bersama pH karena efektivitas P sangat dipengaruhi kemasaman tanah.")
    elif p_status in high_status:
        nutrient_direction.append("P sudah tinggi; batasi SP-36/TSP/pupuk fosfat sampai ada rekomendasi baru.")

    if k_status == "rendah":
        nutrient_direction.append("K perlu diprioritaskan terutama bila tanaman memasuki fase pembungaan/pembuahan.")
    elif k_status in high_status:
        nutrient_direction.append("K sudah tinggi; hindari tambahan KCl/pupuk K berlebih untuk mencegah ketidakseimbangan hara.")

    if not nutrient_direction:
        nutrient_direction.append("NPK relatif tidak menunjukkan faktor pembatas besar; fokus pada pemupukan berimbang dan monitoring berkala.")

    immediate_actions = [item["action_direction"] for item in limiting_factors[:4]]
    if not immediate_actions:
        immediate_actions = ["Lanjutkan monitoring sensor dan cocokkan dengan gejala tanaman sebelum pemupukan berikutnya."]

    monitoring_plan = [
        "Ulangi pembacaan pada titik yang sama setelah sensor stabil.",
        "Bandingkan hasil sensor dengan kondisi visual tanaman dan riwayat pemupukan terakhir.",
        "Gunakan uji tanah/lab atau rekomendasi penyuluh sebagai validasi sebelum dosis pupuk spesifik.",
    ]

    limiting_factor_text = (
        ", ".join(
            f"{item.get('parameter')}={item.get('status')}"
            for item in limiting_factors[:4]
        )
        if limiting_factors
        else "tidak ada faktor pembatas medium/high dari rule engine"
    )

    focus_text = ", ".join(stage_focus.get("focus", [])[:4]) or "monitoring hara dan kondisi tanah"
    diagnosis_summary = (
        f"Fokus agronomi {crop} fase {growth_stage}: {focus_text}. "
        f"Faktor pembatas utama: {limiting_factor_text}."
    )

    return {
        "diagnosis_summary": diagnosis_summary,
        "stage_focus": stage_focus.get("focus", []),
        "stage_avoid": stage_focus.get("avoid", []),
        "limiting_factors": limiting_factors,
        "nutrient_strategy": {
            "npk_balance_status": npk.get("balance_status"),
            "direction": nutrient_direction,
        },
        "immediate_actions": _unique_strings(immediate_actions),
        "monitoring_plan": monitoring_plan,
        "dose_policy": build_dose_policy(rag_request)["text"],
    }

# ==========================================================
# Basic utilities
# ==========================================================


def now_wib_iso() -> str:
    return datetime.now(WIB).isoformat(timespec="seconds")


def safe_json_loads(payload_bytes: bytes) -> Optional[Dict[str, Any]]:
    """Hanya menerima JSON object/dict."""
    try:
        obj = json.loads(payload_bytes.decode("utf-8", errors="strict"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def dumps_compact(obj: Dict[str, Any]) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def normalize_crop_name(value: Any, default: str | None = None) -> str:
    """Normalisasi nama komoditas dari UI/payload ke nama internal backend."""
    raw = str(value or default or "").strip().lower()
    raw = raw.replace("-", "_").replace(" ", "_")
    raw = re.sub(r"_+", "_", raw).strip("_")
    return CROP_ALIASES.get(raw, raw)


def normalize_growth_stage(value: Any, default: str | None = None) -> str:
    """Normalisasi fase tanam dari label UI/payload ke nama internal backend."""
    raw = str(value or default or "").strip().lower()
    raw = raw.replace("-", "_").replace(" ", "_")
    raw = re.sub(r"_+", "_", raw).strip("_")
    return GROWTH_STAGE_ALIASES.get(raw, raw)


def normalize_humidity_type(payload: Dict[str, Any] | None = None, default: str = "soil") -> str:
    """Compatibility helper.

    Untuk sistem ini field `humidity` dari sensor 8-in-1 sudah dipastikan sebagai
    soil moisture / kelembapan tanah. Fungsi ini tetap dipertahankan agar kode lama
    yang memanggilnya tidak error, tetapi hasilnya selalu `soil`.
    Nilai ini hanya dipakai internal dan tidak ditampilkan di JSON response.
    """
    return "soil"


def _first_value(payload: Dict[str, Any], aliases: tuple[str, ...], default: Any = None) -> Any:
    for alias in aliases:
        if alias in payload:
            return payload.get(alias)
    return default


def _has_any_alias(payload: Dict[str, Any], canonical_key: str) -> bool:
    return any(alias in payload for alias in FIELD_ALIASES[canonical_key])


def _is_finite_number(value: float) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _to_float_alias(payload: Dict[str, Any], canonical_key: str) -> float:
    aliases = FIELD_ALIASES[canonical_key]
    for alias in aliases:
        if alias in payload:
            try:
                value = float(payload[alias])
            except Exception as exc:
                raise ValueError(
                    f"Field {alias} untuk {canonical_key} harus berupa angka. "
                    f"Nilai diterima: {payload.get(alias)!r}"
                ) from exc
            if not _is_finite_number(value):
                raise ValueError(f"Field {alias} untuk {canonical_key} harus angka finite, bukan NaN/inf.")
            return value
    raise ValueError(f"Field wajib tidak ada: {'/'.join(aliases)}")


def _to_optional_float_alias(payload: Dict[str, Any], canonical_key: str) -> float | None:
    aliases = FIELD_ALIASES[canonical_key]
    value = _first_value(payload, aliases, default=None)
    if value is None or value == "":
        return None
    try:
        converted = float(value)
    except Exception as exc:
        raise ValueError(
            f"Field {'/'.join(aliases)} untuk {canonical_key} harus berupa angka atau null. "
            f"Nilai diterima: {value!r}"
        ) from exc
    if not _is_finite_number(converted):
        raise ValueError(f"Field {'/'.join(aliases)} untuk {canonical_key} harus angka finite, bukan NaN/inf.")
    return converted


def _setting_value(name: str, default: Any) -> Any:
    return getattr(settings, name, default)


def _is_timeout_exception(error: BaseException) -> bool:
    if isinstance(error, (asyncio.TimeoutError, TimeoutError)):
        return True
    error_name = error.__class__.__name__.lower()
    error_text = str(error).lower()
    return "timeout" in error_name or "timeout" in error_text or "timed out" in error_text


# ==========================================================
# Telemetry validation and normalization
# ==========================================================


def validate_telemetry(payload: Dict[str, Any]) -> list[str]:
    """Validasi payload dan nilai dasar sensor.

    Perubahan utama:
    - required field dicek berdasarkan canonical field + alias pendek/panjang;
    - nilai tidak fisik ditolak dengan ValueError;
    - nilai mencurigakan tetapi masih mungkin diberi warning;
    - crop/growth_stage tetap fleksibel tetapi diberi warning bila di luar dropdown.
    """
    warnings: list[str] = []

    missing = [
        field
        for field in REQUIRED_CANONICAL_SENSOR_FIELDS
        if not _has_any_alias(payload, field)
    ]
    if "crop" not in payload and "tanaman" not in payload:
        missing.append("crop")
    if "growth_stage" not in payload and "fase" not in payload:
        missing.append("growth_stage")

    if missing:
        raise ValueError(f"Field telemetry belum lengkap: {', '.join(missing)}")

    lat = _to_optional_float_alias(payload, "latitude")
    lon = _to_optional_float_alias(payload, "longitude")
    if lat is None or lon is None:
        warnings.append("Latitude/longitude belum tersedia. Analisis tetap diproses tanpa konteks lokasi presisi.")
    else:
        if not (-90 <= lat <= 90):
            raise ValueError("lat/latitude tidak valid. Rentang valid -90 sampai 90.")
        if not (-180 <= lon <= 180):
            raise ValueError("lon/longitude tidak valid. Rentang valid -180 sampai 180.")

    temperature = _to_float_alias(payload, "temperature")
    if not (-20 <= temperature <= 70):
        raise ValueError("Nilai suhu tidak valid untuk sensor lapang. Rentang diterima -20 sampai 70 C.")
    if temperature < 10 or temperature > 45:
        warnings.append("Nilai suhu sangat tidak umum untuk lahan tropis. Cek stabilitas dan kalibrasi sensor suhu.")

    humidity = _to_float_alias(payload, "humidity")
    if not (0 <= humidity <= 100):
        raise ValueError("Nilai humidity tidak valid. Rentang valid 0 sampai 100%.")
    if humidity in {0.0, 100.0}:
        warnings.append(
            "Kelembapan berada tepat di batas sensor (0%/100%). "
            "Stabilkan probe dan ulangi pembacaan sebelum keputusan lapang."
        )

    ph = _to_float_alias(payload, "ph")
    if not (0 < ph <= 14):
        raise ValueError(
            "SENSOR_DATA_INVALID: pH harus lebih besar dari 0. "
            "Nilai 0 biasanya menunjukkan probe belum membaca atau data sensor tidak valid."
        )
    if ph < 2.5 or ph > 10.5:
        warnings.append(
            "Nilai pH sangat ekstrem untuk pembacaan tanah lapang. "
            "Ulangi pengukuran dan cek kalibrasi probe."
        )

    ec = _to_float_alias(payload, "ec")
    if ec < 0:
        raise ValueError("Nilai EC tidak valid karena negatif.")
    if ec > 20000:
        warnings.append("Nilai EC sangat tinggi. Cek satuan sensor, kualitas probe, dan kalibrasi.")

    nutrient_values: Dict[str, float] = {}
    for field in ["nitrogen", "phosphorus", "potassium", "fertility"]:
        value = _to_float_alias(payload, field)
        nutrient_values[field] = value
        if value < 0:
            raise ValueError(f"Nilai {field} tidak valid karena negatif.")
        if field != "fertility" and value > 5000:
            warnings.append(f"Nilai {field} sangat tinggi. Cek satuan sensor dan kalibrasi NPK.")
        if field == "fertility" and value > 5000:
            warnings.append("Nilai fertility sangat tinggi. Cek skala index dari vendor sensor.")

    conductivity_and_nutrients = {
        "ec": ec,
        **nutrient_values,
    }
    zero_parameters = [
        field
        for field, value in conductivity_and_nutrients.items()
        if math.isclose(value, 0.0, abs_tol=1e-9)
    ]
    if len(zero_parameters) == len(conductivity_and_nutrients):
        raise ValueError(
            "SENSOR_DATA_INVALID: EC, N, P, K, dan fertility semuanya bernilai 0. "
            "Stabilkan probe, cek koneksi sensor, lalu kirim telemetry baru."
        )
    if len(zero_parameters) >= 3:
        warnings.append(
            "Beberapa parameter sensor bernilai 0 "
            f"({', '.join(zero_parameters)}). Ulangi pembacaan untuk memastikan probe sudah stabil."
        )

    crop = normalize_crop_name(payload.get("crop") or payload.get("tanaman"))
    growth_stage = normalize_growth_stage(payload.get("growth_stage") or payload.get("fase"))

    if not crop:
        raise ValueError("Field wajib tidak ada: crop")
    if not growth_stage:
        raise ValueError("Field wajib tidak ada: growth_stage")

    if crop not in ALLOWED_CROPS:
        warnings.append(
            f"Nilai crop={crop!r} belum ada di daftar dropdown resmi. "
            f"Gunakan salah satu: {', '.join(sorted(ALLOWED_CROPS))}."
        )
    if growth_stage not in ALLOWED_GROWTH_STAGES:
        warnings.append(
            f"Nilai growth_stage={growth_stage!r} belum ada di daftar fase resmi. "
            f"Gunakan salah satu: {', '.join(sorted(ALLOWED_GROWTH_STAGES))}."
        )


    payload_device_id = _first_value(payload, FIELD_ALIASES["device_id"])
    if payload_device_id in (None, ""):
        warnings.append("Field id kosong/tidak ada. Device ID diambil dari topic MQTT.")

    if payload.get("is_calibrated", True) is False:
        warnings.append("Sensor ditandai belum terkalibrasi. Rekomendasi perlu dianggap sebagai indikasi awal.")

    return warnings


def normalize_sensor_payload(payload: Dict[str, Any], topic_device_id: str) -> Dict[str, Any]:
    """Normalisasi payload ringkas device menjadi snapshot sensor standar."""
    payload_device_id = _first_value(payload, FIELD_ALIASES["device_id"])
    device_id = str(payload_device_id or topic_device_id).strip() or topic_device_id

    # Topic device_id tetap sumber utama agar routing MQTT aman.
    if payload_device_id and str(payload_device_id) != topic_device_id:
        logger.warning(
            "device_id payload berbeda dengan topic. payload=%s topic=%s. Menggunakan topic.",
            payload_device_id,
            topic_device_id,
        )
        device_id = topic_device_id

    return {
        "device_id": device_id,
        "temperature": _to_float_alias(payload, "temperature"),
        "humidity": _to_float_alias(payload, "humidity"),
        "ec": _to_float_alias(payload, "ec"),
        "ph": _to_float_alias(payload, "ph"),
        "nitrogen": _to_float_alias(payload, "nitrogen"),
        "phosphorus": _to_float_alias(payload, "phosphorus"),
        "potassium": _to_float_alias(payload, "potassium"),
        "fertility": _to_float_alias(payload, "fertility"),
        "latitude": _to_optional_float_alias(payload, "latitude"),
        "longitude": _to_optional_float_alias(payload, "longitude"),
    }


# ==========================================================
# Rule resolver per crop/stage
# ==========================================================


def _deep_merge_rule(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = json.loads(json.dumps(base))
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key].update(value)
        else:
            merged[key] = value
    return merged


def resolve_crop_stage_rule(crop: str, growth_stage: str) -> dict[str, Any]:
    crop_rule = CROP_STAGE_RULES.get(crop, {})
    rule = _deep_merge_rule(GLOBAL_RULE_DEFAULTS, crop_rule)

    multipliers = STAGE_NUTRIENT_MULTIPLIERS.get(growth_stage, {})
    for nutrient in ["nitrogen", "phosphorus", "potassium"]:
        multiplier = float(multipliers.get(nutrient, 1.0))
        if nutrient in rule and isinstance(rule[nutrient], dict):
            rule[nutrient] = {
                key: round(float(value) * multiplier, 2)
                for key, value in rule[nutrient].items()
            }
    return rule


# ==========================================================
# Rule engine agronomi
# ==========================================================


def _analysis_item(
    value: float,
    unit: str,
    status: str,
    interpretation: str,
    recommendation: str,
    priority: str = "low",
) -> Dict[str, Any]:
    return {
        "value": value,
        "unit": unit,
        "status": status,
        "priority": priority,
        "interpretation": interpretation,
        "recommendation": recommendation,
    }


def classify_temperature(value: float, crop: str | None = None, growth_stage: str | None = None) -> Dict[str, Any]:
    if value < 15:
        return _analysis_item(
            value,
            "C",
            "perlu_validasi",
            "Nilai suhu sangat rendah untuk kondisi lahan tropis umum; ada kemungkinan sensor belum stabil, titik ukur terlalu dingin, atau kalibrasi perlu dicek.",
            "Ulangi pembacaan setelah sensor stabil dan cek kalibrasi sensor suhu.",
            "high",
        )
    if value < 20:
        return _analysis_item(value, "C", "rendah", "Suhu relatif rendah sehingga aktivitas mikroba dan pertumbuhan tanaman dapat melambat.", "Pantau ulang pada waktu berbeda dan sesuaikan dengan kondisi lokasi.", "medium")
    if value <= 35:
        return _analysis_item(value, "C", "normal", "Suhu berada pada rentang umum yang masih mendukung pertumbuhan banyak tanaman tropis.", "Pertahankan pemantauan berkala.", "low")
    if value <= 40:
        return _analysis_item(value, "C", "tinggi", "Suhu cukup tinggi dan dapat meningkatkan stres tanaman serta penguapan.", "Perhatikan ketersediaan air dan lakukan pemantauan lebih sering.", "medium")
    return _analysis_item(value, "C", "sangat_tinggi", "Suhu sangat tinggi dan berisiko menyebabkan stres tanaman.", "Cek ulang sensor dan lakukan tindakan mitigasi panas/air bila kondisi lapangan sesuai.", "high")


def classify_humidity(
    value: float,
    humidity_type: str = "soil",
    crop: str | None = None,
    growth_stage: str | None = None,
) -> Dict[str, Any]:
    """Klasifikasi humidity sebagai soil moisture / kelembapan tanah.

    Parameter `humidity_type` dipertahankan untuk backward compatibility, tetapi
    sistem sekarang menganggap humidity selalu berasal dari sensor kelembapan tanah.
    """
    if value < 30:
        return _analysis_item(
            value,
            "%",
            "rendah",
            "Kelembapan tanah rendah sehingga ketersediaan air di sekitar perakaran perlu diperhatikan.",
            "Cek kondisi tanah di sekitar titik sensor dan pertimbangkan kebutuhan pengairan sesuai kondisi lapang.",
            "medium",
        )
    if value < 60:
        return _analysis_item(
            value,
            "%",
            "sedang",
            "Kelembapan tanah berada pada tingkat sedang.",
            "Pertahankan pemantauan berkala dan sesuaikan pengairan dengan kondisi tanaman.",
            "low",
        )
    if value <= 80:
        return _analysis_item(
            value,
            "%",
            "cukup_lembap",
            "Kelembapan tanah cukup lembap dan umumnya masih aman untuk banyak kondisi budidaya.",
            "Pantau agar tanah tidak terlalu basah, terutama pada tanaman rentan penyakit akar atau kondisi drainase buruk.",
            "low",
        )
    if crop == "padi" and growth_stage in {"awal_tanam", "vegetatif"} and value < 95:
        return _analysis_item(
            value,
            "%",
            "cukup_lembap",
            "Kelembapan tanah tinggi masih dapat sesuai untuk padi fase awal/vegetatif, tergantung sistem sawah dan tinggi genangan.",
            "Konfirmasi kondisi petakan dan tinggi genangan; lakukan perbaikan drainase hanya bila ada genangan yang tidak terkendali atau gangguan akar.",
            "low",
        )
    return _analysis_item(
        value,
        "%",
        "sangat_lembap",
        "Kelembapan tanah sangat tinggi sehingga kondisi genangan, drainase, dan risiko penyakit terkait kelembapan perlu diperhatikan.",
        "Cek kondisi tanah, genangan, dan drainase di sekitar titik sensor; pantau gejala penyakit atau pertumbuhan yang tidak normal.",
        "medium",
    )


def classify_ec(value: float, rule: dict[str, Any]) -> Dict[str, Any]:
    thresholds = rule.get("ec", GLOBAL_RULE_DEFAULTS["ec"])
    if value < thresholds["very_low"]:
        return _analysis_item(value, "uS/cm", "rendah", "EC rendah mengindikasikan ion/nutrisi terlarut relatif rendah.", "Korelasikan dengan status NPK dan kondisi tanaman sebelum pemupukan.", "medium")
    if value < thresholds["low"]:
        return _analysis_item(value, "uS/cm", "cukup_rendah", "EC cukup rendah sampai sedang; risiko salinitas umumnya rendah.", "Pantau bersama pH dan NPK.", "low")
    if value < thresholds["medium"]:
        return _analysis_item(value, "uS/cm", "sedang", "EC berada pada tingkat sedang; kandungan ion terlarut terdeteksi cukup.", "Pantau agar tidak meningkat berlebihan setelah pemupukan.", "low")
    if value < thresholds["high"]:
        return _analysis_item(value, "uS/cm", "tinggi", "EC tinggi dapat mengindikasikan konsentrasi garam/nutrisi terlarut yang perlu diawasi.", "Hindari pemupukan berlebihan dan cek kondisi air/drainase.", "medium")
    return _analysis_item(value, "uS/cm", "sangat_tinggi", "EC sangat tinggi dan berpotensi menekan serapan air/hara pada tanaman sensitif.", "Cek ulang sensor, kualitas air, dan lakukan evaluasi salinitas.", "high")


def classify_ph(value: float, crop: str, growth_stage: str, rule: dict[str, Any]) -> Dict[str, Any]:
    optimal_low, optimal_high = rule.get("ph_optimal", GLOBAL_RULE_DEFAULTS["ph_optimal"])

    if value < 4.5:
        return _analysis_item(value, "pH", "sangat_asam", "Tanah sangat asam; ketersediaan hara dan toksisitas unsur tertentu dapat menjadi masalah.", "Perlu evaluasi pengapuran dan validasi ulang pH.", "high")
    if value < optimal_low - 0.5:
        return _analysis_item(value, "pH", "asam", f"pH berada di bawah rentang awal yang ditargetkan untuk {crop} fase {growth_stage}.", "Pertimbangkan perbaikan pH sesuai komoditas, fase tanaman, dan rekomendasi lokal.", "medium")
    if value < optimal_low:
        return _analysis_item(value, "pH", "agak_asam", f"pH sedikit di bawah rentang target awal {optimal_low}-{optimal_high} untuk {crop}.", "Pantau pH berkala dan sesuaikan dengan kebutuhan tanaman.", "low")
    if value <= optimal_high:
        return _analysis_item(value, "pH", "optimal_awal", f"pH berada dalam rentang target awal {optimal_low}-{optimal_high} untuk {crop} berdasarkan rule internal.", "Pertahankan pemantauan berkala.", "low")
    if value <= optimal_high + 0.8:
        return _analysis_item(value, "pH", "agak_basa", f"pH berada di atas rentang target awal {optimal_low}-{optimal_high} untuk {crop}.", "Hindari perlakuan yang semakin menaikkan pH. Sesuaikan pemupukan dengan komoditas dan hasil uji tanah.", "medium")
    return _analysis_item(value, "pH", "basa_kuat", "pH sangat basa dan dapat mengganggu ketersediaan beberapa hara.", "Cek ulang sensor dan lakukan strategi koreksi pH berbasis rekomendasi lokal.", "high")


def _nutrient_threshold_tolerance_percent() -> float:
    try:
        value = float(_setting_value("nutrient_threshold_tolerance_percent", 5.0))
    except Exception:
        value = 5.0
    return max(0.0, min(value, 25.0))


def _with_nutrient_classification_context(
    item: Dict[str, Any],
    *,
    nutrient: str,
    thresholds: dict[str, float],
    tolerance_percent: float,
    borderline_between: str | None = None,
    boundary_value: float | None = None,
) -> Dict[str, Any]:
    item.update({
        "classification_basis": "rule_internal_with_sensor_tolerance",
        "nutrient": nutrient,
        "threshold_low": thresholds["low"],
        "threshold_adequate": thresholds["adequate"],
        "threshold_high": thresholds["high"],
        "threshold_tolerance_percent": tolerance_percent,
        "borderline": bool(borderline_between),
        "borderline_between": borderline_between,
        "boundary_value": boundary_value,
    })
    return item


def _classify_nutrient(value: float, unit: str, nutrient: str, thresholds: dict[str, float], interpretation_name: str, low_reco: str, high_reco: str) -> Dict[str, Any]:
    low = float(thresholds["low"])
    adequate = float(thresholds["adequate"])
    high = float(thresholds["high"])
    if not (0 <= low < adequate < high):
        raise ValueError(f"Threshold {nutrient} harus berurutan: low < adequate < high.")

    tolerance_percent = _nutrient_threshold_tolerance_percent()
    tolerance_ratio = tolerance_percent / 100.0
    low_cutoff = low * (1.0 - tolerance_ratio)
    adequate_cutoff = adequate * (1.0 + tolerance_ratio)
    high_cutoff = high * (1.0 + tolerance_ratio)

    if value < low_cutoff:
        item = _analysis_item(
            value,
            unit,
            "rendah",
            f"{interpretation_name} relatif rendah berdasarkan rule internal dengan toleransi sensor {tolerance_percent:g}%.",
            low_reco,
            "medium",
        )
        return _with_nutrient_classification_context(
            item,
            nutrient=nutrient,
            thresholds=thresholds,
            tolerance_percent=tolerance_percent,
        )

    if value <= adequate_cutoff:
        borderline_between: str | None = None
        boundary_value: float | None = None
        if value < low:
            borderline_between = "rendah_cukup"
            boundary_value = low
        elif value >= adequate:
            borderline_between = "cukup_tinggi"
            boundary_value = adequate

        if borderline_between:
            interpretation = (
                f"{interpretation_name} berada di zona toleransi {tolerance_percent:g}% sekitar batas "
                f"{borderline_between.replace('_', '-')} {boundary_value:g} {unit} menurut rule internal; "
                "status dipertahankan cukup sampai pembacaan ulang."
            )
            recommendation = (
                "Ulangi pembacaan pada titik yang sama sebelum mengubah pemupukan dan hindari aplikasi berlebihan."
            )
        else:
            interpretation = f"{interpretation_name} berada pada kisaran cukup berdasarkan rule internal."
            recommendation = "Pertahankan pemantauan dan hindari pemupukan berlebihan."

        item = _analysis_item(value, unit, "cukup", interpretation, recommendation, "low")
        return _with_nutrient_classification_context(
            item,
            nutrient=nutrient,
            thresholds=thresholds,
            tolerance_percent=tolerance_percent,
            borderline_between=borderline_between,
            boundary_value=boundary_value,
        )

    if value <= high_cutoff:
        borderline_between = "tinggi_sangat_tinggi" if value >= high else None
        if borderline_between:
            interpretation = (
                f"{interpretation_name} berada di zona toleransi {tolerance_percent:g}% sekitar batas "
                f"tinggi-sangat tinggi {high:g} {unit} menurut rule internal; status dipertahankan tinggi "
                "sampai pembacaan ulang."
            )
        else:
            interpretation = f"{interpretation_name} relatif tinggi berdasarkan rule internal."
        item = _analysis_item(value, unit, "tinggi", interpretation, high_reco, "medium")
        return _with_nutrient_classification_context(
            item,
            nutrient=nutrient,
            thresholds=thresholds,
            tolerance_percent=tolerance_percent,
            borderline_between=borderline_between,
            boundary_value=high if borderline_between else None,
        )

    item = _analysis_item(
        value,
        unit,
        "sangat_tinggi",
        f"{interpretation_name} sangat tinggi berdasarkan rule internal dengan toleransi sensor {tolerance_percent:g}%.",
        high_reco,
        "high",
    )
    return _with_nutrient_classification_context(
        item,
        nutrient=nutrient,
        thresholds=thresholds,
        tolerance_percent=tolerance_percent,
    )


def classify_nitrogen(value: float, rule: dict[str, Any]) -> Dict[str, Any]:
    return _classify_nutrient(
        value,
        "mg/kg",
        "nitrogen",
        rule.get("nitrogen", GLOBAL_RULE_DEFAULTS["nitrogen"]),
        "Nitrogen",
        "Pertimbangkan pemupukan N bertahap sesuai fase tanaman dan rekomendasi dokumen.",
        "Kurangi risiko kelebihan N, terutama jika tanaman terlalu vegetatif. Hindari tambahan N tanpa dasar kebutuhan tanaman.",
    )


def classify_phosphorus(value: float, rule: dict[str, Any]) -> Dict[str, Any]:
    return _classify_nutrient(
        value,
        "mg/kg",
        "phosphorus",
        rule.get("phosphorus", GLOBAL_RULE_DEFAULTS["phosphorus"]),
        "Fosfor",
        "Pertimbangkan sumber P sesuai fase tanaman dan kondisi pH.",
        "Batasi atau hindari penambahan pupuk P kecuali ada rekomendasi spesifik dari uji tanah/lapang.",
    )


def classify_potassium(value: float, rule: dict[str, Any]) -> Dict[str, Any]:
    return _classify_nutrient(
        value,
        "mg/kg",
        "potassium",
        rule.get("potassium", GLOBAL_RULE_DEFAULTS["potassium"]),
        "Kalium",
        "Pertimbangkan pupuk K sesuai komoditas dan fase generatif.",
        "Jangan menambah K berlebihan tanpa indikasi kebutuhan tanaman.",
    )


def classify_fertility(value: float, rule: dict[str, Any]) -> Dict[str, Any]:
    thresholds = rule.get("fertility", GLOBAL_RULE_DEFAULTS["fertility"])
    if value < thresholds["low"]:
        return _analysis_item(value, "index", "rendah", "Indeks kesuburan rendah berdasarkan skala awal sistem.", "Perlu evaluasi bahan organik, pH, EC, dan NPK secara terpadu.", "high")
    if value < thresholds["medium"]:
        return _analysis_item(value, "index", "sedang", "Indeks kesuburan sedang berdasarkan skala awal sistem.", "Lakukan pemupukan berimbang dan pemantauan berkala.", "medium")
    if value < thresholds["good"]:
        return _analysis_item(value, "index", "baik", "Indeks kesuburan berada pada kategori baik berdasarkan skala awal sistem.", "Pertahankan pengelolaan tanah dan hindari pemupukan berlebihan.", "low")
    return _analysis_item(value, "index", "sangat_tinggi", "Indeks kesuburan sangat tinggi berdasarkan skala awal sistem.", "Pastikan tidak terjadi akumulasi garam/hara berlebih.", "medium")


def build_parameter_analysis(sensor: Dict[str, Any], crop: str, growth_stage: str, humidity_type: str = "unknown") -> Dict[str, Dict[str, Any]]:
    rule = resolve_crop_stage_rule(crop, growth_stage)
    return {
        "temperature": classify_temperature(sensor["temperature"], crop, growth_stage),
        "humidity": classify_humidity(
            sensor["humidity"],
            humidity_type=humidity_type,
            crop=crop,
            growth_stage=growth_stage,
        ),
        "ec": classify_ec(sensor["ec"], rule),
        "ph": classify_ph(sensor["ph"], crop, growth_stage, rule),
        "nitrogen": classify_nitrogen(sensor["nitrogen"], rule),
        "phosphorus": classify_phosphorus(sensor["phosphorus"], rule),
        "potassium": classify_potassium(sensor["potassium"], rule),
        "fertility": classify_fertility(sensor["fertility"], rule),
    }


def _max_priority(items: list[Dict[str, Any]]) -> str:
    if not items:
        return "low"
    return max((item.get("priority", "low") for item in items), key=lambda p: PRIORITY_WEIGHT.get(p, 1))


def build_npk_analysis(parameter_analysis: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    n = parameter_analysis["nitrogen"]
    p = parameter_analysis["phosphorus"]
    k = parameter_analysis["potassium"]

    statuses = [n["status"], p["status"], k["status"]]
    high_statuses = {"tinggi", "sangat_tinggi"}

    if any(s in high_statuses for s in statuses) and any(s == "rendah" for s in statuses):
        balance_status = "tidak_seimbang"
    elif any(s in high_statuses for s in statuses):
        balance_status = "cenderung_tinggi"
    elif any(s == "rendah" for s in statuses):
        balance_status = "cenderung_rendah"
    else:
        balance_status = "relatif_seimbang"

    recommendations = []
    if n["status"] == "rendah":
        recommendations.append("prioritaskan pemenuhan nitrogen secara bertahap")
    if n["status"] in high_statuses:
        recommendations.append("hindari tambahan nitrogen tanpa dasar kebutuhan tanaman")
    if p["status"] in high_statuses:
        recommendations.append("batasi penambahan pupuk fosfor")
    if k["status"] in high_statuses:
        recommendations.append("batasi penambahan pupuk kalium")
    if not recommendations:
        recommendations.append("gunakan pemupukan berimbang sesuai komoditas dan fase tanaman")

    return {
        "summary": f"Status N={n['status']}, P={p['status']}, K={k['status']} dengan keseimbangan {balance_status}.",
        "nitrogen_status": n["status"],
        "phosphorus_status": p["status"],
        "potassium_status": k["status"],
        "balance_status": balance_status,
        "interpretation": "Klasifikasi NPK dibuat oleh rule engine agar tidak bergantung pada tebakan LLM.",
        "recommendation": "; ".join(recommendations) + ".",
    }


def build_soil_condition(parameter_analysis: Dict[str, Dict[str, Any]], warnings: list[str]) -> Dict[str, Any]:
    priority_items = [item for item in parameter_analysis.values() if item.get("priority") in {"medium", "high"}]
    priority_level = _max_priority(priority_items)

    if priority_level == "high":
        overall_status = "perlu_validasi"
    elif priority_level == "medium":
        overall_status = "perlu_perhatian"
    else:
        overall_status = "baik"

    issue_labels = []
    for key, item in parameter_analysis.items():
        if item.get("priority") in {"medium", "high"}:
            issue_labels.append(f"{key}: {item.get('status')}")

    main_issue = ", ".join(issue_labels[:4]) if issue_labels else "Tidak ada isu utama dari rule awal."
    short_summary = (
        f"Analisis rule engine menunjukkan status keseluruhan {overall_status}. "
        f"Isu utama: {main_issue}."
    )
    if warnings:
        short_summary += f" Catatan kualitas data: {'; '.join(warnings[:2])}."

    return {
        "overall_status": overall_status,
        "priority_level": priority_level,
        "main_issue": main_issue,
        "short_summary": short_summary,
    }


def build_recommendation(
    parameter_analysis: Dict[str, Dict[str, Any]],
    npk_analysis: Dict[str, Any],
    crop: str,
    growth_stage: str,
    humidity_type: str = "unknown",
) -> Dict[str, Any]:
    actions: list[Dict[str, str]] = []

    temp_status = parameter_analysis["temperature"]["status"]
    if temp_status == "perlu_validasi":
        actions.append({
            "action": "Validasi ulang sensor suhu",
            "reason": "Suhu terbaca sangat rendah sehingga dapat membuat rekomendasi agronomi bias.",
        })

    if parameter_analysis["ph"]["status"] in {"agak_basa", "basa_kuat"}:
        actions.append({
            "action": "Perhatikan pengelolaan pH tanah",
            "reason": "pH cenderung basa dapat memengaruhi ketersediaan beberapa unsur hara.",
        })
    elif parameter_analysis["ph"]["status"] in {"asam", "sangat_asam"}:
        actions.append({
            "action": "Evaluasi perbaikan pH tanah",
            "reason": "pH asam dapat memengaruhi ketersediaan hara dan perkembangan akar.",
        })

    if parameter_analysis["ec"]["status"] in {"tinggi", "sangat_tinggi"}:
        actions.append({
            "action": "Pantau EC dan hindari pemupukan berlebihan",
            "reason": "EC tinggi dapat menunjukkan akumulasi ion/garam terlarut.",
        })

    humidity_status = parameter_analysis["humidity"]["status"]
    if humidity_status in {"rendah", "sangat_lembap"}:
        actions.append({
            "action": "Cek kelembapan tanah dan drainase",
            "reason": (
                f"Soil moisture terbaca {humidity_status}. Cek kondisi tanah, genangan, drainase, "
                "dan kebutuhan pengairan di sekitar titik sensor sebelum tindakan lapang."
            ),
        })

    if parameter_analysis["nitrogen"]["status"] == "rendah":
        actions.append({
            "action": "Evaluasi kebutuhan nitrogen bertahap",
            "reason": "Nitrogen rendah dapat membatasi pertumbuhan vegetatif.",
        })
    elif parameter_analysis["nitrogen"]["status"] in {"tinggi", "sangat_tinggi"}:
        actions.append({
            "action": "Hindari tambahan nitrogen berlebihan",
            "reason": "Nitrogen tinggi dapat mendorong pertumbuhan vegetatif berlebihan dan ketidakseimbangan hara.",
        })

    if parameter_analysis["phosphorus"]["status"] in {"tinggi", "sangat_tinggi"}:
        actions.append({
            "action": "Batasi pupuk fosfor",
            "reason": "Fosfor sudah terbaca tinggi berdasarkan rule awal sensor.",
        })

    if parameter_analysis["potassium"]["status"] in {"tinggi", "sangat_tinggi"}:
        actions.append({
            "action": "Batasi pupuk kalium",
            "reason": "Kalium sudah terbaca tinggi berdasarkan rule awal sensor.",
        })

    if not actions:
        actions.append({
            "action": "Lakukan pemantauan berkala",
            "reason": "Tidak ada isu kritis dari rule awal, tetapi rekomendasi akhir tetap perlu mengikuti fase tanaman dan dokumen budidaya.",
        })

    priority = _max_priority([item for item in parameter_analysis.values()])
    main_recommendation = (
        f"Untuk tanaman {crop} fase {growth_stage}, gunakan hasil rule engine sebagai dasar awal: "
        f"{npk_analysis['recommendation']} Rekomendasi dosis spesifik sebaiknya diberikan hanya jika satuan sensor, luas lahan, varietas, umur tanaman, dan fase tanaman sudah terkonfirmasi."
    )

    return {
        "main_recommendation": main_recommendation,
        "priority": priority,
        "actions": actions,
    }


def build_risk_assessment(parameter_analysis: Dict[str, Dict[str, Any]], humidity_type: str = "unknown") -> Dict[str, Any]:
    risks: list[Dict[str, str]] = []

    if parameter_analysis["temperature"]["status"] == "perlu_validasi":
        risks.append({
            "risk": "Data suhu tidak wajar",
            "impact": "Rekomendasi dapat bias jika sensor belum stabil atau salah kalibrasi.",
        })
    if parameter_analysis["ph"]["status"] in {"agak_basa", "basa_kuat"}:
        risks.append({
            "risk": "pH cenderung basa",
            "impact": "Beberapa unsur hara mikro dapat kurang tersedia bagi tanaman.",
        })
    if parameter_analysis["ph"]["status"] in {"asam", "sangat_asam"}:
        risks.append({
            "risk": "pH cenderung asam",
            "impact": "Ketersediaan hara dan perkembangan akar dapat terganggu pada sebagian komoditas.",
        })
    if parameter_analysis["ec"]["status"] in {"tinggi", "sangat_tinggi"}:
        risks.append({
            "risk": "EC tinggi",
            "impact": "Potensi akumulasi garam/nutrisi terlarut perlu dipantau.",
        })
    if parameter_analysis["humidity"]["status"] in {"rendah", "sangat_lembap"}:
        risks.append({
            "risk": "Kelembapan tanah perlu perhatian",
            "impact": "Soil moisture yang terlalu rendah atau terlalu tinggi dapat mengganggu perakaran, efisiensi pemupukan, dan kondisi kesehatan tanaman.",
        })
    if parameter_analysis["nitrogen"]["status"] in {"tinggi", "sangat_tinggi"}:
        risks.append({
            "risk": "Nitrogen berlebih",
            "impact": "Tanaman dapat terlalu vegetatif dan pemupukan menjadi tidak efisien.",
        })
    if parameter_analysis["phosphorus"]["status"] in {"tinggi", "sangat_tinggi"}:
        risks.append({
            "risk": "Fosfor berlebih",
            "impact": "Penambahan P yang tidak perlu dapat mengganggu keseimbangan hara.",
        })
    if parameter_analysis["potassium"]["status"] in {"tinggi", "sangat_tinggi"}:
        risks.append({
            "risk": "Kalium berlebih",
            "impact": "Pemupukan K berlebihan dapat menimbulkan ketidakseimbangan hara.",
        })

    if not risks:
        risks.append({
            "risk": "Risiko rendah berdasarkan rule awal",
            "impact": "Tetap diperlukan pemantauan berkala dan validasi lapang.",
        })

    if any(item.get("priority") == "high" for item in parameter_analysis.values()):
        risk_level = "high"
    elif any(item.get("priority") == "medium" for item in parameter_analysis.values()):
        risk_level = "medium"
    else:
        risk_level = "low"

    return {"risk_level": risk_level, "risks": risks}


def build_rule_based_analysis(rag_request: Dict[str, Any], warnings: list[str]) -> Dict[str, Any]:
    sensor = rag_request["input_sensor"]
    crop = rag_request["crop_context"]["crop"]
    growth_stage = rag_request["crop_context"]["growth_stage"]
    humidity_type = "soil"

    parameter_analysis = build_parameter_analysis(sensor, crop, growth_stage, humidity_type=humidity_type)
    npk_analysis = build_npk_analysis(parameter_analysis)
    soil_condition = build_soil_condition(parameter_analysis, warnings)
    recommendation = build_recommendation(parameter_analysis, npk_analysis, crop, growth_stage, humidity_type=humidity_type)
    risk_assessment = build_risk_assessment(parameter_analysis, humidity_type=humidity_type)

    base_analysis = {
        "soil_condition": soil_condition,
        "parameter_analysis": parameter_analysis,
        "npk_analysis": npk_analysis,
        "recommendation": recommendation,
        "risk_assessment": risk_assessment,
    }
    base_analysis["agronomic_diagnosis"] = build_agronomic_diagnosis(rag_request, base_analysis)
    return base_analysis


# ==========================================================
# RAG request, retrieval query, prompt LLM
# ==========================================================


def _payload_bool(payload: Dict[str, Any], *keys: str) -> bool:
    for key in keys:
        if key not in payload:
            continue
        value = payload.get(key)
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value != 0
        return str(value or "").strip().lower() in {"1", "true", "yes", "on", "valid", "validated"}
    return False


def _payload_text(payload: Dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = payload.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def build_field_validation_status(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Status validasi lapang untuk membatasi overconfidence rekomendasi.

    Sensor bisa mengirim bukti opsional seperti calibration_date/calibration_id
    atau soil_test_date/lab_report_id. Jika tidak ada, sistem tetap menjawab,
    tetapi confidence dan dosis pupuk final dibatasi.
    """
    assume_sensor_calibrated = bool(_setting_value("assume_device_sensor_calibrated", False))
    assume_soil_test_validated = bool(_setting_value("assume_soil_test_validated", False))
    validation_note = str(_setting_value("field_validation_note", "") or "").strip()

    sensor_calibrated_flag = (
        _payload_bool(payload, "is_calibrated", "sensor_calibrated")
        or assume_sensor_calibrated
    )
    calibration_reference = _payload_text(
        payload,
        "calibration_id",
        "calibration_date",
        "calibrated_at",
        "sensor_calibration_date",
    )
    soil_test_reference = _payload_text(
        payload,
        "soil_test_id",
        "soil_test_date",
        "lab_report_id",
        "lab_test_date",
    )
    soil_test_confirmed = (
        _payload_bool(payload, "has_soil_test", "soil_test_validated")
        or bool(soil_test_reference)
        or assume_soil_test_validated
    )
    sensor_validation_confirmed = bool(sensor_calibrated_flag and (calibration_reference or assume_sensor_calibrated))

    notes: list[str] = []
    if sensor_validation_confirmed:
        if calibration_reference:
            notes.append(f"Kalibrasi sensor terkonfirmasi: {calibration_reference}.")
        elif validation_note:
            notes.append(validation_note)
        else:
            notes.append("Kalibrasi sensor diasumsikan sudah dilakukan pada perangkat sebelum telemetry dikirim.")
    elif sensor_calibrated_flag:
        notes.append("Payload menandai sensor terkalibrasi, tetapi belum menyertakan tanggal/ID kalibrasi.")
    else:
        notes.append("Kalibrasi sensor belum terkonfirmasi dari payload.")

    if soil_test_confirmed:
        if soil_test_reference:
            notes.append(f"Validasi uji tanah/lab tersedia: {soil_test_reference}.")
        else:
            notes.append("Validasi uji tanah/lab diasumsikan tersedia dari konfigurasi server.")
    else:
        notes.append("Uji tanah/lab belum tersedia; dosis pupuk final harus menunggu validasi lapang.")

    if sensor_validation_confirmed and soil_test_confirmed:
        status = "validated"
    elif sensor_validation_confirmed or soil_test_confirmed:
        status = "partially_validated"
    else:
        status = "needs_field_validation"

    return {
        "status": status,
        "sensor_validation_confirmed": sensor_validation_confirmed,
        "soil_test_confirmed": soil_test_confirmed,
        "calibration_reference": calibration_reference or None,
        "soil_test_reference": soil_test_reference or None,
        "notes": notes,
    }


def build_soil_rag_request(
    device_id: str,
    payload: Dict[str, Any],
    warnings: list[str] | None = None,
) -> Dict[str, Any]:
    timestamp = payload.get("timestamp") or now_wib_iso()
    request_id = str(payload.get("request_id") or f"req-{int(time.time())}-{uuid4().hex[:8]}")
    message_id = str(payload.get("message_id") or f"msg-{int(time.time())}-{uuid4().hex[:8]}")

    sensor = normalize_sensor_payload(payload, topic_device_id=device_id)

    crop = normalize_crop_name(payload.get("crop") or payload.get("tanaman"), default=DEFAULT_CROP)
    growth_stage = normalize_growth_stage(payload.get("growth_stage") or payload.get("fase"), default=DEFAULT_GROWTH_STAGE)
    validation_status = build_field_validation_status(payload)

    return {
        "version": "1.6",
        "request_id": request_id,
        "message_id": message_id,
        "type": "soil_rag_request",
        "timestamp": timestamp,
        "device": {
            "device_id": device_id,
            "device_type": str(payload.get("device_type") or "soil_sensor_8in1"),
            "source": "mqtt",
        },
        "location": {
            "latitude": sensor["latitude"],
            "longitude": sensor["longitude"],
            "region": str(payload.get("region") or "Indonesia"),
        },
        "crop_context": {
            "crop": crop,
            "growth_stage": growth_stage,
            "soil_type": payload.get("soil_type"),
            "planting_date": payload.get("planting_date"),
            "variety": payload.get("variety"),
            "area_m2": payload.get("area_m2"),
        },
        "input_sensor": {
            "temperature": sensor["temperature"],
            "humidity": sensor["humidity"],
            "ec": sensor["ec"],
            "ph": sensor["ph"],
            "nitrogen": sensor["nitrogen"],
            "phosphorus": sensor["phosphorus"],
            "potassium": sensor["potassium"],
            "fertility": sensor["fertility"],
            "latitude": sensor["latitude"],
            "longitude": sensor["longitude"],
        },
        "sensor_units": SENSOR_UNITS,
        "data_quality": {
            "status": "valid" if not warnings else "valid_with_warning",
            "is_calibrated": bool(validation_status.get("sensor_validation_confirmed")),
            "missing_fields": [],
            "warnings": warnings or [],
            "validation_status": validation_status,
        },
        "rag_query": {
            "language": RAG_LANGUAGE,
            "answer_style": RAG_ANSWER_STYLE,
        },
        "rag_options": {
            "top_k": settings.top_k,
            "min_score": settings.min_score,
            "max_answer_tokens": RAG_MAX_ANSWER_TOKENS,
        },
    }


def build_retrieval_query(rag_request: Dict[str, Any], rule_analysis: Dict[str, Any]) -> str:
    """Backward-compatible single query. Multi-query utama ada di build_retrieval_queries()."""
    return build_retrieval_queries(rag_request, rule_analysis)[0]


def build_retrieval_queries(rag_request: Dict[str, Any], rule_analysis: Dict[str, Any]) -> list[str]:
    crop = rag_request["crop_context"]["crop"]
    growth_stage = rag_request["crop_context"]["growth_stage"]
    pa = rule_analysis["parameter_analysis"]
    diagnosis = rule_analysis.get("agronomic_diagnosis", {})

    crop_terms = CROP_TERMS.get(crop, crop.replace("_", " "))
    stage_terms = STAGE_TERMS.get(growth_stage, growth_stage.replace("_", " "))
    stage_focus = " ".join(diagnosis.get("stage_focus", [])[:4])

    issue_terms: list[str] = []
    for issue in diagnosis.get("limiting_factors", [])[:4]:
        param = str(issue.get("parameter") or "")
        status = str(issue.get("status") or "")
        issue_terms.append(f"{param} {status}")
        issue_query = ISSUE_TERMS.get((param, status))
        if issue_query:
            issue_terms.append(issue_query)

    # Query pertama sengaja paling diagnostik: komoditas + fase + isu utama.
    # Ini membuat retrieval mengambil bagian dokumen yang relevan dengan masalah lapang,
    # bukan hanya halaman umum budidaya.
    queries = [
        f"{crop_terms} {stage_terms} {' '.join(issue_terms)} rekomendasi agronomi pemupukan berimbang soil fertility",
        f"{crop_terms} {stage_terms} {stage_focus} SOP petunjuk teknis manual teknologi budidaya pemupukan tanah",
        f"{crop_terms} {stage_terms} kebutuhan hara N P K pH EC kelembapan tanah drainase",
        f"{crop_terms} {stage_terms} faktor pembatas hara tanah serapan akar validasi uji tanah",
    ]

    for param in ["ph", "ec", "humidity", "nitrogen", "phosphorus", "potassium", "fertility"]:
        status = pa[param]["status"]
        issue_query = ISSUE_TERMS.get((param, status))
        if issue_query:
            queries.append(f"{crop_terms} {stage_terms} {issue_query} rekomendasi lapang")

    # Dedup dan batasi latency MQTT.
    deduped: list[str] = []
    for query in queries:
        query = re.sub(r"\s+", " ", query).strip()
        if query and query not in deduped:
            deduped.append(query)
    return deduped[:6]


def build_metadata_filters(rag_request: Dict[str, Any], rule_analysis: Dict[str, Any]) -> Dict[str, Any]:
    crop = rag_request["crop_context"]["crop"]
    growth_stage = rag_request["crop_context"]["growth_stage"]
    pa = rule_analysis["parameter_analysis"]
    diagnosis = rule_analysis.get("agronomic_diagnosis", {})

    topics = ["budidaya", "pemupukan", "NPK", "pH", "EC", "kelembapan tanah", "soil fertility", "uji tanah"]
    topics.extend(diagnosis.get("stage_focus", []))
    for issue in diagnosis.get("limiting_factors", [])[:5]:
        topics.append(str(issue.get("parameter", "")))
        topics.append(str(issue.get("status", "")))
        topics.append(str(issue.get("action_direction", "")))

    for key, item in pa.items():
        if item.get("priority") in {"medium", "high"}:
            topics.append(key)
            topics.append(str(item.get("status", "")))

    return {
        "crop": crop,
        "growth_stage": growth_stage,
        "topics": sorted(set(t for t in topics if str(t).strip())),
        "preferred_authority": ["A", "B"],
        "preferred_doc_types": ["sop_manual", "petunjuk_teknis", "manual_book", "modul_pelatihan", "ebook_manual_resmi"],
        "issue_parameters": [str(x.get("parameter")) for x in diagnosis.get("limiting_factors", [])[:5] if x.get("parameter")],
    }


def build_llm_question(rag_request: Dict[str, Any], rule_analysis: Dict[str, Any]) -> str:
    """
    LLM tidak diminta membuat seluruh response utama.
    Python/rule engine sudah membuat parameter_analysis, npk_analysis, risk, dan recommendation.
    LLM hanya membuat ringkasan berbasis dokumen dan wajib membahas isu medium/high.
    """
    pa = rule_analysis.get("parameter_analysis", {})
    required_issues: list[Dict[str, Any]] = []
    for key, item in pa.items():
        if item.get("priority") in {"medium", "high"}:
            required_issues.append({
                "parameter": key,
                "value": item.get("value"),
                "unit": item.get("unit"),
                "status": item.get("status"),
                "priority": item.get("priority"),
                "interpretation": item.get("interpretation"),
                "recommendation": item.get("recommendation"),
            })

    data_quality_warnings = rag_request.get("data_quality", {}).get("warnings", [])

    payload = {
        "tugas": "Buat penjelasan agronomi teknikal ringkas berbasis manual/SOP RAG dan hasil rule engine.",
        "aturan": [
            "Balas hanya JSON valid tanpa markdown.",
            "Jangan membuat sources; sources akan diisi server.",
            "Prioritaskan manual book/SOP/petunjuk teknis sebagai dasar rekomendasi praktis. Paper penelitian hanya sebagai evidence pendukung.",
            "Gunakan bahasa natural seperti asisten lapangan: jelas, singkat, dan tidak bertele-tele.",
            "Jangan mengubah angka sensor.",
            "Jangan mengubah status rule_engine; gunakan sebagai dasar.",
            "Jika konteks dokumen memuat acuan dosis pupuk (mis. kg/ha) yang relevan dengan komoditas, fase, dan status hara, jabarkan angka itu lengkap dengan syarat yang tertulis di dokumen dan ID sumbernya, serta sebut sebagai 'dosis acuan dokumen'.",
            "Jangan menghitung, menginterpolasi, atau mengarang dosis yang tidak tertulis di dokumen; bila dokumen tidak memuat dosis yang relevan, tulis di document_gap.",
            "Bila tabel dosis dokumen memakai kategori atau satuan yang berbeda dari sensor (mis. status uji tanah mg/100 g ekstrak HCl 25%), jabarkan baris-baris tabel yang relevan apa adanya dan jangan memilihkan satu baris berdasarkan angka sensor.",
            "Jelaskan dengan jujur bahwa status hara berasal dari sensor (rule internal), sedangkan tabel dosis dokumen umumnya berbasis uji tanah, sehingga dosis dokumen adalah acuan pendekatan.",
            "Data yang belum tersedia untuk dosis final per petak: lihat kebijakan_dosis.belum_tersedia; jangan menyebut kalibrasi sensor sebagai kekurangan bila tidak tercantum di sana.",
            "Bahas maksimal dua isu medium/high paling penting; jangan mengulang parameter normal yang tidak diperlukan.",
            "Parameter humidity pada input_sensor adalah soil moisture / kelembapan tanah.",
            "Jangan menambahkan field tambahan untuk jenis kelembapan di output JSON.",
            "Boleh menyebut humidity sebagai kelembapan tanah atau soil moisture.",
            "Sebutkan parameter yang baik/cukup hanya jika penting untuk menjawab isu utama.",
            "Jika konteks dokumen tidak cukup relevan, nyatakan keterbatasan referensi dan gunakan rule engine sebagai analisis awal.",
            "Utamakan diagnosis singkat dan satu tindakan awal; jangan menyalin stage_focus generik bila tidak terkait isu utama.",
            "Semua klaim dari dokumen wajib didukung grounding_source_ids yang tersedia pada header konteks seperti S1 atau S2.",
            "Jika menyebut klasifikasi N/P/K, tulis bahwa klasifikasi tersebut berasal dari rule internal, bukan dari dokumen.",
            "Jangan menyimpulkan fertility index sebagai kesuburan tanah universal; sebut sebagai indeks vendor/rule internal.",
            "human_readable_answer 3-5 kalimat utuh: (1) kondisi lahan dari sensor, (2) penjelasan agronominya menurut dokumen, (3) tindakan yang disarankan dokumen, (4) batasan/hal yang perlu divalidasi.",
            "Semua penjelasan dan saran wajib berasal dari konteks dokumen; jangan memakai pengetahuan umum model di luar dokumen.",
            "Jika dokumen tidak membahas sebagian isu (mis. tidak ada dosis, tidak ada penjelasan untuk parameter tertentu), tulis secara jelas di document_gap; jangan menutupinya dengan kalimat umum.",
            "reference_based_notes dan recommendation_notes masing-masing 2-4 item spesifik tanpa pengulangan.",
            "Jika P/K/N sudah tinggi, jangan menyarankan tambahan pupuk unsur tersebut kecuali hanya sebagai validasi/monitoring.",
        ],
        "schema_output": {
            "rag_answer": {
                "human_readable_answer": "string natural 3-5 kalimat",
                "reference_based_notes": ["string"],
                "grounding_source_ids": ["S1"],
                "document_gap": "string; kosong bila dokumen sudah mencakup semua isu"
            },
            "recommendation_notes": ["string"]
        },
        "kebijakan_dosis": {
            "aturan": build_dose_policy(rag_request)["text"],
            "belum_tersedia": build_dose_policy(rag_request)["missing"],
        },
        "wajib_bahas": {
            "isu_medium_high": required_issues,
            "data_quality_warnings": data_quality_warnings,
            "soil_condition": rule_analysis.get("soil_condition", {}),
            "npk_analysis": rule_analysis.get("npk_analysis", {}),
            "agronomic_diagnosis": rule_analysis.get("agronomic_diagnosis", {}),
        },
        "request_summary": {
            "request_id": rag_request["request_id"],
            "crop_context": rag_request["crop_context"],
            "input_sensor": rag_request["input_sensor"],
            "data_quality": rag_request["data_quality"],
            # soil_condition, npk_analysis, dan agronomic_diagnosis sudah ada di
            # wajib_bahas. Mengirim ulang seluruh rule_analysis menggandakan
            # ~45% prompt (biaya token + latency LLM) tanpa informasi baru.
            "parameter_status": {
                key: {
                    "value": item.get("value"),
                    "unit": item.get("unit"),
                    "status": item.get("status"),
                    "priority": item.get("priority"),
                }
                for key, item in pa.items()
                if isinstance(item, dict)
            },
            "risk_assessment": rule_analysis.get("risk_assessment", {}),
            "output_focus": "diagnosis agronomi, faktor pembatas, tindakan aman, monitoring, dan keterbatasan dosis",
        },
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def soil_json_system_prompt() -> str:
    return """
Anda adalah asisten RAG agronomi.
Tugas Anda hanya memberi penjelasan teknikal berbasis dokumen RAG, terutama manual/SOP/petunjuk teknis, dan hasil rule engine.
Balas hanya JSON valid, tanpa markdown, tanpa ```json.
Jangan membuat field sources.
Jangan membuat ulang seluruh schema soil_rag_response.
Jangan mengubah angka sensor dan jangan mengubah klasifikasi rule engine.
Prioritaskan manual book/SOP/petunjuk teknis untuk rekomendasi praktis; paper penelitian hanya evidence pendukung.
Bahas isu medium/high terpenting dari wajib_bahas.isu_medium_high secara ringkas.
Parameter humidity adalah soil moisture / kelembapan tanah. Jangan menambahkan field jenis kelembapan di jawaban.
Sebutkan parameter yang sudah normal/cukup hanya jika perlu.
Fokuskan jawaban pada diagnosis faktor pembatas, strategi hara, dan monitoring lapang.
Jangan menyarankan penambahan pupuk pada unsur yang statusnya tinggi/sangat_tinggi.
Bila dokumen memuat acuan dosis yang relevan, jabarkan sebagai "dosis acuan dokumen" lengkap dengan syarat dan ID sumbernya; jangan mengarang atau menghitung dosis yang tidak tertulis.
Jika konteks dokumen tidak cukup relevan, tulis keterbatasan referensi secara singkat.
Jangan menyalin fokus fase yang generik bila tidak menjawab isu utama.
Klasifikasi dan ambang N/P/K berasal dari rule internal; dokumen hanya mendukung arah tindakan agronomi.
Jangan menganggap fertility index sebagai hasil uji kesuburan tanah universal.
Gunakan bahasa natural seperti penyuluh pertanian, tidak kaku dan tidak berupa template.
human_readable_answer 3-5 kalimat: kondisi lahan, penjelasan menurut dokumen, tindakan, dan batasan.
Semua penjelasan dan saran wajib dari konteks dokumen; jangan memakai pengetahuan umum di luar dokumen.
Jika dokumen tidak membahas sebagian isu, jelaskan kekurangannya di document_gap secara spesifik.
Isi reference_based_notes dan recommendation_notes masing-masing 2-4 item spesifik tanpa pengulangan.
Isi grounding_source_ids hanya dengan ID konteks seperti S1 atau S2 yang benar-benar mendukung jawaban.
Output wajib persis memiliki struktur:
{
  "rag_answer": {
    "human_readable_answer": "...",
    "reference_based_notes": ["..."],
    "grounding_source_ids": ["S1"],
    "document_gap": "..."
  },
  "recommendation_notes": ["..."]
}
""".strip()



def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None

    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass

    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE | re.MULTILINE)
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None


def _notes_max_items() -> int:
    return max(1, int(_setting_value("rag_notes_max_items", 4)))


def _limit_rag_text(text: Any, max_chars: int | None = None, max_sentences: int | None = None) -> str:
    max_chars = int(max_chars or _setting_value("rag_answer_max_chars", 1000))
    max_sentences = int(max_sentences or _setting_value("rag_answer_max_sentences", 5))
    normalized = re.sub(r"\s+", " ", str(text or "")).strip()
    if not normalized:
        return ""
    sentences = [item.strip() for item in re.split(r"(?<=[.!?])\s+", normalized) if item.strip()]
    limited = " ".join(sentences[:max_sentences]) if sentences else normalized
    if len(limited) > max_chars:
        limited = limited[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:") + "."
    return limited


def validate_llm_payload(
    obj: Dict[str, Any],
    *,
    allowed_source_ids: Iterable[str] | None = None,
    require_grounding: bool = False,
) -> tuple[bool, str | None]:
    rag_answer = obj.get("rag_answer")
    if not isinstance(rag_answer, dict):
        return False, "Field rag_answer harus object."

    human_answer = rag_answer.get("human_readable_answer")
    if not isinstance(human_answer, str) or not human_answer.strip():
        return False, "Field rag_answer.human_readable_answer harus string non-kosong."

    reference_notes = rag_answer.get("reference_based_notes")
    if not isinstance(reference_notes, list):
        return False, "Field rag_answer.reference_based_notes harus list."

    for idx, item in enumerate(reference_notes):
        if not isinstance(item, str):
            return False, f"Item reference_based_notes[{idx}] harus string."

    grounding_source_ids = rag_answer.get("grounding_source_ids")
    if not isinstance(grounding_source_ids, list):
        return False, "Field rag_answer.grounding_source_ids harus list."
    allowed_ids = {str(item).strip() for item in (allowed_source_ids or []) if str(item).strip()}
    valid_ids: list[str] = []
    for idx, item in enumerate(grounding_source_ids):
        if not isinstance(item, str):
            return False, f"Item grounding_source_ids[{idx}] harus string."
        source_id = item.strip()
        if allowed_ids and source_id not in allowed_ids:
            return False, f"grounding_source_ids memuat ID yang tidak tersedia: {source_id}."
        if source_id and source_id not in valid_ids:
            valid_ids.append(source_id)
    if require_grounding and not valid_ids:
        return False, "Jawaban RAG wajib menyertakan grounding_source_ids yang valid."

    document_gap = rag_answer.get("document_gap")
    if document_gap is not None and not isinstance(document_gap, str):
        return False, "Field rag_answer.document_gap harus string."

    recommendation_notes = obj.get("recommendation_notes")
    if not isinstance(recommendation_notes, list):
        return False, "Field recommendation_notes harus list."

    for idx, item in enumerate(recommendation_notes):
        if not isinstance(item, str):
            return False, f"Item recommendation_notes[{idx}] harus string."

    return True, None


def build_rule_based_human_answer(rag_request: Dict[str, Any], rule_analysis: Dict[str, Any]) -> str:
    crop = rag_request["crop_context"]["crop"]
    growth_stage = rag_request["crop_context"]["growth_stage"]
    pa = rule_analysis["parameter_analysis"]
    soil = rule_analysis["soil_condition"]
    diagnosis = rule_analysis.get("agronomic_diagnosis", {})
    limiting = diagnosis.get("limiting_factors", [])[:2]
    borderline = [
        (key, item)
        for key, item in pa.items()
        if isinstance(item, dict) and item.get("borderline")
    ]

    if limiting:
        limiting_text = "; ".join(
            f"{item.get('parameter')} {item.get('status')} ({item.get('value')} {item.get('unit')})"
            for item in limiting
        )
        action_text = "; ".join(diagnosis.get("immediate_actions", [])[:2])
        return (
            f"Untuk {crop} fase {growth_stage}, isu utama menurut rule internal adalah {limiting_text}. "
            f"Tindakan awal: {action_text}; ulangi pengukuran dan validasi lapang sebelum menentukan dosis."
        )

    borderline_text = ""
    if borderline:
        parameter_labels = {
            "nitrogen": "nitrogen",
            "phosphorus": "fosfor",
            "potassium": "kalium",
        }
        borderline_text = "; catatan batas: " + "; ".join(
            f"{parameter_labels.get(key, key)} {item.get('value')} {item.get('unit')} dekat kategori "
            f"{str(item.get('borderline_between') or '').replace('_', '-')}"
            for key, item in borderline[:2]
        )

    return (
        f"Kondisi {crop} fase {growth_stage} tergolong {soil['overall_status']} menurut rule internal; "
        f"N {pa['nitrogen']['status']}, P {pa['phosphorus']['status']}, dan K {pa['potassium']['status']}"
        f"{borderline_text}. Lanjutkan pemantauan dan ulangi pembacaan sebelum mengubah pemupukan."
    )


# ==========================================================
# Ringkasan petani: bahasa sederhana untuk UI
# ==========================================================


def _farmer_crop_label(crop: str) -> str:
    labels = {
        "padi": "Padi",
        "jagung": "Jagung",
        "cabai": "Cabai",
        "cabai_merah": "Cabai Merah",
        "cabai_rawit": "Cabai Rawit",
        "tomat": "Tomat",
        "bawang": "Bawang",
        "bawang_merah": "Bawang Merah",
        "kedelai": "Kedelai",
        "kentang": "Kentang",
        "terong": "Terong",
        "timun": "Timun/Mentimun",
    }
    return labels.get(crop, crop.replace("_", " ").title())


def _farmer_stage_label(stage: str) -> str:
    labels = {
        "awal_tanam": "Awal Tanam",
        "vegetatif": "Pertumbuhan Daun/Batang",
        "pembungaan": "Pembungaan",
        "pembuahan": "Pembentukan Buah/Bulir/Umbi",
        "pematangan": "Pematangan / Menjelang Panen",
    }
    return labels.get(stage, stage.replace("_", " ").title())


def build_ui_status(rule_analysis: Dict[str, Any]) -> Dict[str, Any]:
    """Status tunggal untuk UI agar frontend tidak perlu menebak dari banyak field."""
    soil = rule_analysis.get("soil_condition", {})
    risk = rule_analysis.get("risk_assessment", {})
    overall_status = str(soil.get("overall_status") or "baik")
    priority = str(soil.get("priority_level") or "low")
    risk_level = str(risk.get("risk_level") or priority)

    if priority == "high" or risk_level == "high" or overall_status == "perlu_validasi":
        code = "perlu_validasi"
        label = "Perlu validasi"
        severity = "high"
    elif priority == "medium" or risk_level == "medium" or overall_status == "perlu_perhatian":
        code = "perlu_perhatian"
        label = "Perlu perhatian"
        severity = "medium"
    else:
        code = "baik"
        label = "Baik"
        severity = "low"

    return {
        "code": code,
        "label": label,
        "severity": severity,
        "reason": soil.get("main_issue") or "Tidak ada isu utama dari rule awal.",
    }


def build_farmer_summary(rag_request: Dict[str, Any], rule_analysis: Dict[str, Any]) -> Dict[str, Any]:
    """Membuat ringkasan praktis yang konsisten dengan soil_condition dan ramah petani."""
    crop = rag_request["crop_context"]["crop"]
    stage = rag_request["crop_context"]["growth_stage"]
    pa = rule_analysis["parameter_analysis"]
    npk = rule_analysis["npk_analysis"]
    ui_status = build_ui_status(rule_analysis)

    ph_status = pa["ph"]["status"]
    ec_status = pa["ec"]["status"]
    humidity_status = pa["humidity"]["status"]
    n_status = npk["nitrogen_status"]
    p_status = npk["phosphorus_status"]
    k_status = npk["potassium_status"]

    problems: list[str] = []
    simple_actions: list[str] = []

    if humidity_status in {"sangat_lembap", "tinggi"}:
        problems.append("kelembapan tanah terlalu tinggi")
        simple_actions.append("Cek genangan, drainase, dan kondisi tanah di sekitar titik sensor.")
    elif humidity_status == "rendah":
        problems.append("kelembapan tanah rendah")
        simple_actions.append("Pantau kebutuhan air tanaman dan ulangi pembacaan sensor.")

    if ph_status in {"agak_basa", "basa_kuat"}:
        problems.append("pH tanah cenderung basa")
        simple_actions.append("Pantau ulang pH tanah sebelum pemupukan berikutnya.")
    elif ph_status in {"asam", "sangat_asam"}:
        problems.append("pH tanah asam")
        simple_actions.append("Pertimbangkan perbaikan pH sesuai arahan penyuluh atau hasil uji tanah.")

    if ec_status in {"tinggi", "sangat_tinggi"}:
        problems.append("EC tanah tinggi")
        simple_actions.append("Hindari pemupukan berlebihan dan cek drainase/kualitas air.")

    if n_status == "rendah":
        problems.append("nitrogen rendah")
        simple_actions.append("Evaluasi kebutuhan pupuk nitrogen secara bertahap sesuai kondisi tanaman.")
    elif n_status in {"tinggi", "sangat_tinggi"}:
        problems.append("nitrogen tinggi")
        simple_actions.append("Hindari tambahan pupuk nitrogen/urea untuk sementara kecuali ada dasar kebutuhan lapang.")
    elif n_status == "cukup":
        simple_actions.append("Gunakan pupuk nitrogen secukupnya, jangan berlebihan.")

    if p_status in {"tinggi", "sangat_tinggi"}:
        problems.append("fosfor sudah tinggi")
        simple_actions.append("Jangan tambah pupuk fosfor seperti SP-36/TSP untuk sementara.")
    elif p_status == "rendah":
        problems.append("fosfor rendah")
        simple_actions.append("Pertimbangkan pupuk fosfor sesuai fase tanaman dan anjuran setempat.")

    if k_status in {"tinggi", "sangat_tinggi"}:
        problems.append("kalium sudah tinggi")
        simple_actions.append("Kurangi atau hindari pupuk KCl berlebihan.")
    elif k_status == "rendah":
        problems.append("kalium rendah")
        simple_actions.append("Pertimbangkan pupuk kalium sesuai kebutuhan tanaman.")

    simple_actions.append("Cek ulang data tanah sebelum pemupukan berikutnya.")
    simple_actions.append("Validasi hasil sensor dengan kondisi lapang atau uji tanah bila tersedia.")
    fertility_status = str((pa.get("fertility") or {}).get("status") or "")
    nutrients_are_excessive = any(
        status in {"tinggi", "sangat_tinggi"}
        for status in {n_status, p_status, k_status}
    )
    if fertility_status in {"rendah", "sedang"} and ec_status not in {"tinggi", "sangat_tinggi"} and not nutrients_are_excessive:
        simple_actions.append(
            "Evaluasi kebutuhan kompos atau bahan organik setelah memastikan EC dan riwayat pemupukan."
        )

    unique_actions: list[str] = []
    for action in simple_actions:
        if action not in unique_actions:
            unique_actions.append(action)

    if ui_status["code"] == "baik":
        summary = f"Kondisi tanah untuk {_farmer_crop_label(crop)} fase {_farmer_stage_label(stage)} secara umum masih cukup baik. Tetap lakukan pemantauan berkala."
        main_advice = "Lanjutkan perawatan tanaman dan hindari pemupukan berlebihan."
    else:
        problem_text = ", ".join(problems[:5]) if problems else rule_analysis.get("soil_condition", {}).get("main_issue", "ada parameter yang perlu diperhatikan")
        summary = f"Untuk {_farmer_crop_label(crop)} fase {_farmer_stage_label(stage)}, kondisi perlu perhatian: {problem_text}."
        if n_status == "rendah":
            main_advice = (
                "Jangan langsung memberi dosis tinggi. Ulangi pembacaan sensor, cek kondisi tanah dan tanaman, "
                "lalu lakukan pemupukan nitrogen bertahap bila hasil lapang mendukung."
            )
        else:
            main_advice = (
                "Tunda pemupukan tambahan yang berisiko berlebihan, ulangi pembacaan sensor, "
                "dan sesuaikan tindakan dengan kondisi lapang."
            )

    return {
        "status": ui_status["label"],
        "ui_status": ui_status["code"],
        "severity": ui_status["severity"],
        "crop_label": _farmer_crop_label(crop),
        "growth_stage_label": _farmer_stage_label(stage),
        "summary": summary,
        "main_advice": main_advice,
        "simple_actions": unique_actions[:6],
        "farmer_note": "Rekomendasi ini adalah panduan awal. Untuk dosis pasti, sesuaikan dengan kondisi lapang dan arahan penyuluh.",
    }


# ==========================================================
# Technical analysis: jawaban teknikal berbasis manual/SOP
# ==========================================================


def _response_output_mode() -> str:
    """Mode output untuk UI.

    - farmer: hanya ringkasan petani + rag_answer
    - technical: jawaban teknikal + rag_answer
    - hybrid: farmer_summary + technical_analysis + rag_answer

    Default hybrid agar backend tetap cocok untuk UI petani dan dashboard teknis.
    """
    raw = str(_setting_value("rag_output_mode", "hybrid")).strip().lower()
    return raw if raw in {"farmer", "technical", "hybrid"} else "hybrid"


def _is_manual_source(source: Dict[str, Any]) -> bool:
    doc_type = str(source.get("doc_type") or "").strip().lower()
    source_type = str(source.get("source_type") or "").strip().lower()
    used_for = str(source.get("used_for") or "").strip().lower()
    document = str(source.get("document") or "").strip().lower()

    if source_type == "ebook_manual_resmi":
        return True
    if doc_type in {"sop_manual", "petunjuk_teknis", "manual_book", "modul_pelatihan", "ebook_manual_resmi"}:
        return True
    if "manual/sop" in used_for:
        return True
    return any(keyword in document for keyword in MANUAL_SOURCE_KEYWORDS)


def _source_summary_for_technical(source: Dict[str, Any]) -> Dict[str, Any]:
    metadata = source.get("metadata") if isinstance(source.get("metadata"), dict) else {}
    return {
        "source_id": source.get("source_id"),
        "document": source.get("document"),
        "document_title": metadata.get("document_title") or source.get("document"),
        "doc_type": source.get("doc_type") or metadata.get("doc_type"),
        "source_type": source.get("source_type") or metadata.get("source_type"),
        "authority": source.get("authority") or metadata.get("authority"),
        "chunk_id": source.get("chunk_id"),
        "score": source.get("score"),
        "rerank_score": source.get("rerank_score"),
        "used_for": source.get("used_for"),
    }


def _parameter_technical_interpretation(
    name: str,
    item: Dict[str, Any],
    rag_request: Dict[str, Any],
) -> str:
    value = item.get("value")
    unit = item.get("unit")
    status = item.get("status")
    priority = item.get("priority")
    label = {
        "temperature": "Suhu",
        "humidity": "Kelembapan",
        "ec": "EC",
        "ph": "pH",
        "nitrogen": "Nitrogen",
        "phosphorus": "Fosfor",
        "potassium": "Kalium",
        "fertility": "Indeks kesuburan",
    }.get(name, name)

    if name == "humidity":
        return (
            f"Kelembapan tanah (soil moisture) {value} {unit} berstatus {status} dengan prioritas {priority}. "
            "Gunakan nilai ini bersama observasi genangan, drainase, dan kondisi tanah di sekitar titik sensor."
        )

    return f"{label} {value} {unit} berstatus {status} dengan prioritas {priority}."


def _technical_validation_requirements(rag_request: Dict[str, Any], rule_analysis: Dict[str, Any]) -> list[str]:
    crop_context = rag_request.get("crop_context", {})
    sensor = rag_request.get("input_sensor", {})
    requirements: list[str] = []

    if not crop_context.get("area_m2"):
        requirements.append("Tambahkan area_m2 bila sistem akan menghitung kebutuhan pupuk berbasis luas.")
    if not crop_context.get("variety"):
        requirements.append("Tambahkan variety/varietas agar interpretasi fase dan vigor tanaman lebih presisi.")
    if not crop_context.get("planting_date"):
        requirements.append("Tambahkan planting_date atau umur tanaman untuk menyesuaikan rekomendasi dengan fase aktual.")
    if not rag_request.get("data_quality", {}).get("is_calibrated", True):
        requirements.append("Kalibrasi sensor sebelum memakai rekomendasi sebagai dasar keputusan lapang.")

    pa = rule_analysis.get("parameter_analysis", {})
    if any(item.get("priority") in {"medium", "high"} for item in pa.values()):
        requirements.append("Validasi parameter prioritas medium/high dengan observasi lapang atau uji tanah bila tersedia.")

    unique: list[str] = []
    for item in requirements:
        if item not in unique:
            unique.append(item)
    return unique



def _unique_strings(items: Iterable[str]) -> list[str]:
    unique: list[str] = []
    for item in items:
        text = str(item).strip()
        if text and text not in unique:
            unique.append(text)
    return unique


def _action_specific_validation_requirements(
    action: Dict[str, Any],
    rag_request: Dict[str, Any],
    rule_analysis: Dict[str, Any],
) -> list[str]:
    """Validasi teknis yang spesifik untuk setiap action.

    Versi sebelumnya mengulang semua validation_requirements pada tiap action.
    Fungsi ini membuat daftar validasi lebih presisi berdasarkan jenis action:
    humidity, nitrogen, fosfor, kalium, pH, EC, suhu, atau fallback umum.
    """
    sensor = rag_request.get("input_sensor", {})
    crop_context = rag_request.get("crop_context", {})
    data_quality = rag_request.get("data_quality", {})
    action_text = f"{action.get('action', '')} {action.get('reason', '')}".lower()
    requirements: list[str] = []

    def add_common_sensor_quality() -> None:
        if data_quality.get("is_calibrated", True) is False:
            requirements.append("Kalibrasi sensor sebelum action dipakai sebagai dasar keputusan lapang.")
        requirements.append("Ulangi pembacaan sensor pada titik yang sama untuk memastikan nilai stabil.")

    if any(term in action_text for term in ["humidity", "kelembapan", "pengairan", "drainase", "sirkulasi"]):
        requirements.extend([
            "Cek genangan, drainase petakan, dan kondisi tanah di sekitar titik sensor.",
            "Bandingkan pembacaan soil moisture dengan observasi visual kelembapan tanah.",
            "Pastikan titik sensor mewakili zona perakaran tanaman dan tidak berada di area anomali.",
            "Jangan membuat keputusan pengairan/drainase hanya dari satu pembacaan; cek tren atau ulangi pengukuran.",
        ])
        add_common_sensor_quality()
        return _unique_strings(requirements)

    if any(term in action_text for term in ["nitrogen", "urea", " pupuk n", " n/"]):
        requirements.extend([
            "Cek riwayat pemupukan N/urea terakhir, termasuk dosis dan tanggal aplikasi.",
            "Amati warna daun, vigor tanaman, dan jumlah anakan/pertumbuhan vegetatif.",
            "Konfirmasi umur tanaman atau planting_date agar fase vegetatif sesuai kondisi aktual.",
            "Validasi satuan N sensor 8-in-1 atau bandingkan dengan uji tanah/alat bantu lapang bila tersedia.",
        ])
        if not crop_context.get("area_m2"):
            requirements.append("Tambahkan area_m2 sebelum menghitung kebutuhan pupuk berbasis luas.")
        if not crop_context.get("variety"):
            requirements.append("Tambahkan variety/varietas untuk menilai vigor dan respons pemupukan lebih presisi.")
        add_common_sensor_quality()
        return _unique_strings(requirements)

    if any(term in action_text for term in ["fosfor", "phosphorus", "sp-36", "tsp", "pupuk p"]):
        requirements.extend([
            "Cek riwayat aplikasi pupuk P seperti SP-36/TSP dan tanggal aplikasinya.",
            "Konfirmasi pH tanah karena ketersediaan fosfor sangat dipengaruhi pH.",
            "Validasi satuan P sensor atau bandingkan dengan uji tanah bila tersedia.",
        ])
        if not crop_context.get("area_m2"):
            requirements.append("Tambahkan area_m2 sebelum menghitung kebutuhan pupuk P berbasis luas.")
        add_common_sensor_quality()
        return _unique_strings(requirements)

    if any(term in action_text for term in ["kalium", "potassium", "kcl", "pupuk k"]):
        requirements.extend([
            "Cek riwayat aplikasi pupuk K/KCl dan tanggal aplikasinya.",
            "Amati gejala ketidakseimbangan hara pada daun dan pertumbuhan tanaman.",
            "Validasi satuan K sensor atau bandingkan dengan uji tanah bila tersedia.",
        ])
        if not crop_context.get("area_m2"):
            requirements.append("Tambahkan area_m2 sebelum menghitung kebutuhan pupuk K berbasis luas.")
        add_common_sensor_quality()
        return _unique_strings(requirements)

    if "ph" in action_text or "pengapuran" in action_text or "dolomit" in action_text:
        requirements.extend([
            "Ulangi pengukuran pH pada beberapa titik lahan untuk memastikan nilai representatif.",
            "Cek riwayat pengapuran/dolomit dan bahan amelioran lain.",
            "Gunakan hasil uji tanah lokal sebelum tindakan koreksi pH skala besar.",
        ])
        add_common_sensor_quality()
        return _unique_strings(requirements)

    if "ec" in action_text or "salinitas" in action_text or "garam" in action_text:
        requirements.extend([
            "Ulangi pembacaan EC setelah pemupukan atau pengairan agar nilai lebih stabil.",
            "Cek kualitas air irigasi dan kondisi drainase lahan.",
            "Bandingkan EC dengan gejala stres garam atau pertumbuhan tanaman di lapang.",
        ])
        add_common_sensor_quality()
        return _unique_strings(requirements)

    if "suhu" in action_text or "temperature" in action_text:
        requirements.extend([
            "Pastikan sensor suhu sudah stabil dan tidak terkena panas langsung yang tidak representatif.",
            "Ulangi pembacaan pada waktu berbeda untuk membedakan anomali sensor dan kondisi mikroklimat.",
        ])
        add_common_sensor_quality()
        return _unique_strings(requirements)

    # Fallback: tetap spesifik pada kualitas data dan konteks umum, tidak mengulang seluruh daftar global.
    requirements.extend([
        "Validasi action dengan observasi lapang pada parameter yang diprioritaskan rule engine.",
        "Lengkapi data konteks yang langsung memengaruhi action sebelum membuat keputusan operasional.",
    ])
    add_common_sensor_quality()
    return _unique_strings(requirements)


def build_technical_analysis(
    rag_request: Dict[str, Any],
    rule_analysis: Dict[str, Any],
    sources: list[Dict[str, Any]],
) -> Dict[str, Any]:
    """Membuat jawaban teknikal deterministik berbasis rule engine + manual/SOP.

    Field ini ditujukan untuk dashboard agronom/admin/penyuluh. LLM tidak
    menentukan status sensor di sini; LLM hanya boleh mengisi rag_answer.
    """
    crop = rag_request["crop_context"]["crop"]
    stage = rag_request["crop_context"]["growth_stage"]
    sensor = rag_request["input_sensor"]
    pa = rule_analysis["parameter_analysis"]
    ui_status = build_ui_status(rule_analysis)
    agronomic_diagnosis = rule_analysis.get("agronomic_diagnosis", {})

    manual_sources = [src for src in sources if _is_manual_source(src)]
    research_sources = [src for src in sources if not _is_manual_source(src)]
    primary_sources = manual_sources if manual_sources else sources

    sensor_interpretation = {
        key: {
            "value": item.get("value"),
            "unit": item.get("unit"),
            "status": item.get("status"),
            "priority": item.get("priority"),
            "technical_summary": _parameter_technical_interpretation(key, item, rag_request),
            "rule_interpretation": item.get("interpretation"),
            "rule_recommendation": item.get("recommendation"),
        }
        for key, item in pa.items()
    }

    manual_guidance: list[str] = []
    if manual_sources:
        manual_guidance.append("Sumber manual/SOP tersedia dan diprioritaskan sebagai dasar rekomendasi teknis praktis.")
    else:
        manual_guidance.append("Sumber manual/SOP belum ditemukan pada hasil retrieval; rekomendasi teknis memakai rule engine dan sumber pendukung yang tersedia.")

    manual_guidance.extend([
        "Gunakan manual budidaya sebagai rujukan SOP untuk urutan tindakan lapang, bukan untuk menebak ulang angka sensor.",
        "Dosis pupuk spesifik belum dihitung karena membutuhkan luas lahan, umur tanaman, varietas, riwayat pemupukan, dan validasi satuan sensor.",
        "Paper penelitian dipakai sebagai evidence pendukung; manual/SOP tetap menjadi prioritas untuk rekomendasi praktis.",
    ])

    technical_recommendations: list[Dict[str, Any]] = []
    for action in rule_analysis.get("recommendation", {}).get("actions", []):
        technical_recommendations.append({
            "priority": rule_analysis.get("recommendation", {}).get("priority", ui_status["severity"]),
            "action": action.get("action"),
            "reason": action.get("reason"),
            "basis": "rule_engine + manual_book_priority + agronomic_diagnosis",
            "agronomic_context": agronomic_diagnosis.get("diagnosis_summary"),
            "requires_validation": _action_specific_validation_requirements(action, rag_request, rule_analysis),
        })

    if not technical_recommendations:
        technical_recommendations.append({
            "priority": "low",
            "action": "Lakukan pemantauan berkala",
            "reason": "Tidak ada isu prioritas medium/high dari rule engine.",
            "basis": "rule_engine",
            "requires_validation": _technical_validation_requirements(rag_request, rule_analysis),
        })

    limitations = [
        "Threshold NPK, EC, pH, dan fertility masih berbasis rule internal awal dan perlu kalibrasi dengan sensor/vendor serta uji tanah lokal.",
        "Technical_analysis tidak menggantikan rekomendasi resmi penyuluh atau hasil laboratorium tanah.",
    ]

    return {
        "basis": "manual_book_priority",
        "answer_style": "technical",
        "crop_stage_context": f"{_farmer_crop_label(crop)} fase {_farmer_stage_label(stage)}",
        "ui_status": ui_status,
        "source_policy": {
            "primary": "manual/SOP/petunjuk teknis resmi",
            "secondary": "paper penelitian sebagai evidence pendukung",
            "decision_owner": "rule_engine deterministik; LLM hanya merangkum",
        },
        "evidence_mix": {
            "manual_sources": len(manual_sources),
            "research_sources": len(research_sources),
            "total_sources": len(sources),
            "manual_priority_active": bool(manual_sources),
        },
        "primary_manual_sources": [_source_summary_for_technical(src) for src in primary_sources[:3]],
        "sensor_interpretation": sensor_interpretation,
        "agronomic_diagnosis": agronomic_diagnosis,
        "npk_analysis": rule_analysis.get("npk_analysis", {}),
        "manual_book_guidance": manual_guidance,
        "technical_recommendations": technical_recommendations,
        "risk_assessment": rule_analysis.get("risk_assessment", {}),
        "validation_requirements": _technical_validation_requirements(rag_request, rule_analysis),
        "limitations": limitations,
    }


# ==========================================================
# Retrieval helpers: multi-query, metadata filter, rerank
# ==========================================================


def _item_to_dict(item: Any) -> Dict[str, Any]:
    if isinstance(item, dict):
        return dict(item)

    result: Dict[str, Any] = {}
    if hasattr(item, "__dict__"):
        try:
            result.update(dict(item.__dict__))
        except Exception:
            pass

    # Fallback untuk object ringan/proxy yang menyimpan value sebagai property/class attr.
    for attr in ["source", "document", "file", "path", "chunk_id", "id", "score", "text", "content", "metadata", "title", "document_title"]:
        if attr not in result and hasattr(item, attr):
            try:
                result[attr] = getattr(item, attr)
            except Exception:
                pass
    return result


def _get_score(item: Any) -> float:
    data = _item_to_dict(item)
    try:
        return float(data.get("score", 0.0))
    except Exception:
        return 0.0


def _top_base_score(retrieved: list[Any]) -> float | None:
    """Best lexical (cosine) score among retrieved items, for the MIN_SCORE gate.

    Retrieval hybrid mengurutkan dengan skor gabungan, sehingga item pertama tidak
    selalu memiliki cosine tertinggi. Gerbang relevansi menilai apakah ADA bukti
    yang cukup kuat di konteks, bukan posisi item pertama.
    """
    if not retrieved:
        return None
    return max(_get_score(item) for item in retrieved)


def _infer_metadata_from_source(data: Dict[str, Any]) -> Dict[str, Any]:
    source_text = _stringify([
        data.get("source"),
        data.get("document"),
        data.get("file"),
        data.get("path"),
        data.get("title"),
        data.get("document_title"),
    ]).lower()
    source_norm = source_text.replace("\\", "/").replace("-", "_").replace(" ", "_")

    inferred: Dict[str, Any] = {}

    for crop, keywords in CROP_SOURCE_KEYWORDS.items():
        if any(keyword in source_norm for keyword in keywords):
            inferred["crop"] = crop
            break

    is_manual = any(keyword in source_norm for keyword in MANUAL_SOURCE_KEYWORDS)
    is_research = any(keyword in source_norm for keyword in RESEARCH_SOURCE_KEYWORDS)

    if is_manual:
        if "sop" in source_norm or "standard_operational_procedure" in source_norm:
            doc_type = "sop_manual"
        elif "petunjuk" in source_norm or "teknis" in source_norm or "juknis" in source_norm:
            doc_type = "petunjuk_teknis"
        elif "modul" in source_norm:
            doc_type = "modul_pelatihan"
        else:
            doc_type = "manual_book"
        inferred["doc_type"] = doc_type
        inferred["source_type"] = "ebook_manual_resmi"
        inferred["authority"] = "A"
    elif is_research:
        inferred["doc_type"] = "paper_riset_asli"
        inferred["source_type"] = "paper_riset_asli"
        inferred["authority"] = "B"
    else:
        inferred["doc_type"] = "unknown"
        inferred["source_type"] = "unknown"
        inferred["authority"] = "C"

    # Ambil nama file sebagai fallback title.
    raw_source = str(data.get("source") or data.get("document") or "")
    if raw_source:
        filename = raw_source.replace("\\", "/").rsplit("/", 1)[-1]
        inferred["document_title"] = re.sub(r"\.[A-Za-z0-9]+$", "", filename).replace("_", " ").strip()

    inferred.setdefault("topics", [])
    return inferred


def _get_metadata(item: Any) -> Dict[str, Any]:
    data = _item_to_dict(item)
    metadata = data.get("metadata") or {}
    if not isinstance(metadata, dict):
        metadata = {}
    metadata = dict(metadata)

    # Banyak retriever menyimpan metadata sebagai field datar.
    for key in [
        "crop",
        "komoditas",
        "growth_stage",
        "fase",
        "topic",
        "topics",
        "source_type",
        "doc_type",
        "jenis_dokumen",
        "authority",
        "tingkat_kepercayaan",
        "year",
        "document_title",
        "publisher",
        "url",
    ]:
        if key in data and key not in metadata:
            metadata[key] = data[key]

    inferred = _infer_metadata_from_source(data)
    for key, value in inferred.items():
        if key not in metadata or metadata.get(key) in (None, "", [], {}):
            metadata[key] = value

    if "crop" not in metadata and "komoditas" in metadata:
        metadata["crop"] = metadata["komoditas"]
    if "growth_stage" not in metadata and "fase" in metadata:
        metadata["growth_stage"] = metadata["fase"]
    if "doc_type" not in metadata and "jenis_dokumen" in metadata:
        metadata["doc_type"] = metadata["jenis_dokumen"]
    if "authority" not in metadata and "tingkat_kepercayaan" in metadata:
        metadata["authority"] = metadata["tingkat_kepercayaan"]

    return metadata


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        return " ".join(_stringify(v) for v in value)
    if isinstance(value, dict):
        return " ".join(f"{k} {_stringify(v)}" for k, v in value.items())
    return str(value)


def _candidate_text(item: Any) -> str:
    data = _item_to_dict(item)
    meta = _get_metadata(item)
    parts = [
        data.get("source"),
        data.get("document"),
        data.get("chunk_id"),
        data.get("text"),
        data.get("content"),
        meta,
    ]
    return _stringify(parts).lower()


def _metadata_matches(item: Any, metadata_filters: Dict[str, Any]) -> bool:
    """Soft filter.

    Jika metadata crop tidak tersedia, item tidak dibuang agar kompatibel dengan index lama.
    Jika metadata crop tersedia dan berbeda, item dibuang.
    """
    metadata = _get_metadata(item)
    crop_filter = str(metadata_filters.get("crop") or "").lower()
    stage_filter = str(metadata_filters.get("growth_stage") or "").lower()

    crop_meta = _stringify(metadata.get("crop") or metadata.get("komoditas")).lower()
    crop_general = crop_meta in {"all", "general", "umum", "semua", "multi", "unknown"}
    if crop_meta and crop_filter and not crop_general and crop_filter not in crop_meta and crop_meta not in crop_filter:
        return False

    stage_meta = _stringify(metadata.get("growth_stage") or metadata.get("fase")).lower()
    stage_general = stage_meta in {"all", "general", "umum", "semua", "multi", "unknown"}
    if stage_meta and stage_filter and not stage_general and stage_filter not in stage_meta and stage_meta not in stage_filter:
        return False

    return True


def _computed_rerank_score(item: Any, metadata_filters: Dict[str, Any]) -> float:
    data = _item_to_dict(item)
    for key in ("rerank_score", "rerank", "reranked_score"):
        try:
            existing = data.get(key)
            if existing is not None and math.isfinite(float(existing)):
                return max(0.0, float(existing))
        except Exception:
            pass

    score = _get_score(item)
    text = _candidate_text(item)
    metadata = _get_metadata(item)

    crop = str(metadata_filters.get("crop") or "").lower()
    growth_stage = str(metadata_filters.get("growth_stage") or "").lower()
    topics = [str(t).lower() for t in metadata_filters.get("topics", [])]
    preferred_doc_types = {str(t).lower() for t in metadata_filters.get("preferred_doc_types", [])}
    issue_parameters = {str(t).lower() for t in metadata_filters.get("issue_parameters", [])}

    metadata_crop = _stringify(metadata.get("crop") or metadata.get("komoditas")).lower()
    if crop and metadata_crop:
        if crop == metadata_crop or crop in metadata_crop:
            score += 0.18
        else:
            score -= 0.25
    elif crop and (crop.replace("_", " ") in text or crop in text):
        score += 0.10

    metadata_stage = _stringify(metadata.get("growth_stage") or metadata.get("fase")).lower()
    if growth_stage and metadata_stage:
        if growth_stage == metadata_stage or growth_stage in metadata_stage:
            score += 0.06
    elif growth_stage and (growth_stage.replace("_", " ") in text or growth_stage in text):
        score += 0.03

    topic_hits = sum(1 for t in topics if t and t.lower() in text)
    issue_hits = sum(1 for t in issue_parameters if t and t.lower() in text)
    score += min(topic_hits * 0.015, 0.09)
    score += min(issue_hits * 0.03, 0.09)

    authority = str(metadata.get("authority") or metadata.get("tingkat_kepercayaan") or "").upper()
    doc_type = str(metadata.get("doc_type") or metadata.get("jenis_dokumen") or "unknown").lower()
    source_type = str(metadata.get("source_type") or "unknown").lower()

    if authority == "A":
        score += 0.08
    elif authority == "B":
        score += 0.04

    # Prioritas practical-answer: manual/SOP/juknis lebih tinggi dari paper.
    score += PRACTICAL_DOC_TYPE_WEIGHT.get(doc_type, 0.0)
    if preferred_doc_types and doc_type in preferred_doc_types:
        score += 0.06
    if source_type in {"ebook_manual_resmi", "manual", "sop", "petunjuk_teknis"}:
        score += 0.08
    elif source_type in {"paper", "paper_riset_asli", "jurnal", "journal"}:
        score += 0.025

    return score


def _retrieved_content_key(item: Any) -> str:
    data = _item_to_dict(item)
    text = str(data.get("text") or data.get("content") or "")
    text = re.sub(r"(?im)^(Dokumen|Sumber):[^\n]*\n?", "", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    if text:
        page = data.get("page_start") or (_get_metadata(item).get("page_start")) or "unknown"
        return f"page={page}:body={hashlib.sha256(text.encode('utf-8')).hexdigest()}"
    return str(data.get("chunk_id") or data.get("id") or f"{data.get('source')}::{text[:80]}")


def dedupe_retrieved(results: list[Any]) -> list[Any]:
    """Deduplicate repeated query hits and byte-identical source copies."""
    seen: set[str] = set()
    unique: list[Any] = []

    for item in results:
        key = _retrieved_content_key(item)
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)

    return unique


def rerank_retrieved(results: list[Any], metadata_filters: Dict[str, Any]) -> list[Any]:
    filtered = [item for item in results if _metadata_matches(item, metadata_filters)]
    if not filtered:
        filtered = results
    return sorted(filtered, key=lambda item: _computed_rerank_score(item, metadata_filters), reverse=True)


def _retriever_accepts_kwarg(retriever: Any, kwarg_name: str) -> bool:
    try:
        signature = inspect.signature(retriever.search)
    except Exception:
        return False
    return kwarg_name in signature.parameters


def _search_retriever_once(retriever: Any, query: str, top_k: int, metadata_filters: Dict[str, Any]) -> list[Any]:
    """Cari dengan filter bila retriever mendukung, fallback bila tidak."""
    try:
        if _retriever_accepts_kwarg(retriever, "filters"):
            return list(retriever.search(query, top_k=top_k, filters=metadata_filters))
        if _retriever_accepts_kwarg(retriever, "metadata_filters"):
            return list(retriever.search(query, top_k=top_k, metadata_filters=metadata_filters))
        if _retriever_accepts_kwarg(retriever, "filter"):
            return list(retriever.search(query, top_k=top_k, filter=metadata_filters))
    except TypeError:
        pass
    except Exception:
        logger.exception("Retriever search with metadata filter failed. Falling back to plain search.")

    return list(retriever.search(query, top_k=top_k))


def retrieve_with_multi_query(service: RAGService, rag_request: Dict[str, Any], rule_analysis: Dict[str, Any]) -> tuple[list[Any], list[str], Dict[str, Any]]:
    if service.retriever is None:
        raise RuntimeError("Retriever belum siap. Jalankan build_index.py atau pastikan PDF tersedia di data/pdfs.")

    top_k = int(_setting_value("top_k", 5))
    queries = build_retrieval_queries(rag_request, rule_analysis)
    metadata_filters = build_metadata_filters(rag_request, rule_analysis)

    all_results: list[Any] = []
    per_query_top_k = max(top_k, 4)
    for query in queries:
        try:
            all_results.extend(_search_retriever_once(service.retriever, query, top_k=per_query_top_k, metadata_filters=metadata_filters))
        except Exception:
            logger.exception("Retriever search failed for query=%s", query)

    deduped = dedupe_retrieved(all_results)
    reranked = rerank_retrieved(deduped, metadata_filters)
    # Hasil dari beberapa query bisa berisi paragraf hampir sama dari edisi buku berbeda.
    return suppress_near_duplicates(reranked, top_k), queries, metadata_filters


def _normalize_sources_from_items(items: list[Any], metadata_filters: Optional[Dict[str, Any]] = None) -> list[Dict[str, Any]]:
    normalized = []
    metadata_filters = metadata_filters or {}
    for idx, item in enumerate(items, start=1):
        data = _item_to_dict(item)
        metadata = _get_metadata(item)
        doc_type = str(metadata.get("doc_type") or metadata.get("jenis_dokumen") or "unknown")
        source_type = str(metadata.get("source_type") or "unknown")
        used_for = "konteks RAG"
        if source_type == "ebook_manual_resmi" or doc_type in {"sop_manual", "petunjuk_teknis", "manual_book", "modul_pelatihan"}:
            used_for = "manual/SOP utama untuk rekomendasi praktis"
        elif source_type == "paper_riset_asli" or doc_type in {"paper_riset_asli", "paper", "jurnal"}:
            used_for = "evidence pendukung dari paper penelitian"

        excerpt = str(data.get("text") or data.get("content") or "")
        excerpt = re.sub(r"(?im)^(Dokumen|Sumber|Halaman|Bagian):[^\n]*\n?", "", excerpt)
        excerpt = re.sub(r"\s+", " ", excerpt).strip()
        if len(excerpt) > 360:
            excerpt = excerpt[:360].rsplit(" ", 1)[0].rstrip(" ,;:") + "."

        normalized.append(
            {
                "source_id": idx,
                "document": data.get("source") or data.get("document") or metadata.get("document_title") or "",
                "chunk_id": data.get("chunk_id") or data.get("id"),
                "score": round(_get_score(item), 4),
                "rerank_score": round(_computed_rerank_score(item, metadata_filters), 4),
                "metadata": metadata,
                "source_type": source_type,
                "doc_type": doc_type,
                "authority": metadata.get("authority"),
                "used_for": used_for,
                "page_start": data.get("page_start") or metadata.get("page_start"),
                "page_end": data.get("page_end") or metadata.get("page_end"),
                "section": data.get("section") or metadata.get("section"),
                "excerpt": excerpt,
                "content_sha256": metadata.get("content_sha256"),
            }
        )
    return normalized


def _normalize_sources(sources: list[Dict[str, Any]]) -> list[Dict[str, Any]]:
    """Backward-compatible normalizer untuk caller lama."""
    normalized = []
    for idx, item in enumerate(sources, start=1):
        normalized.append(
            {
                "source_id": idx,
                "document": item.get("source", ""),
                "chunk_id": item.get("chunk_id"),
                "score": round(float(item.get("score", 0.0)), 4),
                "metadata": item.get("metadata", {}),
                "used_for": "konteks RAG",
            }
        )
    return normalized


# ==========================================================
# LLM debounce and confidence
# ==========================================================


def _analysis_fingerprint(rule_analysis: Dict[str, Any]) -> str:
    """Fingerprint status rule engine untuk debounce LLM.

    Versi ini tidak hanya memakai status/prioritas, tetapi juga severity_score.
    Alasannya: perubahan P/K/N dari "tinggi" ke "sangat ekstrem" bisa tetap berada
    dalam label status yang sama, padahal secara agronomi perlu ringkasan baru.
    """
    pa = rule_analysis.get("parameter_analysis", {})
    status_pairs = {}
    for key, value in pa.items():
        status = value.get("status")
        numeric_value = value.get("value")
        # bucket kasar agar perubahan kecil sensor tidak memicu LLM terus-menerus,
        # tetapi perubahan besar tetap terdeteksi.
        try:
            value_bucket = round(float(numeric_value) / 10.0) * 10
        except Exception:
            value_bucket = None
        status_pairs[key] = {
            "status": status,
            "priority": value.get("priority"),
            "severity": _agronomic_severity(status),
            "value_bucket": value_bucket,
        }
    return json.dumps(status_pairs, sort_keys=True, ensure_ascii=False)


def _rounded_sensor_value(value: Any, digits: int = 2) -> Any:
    try:
        if value is None or value == "":
            return None
        number = float(value)
        if not math.isfinite(number):
            return None
        return round(number, digits)
    except Exception:
        return value


def _sensor_value_fingerprint(rag_request: Dict[str, Any]) -> str:
    """Fingerprint angka sensor aktual untuk memastikan cache tidak membawa angka lama.

    Jika status rule engine sama tetapi angka sensor berubah, cache RAG tetap boleh
    dipakai untuk sources/reference notes, tetapi human_readable_answer harus dibuat
    ulang dari rule engine terbaru.
    """
    sensor = rag_request.get("input_sensor") or {}
    context = rag_request.get("crop_context") or {}
    payload = {
        "crop": context.get("crop"),
        "growth_stage": context.get("growth_stage"),
        "sensor": {key: _rounded_sensor_value(sensor.get(key), digits=2) for key in SENSOR_CACHE_KEYS},
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def _rag_cache_key(device_id: str, rule_analysis: Dict[str, Any]) -> str:
    # Key tetap status-based agar cache bisa ditemukan ketika angka sensor berubah kecil.
    # Saat cache diterapkan, _sensor_value_fingerprint menentukan apakah full answer aman dipakai.
    return f"{device_id}:{_analysis_fingerprint(rule_analysis)}"


async def get_cached_rag_bundle(device_id: str, rule_analysis: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    key = _rag_cache_key(device_id, rule_analysis)
    async with _rag_answer_cache_lock:
        cached = _rag_answer_cache.get(key)
        return dict(cached) if isinstance(cached, dict) else None


async def set_cached_rag_bundle(
    device_id: str,
    rule_analysis: Dict[str, Any],
    *,
    rag_request: Dict[str, Any],
    llm_payload: Optional[Dict[str, Any]],
    raw_answer: str,
    sources: list[Dict[str, Any]],
    retrieval_queries: list[str],
    metadata_filters: Dict[str, Any],
    rag_relevance_ok: bool,
    top_score: float | None,
) -> None:
    """Simpan hasil RAG/LLM terakhir untuk status rule engine yang sama.

    Cache menyimpan sensor_fingerprint. Jika telemetry berikutnya punya status sama
    tetapi angka sensor berbeda, sistem tidak akan memakai cached human answer.
    Yang dipakai hanya notes/sources agar tidak muncul angka sensor lama di UI.
    """
    if not llm_payload:
        return

    key = _rag_cache_key(device_id, rule_analysis)
    async with _rag_answer_cache_lock:
        _rag_answer_cache[key] = {
            "cached_at": now_wib_iso(),
            "sensor_fingerprint": _sensor_value_fingerprint(rag_request),
            "llm_payload": llm_payload,
            "raw_answer": raw_answer or "",
            "sources": sources or [],
            "retrieval_queries": retrieval_queries or [],
            "metadata_filters": metadata_filters or {},
            "rag_relevance_ok": bool(rag_relevance_ok),
            "top_score": top_score,
        }

        # Batasi cache agar tidak membesar bila banyak device/status.
        max_cache = int(_setting_value("rag_answer_cache_max_items", 500))
        if len(_rag_answer_cache) > max_cache:
            oldest_key = next(iter(_rag_answer_cache.keys()))
            _rag_answer_cache.pop(oldest_key, None)


def _list_of_strings(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _filter_notes_for_current_rule(notes: list[str], rule_analysis: Dict[str, Any]) -> list[str]:
    """Hilangkan notes cache yang bertentangan dengan status rule terbaru.

    Contoh: pH saat ini agak basa, maka catatan/rekomendasi pengapuran dari
    konteks pH asam tidak boleh tampil sebagai arahan utama.
    """
    pa = rule_analysis.get("parameter_analysis", {})
    ph_status = str((pa.get("ph") or {}).get("status") or "")
    filtered: list[str] = []

    high_ph = ph_status in {"agak_basa", "basa_kuat"}
    for note in notes:
        text = str(note).strip()
        if not text:
            continue
        low = text.lower()
        if high_ph and any(term in low for term in ["pengapuran", "kapur", "dolomit", "menaikkan ph", "menaikkan pH".lower()]):
            # Skip notes yang relevan untuk pH asam, karena sensor sekarang pH tinggi/basa.
            continue
        filtered.append(text)

    if high_ph:
        reminder = (
            "Karena pH saat ini berada di atas rentang target awal, hindari pengapuran/dolomit "
            "atau perlakuan lain yang dapat menaikkan pH sebelum validasi ulang."
        )
        if reminder not in filtered:
            filtered.append(reminder)

    # Hindari notes terlalu panjang untuk Kodular.
    return filtered[:8]


def _safe_cached_llm_payload(
    cached_llm_payload: Optional[Dict[str, Any]],
    rag_request: Dict[str, Any],
    rule_analysis: Dict[str, Any],
    *,
    sensor_same: bool,
) -> Optional[Dict[str, Any]]:
    """Bangun payload cache yang aman terhadap perubahan angka sensor.

    - Jika sensor_same=True: cached human answer boleh dipakai penuh.
    - Jika sensor_same=False: human answer dibuat ulang dari rule engine terbaru,
      notes/sources dari cache tetap boleh dipakai setelah difilter.
    """
    if not isinstance(cached_llm_payload, dict):
        return None

    try:
        payload = json.loads(json.dumps(cached_llm_payload, ensure_ascii=False))
    except Exception:
        payload = dict(cached_llm_payload)

    rag_answer = payload.get("rag_answer") if isinstance(payload.get("rag_answer"), dict) else {}
    reference_notes = _list_of_strings(rag_answer.get("reference_based_notes"))
    grounding_source_ids = _unique_preserve(_list_of_strings(rag_answer.get("grounding_source_ids")))
    recommendation_notes = _list_of_strings(payload.get("recommendation_notes"))

    reference_notes = _filter_notes_for_current_rule(reference_notes, rule_analysis)
    recommendation_notes = _filter_notes_for_current_rule(recommendation_notes, rule_analysis)

    if sensor_same:
        human_answer = str(rag_answer.get("human_readable_answer") or "").strip()
        if not human_answer:
            human_answer = build_rule_based_human_answer(rag_request, rule_analysis)
    else:
        # Jangan pakai cached human answer karena berpotensi memuat angka telemetry lama.
        human_answer = build_rule_based_human_answer(rag_request, rule_analysis)

    safe_payload = {
        "rag_answer": {
            "human_readable_answer": _limit_rag_text(sanitize_humidity_wording(human_answer, rag_request)),
            "reference_based_notes": reference_notes[:_notes_max_items()],
            "grounding_source_ids": grounding_source_ids,
            "document_gap": str(rag_answer.get("document_gap") or "").strip() if sensor_same else "",
        },
        "recommendation_notes": recommendation_notes[:_notes_max_items()],
    }
    return sanitize_llm_payload_for_humidity(safe_payload, rag_request)


def sanitize_llm_payload_for_current_rule(
    llm_payload: Optional[Dict[str, Any]],
    rag_request: Dict[str, Any],
    rule_analysis: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Sanitizer tambahan untuk output LLM fresh maupun cache.

    Fokus: cegah rekomendasi yang bertentangan dengan rule engine terbaru,
    terutama kasus pH agak basa tetapi notes menyarankan kapur/dolomit.
    """
    if not isinstance(llm_payload, dict):
        return llm_payload

    try:
        payload = json.loads(json.dumps(llm_payload, ensure_ascii=False))
    except Exception:
        payload = dict(llm_payload)

    rag_answer = payload.get("rag_answer") if isinstance(payload.get("rag_answer"), dict) else {}
    if rag_answer:
        rag_answer["reference_based_notes"] = _filter_notes_for_current_rule(
            _list_of_strings(rag_answer.get("reference_based_notes")),
            rule_analysis,
        )
        human_answer = rag_answer.get("human_readable_answer")
        if isinstance(human_answer, str):
            rag_answer["human_readable_answer"] = _limit_rag_text(
                sanitize_humidity_wording(human_answer, rag_request)
            )
        rag_answer["reference_based_notes"] = rag_answer["reference_based_notes"][:_notes_max_items()]
        rag_answer["document_gap"] = _limit_rag_text(rag_answer.get("document_gap") or "", max_sentences=3)
        rag_answer["grounding_source_ids"] = _unique_preserve(
            _list_of_strings(rag_answer.get("grounding_source_ids"))
        )
        payload["rag_answer"] = rag_answer

    payload["recommendation_notes"] = _filter_notes_for_current_rule(
        _list_of_strings(payload.get("recommendation_notes")),
        rule_analysis,
    )[:_notes_max_items()]
    return sanitize_llm_payload_for_humidity(payload, rag_request)


async def apply_cached_rag_bundle(
    device_id: str,
    rule_analysis: Dict[str, Any],
    *,
    rag_request: Dict[str, Any],
    normalized_sources: list[Dict[str, Any]],
    retrieval_queries: list[str],
    metadata_filters: Dict[str, Any],
    retrieval_warning: Optional[str],
    llm_skip_reason: Optional[str],
) -> tuple[list[Dict[str, Any]], list[str], Dict[str, Any], Optional[str], Optional[Dict[str, Any]], str, bool, str]:
    cached = await get_cached_rag_bundle(device_id, rule_analysis)
    if not cached:
        warning = retrieval_warning or "LLM dilewati/gagal dan belum ada cache RAG untuk status sensor saat ini."
        return normalized_sources, retrieval_queries, metadata_filters, warning, None, "", False, "none"

    cached_sources = cached.get("sources") if isinstance(cached.get("sources"), list) else []
    cached_queries = cached.get("retrieval_queries") if isinstance(cached.get("retrieval_queries"), list) else []
    cached_filters = cached.get("metadata_filters") if isinstance(cached.get("metadata_filters"), dict) else {}
    cached_llm_payload = cached.get("llm_payload") if isinstance(cached.get("llm_payload"), dict) else None
    cached_raw_answer = str(cached.get("raw_answer") or "")
    cached_at = cached.get("cached_at")

    current_sensor_fp = _sensor_value_fingerprint(rag_request)
    cached_sensor_fp = str(cached.get("sensor_fingerprint") or "")
    sensor_same = bool(cached_sensor_fp and cached_sensor_fp == current_sensor_fp)

    safe_payload = _safe_cached_llm_payload(
        cached_llm_payload,
        rag_request,
        rule_analysis,
        sensor_same=sensor_same,
    )
    cache_mode = "full_cache_same_sensor" if sensor_same else "notes_only_sensor_changed"

    warning_parts = []
    if retrieval_warning:
        warning_parts.append(str(retrieval_warning))
    if sensor_same:
        warning_parts.append(
            f"Menggunakan cache RAG penuh karena LLM tidak dipanggil/bermasalah dan angka sensor sama. "
            f"cached_at={cached_at}; reason={llm_skip_reason or 'not_available'}"
        )
    else:
        warning_parts.append(
            f"Menggunakan cache RAG terbatas karena LLM tidak dipanggil/bermasalah, tetapi angka sensor terbaru berubah. "
            f"Human answer dibuat ulang dari rule engine terbaru; cache hanya dipakai untuk notes/sources. "
            f"cached_at={cached_at}; reason={llm_skip_reason or 'not_available'}"
        )

    return (
        normalized_sources or cached_sources,
        retrieval_queries or cached_queries,
        metadata_filters or cached_filters,
        " ".join(warning_parts),
        safe_payload,
        cached_raw_answer if sensor_same else "",
        True,
        cache_mode,
    )


def _has_significant_issue(rule_analysis: Dict[str, Any]) -> bool:
    pa = rule_analysis.get("parameter_analysis", {})
    for item in pa.values():
        if item.get("priority") in {"medium", "high"}:
            return True
        if item.get("status") in SIGNIFICANT_STATUSES:
            return True
    return False


async def should_call_rag_llm(
    device_id: str,
    rule_analysis: Dict[str, Any],
    min_interval_seconds: int | None = None,
) -> tuple[bool, str]:
    min_interval = int(min_interval_seconds or _setting_value("llm_min_interval_seconds", DEFAULT_LLM_MIN_INTERVAL_SECONDS))
    now_ts = time.time()
    fingerprint = _analysis_fingerprint(rule_analysis)

    async with _last_llm_lock:
        previous = _last_llm_state.get(device_id)
        if previous is None:
            return True, "first_analysis_for_device"

        last_at = float(previous.get("last_at", 0.0))
        last_fingerprint = str(previous.get("fingerprint", ""))

        if fingerprint != last_fingerprint:
            return True, "rule_status_changed"
        if now_ts - last_at >= min_interval:
            return True, "min_interval_elapsed"
        if _has_significant_issue(rule_analysis) and now_ts - last_at >= max(300, min_interval // 3):
            return True, "significant_issue_refresh"

        remaining = max(0, int(min_interval - (now_ts - last_at)))
        return False, f"debounced_same_status_remaining_seconds={remaining}"


async def mark_llm_called(device_id: str, rule_analysis: Dict[str, Any]) -> None:
    async with _last_llm_lock:
        _last_llm_state[device_id] = {
            "last_at": time.time(),
            "fingerprint": _analysis_fingerprint(rule_analysis),
        }


def _effective_retrieval_score(item: Any, metadata_filters: Dict[str, Any] | None = None) -> float:
    """Score yang dipakai untuk confidence retrieval.

    Urutan prioritas:
    1) rerank score dari retriever, jika tersedia;
    2) rerank score yang dihitung ulang dengan metadata_filters;
    3) base TF-IDF score.

    Ini membuat confidence konsisten dengan `source.top_score`, sehingga kasus
    top_score tinggi tidak lagi tampil sebagai rag_retrieval rendah.
    """
    data = _item_to_dict(item)

    for key in ("rerank_score", "rerank", "reranked_score"):
        value = data.get(key)
        try:
            if value is not None:
                score = float(value)
                if math.isfinite(score):
                    return max(0.0, score)
        except Exception:
            pass

    if metadata_filters:
        try:
            score = float(_computed_rerank_score(item, metadata_filters))
            if math.isfinite(score):
                return max(0.0, score)
        except Exception:
            pass

    return max(0.0, _get_score(item))


def build_confidence(
    rag_request: Dict[str, Any],
    retrieved: list[Any],
    llm_ok: bool,
    rag_relevance_ok: bool,
    llm_called: bool,
    cache_used: bool = False,
    cache_mode: str | None = None,
    metadata_filters: Dict[str, Any] | None = None,
) -> Dict[str, float]:
    sensor_quality = 1.0
    warnings = rag_request["data_quality"].get("warnings", [])
    sensor_warnings = [
        warning
        for warning in warnings
        if not str(warning).strip().lower().startswith(("retrieval rag", "relevansi rag"))
    ]
    sensor_quality -= min(len(sensor_warnings) * 0.10, 0.5)

    if not rag_request["data_quality"].get("is_calibrated", True):
        sensor_quality -= 0.25

    validation_status = rag_request.get("data_quality", {}).get("validation_status") or {}
    validation_code = str(validation_status.get("status") or "needs_field_validation")
    validation_factor = {
        "validated": 1.0,
        "partially_validated": 0.90,
        "needs_field_validation": 0.75,
    }.get(validation_code, 0.80)
    sensor_quality = max(0.0, min(sensor_quality, 1.0)) * validation_factor

    # Confidence evidence memakai cosine/base score. Bonus rerank hanya untuk
    # mengurutkan dokumen dan tidak boleh membuat evidence terlihat hampir sempurna.
    top_score = _top_base_score(retrieved) or 0.0
    reference_score = float(_setting_value("rag_confidence_reference_score", DEFAULT_RAG_CONFIDENCE_REFERENCE_SCORE))
    reference_score = max(reference_score, 1e-6)
    rag_score = min(top_score / reference_score, 1.0)

    if not rag_relevance_ok:
        rag_score = min(rag_score, 0.35)

    # Kurangi confidence kalau metadata hasil retrieval masih miskin, tetapi jangan
    # terlalu agresif karena metadata bisa diinfer dari nama PDF lama.
    if retrieved:
        top_metadata = _get_metadata(retrieved[0])
        if not top_metadata.get("crop"):
            rag_score *= 0.92
        if str(top_metadata.get("doc_type") or "unknown") == "unknown":
            rag_score *= 0.95

    if cache_used:
        # Cache tidak setara dengan LLM fresh. Jika angka sensor berubah, cache hanya
        # dipakai untuk notes/sources sehingga confidence LLM harus diturunkan.
        if cache_mode == "full_cache_same_sensor":
            llm_score = 0.75 if llm_ok else 0.55
        elif cache_mode == "notes_only_sensor_changed":
            llm_score = 0.55 if llm_ok else 0.45
        else:
            llm_score = 0.60 if llm_ok else 0.45
    else:
        # LLM gagal/dilewati tidak boleh menjatuhkan output utama karena rule engine
        # dan agronomy engine tetap menghasilkan jawaban deterministik.
        llm_score = 1.0 if llm_ok else 0.7 if not llm_called else 0.45

    # Rule engine deterministik, tetapi tetap tergantung kualitas sensor.
    rule_engine_score = 0.9 * sensor_quality
    overall = (sensor_quality * 0.35) + (rule_engine_score * 0.25) + (rag_score * 0.25) + (llm_score * 0.15)

    return {
        "sensor_quality": round(sensor_quality, 2),
        "rule_engine": round(rule_engine_score, 2),
        "rag_retrieval": round(max(0.0, min(rag_score, 1.0)), 2),
        "llm_response": round(max(0.0, min(llm_score, 1.0)), 2),
        "retrieval_base_score": round(max(0.0, top_score), 4),
        "validation_factor": round(validation_factor, 2),
        "overall": round(max(0.0, min(overall, 1.0)), 2),
    }


def build_soil_health_score(rule_analysis: Dict[str, Any]) -> int:
    """Score kondisi tanah 0-100 dari rule engine, terpisah dari confidence AI."""
    parameter_analysis = rule_analysis.get("parameter_analysis") or {}
    if not parameter_analysis:
        return 0

    priority_penalties = {
        "low": 0,
        "medium": 5,
        "high": 10,
        "critical": 18,
    }
    severity_penalties = {
        0: 0,
        1: 3,
        2: 9,
        3: 16,
    }
    score = 100
    for item in parameter_analysis.values():
        if not isinstance(item, dict):
            continue
        priority = str(item.get("priority") or "low").strip().lower()
        status = str(item.get("status") or "").strip().lower()
        score -= max(
            priority_penalties.get(priority, 5),
            severity_penalties.get(_agronomic_severity(status), 5),
        )
        if item.get("borderline"):
            score -= 2

    risk = rule_analysis.get("risk_assessment") or {}
    risk_level = str(risk.get("risk_level") or "").strip().lower()
    if risk_level == "high":
        score -= 10
    elif risk_level == "medium":
        score -= 5

    return int(max(0, min(100, round(score))))


# ==========================================================
# LLM safety sanitizer
# ==========================================================


def sanitize_humidity_wording(text: str, rag_request: Dict[str, Any]) -> str:
    """Rapikan istilah humidity agar konsisten sebagai soil moisture.

    Output JSON tidak lagi memakai field tambahan untuk jenis kelembapan. Semua narasi humidity harus
    ditulis sebagai kelembapan tanah / soil moisture.
    """
    if not isinstance(text, str) or not text.strip():
        return text

    sanitized = text.strip()
    replacements = {
        "jenis kelembapan": "kelembapan tanah",
        "Jenis kelembapan": "Kelembapan tanah",
        "kelembapan udara atau tanah": "kelembapan tanah",
        "kelembapan tanah atau udara": "kelembapan tanah",
        "sensor kelembapan tanah atau kelembapan udara": "sensor kelembapan tanah",
        "humidity_type": "soil moisture",
        "nilai kelembapan atau udara": "kelembapan tanah",
        "berasal dari nilai kelembapan atau udara": "berasal dari sensor kelembapan tanah",
        "air humidity": "soil moisture",
        "kelembapan udara": "kelembapan tanah",
    }
    for source, target in replacements.items():
        sanitized = sanitized.replace(source, target)

    awkward_patterns = [
        r"(?i)kelembapan\s+belum\s+jelas\s+apakah\s+berasal\s+dari\s+nilai\s+kelembapan\s+atau\s+udara",
        r"(?i)nilai\s+kelembapan\s+belum\s+jelas\s+apakah\s+berasal\s+dari\s+sensor\s+kelembapan\s+tanah\s+atau\s+kelembapan\s+udara",
    ]
    for pattern in awkward_patterns:
        sanitized = re.sub(pattern, "Nilai kelembapan tanah berasal dari sensor soil moisture", sanitized)

    sanitized = re.sub(r"\s+", " ", sanitized).strip()
    sanitized = re.sub(r"\s+([,.!?])", r"\1", sanitized)
    sanitized = re.sub(r"\.{2,}", ".", sanitized)
    return sanitized


# Backward-compatible name: sanitizer tetap dipakai pada payload LLM.
def sanitize_llm_payload_for_humidity(llm_payload: Optional[Dict[str, Any]], rag_request: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(llm_payload, dict):
        return llm_payload

    rag_answer = llm_payload.get("rag_answer")
    if isinstance(rag_answer, dict):
        human_answer = rag_answer.get("human_readable_answer")
        if isinstance(human_answer, str):
            rag_answer["human_readable_answer"] = sanitize_humidity_wording(human_answer, rag_request)

    notes = llm_payload.get("recommendation_notes")
    if isinstance(notes, list):
        llm_payload["recommendation_notes"] = [
            sanitize_humidity_wording(str(note), rag_request)
            for note in notes
            if str(note).strip()
        ]

    return llm_payload


# ==========================================================
# Response builder
# ==========================================================


def build_response(
    rag_request: Dict[str, Any],
    rule_analysis: Dict[str, Any],
    sources: list[Dict[str, Any]],
    llm_payload: Optional[Dict[str, Any]],
    raw_answer: str,
    llm_error: Optional[str],
    confidence: Optional[Dict[str, float]] = None,
    retrieval_info: Optional[Dict[str, Any]] = None,
    llm_called: bool = True,
    llm_skip_reason: Optional[str] = None,
) -> Dict[str, Any]:
    llm_ok = llm_payload is not None and not llm_error

    # Status MQTT/Kodular harus menunjukkan keberhasilan pemrosesan agronomi,
    # bukan semata-mata keberhasilan LLM. Jika rule engine + agronomy engine
    # sudah terbentuk, hasil tetap aman dibuka aplikasi sebagai success.
    rule_engine_ok = bool(rule_analysis.get("parameter_analysis") and rule_analysis.get("recommendation"))
    agronomy_ok = bool(rule_analysis.get("agronomic_diagnosis"))
    status = "success" if rule_engine_ok and agronomy_ok else "partial_success"

    human_answer = build_rule_based_human_answer(rag_request, rule_analysis)
    human_answer = _limit_rag_text(sanitize_humidity_wording(human_answer, rag_request))
    reference_based_notes: list[str] = []
    recommendation_notes: list[str] = []
    grounding_source_ids: list[str] = []
    document_gap = ""

    llm_payload = sanitize_llm_payload_for_humidity(llm_payload, rag_request)

    if llm_payload:
        rag_answer_obj = llm_payload.get("rag_answer")
        if isinstance(rag_answer_obj, dict):
            llm_text = rag_answer_obj.get("human_readable_answer")
            if isinstance(llm_text, str) and llm_text.strip():
                human_answer = llm_text.strip()
            notes = rag_answer_obj.get("reference_based_notes")
            if isinstance(notes, list):
                reference_based_notes = [str(x) for x in notes if str(x).strip()][:_notes_max_items()]
            grounding_source_ids = _unique_preserve(
                _list_of_strings(rag_answer_obj.get("grounding_source_ids"))
            )
            document_gap = str(rag_answer_obj.get("document_gap") or "").strip()

        notes = llm_payload.get("recommendation_notes")
        if isinstance(notes, list):
            recommendation_notes = [str(x) for x in notes if str(x).strip()][:_notes_max_items()]

    human_answer = _limit_rag_text(human_answer)
    cited_source_ids = set(grounding_source_ids)
    source_evidence: list[Dict[str, Any]] = []
    for source in sources:
        raw_source_id = source.get("source_id")
        source_id = str(raw_source_id or "").strip()
        if source_id and not source_id.upper().startswith("S"):
            source_id = f"S{source_id}"
        if source_id not in cited_source_ids:
            continue
        source_evidence.append({
            "source_id": source_id,
            "document": source.get("document"),
            "page_start": source.get("page_start"),
            "page_end": source.get("page_end"),
            "chunk_id": source.get("chunk_id"),
            "score": source.get("score"),
            "excerpt": source.get("excerpt"),
        })

    ui_status = build_ui_status(rule_analysis)
    answer_mode = "rag_llm_strict" if bool(_setting_value("rag_require_llm_success", False)) else _response_output_mode()
    technical_analysis = build_technical_analysis(rag_request, rule_analysis, sources)
    confidence = confidence or {}
    soil_health_score = build_soil_health_score(rule_analysis)
    confidence_score = int(round(float(confidence.get("overall") or 0.0) * 100))

    response: Dict[str, Any] = {
        "version": "1.6",
        "answer_mode": answer_mode,
        "request_id": rag_request["request_id"],
        "message_id": f"res-{int(time.time())}-{uuid4().hex[:8]}",
        "type": "soil_rag_response",
        "timestamp": now_wib_iso(),
        "device": {"device_id": rag_request["device"]["device_id"]},
        "status": status,
        "input_snapshot": rag_request["input_sensor"],
        "sensor_units": rag_request["sensor_units"],
        "data_quality": rag_request["data_quality"],
        "crop_context": rag_request["crop_context"],
        "ui_status": ui_status,
        "soil_condition": rule_analysis["soil_condition"],
        "parameter_analysis": rule_analysis["parameter_analysis"],
        "npk_analysis": rule_analysis["npk_analysis"],
        "recommendation": rule_analysis["recommendation"],
        "risk_assessment": rule_analysis["risk_assessment"],
        "agronomic_diagnosis": rule_analysis.get("agronomic_diagnosis", {}),
        "farmer_summary": build_farmer_summary(rag_request, rule_analysis),
        "technical_analysis": technical_analysis,
        "rag_answer": {
            "human_readable_answer": human_answer,
            "reference_based_notes": reference_based_notes,
            "recommendation_notes": recommendation_notes,
            "grounding_source_ids": grounding_source_ids,
            # Bagian pertanyaan/isu yang tidak dibahas dokumen RAG (transparansi korpus).
            "document_gap": document_gap,
            "rag_grounded": bool(source_evidence),
            "source_evidence": source_evidence,
        },
        "sources": sources,
        "retrieval": retrieval_info or {},
        "scores": {
            "soil_health_score": soil_health_score,
            "confidence_score": confidence_score,
            "score_label": "confidence_score",
        },
        "confidence": confidence,
        "model_usage": {
            "model": settings.openrouter_model,
            "answer_mode": answer_mode,
            "top_k": settings.top_k,
            "min_score": settings.min_score,
            "llm_called": llm_called,
            "llm_skip_reason": llm_skip_reason,
            "llm_json_valid": llm_ok,
            "fallback_used": bool(llm_error or llm_payload is None),
            "model_warning": llm_error,
        },
    }

    if llm_error:
        # LLM failure is a model warning, not a fatal response error, because the
        # rule engine and agronomic diagnosis already produce the main answer.
        response["warning"] = {
            "code": "LLM_FALLBACK_USED",
            "message": llm_error,
            "raw_answer_preview": raw_answer[:500] if raw_answer else "",
        }

    return response



def _unique_preserve(value: Iterable[Any]) -> list[str]:
    """Deduplicate list sambil mempertahankan urutan awal."""
    seen: set[str] = set()
    output: list[str] = []
    for item in value:
        text = str(item).strip()
        if not text:
            continue
        key = text.replace("\\", "/").lower()
        if key in seen:
            continue
        seen.add(key)
        output.append(text)
    return output


def _join_text(value: Any, sep: str = "\n") -> str:
    """Ubah list/string menjadi text datar agar mudah dibaca Kodular."""
    if value is None:
        return ""
    if isinstance(value, list):
        return sep.join(str(item).strip() for item in value if str(item).strip())
    return str(value).strip()

def _capital_first(value: Any) -> Any:
    """Ubah teks menjadi kapital di huruf pertama saja.

    Contoh:
    padi -> Padi
    jagung -> Jagung
    awal_tanam -> Awal_tanam
    pembuahan -> Pembuahan
    """
    if value is None:
        return None

    text = str(value).strip()
    if not text:
        return text

    return text[:1].upper() + text[1:].lower()


def build_kodular_response(full: Dict[str, Any]) -> Dict[str, Any]:
    """Response final maksimal 2 tingkat/nested untuk Kodular.

    Aturan struktur:
    - root -> group -> primitive/string/number/bool/null
    - tidak ada object di dalam object level-2
    - tidak ada list of object
    - list penting diubah menjadi string dengan pemisah newline
    """
    pa = full.get("parameter_analysis") or {}
    farmer = full.get("farmer_summary") or {}
    rag = full.get("rag_answer") or {}
    recommendation = full.get("recommendation") or {}
    risk = full.get("risk_assessment") or {}
    soil = full.get("soil_condition") or {}
    npk = full.get("npk_analysis") or {}
    ui_status = full.get("ui_status") or {}
    confidence = full.get("confidence") or {}
    scores = full.get("scores") or {}
    retrieval = full.get("retrieval") or {}
    sources = full.get("sources") or {}
    data_quality = full.get("data_quality") or {}
    validation_status = data_quality.get("validation_status") or {}
    agronomy = full.get("agronomic_diagnosis") or {}

    analysis: Dict[str, Any] = {}

    for key in [
        "temperature",
        "humidity",
        "ec",
        "ph",
        "nitrogen",
        "phosphorus",
        "potassium",
        "fertility",
    ]:
        item = pa.get(key) or {}

        analysis[f"{key}_value"] = item.get("value")
        analysis[f"{key}_unit"] = item.get("unit")
        analysis[f"{key}_status"] = item.get("status")
        analysis[f"{key}_priority"] = item.get("priority")
        analysis[f"{key}_interpretation"] = item.get("interpretation")
        analysis[f"{key}_recommendation"] = item.get("recommendation")
        analysis[f"{key}_classification_basis"] = item.get("classification_basis")
        analysis[f"{key}_borderline"] = item.get("borderline")
        analysis[f"{key}_borderline_between"] = item.get("borderline_between")
        analysis[f"{key}_boundary_value"] = item.get("boundary_value")
        analysis[f"{key}_threshold_tolerance_percent"] = item.get("threshold_tolerance_percent")

    action_lines: list[str] = []
    for item in recommendation.get("actions") or []:
        if isinstance(item, dict):
            action = str(item.get("action") or "").strip()
            reason = str(item.get("reason") or "").strip()
            if action or reason:
                action_lines.append(f"{action} - {reason}".strip(" -"))
        else:
            action_lines.append(str(item))

    risk_lines: list[str] = []
    for item in risk.get("risks") or []:
        if isinstance(item, dict):
            risk_name = str(item.get("risk") or "").strip()
            impact = str(item.get("impact") or "").strip()
            if risk_name or impact:
                risk_lines.append(f"{risk_name} - {impact}".strip(" -"))
        else:
            risk_lines.append(str(item))

    limiting_lines: list[str] = []
    for item in agronomy.get("limiting_factors") or []:
        if isinstance(item, dict):
            parameter = str(item.get("parameter") or "").strip()
            status = str(item.get("status") or "").strip()
            effect = str(item.get("agronomic_effect") or "").strip()
            action = str(item.get("action_direction") or "").strip()
            text = f"{parameter} {status} - {effect} - {action}".strip(" -")
            if text:
                limiting_lines.append(text)
        else:
            limiting_lines.append(str(item))

    source_docs: list[str] = []
    if isinstance(sources, list):
        for item in sources:
            if isinstance(item, dict):
                document = str(item.get("document") or "").strip()
                if document:
                    source_docs.append(document)
            else:
                source_docs.append(str(item))

    evidence_lines: list[str] = []
    for item in rag.get("source_evidence") or []:
        if not isinstance(item, dict):
            continue
        page_start = item.get("page_start")
        page_end = item.get("page_end")
        page_text = str(page_start or "?")
        if page_end and page_end != page_start:
            page_text = f"{page_text}-{page_end}"
        evidence_lines.append(
            f"{item.get('source_id')} | {item.get('document')} | halaman {page_text} | "
            f"chunk {item.get('chunk_id')} | score {item.get('score')} | {item.get('excerpt')}"
        )

    return {
        "meta": {
            "version": full.get("version"),
            "answer_mode": full.get("answer_mode"),
            "request_id": full.get("request_id"),
            "message_id": full.get("message_id"),
            "type": full.get("type"),
            "timestamp": full.get("timestamp"),
            "device_id": (full.get("device") or {}).get("device_id"),
            "status": full.get("status"),
        },

        "score": scores.get("confidence_score"),
        "soil_health_score": scores.get("soil_health_score"),
        "confidence_score": scores.get("confidence_score"),
        "analysis_score": scores.get("confidence_score"),

        "sensor": full.get("input_snapshot") or {},

        "context": {
        "crop": _farmer_crop_label(str((full.get("crop_context") or {}).get("crop") or "")),
        "growth_stage": _farmer_stage_label(str((full.get("crop_context") or {}).get("growth_stage") or "")),
        "soil_type": (full.get("crop_context") or {}).get("soil_type"),
        "planting_date": (full.get("crop_context") or {}).get("planting_date"),
        "variety": (full.get("crop_context") or {}).get("variety"),
        "area_m2": (full.get("crop_context") or {}).get("area_m2"),
    },

        "data_quality": {
            "status": data_quality.get("status"),
            "is_calibrated": data_quality.get("is_calibrated"),
            "missing_fields_text": _join_text(data_quality.get("missing_fields")),
            "warnings_text": _join_text(data_quality.get("warnings")),
            "validation_status": validation_status.get("status"),
            "sensor_validation_confirmed": validation_status.get("sensor_validation_confirmed"),
            "soil_test_confirmed": validation_status.get("soil_test_confirmed"),
            "calibration_reference": validation_status.get("calibration_reference"),
            "soil_test_reference": validation_status.get("soil_test_reference"),
            "validation_notes_text": _join_text(validation_status.get("notes")),
        },

        "status": {
            "ui_status": ui_status.get("code") or farmer.get("ui_status"),
            "status_label": ui_status.get("label") or farmer.get("status"),
            "severity": ui_status.get("severity") or farmer.get("severity"),
            "overall_status": soil.get("overall_status"),
            "priority_level": soil.get("priority_level"),
            "main_issue": soil.get("main_issue"),
            "short_summary": soil.get("short_summary"),
        },

        "analysis": analysis,

        "npk": {
            "summary": npk.get("summary"),
            "nitrogen_status": npk.get("nitrogen_status"),
            "phosphorus_status": npk.get("phosphorus_status"),
            "potassium_status": npk.get("potassium_status"),
            "balance_status": npk.get("balance_status"),
            "interpretation": npk.get("interpretation"),
            "recommendation": npk.get("recommendation"),
        },

        "recommendation": {
            "main": recommendation.get("main_recommendation"),
            "priority": recommendation.get("priority"),
            "actions_text": _join_text(action_lines),
            "farmer_status": farmer.get("status"),
            "farmer_summary": farmer.get("summary"),
            "farmer_advice": farmer.get("main_advice"),
            "simple_actions_text": _join_text(farmer.get("simple_actions")),
            "farmer_note": farmer.get("farmer_note"),
        },

        "risk": {
            "risk_level": risk.get("risk_level"),
            "risks_text": _join_text(risk_lines),
        },

        "agronomy": {
            "diagnosis_summary": agronomy.get("diagnosis_summary"),
            "stage_focus_text": _join_text(agronomy.get("stage_focus")),
            "stage_avoid_text": _join_text(agronomy.get("stage_avoid")),
            "limiting_factors_text": _join_text(limiting_lines),
            "nutrient_strategy_text": _join_text((agronomy.get("nutrient_strategy") or {}).get("direction")),
            "immediate_actions_text": _join_text(agronomy.get("immediate_actions")),
            "monitoring_plan_text": _join_text(agronomy.get("monitoring_plan")),
            "dose_policy": agronomy.get("dose_policy"),
        },

        "rag": {
            "answer": rag.get("human_readable_answer"),
            "reference_notes_text": _join_text(rag.get("reference_based_notes")),
            "recommendation_notes_text": _join_text(rag.get("recommendation_notes")),
            "grounding_source_ids_text": _join_text(rag.get("grounding_source_ids"), sep=" | "),
            "document_gap": rag.get("document_gap") or "",
            "rag_grounded": rag.get("rag_grounded"),
        },

        "source": {
            "documents_text": _join_text(_unique_preserve(source_docs), sep=" | "),
            "evidence_text": _join_text(evidence_lines),
            "top_score": retrieval.get("top_score"),
            "base_top_score": retrieval.get("base_top_score"),
            "min_score": retrieval.get("min_score"),
            "rag_relevance_ok": retrieval.get("rag_relevance_ok"),
            "warning": retrieval.get("warning"),
            "model_warning": (full.get("model_usage") or {}).get("model_warning"),
            "fallback_used": (full.get("model_usage") or {}).get("fallback_used"),
        },

        "confidence": {
            "sensor_quality": confidence.get("sensor_quality"),
            "rule_engine": confidence.get("rule_engine"),
            "rag_retrieval": confidence.get("rag_retrieval"),
            "llm_response": confidence.get("llm_response"),
            "retrieval_base_score": confidence.get("retrieval_base_score"),
            "validation_factor": confidence.get("validation_factor"),
            "overall": confidence.get("overall"),
            "confidence_score": scores.get("confidence_score"),
            "soil_health_score": scores.get("soil_health_score"),
        },
    }


# ==========================================================
# Chatbot MQTT
# ==========================================================


def _latest_result_path(device_id: str) -> str:
    device_id = str(device_id or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", device_id):
        raise ValueError("device_id tidak valid untuk membaca hasil sensor terakhir.")
    try:
        from mqtt_config import WEB_OUTPUT_BASENAME, WEB_OUTPUT_DIR

        return str((settings.project_root / WEB_OUTPUT_DIR / f"{WEB_OUTPUT_BASENAME}_{device_id}.json").resolve())
    except Exception:
        return str((settings.project_root / "web_data" / f"latest_{device_id}.json").resolve())


def load_latest_device_result(device_id: str) -> Dict[str, Any] | None:
    path = ""
    try:
        path = _latest_result_path(device_id)
        with open(path, "r", encoding="utf-8") as file:
            value = json.loads(file.read())
        return value if isinstance(value, dict) else None
    except FileNotFoundError:
        return None
    except Exception as exc:
        logger.warning("Failed reading latest result device_id=%s path=%s err=%s", device_id, path, exc)
        return None


def _latest_result_age_seconds(latest_result: Dict[str, Any]) -> float | None:
    raw_timestamp = str((latest_result.get("meta") or {}).get("timestamp") or "").strip()
    if not raw_timestamp:
        return None
    try:
        parsed = datetime.fromisoformat(raw_timestamp.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=WIB)
        return (datetime.now(timezone.utc) - parsed.astimezone(timezone.utc)).total_seconds()
    except Exception:
        return None


def _latest_analysis_success(latest_result: Dict[str, Any]) -> bool:
    meta = latest_result.get("meta") if isinstance(latest_result.get("meta"), dict) else {}
    status = str(meta.get("status") or latest_result.get("status") or "").strip().lower()
    return status == "success"


def _chat_cache_key(device_id: str, latest_result: Dict[str, Any], question: str) -> str:
    timestamp = str((latest_result.get("meta") or {}).get("timestamp") or "").strip()
    normalized_question = re.sub(r"\s+", " ", str(question or "").strip().lower())
    return f"{_safe_runtime_device_id(device_id)}|{timestamp}|{normalized_question}"


async def _get_cached_chat_answer(key: str) -> Dict[str, Any] | None:
    async with _chat_answer_cache_lock:
        cached = _chat_answer_cache.get(key)
        if not cached:
            return None
        return json.loads(json.dumps(cached, ensure_ascii=False))


async def _set_cached_chat_answer(key: str, response: Dict[str, Any]) -> None:
    async with _chat_answer_cache_lock:
        _chat_answer_cache[key] = json.loads(json.dumps(response, ensure_ascii=False))
        max_items = int(_setting_value("chat_answer_cache_max_items", 300))
        while len(_chat_answer_cache) > max_items:
            oldest_key = next(iter(_chat_answer_cache.keys()))
            _chat_answer_cache.pop(oldest_key, None)


def _chat_question(payload: Dict[str, Any]) -> str:
    for key in ("question", "message", "text", "prompt", "query"):
        value = payload.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _chat_extra_context(payload: Dict[str, Any]) -> Dict[str, Any]:
    allowed = {
        "area_ha",
        "area_m2",
        "umur_tanaman_hst",
        "plant_age_days",
        "variety",
        "riwayat_pemupukan",
        "fertilizer_history",
        "visual_condition",
        "kondisi_visual",
        "soil_type",
        "target",
    }
    return {key: payload.get(key) for key in allowed if payload.get(key) not in (None, "")}


AGRICULTURE_CHAT_TERMS = {
    "agronomi",
    "air",
    "akar",
    "anakan",
    "asam",
    "basa",
    "benih",
    "bibit",
    "budidaya",
    "cangkok",
    "cabai",
    "cabe",
    "dolomit",
    "drainase",
    "ec",
    "fase",
    "fertility",
    "fosfor",
    "fungisida",
    "gabah",
    "hara",
    "hama",
    "herbisida",
    "hidroponik",
    "hortikultura",
    "hst",
    "insektisida",
    "irigasi",
    "jerami",
    "jagung",
    "kalium",
    "kcl",
    "kelembapan",
    "kompos",
    "lahan",
    "mulsa",
    "menanam",
    "nitrogen",
    "npk",
    "organik",
    "padi",
    "panen",
    "pascapanen",
    "patogen",
    "pembibitan",
    "penanaman",
    "penyemprotan",
    "penyiraman",
    "persemaian",
    "pemupukan",
    "penyakit",
    "pestisida",
    "ph",
    "produksi",
    "pupuk",
    "sawah",
    "sensor",
    "semai",
    "semaian",
    "stek",
    "sp-36",
    "sp36",
    "tanah",
    "tanam",
    "tanaman",
    "transplanting",
    "tsp",
    "urea",
    "unsur",
    "varietas",
}

PLANT_CHAT_TERMS = {
    "alpukat",
    "anggur",
    "apel",
    "bawang",
    "bawang_merah",
    "bawang_putih",
    "bayam",
    "belimbing",
    "brokoli",
    "buah",
    "buncis",
    "cabai",
    "cabe",
    "caisim",
    "cokelat",
    "cengkeh",
    "duren",
    "durian",
    "gambas",
    "jagung",
    "jahe",
    "jambu",
    "jeruk",
    "kacang",
    "kakao",
    "kangkung",
    "karet",
    "kedelai",
    "kelapa",
    "kelapa_sawit",
    "kentang",
    "kiwi",
    "kopi",
    "kubis",
    "lada",
    "lengkuas",
    "mangga",
    "manggis",
    "melon",
    "mentimun",
    "nanas",
    "padi",
    "palawija",
    "pala",
    "pare",
    "pepper",
    "pepaya",
    "pisang",
    "rambutan",
    "sawit",
    "sawi",
    "selada",
    "semangka",
    "serai",
    "singkong",
    "stroberi",
    "tanaman",
    "teh",
    "tembakau",
    "tebu",
    "terong",
    "terung",
    "timun",
    "tomat",
    "ubi",
    "umbi",
    "wortel",
}

NON_AGRICULTURE_OBJECT_TERMS = {
    "aplikasi",
    "bitcoin",
    "crypto",
    "dokumen",
    "file",
    "handphone",
    "hp",
    "internet",
    "komputer",
    "laptop",
    "mobil",
    "motor",
    "politik",
    "presiden",
    "printer",
    "rumah",
    "saham",
    "server",
    "uang",
}

AGRICULTURE_ACTION_TERMS = {
    "cek",
    "ditanam",
    "memantau",
    "menanam",
    "monitor",
    "monitoring",
    "pantau",
    "semai",
    "tanam",
}

AGRICULTURE_CHAT_INTENTS = {
    "analisis",
    "apa yang harus",
    "butuh",
    "cek",
    "dosis",
    "kondisi",
    "rekomendasi",
    "saran",
    "solusi",
    "status",
    "tindakan",
}

GENERIC_SENSOR_CHAT_PATTERNS = {
    "apa rekomendasi",
    "apa saran",
    "apa solusinya",
    "apa tindakan",
    "apa yang harus dilakukan",
    "bagaimana kondisi",
    "bagaimana kondisinya",
    "bagaimana status",
    "cek kondisi",
    "cek status",
    "kapan mulai menanam",
    "kapan menanam",
    "mulai menanam",
    "waktu menanam",
    "waktu tanam",
}


def _is_agriculture_chat_question(question: str) -> bool:
    normalized = str(question or "").lower()
    normalized = re.sub(r"[^a-z0-9+\-_.%/ ]+", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    if not normalized:
        return False

    tokens = set(normalized.split())

    token_list = normalized.split()
    for index, token in enumerate(token_list):
        if token not in AGRICULTURE_ACTION_TERMS:
            continue
        nearby = set(token_list[index + 1 : index + 4])
        if nearby & NON_AGRICULTURE_OBJECT_TERMS:
            return False
        if nearby & PLANT_CHAT_TERMS:
            return True

    for term in AGRICULTURE_CHAT_TERMS | PLANT_CHAT_TERMS:
        if " " in term or "-" in term:
            if term in normalized:
                return True
        elif term in tokens:
            return True

    if any(pattern in normalized for pattern in GENERIC_SENSOR_CHAT_PATTERNS):
        return True

    return any(intent in tokens for intent in AGRICULTURE_CHAT_INTENTS) and any(
        context_term in tokens
        for context_term in {"lahan", "tanah", "tanaman", "sensor", "padi", "jagung", "cabai", "cabe"}
    )


def _chat_ignored_response(
    *,
    request_id: str,
    device_id: str,
    question: str,
    reason: str,
    answer: str,
    warning: str,
    mode: str = "out_of_scope",
    source_documents: list[str] | None = None,
    retrieval_info: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    return {
        "version": "1.0",
        "type": "soil_chat_response",
        "request_id": request_id,
        "device_id": device_id,
        "timestamp": now_wib_iso(),
        "status": "ignored",
        "question": question,
        "answer": answer,
        "mode": mode,
        "safe_actions": [],
        "data_needed": [],
        "warning": warning,
        "document_gap": "",
        "ignore_reason": reason,
        "source_documents": source_documents or [],
        "retrieval": retrieval_info or {},
    }


CHAT_DOCUMENT_LOOKUP_PHRASES = {
    "angka pasti",
    "berapa angka",
    "berapa persen",
    "berapa rentang",
    "database",
    "dokumen",
    "berdasarkan sumber",
    "menurut sumber",
    "nilai ideal",
    "nilai optimal",
    "rentang ideal",
    "rentang optimal",
}


def _normalized_chat_text(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[^a-z0-9%+\-_. ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _chat_question_mode(question: str) -> str:
    normalized = _normalized_chat_text(question)
    if any(phrase in normalized for phrase in CHAT_DOCUMENT_LOOKUP_PHRASES):
        return "document_lookup"
    if any(term in normalized for term in ["ideal", "optimal", "rentang", "standar", "batas"]):
        return "document_lookup"
    if any(term in normalized for term in ["kondisi", "status", "hasil sensor", "tanah saya"]):
        return "sensor_status"
    if any(term in normalized for term in ["saran", "rekomendasi", "tindakan", "harus dilakukan", "solusi"]):
        return "safe_action"
    return "explanation"


def _chat_question_references_current_sensor(question: str) -> bool:
    normalized = _normalized_chat_text(question)
    return any(
        phrase in normalized
        for phrase in ["sensor", "saat ini", "sekarang", "kali ini", "tanah saya", "lahan saya", "hasil saya"]
    )


def _chat_uses_sensor_context(question: str, question_mode: str) -> bool:
    """Data sensor hanya relevan bila pertanyaan menyangkut kondisi lahan saat ini atau saran tindakan.

    Dipakai bersama oleh query retrieval, prompt, dan pemeriksaan angka agar
    konsisten. Mengirim data sensor untuk pertanyaan umum membuat model menyelipkan
    kalimat "kondisi tanah Anda baik" yang tidak ditanyakan.
    """
    return question_mode in {"sensor_status", "safe_action"} or _chat_question_references_current_sensor(question)


def _chat_retrieval_topics(question: str) -> list[str]:
    normalized = _normalized_chat_text(question)
    topics = ["budidaya", "uji tanah"]
    topic_terms = {
        "humidity": ["kelembapan tanah", "kadar air tanah", "irigasi", "pengairan", "kapasitas lapang"],
        "kelembapan": ["kelembapan tanah", "kadar air tanah", "irigasi", "pengairan", "kapasitas lapang"],
        "air": ["kelembapan tanah", "kadar air tanah", "irigasi", "pengairan"],
        "ph": ["pH", "kemasaman tanah"],
        "ec": ["EC", "salinitas", "drainase"],
        "nitrogen": ["nitrogen", "N", "urea", "pemupukan"],
        "fosfor": ["fosfor", "P", "SP-36", "TSP", "pemupukan"],
        "kalium": ["kalium", "K", "KCl", "pemupukan"],
        "pupuk": ["pemupukan", "NPK", "hara"],
    }
    for term, additions in topic_terms.items():
        if term in normalized:
            topics.extend(additions)
    return _unique_preserve(topics)


def _build_chat_retrieval_query(
    question: str,
    latest_result: Dict[str, Any],
    question_mode: str,
) -> str:
    context = latest_result.get("context") or {}
    crop = str(context.get("crop") or "").strip()

    if question_mode == "document_lookup":
        normalized = _normalized_chat_text(question)
        if "kelembapan" in normalized or "humidity" in normalized or "kadar air" in normalized:
            return re.sub(
                r"\s+",
                " ",
                f"{crop} kriteria kesesuaian lahan ketersediaan air kelembaban persen kelas S1 S2 S3",
            ).strip()
        if re.search(r"(?<!\w)ph(?!\w)", normalized):
            return re.sub(r"\s+", " ", f"{crop} kriteria kesesuaian lahan pH rentang kelas S1 S2 S3").strip()
        if any(term in normalized for term in ["nitrogen", "fosfor", "kalium", "npk", "pupuk", "dosis"]):
            return re.sub(r"\s+", " ", f"{question} {crop} rekomendasi pemupukan hara dosis fase tanaman").strip()
        parts = [question, crop, "pedoman teknis manual"]
    else:
        parts = [question, crop]
        # Ringkasan sensor hanya relevan untuk pertanyaan tentang kondisi lahan saat
        # ini atau permintaan saran. Untuk pertanyaan umum (hama, panen, alat) teks
        # ini menenggelamkan kata kunci: Hit@5 turun 0,90 -> 0,85 pada eval padi.
        if _chat_uses_sensor_context(question, question_mode):
            parts.extend([
                str((latest_result.get("status") or {}).get("main_issue") or ""),
                str((latest_result.get("npk") or {}).get("summary") or ""),
            ])

    return re.sub(r"\s+", " ", " ".join(part for part in parts if str(part).strip())).strip()


def _chat_source_evidence(retrieved: list[Any]) -> list[Dict[str, Any]]:
    evidence: list[Dict[str, Any]] = []
    for index, item in enumerate(retrieved, start=1):
        data = _item_to_dict(item)
        metadata = _get_metadata(item)
        raw_text = str(data.get("text") or data.get("content") or "")
        raw_text = re.sub(r"(?im)^(Dokumen|Sumber|Halaman|Bagian):[^\n]*\n?", "", raw_text)
        raw_text = re.sub(r"\s+", " ", raw_text).strip()
        evidence.append({
            "source_id": f"S{index}",
            "document": data.get("source") or data.get("document") or "",
            "document_title": metadata.get("document_title") or data.get("source") or "",
            "chunk_id": data.get("chunk_id") or data.get("id"),
            "page_start": data.get("page_start"),
            "page_end": data.get("page_end"),
            "score": round(_get_score(item), 4),
            "excerpt": raw_text[:420],
        })
    return evidence


def _limit_chat_answer(text: Any, max_chars: int | None = None, max_sentences: int | None = None) -> str:
    max_chars = int(max_chars or _setting_value("chat_answer_max_chars", 1000))
    max_sentences = int(max_sentences or _setting_value("chat_answer_max_sentences", 6))
    normalized = re.sub(r"\s+", " ", str(text or "")).strip()
    if not normalized:
        return ""
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", normalized) if part.strip()]
    limited = " ".join(sentences[:max_sentences]) if sentences else normalized
    if len(limited) <= max_chars:
        return limited
    clipped = limited[: max_chars + 1].rsplit(" ", 1)[0].rstrip(" ,;:")
    return clipped + "."


def _chat_unsupported_numeric_claims(answer: str, grounding_text: str) -> list[str]:
    """Return numeric claims from an answer that do not occur in its evidence."""
    def tokens(value: str) -> set[str]:
        output: set[str] = set()
        for raw in re.findall(r"(?<!\w)\d+(?:[.,]\d+)?", str(value or "")):
            normalized = raw.replace(",", ".").lstrip("0") or "0"
            if normalized.startswith("."):
                normalized = "0" + normalized
            output.add(normalized.rstrip("0").rstrip(".") if "." in normalized else normalized)
        return output

    return sorted(tokens(answer) - tokens(grounding_text))


def build_chat_system_prompt() -> str:
    return """
Anda adalah chatbot agronomi terbatas untuk aplikasi sensor tanah.
Jawab berdasarkan potongan dokumen RAG yang diberikan, data sensor terakhir, rule engine, dan konteks petani.
Gunakan bahasa Indonesia yang natural, ramah, dan mudah dipahami petani.
Jawab seperti penyuluh pertanian yang menjelaskan kepada petani: hangat, runtut, tidak kaku, dan tidak berupa template.
Mulailah dari kata-kata atau kondisi yang disebut penanya (mis. "daun kuning"), lalu jelaskan isi dokumen yang relevan.
Jawaban utama 3-6 kalimat utuh: inti jawaban, penjelasan/alasan menurut dokumen, syarat atau batasan yang disebut dokumen (mis. target hasil, fase, kapan tidak perlu tindakan), lalu tindakan praktis.
Hindari membuka setiap jawaban dengan frasa yang sama seperti "Berdasarkan dokumen".
Jangan menambahkan kalimat tentang kondisi sensor/tanah pengguna bila pertanyaan tidak menanyakannya.
Jangan menambahkan saran umum yang tidak tertulis di dokumen (mis. "pastikan air bersih"); lebih baik sebutkan di document_gap bahwa dokumen tidak membahasnya.
Semua fakta, angka, dosis, dan saran wajib berasal dari rag_context; jangan memakai pengetahuan umum di luar dokumen walaupun Anda mengetahuinya.
Jika dokumen hanya menjawab sebagian pertanyaan, jawab bagian yang didukung dokumen lalu jelaskan secara spesifik bagian yang tidak dibahas dokumen di field document_gap (contoh: "Dokumen tidak menyebut dosis untuk lahan pasang surut").
Jika dokumen sama sekali tidak membahas pertanyaan, katakan dengan jujur bahwa informasinya belum tersedia di dokumen (mode needs_more_data) dan isi document_gap dengan topik yang belum tersedia.
Anda boleh:
- menjelaskan arti data sensor;
- memberi diagnosis awal;
- memberi tindakan awal aman;
- memberi saran pupuk bersyarat jika data cukup dan tetap berbasis dokumen.
Anda tidak boleh:
- mengklaim angka, rentang, dosis, atau fakta dokumen yang tidak tertulis pada rag_context;
- memakai nama file sebagai bukti bila isi chunk tidak mendukung jawaban;
- menyamakan istilah kelembapan pada dokumen dengan skala soil-moisture sensor jika dokumen tidak mendefinisikan metrik dan satuannya secara sama;
- membahas parameter sensor lain yang tidak ditanyakan, kecuali sangat penting untuk keselamatan tindakan;
- mengulang isi answer di safe_actions, data_needed, dan warning;
- mengarang, menghitung, atau menginterpolasi dosis yang tidak tertulis di rag_context;
- menyarankan tambahan pupuk untuk unsur yang statusnya tinggi/sangat_tinggi;
- menjawab topik di luar pertanian, sensor tanah, atau dokumen.
Untuk pertanyaan gejala/diagnosis, sebut penyebab hanya jika gejala yang ditanyakan dijelaskan di rag_context untuk penyebab tersebut; jangan menyimpulkan penyebab dari kemiripan kata atau dari data sensor. Jika tidak ada yang cocok, katakan dokumen tidak menjelaskan gejala itu (mode needs_more_data).
Periksa SEMUA sumber S1..Sn sebelum menyatakan informasi tidak ditemukan.
Untuk pertanyaan angka/rentang/standar, gunakan hanya nilai yang eksplisit di rag_context. Jika tidak ada, katakan dokumen yang ditemukan belum menyebut angka tersebut dan jangan menebak.
Isi grounding_source_ids hanya dengan ID sumber seperti S1 yang benar-benar mendukung answer.
Isi safe_actions maksimal 3 item dan kosongkan bila pengguna hanya meminta fakta.
Isi data_needed maksimal 2 item dan kosongkan bila jawaban tidak terhalang oleh data tambahan.
Isi warning hanya jika ada risiko penting; selain itu gunakan string kosong.
Balas hanya JSON valid tanpa markdown dengan struktur:
{
  "answer": "...",
  "mode": "explanation|initial_diagnosis|safe_action|conditional_estimate|needs_more_data|out_of_scope",
  "safe_actions": ["..."],
  "data_needed": ["..."],
  "warning": "...",
  "grounding_source_ids": ["S1"],
  "document_gap": "bagian pertanyaan yang tidak dibahas dokumen; string kosong bila dokumen lengkap"
}
""".strip()


def build_chat_prompt(
    device_id: str,
    question: str,
    latest_result: Dict[str, Any],
    retrieved_context: str,
    extra_context: Dict[str, Any],
    question_mode: str = "explanation",
    source_catalog: list[Dict[str, Any]] | None = None,
) -> str:
    include_sensor = _chat_uses_sensor_context(question, question_mode)
    if include_sensor:
        compact_latest = {
            "meta": latest_result.get("meta"),
            "sensor": latest_result.get("sensor"),
            "context": latest_result.get("context"),
            "data_quality": latest_result.get("data_quality"),
            "status": latest_result.get("status"),
            "analysis": latest_result.get("analysis"),
            "npk": latest_result.get("npk"),
            "recommendation": latest_result.get("recommendation"),
            "risk": latest_result.get("risk"),
        }
    else:
        compact_latest = {
            "context": latest_result.get("context"),
            "note": "Data sensor sengaja tidak disertakan karena pertanyaan tidak menanyakan kondisi lahan saat ini. Jangan membahas kondisi sensor/tanah pengguna.",
        }
    payload = {
        "device_id": device_id,
        "question": question,
        "question_mode": question_mode,
        "extra_context_from_farmer": extra_context,
        "latest_sensor_result": compact_latest,
        "rag_context": retrieved_context,
        "source_catalog": source_catalog or [],
        "rules": [
            "Jangan mengubah angka sensor.",
            "Setiap fakta dari dokumen harus didukung oleh source_id pada rag_context.",
            "Jawab pertanyaan pengguna secara langsung; jangan membawa isu sensor lain yang tidak ditanyakan.",
            "Untuk document_lookup, jangan gunakan pengetahuan umum model di luar rag_context dan jangan menebak angka.",
            "Bedakan kriteria kelembapan/ketersediaan air pada dokumen dari pembacaan soil-moisture sensor jika definisi metriknya tidak eksplisit sama.",
            "Jika P/K/N tinggi atau sangat_tinggi, jangan menyarankan tambahan pupuk unsur tersebut.",
            "Jika rag_context memuat acuan dosis (kg/ha) yang relevan, jabarkan lengkap dengan syaratnya (status hara, fase, target hasil) dan sebut sebagai dosis acuan dokumen.",
            "Konversi ke luas petak hanya boleh bila penanya memberi luas lahan dan dokumen menyediakan dasar kg/ha.",
            "Jelaskan bahwa status hara dari sensor berbeda metode dengan status uji tanah pada tabel dokumen, sehingga dosis dokumen adalah acuan pendekatan.",
            "Jika dokumen tidak memuat dosis yang relevan, tulis di document_gap dan jangan menebak.",
            "Bila tabel dosis dokumen memakai kategori atau satuan yang berbeda dari sensor (mis. status uji tanah mg/100 g ekstrak HCl 25%), jabarkan baris-baris tabel yang relevan apa adanya dan jangan memilihkan satu baris berdasarkan angka sensor.",
            "Jangan menambahkan catatan dosis final bila pertanyaan tidak membahas dosis atau pemupukan.",
            "Bila rag_context tidak cukup untuk sebagian pertanyaan, sebutkan kekurangannya di document_gap; jangan mengisinya dengan pengetahuan umum.",
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _fallback_chat_answer(question: str, latest_result: Dict[str, Any], extra_context: Dict[str, Any] | None = None) -> Dict[str, Any]:
    extra_context = extra_context or {}
    question_mode = _chat_question_mode(question)
    recommendation = latest_result.get("recommendation") or {}
    status = latest_result.get("status") or {}
    npk = latest_result.get("npk") or {}

    sensor_question = question_mode == "sensor_status" or _chat_question_references_current_sensor(question)
    if question_mode == "document_lookup" or not sensor_question:
        # Ringkasan status sensor bukan jawaban untuk pertanyaan hama/panen/alat;
        # sebelumnya fallback ini membalas "kondisi lahan Baik" untuk semua topik.
        return {
            "answer": "Jawaban berbasis dokumen belum dapat diverifikasi untuk pertanyaan ini. Coba ulangi dengan kata lain atau tanyakan kepada penyuluh setempat.",
            "mode": "needs_more_data",
            "safe_actions": [],
            "data_needed": [],
            "warning": "Sistem tidak menebak fakta atau angka yang belum berhasil diverifikasi dari dokumen.",
            "grounding_source_ids": [],
        }

    status_text = status.get("status_label") or status.get("ui_status") or "perlu dicek"
    main_text = (
        recommendation.get("farmer_summary")
        or recommendation.get("main")
        or recommendation.get("farmer_advice")
        or ""
    )
    answer_parts = [f"Berdasarkan sensor terakhir, kondisi lahan {status_text}."]
    if main_text:
        first_sentence = re.split(r"(?<=[.!?])\s+", str(main_text).strip())[0]
        answer_parts.append(first_sentence)
    if any(term in question.lower() for term in ["pupuk", "fosfor", "sp-36", "sp36", "tsp", "kalium", "kcl"]):
        answer_parts.append(
            f"Status NPK: {npk.get('summary') or 'lihat hasil sensor terakhir'}; hindari menambah unsur yang sudah tinggi."
        )
    answer = " ".join(part for part in answer_parts if part).strip()
    data_needed = []
    if any(term in question.lower() for term in ["dosis", "kg", "hektar", "ha", "luas"]):
        if not (extra_context.get("area_ha") or extra_context.get("area_m2")):
            data_needed.append("luas lahan")
        if not (extra_context.get("umur_tanaman_hst") or extra_context.get("plant_age_days")):
            data_needed.append("umur tanaman/HST")
    return {
        "answer": _limit_chat_answer(answer or "Data sensor terakhir tersedia, tetapi jawaban detail belum bisa dibuat.", max_sentences=2),
        "mode": "safe_action",
        "safe_actions": _list_of_strings(str(recommendation.get("simple_actions_text") or "").splitlines())[:2],
        "data_needed": data_needed[:2],
        "warning": "Jawaban memakai rule engine karena model RAG tidak tersedia.",
        "grounding_source_ids": [],
    }


# Jawaban "tidak ditemukan di dokumen" dari LLM adalah hasil yang benar untuk
# pertanyaan di luar korpus. Sebelumnya ditolak karena tanpa sumber dan diganti
# fallback status sensor ("kondisi lahan Baik") yang tidak menjawab pertanyaan.
CHAT_REFUSAL_PATTERN = re.compile(
    r"tidak (secara \w+ |\w+kan )?(ditemukan|tersedia|terdapat|ada informasi|ada data|menyebut\w*|memuat|membahas"
    r"|mencantumkan|menjelaskan|berisi|mengandung|memberikan informasi)"
    r"|belum (ditemukan|menyebut\w*|tersedia|ada|menjelaskan)|di luar (cakupan|dokumen)",
    re.IGNORECASE,
)


def validate_chat_payload(
    obj: Dict[str, Any],
    *,
    allowed_source_ids: Iterable[str] | None = None,
    require_grounding: bool = False,
) -> Dict[str, Any]:
    answer = _limit_chat_answer(obj.get("answer"))
    if not answer:
        raise ValueError("Field answer kosong.")
    mode = str(obj.get("mode") or "safe_action").strip()
    if mode not in {"explanation", "initial_diagnosis", "safe_action", "conditional_estimate", "needs_more_data", "out_of_scope"}:
        mode = "safe_action"
    allowed_ids = {str(item).strip() for item in (allowed_source_ids or []) if str(item).strip()}
    grounding_source_ids = _unique_preserve(_list_of_strings(obj.get("grounding_source_ids")))
    if allowed_ids:
        grounding_source_ids = [item for item in grounding_source_ids if item in allowed_ids]
    honest_refusal = (
        not grounding_source_ids
        and mode in {"needs_more_data", "out_of_scope"}
        and bool(CHAT_REFUSAL_PATTERN.search(answer))
    )
    if require_grounding and not grounding_source_ids and not honest_refusal:
        raise ValueError("Jawaban LLM tidak menyertakan grounding_source_ids yang valid.")

    return {
        "answer": answer,
        "mode": mode,
        # Penolakan jujur tidak mengklaim isi dokumen, jadi tidak butuh sumber;
        # tindakan/data tambahan dikosongkan agar tidak ada saran tanpa dasar.
        "safe_actions": [] if honest_refusal else _list_of_strings(obj.get("safe_actions"))[:3],
        "data_needed": _list_of_strings(obj.get("data_needed"))[:2],
        "warning": _limit_chat_answer(obj.get("warning"), max_chars=220, max_sentences=2),
        "grounding_source_ids": grounding_source_ids,
        "document_gap": _limit_chat_answer(obj.get("document_gap"), max_chars=400, max_sentences=3),
    }


async def process_chat_question(device_id: str, topic: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    question = _chat_question(payload)
    request_id = str(payload.get("request_id") or f"chat-{int(time.time())}-{uuid4().hex[:8]}")
    update_pipeline_status(
        device_id=device_id,
        request_id=request_id,
        stage="chat_received",
        status="processing",
        message="Pertanyaan chat diterima.",
        progress=15,
    )
    if not question:
        update_pipeline_status(
            device_id=device_id,
            request_id=request_id,
            stage="chat_blocked",
            status="failed",
            message="Pertanyaan chat kosong.",
            progress=0,
        )
        return {
            "version": "1.0",
            "type": "soil_chat_response",
            "request_id": request_id,
            "device_id": device_id,
            "timestamp": now_wib_iso(),
            "status": "failed",
            "answer": "Pertanyaan kosong. Kirim field question/message/text pada payload chat.",
            "mode": "needs_more_data",
            "safe_actions": [],
            "data_needed": ["question"],
            "warning": "Payload chat belum berisi pertanyaan.",
        }

    if not _is_agriculture_chat_question(question):
        update_pipeline_status(
            device_id=device_id,
            request_id=request_id,
            stage="chat_blocked",
            status="ignored",
            message="Pertanyaan di luar cakupan pertanian.",
            progress=0,
            detail={"reason": "out_of_agriculture_scope"},
        )
        return _chat_ignored_response(
            request_id=request_id,
            device_id=device_id,
            question=question,
            reason="out_of_agriculture_scope",
            answer="Pertanyaan diabaikan karena chatbot ini hanya menjawab topik pertanian, sensor tanah, budidaya, dan dokumen RAG terkait.",
            warning="Di luar cakupan chatbot pertanian.",
        )

    question_mode = _chat_question_mode(question)
    latest_result = load_latest_device_result(device_id)
    if not latest_result:
        update_pipeline_status(
            device_id=device_id,
            request_id=request_id,
            stage="chat_waiting_analysis",
            status="failed",
            message="Belum ada result analysis untuk device ini.",
            progress=0,
        )
        return {
            "version": "1.0",
            "type": "soil_chat_response",
            "request_id": request_id,
            "device_id": device_id,
            "timestamp": now_wib_iso(),
            "status": "failed",
            "answer": "Data sensor terakhir belum tersedia. Kirim telemetry sensor terlebih dahulu, lalu ulangi pertanyaan.",
            "mode": "needs_more_data",
            "safe_actions": ["Kirim telemetry sensor terbaru dari device."],
            "data_needed": ["telemetry sensor terakhir"],
            "warning": "Chatbot membutuhkan hasil analisis sensor terakhir sebagai konteks.",
        }

    if not _latest_analysis_success(latest_result):
        update_pipeline_status(
            device_id=device_id,
            request_id=request_id,
            stage="chat_waiting_analysis",
            status="failed",
            message="Result analysis terakhir belum success.",
            progress=0,
        )
        return {
            "version": "1.0",
            "type": "soil_chat_response",
            "request_id": request_id,
            "device_id": device_id,
            "timestamp": now_wib_iso(),
            "status": "failed",
            "answer": "Analisis sensor terakhir belum selesai atau belum berstatus success. Tunggu result analysis/feedback success terlebih dahulu, lalu ulangi pertanyaan.",
            "mode": "needs_more_data",
            "safe_actions": ["Tunggu feedback success dari proses analysis.", "Kirim telemetry baru jika result belum pernah berhasil."],
            "data_needed": ["result analysis dengan status success"],
            "warning": "Chatbot hanya aktif setelah analisis sensor selesai.",
        }

    max_sensor_age = int(_setting_value("chat_max_sensor_age_seconds", 1800))
    sensor_age = _latest_result_age_seconds(latest_result)
    if max_sensor_age > 0 and (sensor_age is None or sensor_age < -300 or sensor_age > max_sensor_age):
        age_text = "tidak diketahui" if sensor_age is None else f"{max(sensor_age, 0) / 60:.1f} menit"
        update_pipeline_status(
            device_id=device_id,
            request_id=request_id,
            stage="chat_waiting_fresh_telemetry",
            status="failed",
            message=f"Data sensor terakhir terlalu lama: {age_text}.",
            progress=0,
        )
        return {
            "version": "1.0",
            "type": "soil_chat_response",
            "request_id": request_id,
            "device_id": device_id,
            "timestamp": now_wib_iso(),
            "status": "failed",
            "answer": "Data sensor terakhir sudah tidak cukup baru untuk konsultasi. Kirim telemetry terbaru lalu ulangi pertanyaan.",
            "mode": "needs_more_data",
            "safe_actions": ["Kirim dan proses telemetry sensor terbaru."],
            "data_needed": ["telemetry sensor terbaru"],
            "warning": f"Usia data sensor: {age_text}. Batas chatbot: {max_sensor_age / 60:.0f} menit.",
        }

    service = await get_rag_service()
    retrieved: list[Any] = []
    relevant_retrieved: list[Any] = []
    selected_context = ""
    source_evidence: list[Dict[str, Any]] = []
    retrieval_info: Dict[str, Any] = {}
    try:
        crop = ((latest_result.get("context") or {}).get("crop") or "").lower().replace(" ", "_")
        query = _build_chat_retrieval_query(question, latest_result, question_mode)
        filters = {
            "crop": crop,
            "topics": _chat_retrieval_topics(question),
            "preferred_doc_types": ["sop_manual", "petunjuk_teknis", "manual_book", "ebook_manual_resmi"],
        }
        if service.retriever is None:
            update_pipeline_status(
                device_id=device_id,
                request_id=request_id,
                stage="chat_retrieval",
                status="failed",
                message="Retriever RAG belum siap.",
                progress=30,
            )
            return _chat_ignored_response(
                request_id=request_id,
                device_id=device_id,
                question=question,
                reason="retriever_not_ready",
                answer="Retriever dokumen RAG belum siap, jadi chatbot tidak membuat jawaban generatif.",
                warning="Retriever belum tersedia.",
                mode="needs_more_data",
            )

        chat_top_k = int(_setting_value("chat_top_k", 6))
        retrieved = _search_retriever_once(
            service.retriever,
            query,
            top_k=chat_top_k,
            metadata_filters=filters,
        )
        base_top_score = _top_base_score(retrieved)
        rerank_top_score = _computed_rerank_score(retrieved[0], filters) if retrieved else None
        min_score = float(_setting_value("chat_min_score", _setting_value("min_score", 0.0)))
        relevant_retrieved = [item for item in retrieved if _get_score(item) >= min_score]
        rag_relevance_ok = bool(relevant_retrieved and base_top_score is not None and base_top_score >= min_score)
        retrieval_info = {
            "query": query,
            "question_mode": question_mode,
            "top_score": base_top_score,
            "base_top_score": base_top_score,
            "rerank_top_score": rerank_top_score,
            "min_score": min_score,
            "rag_relevance_ok": rag_relevance_ok,
            "filters": filters,
        }
        if not rag_relevance_ok:
            update_pipeline_status(
                device_id=device_id,
                request_id=request_id,
                stage="chat_retrieval",
                status="ignored",
                message="Dokumen RAG belum cukup relevan untuk pertanyaan chat.",
                progress=35,
                detail=retrieval_info,
            )
            return _chat_ignored_response(
                request_id=request_id,
                device_id=device_id,
                question=question,
                reason="no_relevant_document",
                answer="Pertanyaan pertanian ini belum ditemukan cukup kuat di dokumen RAG, jadi chatbot tidak membuat jawaban generatif.",
                warning=f"Relevansi dokumen rendah. base_top_score={base_top_score}, min_score={min_score}.",
                mode="needs_more_data",
                retrieval_info=retrieval_info,
            )
        source_evidence = _chat_source_evidence(relevant_retrieved)
        selected_context = service._format_context(relevant_retrieved)
    except Exception as exc:
        logger.warning("Chat retrieval failed device_id=%s err=%s", device_id, exc)
        update_pipeline_status(
            device_id=device_id,
            request_id=request_id,
            stage="chat_retrieval",
            status="failed",
            message=f"Retrieval RAG gagal: {exc}",
            progress=30,
        )
        return _chat_ignored_response(
            request_id=request_id,
            device_id=device_id,
            question=question,
            reason="retrieval_failed",
            answer="Retrieval dokumen RAG gagal, jadi chatbot tidak membuat jawaban generatif.",
            warning=f"Retrieval RAG gagal: {exc}",
        )

    extra_context = _chat_extra_context(payload)
    llm_payload: Dict[str, Any] | None = None
    model_warning = None
    llm_fallback_used = False

    cache_key = _chat_cache_key(device_id, latest_result, question)
    cached_response = await _get_cached_chat_answer(cache_key)
    if cached_response is not None:
        cached_response["request_id"] = request_id
        cached_response["timestamp"] = now_wib_iso()
        cached_response["cache_used"] = True
        cached_response["model_warning"] = "Jawaban dari cache chat untuk result sensor dan pertanyaan yang sama."
        update_pipeline_status(
            device_id=device_id,
            request_id=request_id,
            stage="chat_ready",
            status="success",
            message="Jawaban chat dikirim dari cache.",
            progress=100,
            detail={"cache_used": True},
        )
        return cached_response

    try:
        update_pipeline_status(
            device_id=device_id,
            request_id=request_id,
            stage="chat_llm",
            status="processing",
            message="Membuat jawaban chat dengan OpenRouter.",
            progress=60,
        )
        client = OpenRouterClient()
        raw_answer = await asyncio.wait_for(
            asyncio.to_thread(
                client.generate_answer,
                question=build_chat_prompt(
                    device_id,
                    question,
                    latest_result,
                    selected_context,
                    extra_context,
                    question_mode=question_mode,
                    source_catalog=source_evidence,
                ),
                selected_context=selected_context or "Konteks dokumen RAG tidak tersedia; gunakan data sensor terakhir dan rule engine.",
                model=settings.openrouter_model,
                temperature=0.1,
                system_prompt=build_chat_system_prompt(),
                max_tokens=int(_setting_value("chat_max_answer_tokens", 350)),
                # Ikuti OPENROUTER_JSON_MODE seperti jalur telemetry. Memaksa
                # response_format membuat chat selalu gagal pada model yang tidak
                # mendukung JSON mode; _extract_json_object tetap mem-parse teks.
                use_json_mode=True,
            ),
            timeout=int(_setting_value("llm_timeout_seconds", DEFAULT_LLM_TIMEOUT_SECONDS)),
        )
        extracted = _extract_json_object(raw_answer)
        if not extracted:
            raise ValueError("Model tidak mengembalikan JSON valid.")
        llm_payload = validate_chat_payload(
            extracted,
            allowed_source_ids=[item["source_id"] for item in source_evidence],
            require_grounding=True,
        )
        # Semua angka di jawaban (bukan hanya pertanyaan angka/standar) harus ada di
        # dokumen, pertanyaan, atau data sensor bila pertanyaannya tentang lahan saat ini.
        numeric_grounding_parts = [selected_context, question, json.dumps(extra_context or {}, ensure_ascii=False)]
        if _chat_uses_sensor_context(question, question_mode):
            numeric_grounding_parts.append(json.dumps(latest_result.get("sensor") or {}, ensure_ascii=False))
        unsupported_numbers = _chat_unsupported_numeric_claims(
            llm_payload["answer"], "\n".join(numeric_grounding_parts)
        )
        if unsupported_numbers:
            raise ValueError(
                "Jawaban LLM memuat angka yang tidak ditemukan pada chunk RAG: "
                + ", ".join(unsupported_numbers)
            )
    except Exception as exc:
        model_warning = str(exc)
        logger.warning("Chat LLM fallback used device_id=%s err=%s", device_id, exc)
        llm_payload = _fallback_chat_answer(question, latest_result, extra_context)
        llm_fallback_used = True

    cited_source_ids = set(llm_payload.get("grounding_source_ids") or [])
    cited_evidence = [item for item in source_evidence if item.get("source_id") in cited_source_ids]
    source_docs = _unique_preserve(
        [str(item.get("document") or "") for item in cited_evidence if item.get("document")]
    )

    response = {
        "version": "1.1",
        "type": "soil_chat_response",
        "request_id": request_id,
        "device_id": device_id,
        "timestamp": now_wib_iso(),
        "status": "partial_success" if llm_fallback_used else "success",
        "question": question,
        "answer": llm_payload["answer"],
        "mode": llm_payload["mode"],
        "question_mode": question_mode,
        "safe_actions": llm_payload["safe_actions"],
        "data_needed": llm_payload["data_needed"],
        "warning": llm_payload["warning"],
        "document_gap": llm_payload.get("document_gap") or "",
        "based_on": "sensor_terakhir_rule_engine" if llm_fallback_used else "sensor_terakhir_rule_engine_rag",
        "rag_grounded": bool(cited_evidence) and not llm_fallback_used,
        "grounding_source_ids": llm_payload.get("grounding_source_ids") or [],
        "latest_result_timestamp": ((latest_result.get("meta") or {}).get("timestamp")),
        "source_documents": source_docs[:4],
        "source_evidence": cited_evidence[:4],
        "source_evidence_text": _join_text(
            [
                (
                    f"{item.get('source_id')} | {item.get('document_title')} | "
                    f"halaman {item.get('page_start')} | chunk {item.get('chunk_id')} | "
                    f"score {item.get('score')} | {item.get('excerpt')}"
                )
                for item in cited_evidence[:4]
            ]
        ),
        "retrieval": retrieval_info,
        "model_warning": model_warning,
        "cache_used": False,
    }
    if not llm_fallback_used:
        # Fallback tidak di-cache agar pertanyaan yang sama dicoba ulang ke LLM
        # setelah layanan pulih, bukan terkunci pada jawaban rule engine.
        await _set_cached_chat_answer(cache_key, response)
    update_pipeline_status(
        device_id=device_id,
        request_id=request_id,
        stage="chat_ready",
        status="success",
        message="Jawaban chat siap.",
        progress=100,
        detail={"cache_used": False, "model_warning": model_warning},
    )
    return response


async def get_rag_service() -> RAGService:
    global _rag_service
    if _rag_service is not None:
        return _rag_service

    async with _rag_lock:
        if _rag_service is None:
            logger.info("Loading/building RAG index for MQTT processor...")
            service = RAGService()
            await asyncio.to_thread(service.load_or_build_index)
            _rag_service = service
            logger.info("RAG index loaded/built for MQTT processor.")
    return _rag_service


async def process_telemetry(device_id: str, topic: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Process one MQTT telemetry payload.

    Mode default mengutamakan result yang tetap tersedia:
    - telemetry tidak valid diblokir sebelum rule engine/RAG;
    - retrieval dan LLM tetap dicoba;
    - bila LLM gagal, rule engine menghasilkan fallback dengan model_warning;
    - strict RAG+LLM tetap dapat diaktifkan melalui RAG_REQUIRE_LLM_SUCCESS=true.
    """
    logger.info("process_telemetry started device_id=%s topic=%s", device_id, topic)
    update_pipeline_status(
        device_id=device_id,
        request_id=payload.get("request_id") if isinstance(payload, dict) else None,
        stage="telemetry_received",
        status="processing",
        message="Telemetry diterima dan mulai divalidasi.",
        progress=10,
    )
    warnings = validate_telemetry(payload)
    rag_request = build_soil_rag_request(device_id=device_id, payload=payload, warnings=warnings)
    request_id = rag_request.get("request_id")
    update_pipeline_status(
        device_id=device_id,
        request_id=request_id,
        stage="analyzing",
        status="processing",
        message="Rule engine dan RAG analysis berjalan.",
        progress=25,
        detail={"warnings": len(warnings)},
    )
    rule_analysis = build_rule_based_analysis(rag_request, warnings=warnings)
    logger.info(
        "Rule engine completed device_id=%s crop=%s growth_stage=%s warnings=%s",
        device_id,
        (rag_request.get("crop_context") or {}).get("crop"),
        (rag_request.get("crop_context") or {}).get("growth_stage"),
        len(warnings),
    )

    service = await get_rag_service()
    if service.retriever is None:
        raise RuntimeError("Retriever belum siap. Jalankan build_index.py atau pastikan PDF tersedia di data/pdfs.")
    logger.info("RAG service ready device_id=%s", device_id)

    retrieved: list[Any] = []
    normalized_sources: list[Dict[str, Any]] = []
    retrieval_queries: list[str] = []
    metadata_filters: Dict[str, Any] = {}
    retrieval_warning: Optional[str] = None
    rag_relevance_ok = False
    cache_used = False
    cache_mode = "none"

    llm_called = False
    llm_skip_reason: Optional[str] = None
    raw_answer = ""
    llm_payload: Optional[Dict[str, Any]] = None
    llm_error: Optional[str] = None
    llm_timeout_fallback_used = False

    strict_result_required = bool(_setting_value("rag_require_llm_success", False))
    require_relevant_sources = bool(_setting_value("rag_require_relevant_sources", True))
    fallback_on_llm_timeout = bool(_setting_value("rag_fallback_on_llm_timeout", True))

    if strict_result_required:
        should_call, reason = True, "strict_rag_llm_required"
        llm_skip_reason = None
    else:
        should_call, reason = await should_call_rag_llm(device_id, rule_analysis)
        llm_skip_reason = None if should_call else reason

    # Retrieval sekarang tetap dicoba lebih awal. Ini cepat dibanding LLM dan
    # membuat sources/retrieval_info tetap terisi pada kasus debounce.
    try:
        logger.info("RAG retrieval started device_id=%s", device_id)
        update_pipeline_status(
            device_id=device_id,
            request_id=request_id,
            stage="rag_retrieval",
            status="processing",
            message="Mencari dokumen RAG relevan.",
            progress=45,
        )
        retrieved, retrieval_queries, metadata_filters = retrieve_with_multi_query(service, rag_request, rule_analysis)
        normalized_sources = _normalize_sources_from_items(retrieved, metadata_filters=metadata_filters)

        top_score = _computed_rerank_score(retrieved[0], metadata_filters) if retrieved else None
        base_top_score = _top_base_score(retrieved)
        min_score = float(_setting_value("min_score", 0.0))
        # Relevance gate memakai cosine/base score. Rerank score mengandung bonus
        # crop/doc-type/authority dan hanya layak dipakai untuk ordering.
        rag_relevance_ok = bool(
            retrieved
            and base_top_score is not None
            and base_top_score >= min_score
        )
        logger.info(
            "RAG retrieval completed device_id=%s results=%s base_top_score=%s rerank_top_score=%s min_score=%s relevant=%s",
            device_id,
            len(retrieved),
            base_top_score,
            top_score,
            min_score,
            rag_relevance_ok,
        )
        update_pipeline_status(
            device_id=device_id,
            request_id=request_id,
            stage="rag_retrieval",
            status="success" if rag_relevance_ok else "warning",
            message="Retrieval RAG selesai.",
            progress=60,
            detail={
                "base_top_score": base_top_score,
                "rerank_top_score": top_score,
                "min_score": min_score,
                "rag_relevance_ok": rag_relevance_ok,
            },
        )

        if not rag_relevance_ok:
            retrieval_warning = (
                f"Relevansi RAG rendah. base_top_score={base_top_score}, "
                f"rerank_top_score={top_score}, min_score={min_score}. "
                "Konteks dokumen tidak cukup kuat untuk dijadikan dasar LLM."
            )
            logger.warning("Low RAG relevance device_id=%s %s", device_id, retrieval_warning)
            # Jangan tampilkan source low-score sebagai sumber rekomendasi.
            normalized_sources = []
    except Exception as exc:
        retrieval_warning = f"Retrieval RAG gagal: {exc}"
        logger.exception("Retriever failed device_id=%s", device_id)

    if retrieval_warning:
        rag_request["data_quality"].setdefault("warnings", []).append(retrieval_warning)
        if rag_request["data_quality"].get("status") == "valid":
            rag_request["data_quality"]["status"] = "valid_with_warning"

    if strict_result_required and require_relevant_sources:
        if retrieval_warning:
            raise RuntimeError(f"RAG retrieval gagal/tidak layak untuk result: {retrieval_warning}")
        if not rag_relevance_ok:
            top_score = _computed_rerank_score(retrieved[0], metadata_filters) if retrieved else None
            base_top_score = _top_base_score(retrieved)
            min_score = float(_setting_value("min_score", 0.0))
            raise RuntimeError(
                "RAG retrieval belum cukup relevan, sehingga result tidak dikirim. "
                f"base_top_score={base_top_score}, rerank_top_score={top_score}, min_score={min_score}."
            )
        if not normalized_sources:
            raise RuntimeError("RAG retrieval tidak menghasilkan sumber dokumen valid, sehingga result tidak dikirim.")

    retrieved_for_confidence = retrieved

    if should_call:
        llm_called = True
        try:
            if rag_relevance_ok:
                selected_context = service._format_context(retrieved)
            else:
                selected_context = (
                    "Tidak ada konteks dokumen yang cukup relevan. "
                    "Gunakan hanya rule engine dan nyatakan keterbatasan referensi."
                )

            llm_question = build_llm_question(rag_request, rule_analysis)
            client = OpenRouterClient()
            timeout_seconds = int(_setting_value("llm_timeout_seconds", DEFAULT_LLM_TIMEOUT_SECONDS))
            logger.info(
                "OpenRouter call started device_id=%s model=%s timeout=%ss",
                device_id,
                settings.openrouter_model,
                timeout_seconds,
            )

            try:
                update_pipeline_status(
                    device_id=device_id,
                    request_id=request_id,
                    stage="llm_generation",
                    status="processing",
                    message="OpenRouter sedang membuat jawaban JSON.",
                    progress=75,
                )
                raw_answer = await asyncio.wait_for(
                    asyncio.to_thread(
                        client.generate_answer,
                        question=llm_question,
                        selected_context=selected_context,
                        model=settings.openrouter_model,
                        temperature=RAG_TEMPERATURE,
                        system_prompt=soil_json_system_prompt(),
                        max_tokens=RAG_MAX_ANSWER_TOKENS,
                        use_json_mode=True,
                    ),
                    timeout=timeout_seconds,
                )
            except asyncio.TimeoutError:
                llm_error = (
                    f"LLM timeout setelah {timeout_seconds} detik. "
                    "Result memakai fallback rule engine karena RAG retrieval sudah relevan."
                )
                logger.warning("OpenRouter timeout device_id=%s timeout=%s", device_id, timeout_seconds)
                if strict_result_required and not fallback_on_llm_timeout:
                    raise RuntimeError(llm_error)
                llm_timeout_fallback_used = True
            else:
                logger.info("OpenRouter call completed device_id=%s response_chars=%s", device_id, len(raw_answer or ""))
                update_pipeline_status(
                    device_id=device_id,
                    request_id=request_id,
                    stage="llm_generation",
                    status="success",
                    message="OpenRouter selesai merespons.",
                    progress=88,
                )
                extracted = _extract_json_object(raw_answer)
                if extracted is None:
                    llm_error = "Model tidak mengembalikan JSON valid. Result tidak dikirim karena mode strict RAG+LLM aktif."
                    logger.warning("OpenRouter returned non-JSON answer. Result blocked in strict mode.")
                    if strict_result_required:
                        raise RuntimeError(llm_error)
                else:
                    valid_schema, schema_error = validate_llm_payload(
                        extracted,
                        allowed_source_ids=[f"S{index}" for index in range(1, len(retrieved) + 1)],
                        require_grounding=rag_relevance_ok,
                    )
                    unsupported_numbers = (
                        _telemetry_unsupported_numbers(extracted, selected_context, llm_question)
                        if valid_schema
                        else []
                    )
                    if valid_schema and unsupported_numbers:
                        # Angka (mis. dosis) yang tidak ada di dokumen maupun data sensor/rule
                        # engine dianggap karangan: jawaban LLM tidak dipakai.
                        valid_schema = False
                        schema_error = (
                            "Jawaban LLM memuat angka yang tidak ditemukan pada dokumen atau data sensor: "
                            + ", ".join(unsupported_numbers)
                        )
                    if not valid_schema:
                        llm_error = f"JSON LLM tidak sesuai schema: {schema_error}. Result tidak dikirim karena mode strict RAG+LLM aktif."
                        logger.warning("OpenRouter returned invalid schema: %s", schema_error)
                        if strict_result_required:
                            raise RuntimeError(llm_error)
                    else:
                        llm_payload = sanitize_llm_payload_for_current_rule(
                            extracted,
                            rag_request,
                            rule_analysis,
                        )
                        await mark_llm_called(device_id, rule_analysis)
                        await set_cached_rag_bundle(
                            device_id,
                            rule_analysis,
                            rag_request=rag_request,
                            llm_payload=llm_payload,
                            raw_answer=raw_answer,
                            sources=normalized_sources,
                            retrieval_queries=retrieval_queries,
                            metadata_filters=metadata_filters,
                            rag_relevance_ok=rag_relevance_ok,
                            top_score=_computed_rerank_score(retrieved[0], metadata_filters) if retrieved else None,
                        )

        except Exception as exc:
            timeout_like = _is_timeout_exception(exc)
            if timeout_like and fallback_on_llm_timeout and rag_relevance_ok:
                llm_timeout_fallback_used = True
                llm_error = (
                    f"OpenRouter timeout: {exc}. "
                    "Result memakai fallback rule engine karena retrieval RAG tetap relevan."
                )
                logger.warning("OpenRouter client timeout fallback device_id=%s err=%s", device_id, exc)
            else:
                llm_error = f"Gagal memanggil/parse OpenRouter atau retrieval RAG: {exc}"
            if strict_result_required and not llm_timeout_fallback_used:
                logger.warning("Strict RAG+LLM failed. Result not published device_id=%s err=%s", device_id, exc)
                raise RuntimeError(llm_error) from exc
            if not llm_timeout_fallback_used:
                # Non-strict fallback: rule engine + agronomy engine tetap menghasilkan output.
                logger.warning("OpenRouter/RAG fallback used device_id=%s err=%s", device_id, exc)
    else:
        if strict_result_required:
            raise RuntimeError("LLM tidak dipanggil karena debounce, sehingga result tidak dikirim dalam mode strict RAG+LLM.")
        retrieval_warning = (
            (retrieval_warning + " " if retrieval_warning else "")
            + f"LLM dilewati karena debounce; retrieval tetap diproses. reason={reason}"
        )

    # Jika non-strict dan LLM tidak dipanggil, timeout, non-JSON, atau invalid schema, pakai cache
    # untuk fingerprint yang sama agar rag_answer tidak kosong/template.
    if llm_payload is None:
        if strict_result_required and not llm_timeout_fallback_used:
            raise RuntimeError("LLM belum menghasilkan payload JSON valid, sehingga result tidak dikirim dalam mode strict RAG+LLM.")
        # Timeout juga memakai cache: sebelumnya cabang ini dilewati saat timeout,
        # sehingga rag_answer kosong tepat ketika cache paling dibutuhkan.
        (
            normalized_sources,
            retrieval_queries,
            metadata_filters,
            retrieval_warning,
            cached_payload,
            cached_raw_answer,
            cache_used,
            cache_mode,
        ) = await apply_cached_rag_bundle(
            device_id,
            rule_analysis,
            rag_request=rag_request,
            normalized_sources=normalized_sources,
            retrieval_queries=retrieval_queries,
            metadata_filters=metadata_filters,
            retrieval_warning=retrieval_warning,
            llm_skip_reason=llm_skip_reason or reason,
        )
        if cached_payload is not None:
            llm_payload = cached_payload
            raw_answer = cached_raw_answer
            # Cache valid dianggap cukup untuk menghindari partial_success yang tidak perlu
            # pada kasus debounce. Jika error aktual terjadi saat LLM dipanggil, tetap catat
            # sebagai warning retrieval/model_usage, bukan error utama UI.
            if not should_call:
                llm_error = None

    retrieval_info = {
        "queries": retrieval_queries,
        "metadata_filters": metadata_filters,
        "top_score": _computed_rerank_score(retrieved[0], metadata_filters) if retrieved else None,
        "base_top_score": _top_base_score(retrieved),
        "min_score": float(_setting_value("min_score", 0.0)),
        "confidence_reference_score": float(_setting_value("rag_confidence_reference_score", DEFAULT_RAG_CONFIDENCE_REFERENCE_SCORE)),
        "rag_relevance_ok": rag_relevance_ok,
        "warning": retrieval_warning,
        "cache_used": cache_used,
        "cache_mode": cache_mode,
    }

    confidence = build_confidence(
        rag_request=rag_request,
        retrieved=retrieved_for_confidence,
        llm_ok=llm_payload is not None and llm_error is None,
        rag_relevance_ok=rag_relevance_ok,
        llm_called=llm_called,
        cache_used=cache_used,
        cache_mode=cache_mode,
        metadata_filters=metadata_filters,
    )

    full_response = build_response(
        rag_request=rag_request,
        rule_analysis=rule_analysis,
        sources=normalized_sources,
        llm_payload=llm_payload,
        raw_answer=raw_answer,
        llm_error=llm_error,
        confidence=confidence,
        retrieval_info=retrieval_info,
        llm_called=llm_called,
        llm_skip_reason=llm_skip_reason,
    )

    kodular_response = build_kodular_response(full_response)
    # Info cache ditambahkan di output 2-level agar Kodular/debug bisa melihat sumber jawaban.
    kodular_response.setdefault("source", {})["cache_used"] = cache_used
    kodular_response.setdefault("source", {})["cache_mode"] = cache_mode
    kodular_response.setdefault("source", {})["retrieval_queries_text"] = _join_text(retrieval_queries, sep=" | ")
    update_pipeline_status(
        device_id=device_id,
        request_id=kodular_response.get("request_id") or (kodular_response.get("meta") or {}).get("request_id"),
        stage="result_success",
        status="success",
        message="Result analysis berhasil dibuat.",
        progress=100,
        detail={
            "soil_health_score": kodular_response.get("soil_health_score"),
            "confidence_score": kodular_response.get("confidence_score"),
        },
    )
    return kodular_response


# ==========================================================
# Feedback response
# ==========================================================


def make_feedback(
    device_id: str,
    level: str,
    status: str,
    message: str,
    request_id: str | None = None,
    code: str | None = None,
    stage: str | None = None,
    progress: int | None = None,
    detail: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    data: Dict[str, Any] = {
        "version": "1.6",
        "message_id": f"fb-{int(time.time())}-{uuid4().hex[:8]}",
        "request_id": request_id,
        "device_id": device_id,
        "timestamp": now_wib_iso(),
        "type": "rag_feedback",
        "level": level,
        "status": status,
        "message": message,
    }
    if stage:
        data["stage"] = stage
    if progress is not None:
        data["progress"] = max(0, min(100, int(progress)))
    if detail:
        data["detail"] = detail
    if code:
        if level == "error":
            data["error"] = {"code": code, "message": message}
        elif level == "warning":
            data["warning"] = {"code": code, "message": message}
    return data


# ==========================================================
# Offline evaluation helpers
# Jalankan manual dari shell/dev notebook untuk uji rule engine tanpa MQTT/LLM:
#   python -m app.mqtt_processor
# atau panggil run_offline_rule_engine_evaluation()
# ==========================================================

OFFLINE_EVAL_CASES: list[Dict[str, Any]] = [
    {
        "name": "padi_vegetatif_p_tinggi_k_tinggi",
        "payload": {
            "id": "SS8IN12462",
            "t": 23.9,
            "h": 45.0,
            "ec": 1362,
            "ph": 7.5,
            "n": 68,
            "p": 96,
            "k": 215,
            "f": 748,
            "lat": 3.60645,
            "lon": 98.71109,
            "crop": "padi",
            "growth_stage": "vegetatif",
        },
        "expected": {
            "ph": {"status_in": ["agak_basa", "optimal_awal"]},
            "phosphorus": {"status_in": ["sangat_tinggi", "tinggi"]},
            "potassium": {"status_in": ["tinggi", "cukup"]},
        },
    },
    {
        "name": "cabai_merah_ph_asam_n_rendah",
        "payload": {
            "id": "TEST-CABAI-1",
            "t": 28.0,
            "h": 55.0,
            "ec": 700,
            "ph": 5.2,
            "n": 20,
            "p": 25,
            "k": 160,
            "f": 420,
            "crop": "cabai_merah",
            "growth_stage": "vegetatif",
        },
        "expected": {
            "ph": {"status_in": ["asam", "agak_asam"]},
            "nitrogen": {"status_in": ["rendah"]},
        },
    },
]


def evaluate_rule_engine_payload(payload: Dict[str, Any], device_id: str = "offline-device") -> Dict[str, Any]:
    warnings = validate_telemetry(payload)
    request = build_soil_rag_request(device_id=device_id, payload=payload, warnings=warnings)
    analysis = build_rule_based_analysis(request, warnings=warnings)
    return {
        "warnings": warnings,
        "request": request,
        "analysis": analysis,
        "farmer_summary": build_farmer_summary(request, analysis),
    }


def run_offline_rule_engine_evaluation() -> Dict[str, Any]:
    results: list[Dict[str, Any]] = []
    passed = 0

    for case in OFFLINE_EVAL_CASES:
        name = case["name"]
        try:
            result = evaluate_rule_engine_payload(case["payload"], device_id=str(case["payload"].get("id", "offline-device")))
            pa = result["analysis"]["parameter_analysis"]
            checks: list[Dict[str, Any]] = []
            ok = True

            for param, expectation in case.get("expected", {}).items():
                actual_status = pa[param]["status"]
                allowed = expectation.get("status_in", [])
                check_ok = actual_status in allowed
                checks.append({
                    "param": param,
                    "actual_status": actual_status,
                    "allowed_statuses": allowed,
                    "passed": check_ok,
                })
                if not check_ok:
                    ok = False

            if ok:
                passed += 1

            results.append({
                "name": name,
                "passed": ok,
                "checks": checks,
                "farmer_summary": result["farmer_summary"],
            })
        except Exception as exc:
            results.append({
                "name": name,
                "passed": False,
                "error": str(exc),
            })

    return {
        "passed": passed,
        "total": len(OFFLINE_EVAL_CASES),
        "results": results,
    }


if __name__ == "__main__":
    print(json.dumps(run_offline_rule_engine_evaluation(), ensure_ascii=False, indent=2))
