from __future__ import annotations

import os
from dotenv import load_dotenv

from app.config import settings

load_dotenv()


def _get_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _get_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return int(value)


def _get_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return float(value)


def _get_str(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


# =========================
# MQTT Broker Configuration
# =========================
BROKER = (os.getenv("MQTT_BROKER") or os.getenv("BROKER", "localhost")).strip()
PORT = _get_int("MQTT_PORT", _get_int("PORT", 1883))

USERNAME = os.getenv("MQTT_USERNAME", "").strip()
PASSWORD = os.getenv("MQTT_PASSWORD", "").strip()

CLIENT_ID = (os.getenv("MQTT_CLIENT_ID") or os.getenv("CLIENT_ID", "rag-mqtt-server")).strip()
KEEPALIVE = _get_int("MQTT_KEEPALIVE", _get_int("KEEPALIVE", 60))

# =========================
# MQTT Topic Configuration
# =========================
# Dua format didukung:
# 1) legacy/compact, cocok dengan device Anda saat ini:
#    pkmunimed/{device_id}/SmartSoilsense-BIMA-telemetry
#    pkmunimed/{device_id}/SmartSoilsense-BIMA-result
#    pkmunimed/{device_id}/SmartSoilsense-BIMA-feedback
#
# 2) path/clean, lebih rapi untuk pengembangan berikutnya:
#    pkmunimed/{device_id}/SmartSoilsense-BIMA/telemetry
#    pkmunimed/{device_id}/SmartSoilsense-BIMA/result
#    pkmunimed/{device_id}/SmartSoilsense-BIMA/feedback
#
# Set MQTT_TOPIC_STYLE=path bila firmware/device sudah mengikuti format path.
MQTT_TOPIC_STYLE = _get_str("MQTT_TOPIC_STYLE", "legacy").lower()
MQTT_TOPIC_NAMESPACE = _get_str("MQTT_TOPIC_NAMESPACE", "pkmunimed")
MQTT_PROJECT_SLUG = _get_str("MQTT_PROJECT_SLUG", "SmartSoilsense-BIMA")

if MQTT_TOPIC_STYLE == "path":
    DEFAULT_TOPIC_TELEMETRY = f"{MQTT_TOPIC_NAMESPACE}/+/{MQTT_PROJECT_SLUG}/telemetry"
    DEFAULT_TOPIC_RESPONSE = f"{MQTT_TOPIC_NAMESPACE}/{{device_id}}/{MQTT_PROJECT_SLUG}/result"
    DEFAULT_TOPIC_FEEDBACK = f"{MQTT_TOPIC_NAMESPACE}/{{device_id}}/{MQTT_PROJECT_SLUG}/feedback"
    DEFAULT_TOPIC_CHAT = f"{MQTT_TOPIC_NAMESPACE}/+/{MQTT_PROJECT_SLUG}/chat"
    DEFAULT_TOPIC_CHAT_RESPONSE = f"{MQTT_TOPIC_NAMESPACE}/{{device_id}}/{MQTT_PROJECT_SLUG}/chat-result"
else:
    DEFAULT_TOPIC_TELEMETRY = f"{MQTT_TOPIC_NAMESPACE}/+/{MQTT_PROJECT_SLUG}-telemetry"
    DEFAULT_TOPIC_RESPONSE = f"{MQTT_TOPIC_NAMESPACE}/{{device_id}}/{MQTT_PROJECT_SLUG}-result"
    DEFAULT_TOPIC_FEEDBACK = f"{MQTT_TOPIC_NAMESPACE}/{{device_id}}/{MQTT_PROJECT_SLUG}-feedback"
    DEFAULT_TOPIC_CHAT = f"{MQTT_TOPIC_NAMESPACE}/+/{MQTT_PROJECT_SLUG}-chat"
    DEFAULT_TOPIC_CHAT_RESPONSE = f"{MQTT_TOPIC_NAMESPACE}/{{device_id}}/{MQTT_PROJECT_SLUG}-chat-result"

TOPIC_TELEMETRY = os.getenv("TOPIC_TELEMETRY", DEFAULT_TOPIC_TELEMETRY).strip()
TOPIC_RESPONSE = os.getenv("TOPIC_RESPONSE", DEFAULT_TOPIC_RESPONSE).strip()
TOPIC_FEEDBACK = os.getenv("TOPIC_FEEDBACK", DEFAULT_TOPIC_FEEDBACK).strip()
TOPIC_CHAT = os.getenv("TOPIC_CHAT", DEFAULT_TOPIC_CHAT).strip()
TOPIC_CHAT_RESPONSE = os.getenv("TOPIC_CHAT_RESPONSE", DEFAULT_TOPIC_CHAT_RESPONSE).strip()

# =========================
# MQTT Runtime Configuration
# =========================
# QoS 1 lebih aman untuk telemetry/result/feedback karena Kodular menunggu status.
QOS = _get_int("QOS", _get_int("MQTT_QOS", 1))
PUBLISH_RETAIN = _get_bool("PUBLISH_RETAIN", False)
MQTT_RECONNECT_DELAY_MIN = _get_int("MQTT_RECONNECT_DELAY_MIN", 1)
MQTT_RECONNECT_DELAY_MAX = _get_int("MQTT_RECONNECT_DELAY_MAX", 30)
MQTT_TLS_ENABLED = _get_bool("MQTT_TLS_ENABLED", False)
MQTT_TLS_CA_CERT = _get_str("MQTT_TLS_CA_CERT", "")
MQTT_TLS_INSECURE = _get_bool("MQTT_TLS_INSECURE", False)

# =========================
# Worker / Queue Configuration
# =========================
MAX_CONCURRENCY = _get_int("MAX_CONCURRENCY", 5)
WORKER_COUNT = _get_int("WORKER_COUNT", 3)
QUEUE_MAXSIZE = _get_int("QUEUE_MAXSIZE", 1000)

# =========================
# MQTT Rate Limit Configuration
# =========================
# Mencegah satu device/topic membanjiri queue RAG/LLM.
# Set 0 atau angka negatif untuk mematikan rate limit.
MQTT_MAX_MESSAGES_PER_MINUTE = _get_int("MQTT_MAX_MESSAGES_PER_MINUTE", 6)
MQTT_CHAT_MAX_MESSAGES_PER_MINUTE = _get_int("MQTT_CHAT_MAX_MESSAGES_PER_MINUTE", 6)
MQTT_RATE_LIMIT_SCOPE = _get_str("MQTT_RATE_LIMIT_SCOPE", "device").lower()
MQTT_PROCESSING_TIMEOUT_SECONDS = _get_int("MQTT_PROCESSING_TIMEOUT_SECONDS", 120)
MQTT_QUEUE_WARN_SIZE = _get_int("MQTT_QUEUE_WARN_SIZE", max(10, int(QUEUE_MAXSIZE * 0.7)))
MQTT_QUEUE_LOG_INTERVAL_SECONDS = _get_int("MQTT_QUEUE_LOG_INTERVAL_SECONDS", 30)
MQTT_MAX_PAYLOAD_BYTES = _get_int("MQTT_MAX_PAYLOAD_BYTES", 16384)
MQTT_CHAT_MAX_QUESTION_CHARS = _get_int("MQTT_CHAT_MAX_QUESTION_CHARS", 1000)
MQTT_DUPLICATE_WINDOW_SECONDS = _get_int("MQTT_DUPLICATE_WINDOW_SECONDS", 10)

# =========================
# Crop defaults for enriched RAG request
# =========================
# Satu sumber dengan app.config.settings agar default tidak saling berbeda.
DEFAULT_CROP = settings.default_crop
DEFAULT_GROWTH_STAGE = settings.default_growth_stage
DEFAULT_FIELD_ID = os.getenv("DEFAULT_FIELD_ID", "lahan_1")
DEFAULT_BLOCK_ID = os.getenv("DEFAULT_BLOCK_ID", "blok_a")

# =========================
# RAG output behaviour
# =========================
# Nilai ini dibaca sekali di app.config.settings. Nama konstanta dipertahankan
# agar import lama di mqtt_processor tetap berjalan.
RAG_MAX_ANSWER_TOKENS = settings.rag_max_answer_tokens
RAG_TEMPERATURE = settings.rag_temperature
RAG_LANGUAGE = settings.rag_language
RAG_ANSWER_STYLE = settings.rag_answer_style

# =========================
# Optional latest JSON file output for dashboard/debugging
# =========================
WEB_OUTPUT_ENABLED = _get_bool("WEB_OUTPUT_ENABLED", True)
WEB_OUTPUT_DIR = os.getenv("WEB_OUTPUT_DIR", "web_data")
WEB_OUTPUT_BASENAME = os.getenv("WEB_OUTPUT_BASENAME", "latest")
WEB_OUTPUT_PER_DEVICE = _get_bool("WEB_OUTPUT_PER_DEVICE", True)

if __name__ == "__main__":
    print("BROKER:", repr(BROKER))
    print("PORT:", PORT)
    print("USERNAME:", repr(USERNAME))
    print("PASSWORD_LEN:", len(PASSWORD))
    print("CLIENT_ID:", repr(CLIENT_ID))
    print("MQTT_TOPIC_STYLE:", repr(MQTT_TOPIC_STYLE))
    print("TOPIC_TELEMETRY:", repr(TOPIC_TELEMETRY))
    print("TOPIC_RESPONSE:", repr(TOPIC_RESPONSE))
    print("TOPIC_FEEDBACK:", repr(TOPIC_FEEDBACK))
