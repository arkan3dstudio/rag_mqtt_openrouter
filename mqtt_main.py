from __future__ import annotations

import asyncio
import logging
import signal

from logging_setup import setup_logging
from app.config import is_invalid_api_key, is_placeholder, settings
from mqtt_config import BROKER, PORT, USERNAME, PASSWORD, KEEPALIVE, WORKER_COUNT
from mqtt_handler import MqttApp
from mqtt_processor import get_rag_service


def validate_startup_config(logger: logging.Logger) -> None:
    """Fail fast on missing required config instead of failing mid-pipeline."""
    errors: list[str] = []
    if is_placeholder(BROKER):
        errors.append("MQTT_BROKER belum diisi di .env.")
    if not (0 < int(PORT) < 65536):
        errors.append(f"MQTT_PORT tidak valid: {PORT}.")
    if USERNAME and is_placeholder(USERNAME):
        errors.append("MQTT_USERNAME masih berisi nilai contoh dari .env.example.")
    if PASSWORD and is_placeholder(PASSWORD):
        errors.append("MQTT_PASSWORD masih berisi nilai contoh dari .env.example.")

    if is_invalid_api_key(settings.openrouter_api_key):
        message = "OPENROUTER_API_KEY belum diisi atau masih placeholder (bukan token OpenRouter yang valid)."
        if settings.rag_require_llm_success:
            errors.append(message + " RAG_REQUIRE_LLM_SUCCESS=true membutuhkan LLM.")
        else:
            logger.warning(
                "%s Worker tetap berjalan, tetapi result hanya memakai fallback rule engine.",
                message,
            )

    if errors:
        for error in errors:
            logger.error("Konfigurasi tidak valid: %s", error)
        raise SystemExit("Startup dibatalkan: perbaiki konfigurasi .env lalu jalankan ulang.")


async def main():
    setup_logging()
    logger = logging.getLogger("mqtt_main")
    validate_startup_config(logger)

    app = MqttApp()
    loop = asyncio.get_running_loop()
    app.setup(USERNAME, PASSWORD, loop)

    stop_event = asyncio.Event()

    def _request_shutdown():
        logger.info("Shutdown signal received.")
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_shutdown)
        except NotImplementedError:
            # Windows fallback
            pass

    mqtt_loop_started = False
    try:
        logger.info("Connecting to MQTT broker %s:%s", BROKER, PORT)
        app.client.connect(BROKER, PORT, KEEPALIVE)
        app.client.loop_start()
        mqtt_loop_started = True

        if settings.rag_preload_on_startup:
            logger.info(
                "Preloading RAG index before starting workers timeout=%ss...",
                settings.rag_startup_timeout_seconds,
            )
            try:
                await asyncio.wait_for(
                    get_rag_service(),
                    timeout=max(settings.rag_startup_timeout_seconds, 1),
                )
            except Exception:
                logger.exception("RAG index preload failed.")
                if settings.rag_preload_required:
                    raise
            else:
                logger.info("RAG index preload completed. MQTT workers can process telemetry.")

        app.worker_tasks = [
            asyncio.create_task(app.worker(), name=f"worker-{i+1}")
            for i in range(WORKER_COUNT)
        ]
        app.workers_ready = True
        await stop_event.wait()
    finally:
        logger.info("Stopping MQTT RAG application...")
        app.workers_ready = False
        for task in app.worker_tasks:
            task.cancel()
        await asyncio.gather(*app.worker_tasks, return_exceptions=True)
        if mqtt_loop_started:
            app.client.loop_stop()
            app.client.disconnect()
        logger.info("MQTT RAG application stopped.")


if __name__ == "__main__":
    asyncio.run(main())
