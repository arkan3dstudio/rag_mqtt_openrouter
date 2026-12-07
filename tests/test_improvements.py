"""Regression tests for the fixes made during the full-project review."""

from __future__ import annotations

import json
import time
import unittest
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

import mqtt_processor
from mqtt_handler import MqttApp
from mqtt_processor import (
    build_llm_question,
    build_rule_based_analysis,
    build_soil_rag_request,
    normalize_growth_stage,
    now_wib_iso,
    process_chat_question,
    record_request_event,
    set_cached_rag_bundle,
    validate_telemetry,
)


def _payload(**overrides):
    payload = {
        "id": "TEST-IMPROVE-1",
        "t": 28.3,
        "h": 55.8,
        "ec": 956,
        "ph": 6.3,
        "n": 74,
        "p": 35,
        "k": 177,
        "f": 689,
        "crop": "padi",
        "growth_stage": "vegetatif",
    }
    payload.update(overrides)
    return payload


class _FakeRetriever:
    def search(self, question, top_k=5, filters=None):
        return [
            {
                "score": 0.30,
                "source": "data/pdfs/manual-padi.pdf",
                "chunk_id": 1,
                "text": "Panduan pemupukan dan pengairan padi.",
                "metadata": {
                    "crop": "padi",
                    "doc_type": "manual_book",
                    "source_type": "ebook_manual_resmi",
                    "authority": "A",
                },
            }
        ]


class _FakeService:
    retriever = _FakeRetriever()

    @staticmethod
    def _format_context(retrieved):
        return "Konteks manual padi."


class GrowthStageNormalizationTests(unittest.TestCase):
    def test_ui_labels_map_to_internal_stage(self):
        self.assertEqual(normalize_growth_stage("Awal Tanam"), "awal_tanam")
        self.assertEqual(normalize_growth_stage("awal-tanam"), "awal_tanam")
        self.assertEqual(normalize_growth_stage("Pertumbuhan Daun/Batang"), "vegetatif")
        self.assertEqual(normalize_growth_stage("Pematangan / Menjelang Panen"), "pematangan")
        self.assertEqual(normalize_growth_stage(None, default="vegetatif"), "vegetatif")

    def test_display_label_stage_is_accepted_without_warning(self):
        payload = _payload(growth_stage="Awal Tanam")
        warnings = validate_telemetry(payload)
        self.assertFalse(any("growth_stage" in item for item in warnings))
        request = build_soil_rag_request("TEST-IMPROVE-1", payload, warnings)
        self.assertEqual(request["crop_context"]["growth_stage"], "awal_tanam")

    def test_padi_early_stage_moisture_rule_applies_to_display_label(self):
        payload = _payload(growth_stage="Awal Tanam", h=87.5)
        request = build_soil_rag_request("TEST-IMPROVE-1", payload, [])
        analysis = build_rule_based_analysis(request, [])
        self.assertEqual(analysis["parameter_analysis"]["humidity"]["status"], "cukup_lembap")


class LlmPromptSizeTests(unittest.TestCase):
    def test_prompt_does_not_duplicate_full_rule_analysis(self):
        payload = _payload(p=96, k=215)
        warnings = validate_telemetry(payload)
        request = build_soil_rag_request("TEST-IMPROVE-1", payload, warnings)
        analysis = build_rule_based_analysis(request, warnings)
        prompt = json.loads(build_llm_question(request, analysis))

        summary = prompt["request_summary"]
        self.assertNotIn("rule_engine_result", summary)
        self.assertEqual(summary["parameter_status"]["phosphorus"]["status"],
                         analysis["parameter_analysis"]["phosphorus"]["status"])
        # Information the model must discuss is still present exactly once.
        self.assertIn("agronomic_diagnosis", prompt["wajib_bahas"])
        self.assertLess(len(json.dumps(prompt, ensure_ascii=False)), 12_000)


class TimeoutCacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_llm_timeout_reuses_cached_rag_notes(self):
        device_id = f"TEST-TIMEOUT-{time.time_ns()}"
        payload = _payload(id=device_id)
        warnings = validate_telemetry(payload)
        request = build_soil_rag_request(device_id, payload, warnings)
        analysis = build_rule_based_analysis(request, warnings)
        await set_cached_rag_bundle(
            device_id,
            analysis,
            rag_request=request,
            llm_payload={
                "rag_answer": {
                    "human_readable_answer": "Jawaban cache.",
                    "reference_based_notes": ["Catatan dari cache manual padi."],
                    "grounding_source_ids": ["S1"],
                },
                "recommendation_notes": [],
            },
            raw_answer="{}",
            sources=[],
            retrieval_queries=[],
            metadata_filters={},
            rag_relevance_ok=True,
            top_score=0.3,
        )

        class TimeoutClient:
            @staticmethod
            def generate_answer(**kwargs):
                raise TimeoutError("Request timed out.")

        original_setting_value = mqtt_processor._setting_value

        def test_setting(name, default):
            overrides = {
                "rag_require_llm_success": False,
                "rag_fallback_on_llm_timeout": True,
                "min_score": 0.15,
            }
            return overrides.get(name, original_setting_value(name, default))

        with (
            patch.object(mqtt_processor, "get_rag_service", AsyncMock(return_value=_FakeService())),
            patch.object(mqtt_processor, "OpenRouterClient", return_value=TimeoutClient()),
            patch.object(mqtt_processor, "update_pipeline_status"),
            patch.object(mqtt_processor, "_setting_value", side_effect=test_setting),
        ):
            result = await mqtt_processor.process_telemetry(
                device_id, f"pkmunimed/{device_id}/SmartSoilsense-BIMA-telemetry", payload
            )

        self.assertTrue(result["source"]["fallback_used"])
        self.assertTrue(result["source"]["cache_used"])
        self.assertIn("Catatan dari cache", result["rag"]["reference_notes_text"])


class ChatFallbackCacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_fallback_chat_answer_is_not_cached(self):
        latest = {
            "meta": {"status": "success", "timestamp": now_wib_iso()},
            "sensor": {"humidity": 40.0},
            "context": {"crop": "Padi", "growth_stage": "Vegetatif"},
            "status": {"status_label": "Baik"},
            "recommendation": {"farmer_summary": "Kondisi baik."},
        }
        set_cache = AsyncMock()
        with (
            patch.object(mqtt_processor, "load_latest_device_result", return_value=latest),
            patch.object(mqtt_processor, "get_rag_service", AsyncMock(return_value=_FakeService())),
            patch.object(mqtt_processor, "OpenRouterClient", side_effect=RuntimeError("offline")),
            patch.object(mqtt_processor, "update_pipeline_status"),
            patch.object(mqtt_processor, "_get_cached_chat_answer", AsyncMock(return_value=None)),
            patch.object(mqtt_processor, "_set_cached_chat_answer", set_cache),
        ):
            response = await process_chat_question(
                "DEVICE-1",
                "pkmunimed/DEVICE-1/SmartSoilsense-BIMA-chat",
                {"question": "Bagaimana kondisi tanah padi saya?"},
            )

        self.assertEqual(response["status"], "partial_success")
        set_cache.assert_not_awaited()


class AuditLogRotationTests(unittest.TestCase):
    def test_audit_log_rotates_when_over_limit(self):
        original_setting_value = mqtt_processor._setting_value

        def test_setting(name, default):
            if name == "audit_log_max_bytes":
                return 300
            return original_setting_value(name, default)

        with TemporaryDirectory() as tmp:
            with (
                patch.object(mqtt_processor, "_runtime_output_dir", return_value=Path(tmp)),
                patch.object(mqtt_processor, "_setting_value", side_effect=test_setting),
            ):
                for index in range(10):
                    record_request_event(device_id="DEVICE-1", event=f"event-{index}")

            current = Path(tmp) / "request_audit.jsonl"
            rotated = Path(tmp) / "request_audit.jsonl.1"
            self.assertTrue(rotated.exists())
            self.assertLess(current.stat().st_size, 300 + 400)


class RateLimitStateTests(unittest.TestCase):
    def test_expired_device_windows_are_pruned(self):
        app = MqttApp()
        stale_time = time.monotonic() - 3600
        for index in range(300):
            app.rate_limit_hits[f"telemetry:device:OLD-{index}"] = deque([stale_time])

        limited, _, _ = app._is_rate_limited("NEW-DEVICE", "topic", "telemetry")

        self.assertFalse(limited)
        self.assertLess(len(app.rate_limit_hits), 10)
        self.assertIn("telemetry:device:NEW-DEVICE", app.rate_limit_hits)


class HybridRetrievalTests(unittest.TestCase):
    def _chunks(self):
        from app.chunker import Chunk

        texts = [
            "Pemupukan nitrogen bertahap dengan urea pada fase vegetatif padi sawah.",
            "Kekurangan nitrogen menyebabkan daun menguning dan pertumbuhan terhambat.",
            "Pengendalian wereng batang coklat dengan varietas tahan dan musuh alami.",
            "B A B 4 P E R K E M B A N G A N V A R I E T A S nitrogen daun",
        ]
        return [
            Chunk(source=f"doc{i}.pdf", chunk_id=i, text=text, metadata={"crop": "padi"})
            for i, text in enumerate(texts)
        ]

    def test_hybrid_ranks_affixed_words_and_keeps_cosine_score(self):
        from app.retriever import TfidfRetriever

        word_only = TfidfRetriever()
        word_only.fit(self._chunks(), hybrid=False)
        hybrid = TfidfRetriever()
        hybrid.fit(self._chunks(), hybrid=True)
        self.assertTrue(hybrid.has_hybrid)

        query = "daun kuning karena kurang nitrogen"
        hybrid_top = hybrid.search(query, top_k=4)
        self.assertEqual(hybrid_top[0].chunk_id, 1)
        # Letter-spaced extraction noise must not win.
        self.assertNotEqual(hybrid_top[0].chunk_id, 3)
        # `score` stays the word-cosine value so MIN_SCORE gates do not shift.
        word_scores = {item.chunk_id: item.score for item in word_only.search(query, top_k=4)}
        for item in hybrid_top:
            self.assertAlmostEqual(item.score, word_scores[item.chunk_id], places=6)

    def test_saved_index_stays_small_and_rebuilds_hybrid_on_load(self):
        from app.retriever import TfidfRetriever

        retriever = TfidfRetriever()
        retriever.fit(self._chunks(), hybrid=True)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "index.joblib"
            retriever.save(path)
            import joblib

            self.assertNotIn("char_matrix", joblib.load(path))
            loaded = TfidfRetriever.load(path)
        self.assertTrue(loaded.has_hybrid)

    def test_gate_uses_best_cosine_not_first_position(self):
        items = [{"score": 0.05}, {"score": 0.31}, {"score": 0.2}]
        self.assertEqual(mqtt_processor._top_base_score(items), 0.31)
        self.assertIsNone(mqtt_processor._top_base_score([]))


class ApiKeyValidationTests(unittest.TestCase):
    def test_placeholder_and_malformed_keys_are_rejected(self):
        from app.config import is_invalid_api_key

        self.assertTrue(is_invalid_api_key(""))
        self.assertTrue(is_invalid_api_key("API KAMU "))
        self.assertTrue(is_invalid_api_key("masukan_token_openrouter_kamu"))
        self.assertFalse(is_invalid_api_key("sk-or-v1-" + "a" * 64))


class FarmerPhraseExpansionTests(unittest.TestCase):
    def test_dose_expansion_requires_fertilizer_context(self):
        from app.retriever import farmer_phrase_terms

        self.assertIn("pemupukan", farmer_phrase_terms("berapa kilo pupuk urea per hektar"))
        self.assertNotIn("pemupukan", farmer_phrase_terms("butuh berapa kilo benih padi"))
        self.assertIn("pengairan berselang", farmer_phrase_terms("sawah dikeringkan lalu digenangi bergantian"))


class ChatRefusalTests(unittest.TestCase):
    def test_honest_refusal_without_sources_is_accepted(self):
        result = mqtt_processor.validate_chat_payload(
            {"answer": "Dokumen yang tersedia tidak memuat informasi harga gabah.", "mode": "needs_more_data",
             "safe_actions": ["Cek pasar"], "grounding_source_ids": []},
            allowed_source_ids=["S1"],
            require_grounding=True,
        )
        self.assertEqual(result["mode"], "needs_more_data")
        self.assertEqual(result["safe_actions"], [])

    def test_refusal_phrasing_variants_are_recognised(self):
        for answer in (
            "Dokumen yang tersedia tidak menjelaskan cara menyimpan gabah agar tidak diserang kutu.",
            "Dokumen tidak secara spesifik menyebutkan rendemen giling.",
            "Konteks tidak berisi informasi tentang upah buruh tanam.",
        ):
            self.assertRegex(answer, mqtt_processor.CHAT_REFUSAL_PATTERN)

    def test_substantive_answer_without_sources_is_still_rejected(self):
        for mode in ("needs_more_data", "explanation"):
            with self.assertRaises(ValueError):
                mqtt_processor.validate_chat_payload(
                    {"answer": "Harga gabah Rp7.000 per kg.", "mode": mode, "grounding_source_ids": []},
                    allowed_source_ids=["S1"],
                    require_grounding=True,
                )


class EvalDatasetIntegrityTests(unittest.TestCase):
    def test_eval_files_have_valid_regexes_without_control_characters(self):
        import re

        for path in Path("data/eval").glob("*.json"):
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or "cases" not in data:
                continue
            for case in data["cases"]:
                for group in case.get("must", []):
                    self.assertFalse(any(ord(ch) < 32 for ch in group), f"{path.name}:{case['id']} {group!r}")
                    re.compile(group)


class ChatQueryAndFallbackTests(unittest.TestCase):
    LATEST = {
        "context": {"crop": "Padi"},
        "status": {"main_issue": "phosphorus: sangat_tinggi", "status_label": "Perlu perhatian"},
        "npk": {"summary": "Status N=cukup, P=sangat_tinggi"},
        "recommendation": {"farmer_summary": "Fosfor tinggi."},
    }

    def test_general_question_query_is_not_polluted_by_sensor_summary(self):
        question = "cara mengusir tikus yang merusak sawah"
        query = mqtt_processor._build_chat_retrieval_query(
            question, self.LATEST, mqtt_processor._chat_question_mode(question)
        )
        self.assertNotIn("phosphorus", query)

    def test_sensor_question_query_keeps_sensor_summary(self):
        question = "bagaimana kondisi tanah saya sekarang"
        query = mqtt_processor._build_chat_retrieval_query(
            question, self.LATEST, mqtt_processor._chat_question_mode(question)
        )
        self.assertIn("phosphorus", query)

    def test_fallback_for_general_question_does_not_answer_with_sensor_status(self):
        fallback = mqtt_processor._fallback_chat_answer("serangga yang membantu memakan hama di sawah", self.LATEST)
        self.assertNotIn("sensor terakhir", fallback["answer"])
        self.assertEqual(fallback["mode"], "needs_more_data")


class DocumentGapTests(unittest.TestCase):
    def test_telemetry_document_gap_reaches_kodular_output(self):
        payload = _payload()
        warnings = validate_telemetry(payload)
        request = build_soil_rag_request("TEST-GAP", payload, warnings)
        analysis = build_rule_based_analysis(request, warnings)
        llm_payload = {
            "rag_answer": {
                "human_readable_answer": "Kondisi lahan cukup baik. Dokumen menyarankan pemupukan berimbang. Ulangi pengukuran.",
                "reference_based_notes": ["Catatan 1", "Catatan 2", "Catatan 3"],
                "grounding_source_ids": ["S1"],
                "document_gap": "Dokumen tidak menyebut dosis untuk varietas lokal.",
            },
            "recommendation_notes": ["Saran 1", "Saran 2", "Saran 3"],
        }
        ok, err = mqtt_processor.validate_llm_payload(llm_payload, allowed_source_ids=["S1"], require_grounding=True)
        self.assertTrue(ok, err)
        full = mqtt_processor.build_response(
            rag_request=request, rule_analysis=analysis, sources=[], llm_payload=llm_payload,
            raw_answer="{}", llm_error=None,
        )
        kodular = mqtt_processor.build_kodular_response(full)
        self.assertIn("varietas lokal", kodular["rag"]["document_gap"])
        self.assertEqual(len(full["rag_answer"]["reference_based_notes"]), 3)

    def test_document_gap_must_be_string(self):
        ok, err = mqtt_processor.validate_llm_payload({
            "rag_answer": {"human_readable_answer": "x", "reference_based_notes": [], "grounding_source_ids": [],
                           "document_gap": ["bukan string"]},
            "recommendation_notes": [],
        })
        self.assertFalse(ok)

    def test_chat_payload_returns_document_gap(self):
        value = mqtt_processor.validate_chat_payload(
            {"answer": "Pupuk dasar diberikan sehari sebelum tanam.", "mode": "explanation",
             "grounding_source_ids": ["S1"], "document_gap": "Dokumen tidak menyebut dosis pupuk organik."},
            allowed_source_ids=["S1"], require_grounding=True,
        )
        self.assertIn("pupuk organik", value["document_gap"])


class DosePolicyTests(unittest.TestCase):
    def _request(self, **overrides):
        payload = _payload(**overrides)
        return build_soil_rag_request("TEST-DOSE", payload, validate_telemetry(payload))

    def test_calibrated_sensor_is_not_listed_as_missing(self):
        original = mqtt_processor._setting_value

        def setting(name, default):
            if name == "assume_device_sensor_calibrated":
                return True
            if name == "assume_soil_test_validated":
                return False
            return original(name, default)

        with patch.object(mqtt_processor, "_setting_value", side_effect=setting):
            policy = mqtt_processor.build_dose_policy(self._request())
        self.assertNotIn("konfirmasi kalibrasi sensor", policy["missing"])
        self.assertIn("hasil uji tanah PUTS/laboratorium", policy["missing"])
        self.assertIn("Dosis acuan per hektar boleh disebut", policy["text"])

    def test_payload_fields_remove_items_from_missing_list(self):
        policy = mqtt_processor.build_dose_policy(self._request(variety="Inpari 32", area_m2=2500))
        self.assertNotIn("varietas", policy["missing"])
        self.assertNotIn("luas lahan", policy["missing"])

    def test_invented_dose_in_telemetry_answer_is_detected(self):
        context = "Tabel rekomendasi SP-36: status P sedang 75 kg/ha."
        question = '{"input_sensor": {"phosphorus": 38}}'
        grounded = {"rag_answer": {"human_readable_answer": "Dosis acuan dokumen SP-36 75 kg/ha; P sensor 38.",
                                   "reference_based_notes": [], "grounding_source_ids": ["S1"]},
                    "recommendation_notes": []}
        invented = {"rag_answer": {"human_readable_answer": "Berikan SP-36 125 kg/ha.",
                                   "reference_based_notes": [], "grounding_source_ids": ["S1"]},
                    "recommendation_notes": []}
        self.assertEqual(mqtt_processor._telemetry_unsupported_numbers(grounded, context, question), [])
        self.assertEqual(mqtt_processor._telemetry_unsupported_numbers(invented, context, question), ["125"])


if __name__ == "__main__":
    unittest.main()
