from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

import mqtt_processor
from app.pdf_loader import deduplicate_pdf_files
from mqtt_handler import MqttApp
from mqtt_processor import (
    build_confidence,
    build_llm_question,
    build_response,
    build_rule_based_analysis,
    build_soil_health_score,
    build_soil_rag_request,
    classify_humidity,
    classify_potassium,
    dedupe_retrieved,
    resolve_crop_stage_rule,
    validate_llm_payload,
    validate_telemetry,
)


def _payload(**overrides):
    payload = {
        "id": "TEST-QUALITY-1",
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


class TelemetryQualityTests(unittest.TestCase):
    def test_zero_ph_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "SENSOR_DATA_INVALID"):
            validate_telemetry(_payload(ph=0, ec=0, n=0, p=0, k=0, f=0, h=0))

    def test_all_zero_conductivity_and_nutrients_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "EC, N, P, K, dan fertility"):
            validate_telemetry(_payload(ec=0, n=0, p=0, k=0, f=0))

    def test_multiple_zero_parameters_add_warning(self):
        warnings = validate_telemetry(_payload(n=0, p=0, k=0, ec=150, f=220))
        self.assertTrue(any("Beberapa parameter sensor bernilai 0" in item for item in warnings))

    def test_padi_early_stage_handles_high_moisture_contextually(self):
        padi = classify_humidity(87.5, crop="padi", growth_stage="awal_tanam")
        cabai = classify_humidity(87.5, crop="cabai_merah", growth_stage="vegetatif")
        self.assertEqual(padi["status"], "cukup_lembap")
        self.assertEqual(padi["priority"], "low")
        self.assertEqual(cabai["status"], "sangat_lembap")

    def test_confidence_uses_base_score_and_varies(self):
        request = build_soil_rag_request("TEST-QUALITY-1", _payload(), warnings=[])
        request["data_quality"]["is_calibrated"] = True
        request["data_quality"]["validation_status"]["status"] = "partially_validated"
        common = {
            "metadata": {
                "crop": "padi",
                "doc_type": "manual_book",
                "source_type": "ebook_manual_resmi",
            },
            "rerank_score": 0.99,
        }
        high = build_confidence(
            request,
            retrieved=[{"score": 0.30, **common}],
            llm_ok=True,
            rag_relevance_ok=True,
            llm_called=True,
        )
        low = build_confidence(
            request,
            retrieved=[{"score": 0.08, **common}],
            llm_ok=True,
            rag_relevance_ok=True,
            llm_called=True,
        )
        self.assertGreater(high["overall"], low["overall"])
        self.assertLess(high["rag_retrieval"], 1.0)
        self.assertEqual(high["retrieval_base_score"], 0.30)

    def test_healthy_rule_result_can_reach_100(self):
        payload = _payload()
        warnings = validate_telemetry(payload)
        request = build_soil_rag_request("TEST-QUALITY-1", payload, warnings)
        analysis = build_rule_based_analysis(request, warnings)
        self.assertEqual(build_soil_health_score(analysis), 100)

    def test_nutrient_threshold_uses_sensor_tolerance(self):
        rule = resolve_crop_stage_rule("padi", "awal_tanam")

        borderline = classify_potassium(193, rule)
        clearly_high = classify_potassium(205, rule)

        self.assertEqual(borderline["status"], "cukup")
        self.assertTrue(borderline["borderline"])
        self.assertEqual(borderline["borderline_between"], "cukup_tinggi")
        self.assertEqual(borderline["boundary_value"], 190)
        self.assertEqual(borderline["threshold_tolerance_percent"], 5.0)
        self.assertEqual(clearly_high["status"], "tinggi")
        self.assertFalse(clearly_high["borderline"])

        payload = _payload(k=193, growth_stage="awal_tanam", h=87.4)
        warnings = validate_telemetry(payload)
        request = build_soil_rag_request("TEST-QUALITY-1", payload, warnings)
        analysis = build_rule_based_analysis(request, warnings)
        self.assertEqual(build_soil_health_score(analysis), 98)

    def test_telemetry_prompt_requires_source_grounding_and_short_answer(self):
        payload = _payload(k=205)
        warnings = validate_telemetry(payload)
        request = build_soil_rag_request("TEST-QUALITY-1", payload, warnings)
        analysis = build_rule_based_analysis(request, warnings)
        prompt = build_llm_question(request, analysis)

        self.assertIn("grounding_source_ids", prompt)
        self.assertIn("3-5 kalimat", prompt)
        self.assertIn("document_gap", prompt)

        valid, error = validate_llm_payload(
            {
                "rag_answer": {
                    "human_readable_answer": "Kalium tinggi menurut rule internal; batasi tambahan K.",
                    "reference_based_notes": ["Manual mendukung pemupukan berimbang."],
                    "grounding_source_ids": ["S1"],
                },
                "recommendation_notes": ["Ulangi pengukuran."],
            },
            allowed_source_ids=["S1"],
            require_grounding=True,
        )
        self.assertTrue(valid, error)

        invalid, error = validate_llm_payload(
            {
                "rag_answer": {
                    "human_readable_answer": "Jawaban tanpa sumber.",
                    "reference_based_notes": [],
                    "grounding_source_ids": [],
                },
                "recommendation_notes": [],
            },
            allowed_source_ids=["S1"],
            require_grounding=True,
        )
        self.assertFalse(invalid)
        self.assertIn("grounding_source_ids", str(error))

    def test_telemetry_response_exposes_only_cited_source_evidence(self):
        payload = _payload(k=205)
        warnings = validate_telemetry(payload)
        request = build_soil_rag_request("TEST-QUALITY-1", payload, warnings)
        analysis = build_rule_based_analysis(request, warnings)
        response = build_response(
            request,
            analysis,
            sources=[
                {
                    "source_id": 1,
                    "document": "manual-padi.pdf",
                    "page_start": 12,
                    "page_end": 12,
                    "chunk_id": 8,
                    "score": 0.31,
                    "excerpt": "Pemupukan kalium perlu disesuaikan dengan hasil analisis tanah.",
                },
                {
                    "source_id": 2,
                    "document": "paper-lain.pdf",
                    "page_start": 4,
                    "chunk_id": 9,
                    "score": 0.22,
                    "excerpt": "Sumber ini tidak dikutip model.",
                },
            ],
            llm_payload={
                "rag_answer": {
                    "human_readable_answer": "Kalium tinggi menurut rule internal. Batasi tambahan K. Kalimat tiga. Kalimat empat. Kalimat lima. Kalimat keenam dibuang.",
                    "reference_based_notes": ["A", "B", "C", "D", "E"],
                    "grounding_source_ids": ["S1"],
                },
                "recommendation_notes": ["R1", "R2", "R3", "R4", "R5"],
            },
            raw_answer="",
            llm_error=None,
            confidence={"overall": 0.8},
        )

        rag = response["rag_answer"]
        self.assertTrue(rag["rag_grounded"])
        self.assertEqual(rag["grounding_source_ids"], ["S1"])
        self.assertEqual(len(rag["source_evidence"]), 1)
        self.assertEqual(rag["source_evidence"][0]["document"], "manual-padi.pdf")
        # Maks RAG_ANSWER_MAX_SENTENCES=5 kalimat; kalimat keenam dipotong.
        self.assertIn("Kalimat lima", rag["human_readable_answer"])
        self.assertNotIn("Kalimat keenam", rag["human_readable_answer"])
        # Maks RAG_NOTES_MAX_ITEMS=4 butir catatan.
        self.assertEqual(rag["reference_based_notes"], ["A", "B", "C", "D"])
        self.assertEqual(rag["recommendation_notes"], ["R1", "R2", "R3", "R4"])


class RAGDeduplicationTests(unittest.TestCase):
    def test_pdf_files_are_deduplicated_by_content_hash(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            canonical = root / "manual-padi.pdf"
            duplicate = root / "materi2.pdf"
            unique = root / "manual-jagung.pdf"
            canonical.write_bytes(b"same-pdf-content")
            duplicate.write_bytes(b"same-pdf-content")
            unique.write_bytes(b"different-pdf-content")

            result = deduplicate_pdf_files([duplicate, unique, canonical])

        self.assertEqual(set(result.unique_files), {canonical, unique})
        self.assertEqual(len(result.duplicates), 1)
        self.assertEqual(Path(result.duplicates[0]["canonical"]), canonical)
        self.assertEqual(Path(result.duplicates[0]["duplicate"]), duplicate)

    def test_retrieval_dedup_ignores_different_source_headers(self):
        common_body = "Halaman: 7\nKalium perlu dikelola secara berimbang pada tanaman padi."
        results = dedupe_retrieved([
            {
                "source": "manual-padi.pdf",
                "chunk_id": 1,
                "page_start": 7,
                "text": f"Dokumen: Manual Padi\nSumber: manual-padi.pdf\n{common_body}",
            },
            {
                "source": "materi2.pdf",
                "chunk_id": 99,
                "page_start": 7,
                "text": f"Dokumen: materi2\nSumber: materi2.pdf\n{common_body}",
            },
        ])

        self.assertEqual(len(results), 1)


class MqttDeduplicationTests(unittest.TestCase):
    def test_identical_measurement_without_identity_can_be_reprocessed(self):
        app = MqttApp()
        raw = b'{"t":28.3}'
        payload = {"t": 28.3}
        self.assertFalse(app._is_duplicate_telemetry("DEVICE-1", raw, payload))
        self.assertFalse(app._is_duplicate_telemetry("DEVICE-1", raw, payload))

    def test_same_request_id_is_deduplicated(self):
        app = MqttApp()
        raw = b'{"request_id":"req-1","t":28.3}'
        payload = {"request_id": "req-1", "t": 28.3}
        self.assertFalse(app._is_duplicate_telemetry("DEVICE-1", raw, payload))
        self.assertTrue(app._is_duplicate_telemetry("DEVICE-1", raw, payload))


class ReliableFallbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_non_strict_mode_returns_result_when_openrouter_fails(self):
        class FakeRetriever:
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

        class FakeService:
            retriever = FakeRetriever()

            @staticmethod
            def _format_context(retrieved):
                return "Konteks manual padi."

        original_setting_value = mqtt_processor._setting_value

        def test_setting(name, default):
            overrides = {
                "rag_require_llm_success": False,
                "rag_require_relevant_sources": True,
                "rag_fallback_on_llm_timeout": True,
                "min_score": 0.15,
            }
            return overrides.get(name, original_setting_value(name, default))

        with (
            patch.object(mqtt_processor, "get_rag_service", AsyncMock(return_value=FakeService())),
            patch.object(mqtt_processor, "OpenRouterClient", side_effect=RuntimeError("OpenRouter offline")),
            patch.object(mqtt_processor, "update_pipeline_status"),
            patch.object(mqtt_processor, "_setting_value", side_effect=test_setting),
        ):
            result = await mqtt_processor.process_telemetry(
                "TEST-QUALITY-1",
                "pkmunimed/TEST-QUALITY-1/SmartSoilsense-BIMA-telemetry",
                _payload(),
            )

        self.assertEqual(result["meta"]["status"], "success")
        self.assertTrue(result["source"]["fallback_used"])
        self.assertTrue(result["rag"]["answer"])


if __name__ == "__main__":
    unittest.main()
