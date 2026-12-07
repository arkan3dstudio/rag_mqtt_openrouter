from __future__ import annotations

import json
import unittest
from unittest.mock import AsyncMock, patch

import mqtt_processor
from app.chunker import Chunk
from app.retriever import TfidfRetriever
from mqtt_processor import (
    _build_chat_retrieval_query,
    _chat_question_mode,
    _chat_unsupported_numeric_claims,
    build_chat_prompt,
    now_wib_iso,
    process_chat_question,
    validate_chat_payload,
)


def _latest_result() -> dict:
    return {
        "meta": {"status": "success", "timestamp": now_wib_iso()},
        "sensor": {"humidity": 24.1, "phosphorus": 142},
        "context": {"crop": "Padi", "growth_stage": "Awal Tanam"},
        "status": {"main_issue": "humidity: rendah, phosphorus: sangat_tinggi"},
        "npk": {"summary": "P sangat_tinggi"},
        "recommendation": {"farmer_summary": "Kelembapan rendah dan fosfor tinggi."},
    }


class ContentFirstRetrieverTests(unittest.TestCase):
    def test_cover_page_does_not_beat_matching_document_content(self):
        metadata = {
            "crop": "padi",
            "doc_type": "manual_book",
            "source_type": "ebook_manual_resmi",
            "authority": "A",
            "topics": ["padi", "kelembapan tanah", "pengairan"],
        }
        retriever = TfidfRetriever(max_features=2000, ngram_max=2)
        retriever.fit([
            Chunk(
                source="manual-padi.pdf",
                chunk_id=1,
                text="Dokumen: Manual Budidaya Padi\nSumber: manual-padi.pdf\nHalaman: 1\ni",
                metadata=metadata,
            ),
            Chunk(
                source="manual-padi.pdf",
                chunk_id=2,
                text=(
                    "Dokumen: Manual Budidaya Padi\nSumber: manual-padi.pdf\nHalaman: 35\n"
                    "Kriteria kesesuaian lahan padi sawah. Ketersediaan air, kelembaban (%): "
                    "kelas S1 33-90, kelas S2 30-33, kelas S3 kurang dari 30 atau lebih dari 90."
                ),
                metadata=metadata,
            ),
        ])

        results = retriever.search(
            "berapa rentang optimal kelembapan tanah padi",
            top_k=2,
            filters={"crop": "padi", "topics": ["kelembapan tanah", "kesesuaian lahan"]},
        )

        self.assertEqual(results[0].chunk_id, 2)
        self.assertIn("33-90", results[0].text)
        self.assertEqual(results[1].score, 0.0)


class ChatPromptGroundingTests(unittest.TestCase):
    def test_document_lookup_query_is_not_polluted_by_current_npk_issue(self):
        question = "Berapa rentang optimal kelembapan tanah padi?"
        mode = _chat_question_mode(question)
        query = _build_chat_retrieval_query(question, _latest_result(), mode)

        self.assertEqual(mode, "document_lookup")
        self.assertIn("kriteria kesesuaian lahan", query)
        self.assertNotIn("phosphorus", query)
        self.assertNotIn("sangat_tinggi", query)

    def test_document_lookup_prompt_omits_unrequested_sensor_values(self):
        prompt = json.loads(
            build_chat_prompt(
                "DEVICE-1",
                "Berapa rentang optimal kelembapan tanah padi?",
                _latest_result(),
                "[Sumber 1] Kelembaban 33-90%.",
                {},
                question_mode="document_lookup",
                source_catalog=[{"source_id": "S1", "document": "manual-padi.pdf"}],
            )
        )

        self.assertNotIn("sensor", prompt["latest_sensor_result"])
        self.assertNotIn("analysis", prompt["latest_sensor_result"])
        self.assertEqual(prompt["question_mode"], "document_lookup")

    def test_chat_payload_requires_valid_grounding_and_caps_verbosity(self):
        value = validate_chat_payload(
            {
                "answer": "Satu. Dua. Tiga. Empat. Lima. Enam. Tujuh.",
                "mode": "explanation",
                "safe_actions": ["A", "B", "C", "D"],
                "data_needed": ["X", "Y", "Z"],
                "warning": "",
                "grounding_source_ids": ["S1", "S9"],
            },
            allowed_source_ids=["S1", "S2"],
            require_grounding=True,
        )

        # Jawaban boleh lebih panjang (maks CHAT_ANSWER_MAX_SENTENCES=6), tidak lagi 3 kalimat.
        self.assertEqual(value["answer"], "Satu. Dua. Tiga. Empat. Lima. Enam.")
        self.assertEqual(value["safe_actions"], ["A", "B", "C"])
        self.assertEqual(value["data_needed"], ["X", "Y"])
        self.assertEqual(value["grounding_source_ids"], ["S1"])

        with self.assertRaisesRegex(ValueError, "grounding_source_ids"):
            validate_chat_payload(
                {"answer": "Tidak bersumber", "grounding_source_ids": []},
                allowed_source_ids=["S1"],
                require_grounding=True,
            )

    def test_numeric_claims_must_exist_in_grounding(self):
        grounding = "Kelembaban kelas S1 adalah 33-90 persen."
        self.assertEqual(_chat_unsupported_numeric_claims("Rentangnya 33 sampai 90%.", grounding), [])
        self.assertEqual(_chat_unsupported_numeric_claims("Rentangnya 40-60%.", grounding), ["40", "60"])


class ChatResponseGroundingTests(unittest.IsolatedAsyncioTestCase):
    async def test_chat_returns_only_the_source_cited_by_the_model(self):
        class FakeRetriever:
            last_query = ""

            def search(self, question, top_k=6, filters=None):
                self.last_query = question
                common = {
                    "metadata": {
                        "crop": "padi",
                        "doc_type": "manual_book",
                        "source_type": "ebook_manual_resmi",
                        "authority": "A",
                    }
                }
                return [
                    {
                        "score": 0.31,
                        "source": "data/pdfs/manual-padi.pdf",
                        "chunk_id": 35,
                        "page_start": 35,
                        "page_end": 35,
                        "text": "Kelas S1 untuk kelembaban adalah 33-90 persen.",
                        **common,
                    },
                    {
                        "score": 0.24,
                        "source": "data/pdfs/manual-lain.pdf",
                        "chunk_id": 8,
                        "page_start": 8,
                        "page_end": 8,
                        "text": "Pengairan padi perlu disesuaikan dengan fase.",
                        **common,
                    },
                ]

        class FakeService:
            def __init__(self):
                self.retriever = FakeRetriever()

            @staticmethod
            def _format_context(items):
                return "\n".join(
                    f"[Sumber {index}] {item['text']}" for index, item in enumerate(items, start=1)
                )

        class FakeClient:
            @staticmethod
            def generate_answer(**kwargs):
                return json.dumps({
                    "answer": "Manual menyebut kelembapan 33-90% sebagai kelas kesesuaian S1 untuk padi sawah.",
                    "mode": "explanation",
                    "safe_actions": [],
                    "data_needed": [],
                    "warning": "Nilai ini adalah kriteria kesesuaian lahan, bukan target irigasi universal.",
                    "grounding_source_ids": ["S1"],
                })

        service = FakeService()
        with (
            patch.object(mqtt_processor, "load_latest_device_result", return_value=_latest_result()),
            patch.object(mqtt_processor, "get_rag_service", AsyncMock(return_value=service)),
            patch.object(mqtt_processor, "OpenRouterClient", return_value=FakeClient()),
            patch.object(mqtt_processor, "update_pipeline_status"),
            patch.object(mqtt_processor, "_get_cached_chat_answer", AsyncMock(return_value=None)),
            patch.object(mqtt_processor, "_set_cached_chat_answer", AsyncMock()),
        ):
            response = await process_chat_question(
                "DEVICE-1",
                "pkmunimed/DEVICE-1/SmartSoilsense-BIMA-chat",
                {"question": "Berapa rentang optimal kelembapan tanah padi?"},
            )

        self.assertTrue(response["rag_grounded"])
        self.assertEqual(response["grounding_source_ids"], ["S1"])
        self.assertEqual(response["source_documents"], ["data/pdfs/manual-padi.pdf"])
        self.assertEqual(response["source_evidence"][0]["page_start"], 35)
        self.assertIn("33-90", response["source_evidence"][0]["excerpt"])
        self.assertNotIn("phosphorus", service.retriever.last_query)
        self.assertEqual(response["retrieval"]["top_score"], 0.31)


if __name__ == "__main__":
    unittest.main()
