"""Evaluasi kualitas retrieval RAG terhadap test set data/eval/retrieval_eval.json.

Menjalankan jalur produksi yang sama dengan worker MQTT:
- kasus chat  -> query dari _build_chat_retrieval_query + filter chat;
- kasus telemetry -> retrieve_with_multi_query dari payload sensor.

Tidak memanggil LLM. Contoh:
    python eval_retrieval.py                       # index produksi
    python eval_retrieval.py --save data/eval/baseline.json
    python eval_retrieval.py --compare data/eval/baseline.json
    python eval_retrieval.py --index storage/index/kandidat.joblib
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import mqtt_processor
from app.config import settings
from app.retriever import TfidfRetriever

EVAL_FILE = settings.project_root / "data" / "eval" / "retrieval_eval.json"
GENERAL_CROPS = {"", "all", "general", "umum", "semua", "multi", "unknown", "none"}
CHAT_DOC_TYPES = ["sop_manual", "petunjuk_teknis", "manual_book", "ebook_manual_resmi"]
EVAL_TOP_K = 10


def _body(text: str) -> str:
    """Chunk text without the source header, so a file name never counts as evidence."""
    return re.sub(r"(?im)^(Dokumen|Sumber|Halaman|Bagian):[^\n]*\n?", "", str(text or ""))


def _field(item: Any, name: str) -> Any:
    return item.get(name) if isinstance(item, dict) else getattr(item, name, None)


def _crop_conflict(case_crop: str, chunk_crop: Any) -> bool:
    case_crop = (case_crop or "").lower()
    chunk_crop = str(chunk_crop or "").lower()
    if not case_crop or chunk_crop in GENERAL_CROPS:
        return False
    return case_crop not in chunk_crop and chunk_crop not in case_crop


def is_relevant(case: dict[str, Any], text: str, metadata: dict[str, Any]) -> bool:
    if _crop_conflict(case.get("crop", ""), (metadata or {}).get("crop")):
        return False
    body = _body(text)
    return all(re.search(group, body, flags=re.IGNORECASE) for group in case["must"])


def _chat_results(retriever: TfidfRetriever, case: dict[str, Any]) -> list[Any]:
    crop = case.get("crop", "")
    question = case["question"]
    mode = mqtt_processor._chat_question_mode(question)
    # Konteks realistis seperti hasil sensor produksi (status + NPK ikut tersedia),
    # agar pengaruh ringkasan sensor pada query chat ikut terukur.
    latest = {
        "context": {"crop": mqtt_processor._farmer_crop_label(crop) if crop else ""},
        "status": {"main_issue": "Tidak ada isu utama dari rule awal."},
        "npk": {"summary": "Status N=cukup, P=cukup, K=cukup dengan keseimbangan relatif_seimbang."},
    }
    query = mqtt_processor._build_chat_retrieval_query(question, latest, mode)
    filters = {
        "crop": crop,
        "topics": mqtt_processor._chat_retrieval_topics(question),
        "preferred_doc_types": CHAT_DOC_TYPES,
    }
    return retriever.search(query, top_k=EVAL_TOP_K, filters=filters)


def _telemetry_results(retriever: TfidfRetriever, case: dict[str, Any]) -> list[Any]:
    payload = dict(case["payload"])
    warnings = mqtt_processor.validate_telemetry(payload)
    request = mqtt_processor.build_soil_rag_request("EVAL-DEVICE", payload, warnings)
    analysis = mqtt_processor.build_rule_based_analysis(request, warnings)
    original = mqtt_processor._setting_value

    def setting(name: str, default: Any) -> Any:
        return EVAL_TOP_K if name == "top_k" else original(name, default)

    with patch.object(mqtt_processor, "_setting_value", side_effect=setting):
        results, _, _ = mqtt_processor.retrieve_with_multi_query(
            SimpleNamespace(retriever=retriever), request, analysis
        )
    return results


def evaluate(retriever: TfidfRetriever, cases: list[dict[str, Any]]) -> dict[str, Any]:
    per_case: list[dict[str, Any]] = []
    started = time.perf_counter()
    for case in cases:
        results = _telemetry_results(retriever, case) if case.get("type") == "telemetry" else _chat_results(retriever, case)
        first_rank = None
        wrong_crop_top3 = 0
        for rank, item in enumerate(results[:EVAL_TOP_K], start=1):
            metadata = _field(item, "metadata") or {}
            if rank <= 3 and _crop_conflict(case.get("crop", ""), metadata.get("crop")):
                wrong_crop_top3 += 1
            if first_rank is None and is_relevant(case, _field(item, "text"), metadata):
                first_rank = rank
        top = results[0] if results else None
        production_k = settings.top_k if case.get("type") == "telemetry" else settings.chat_top_k
        gate_score = max((float(_field(item, "score") or 0.0) for item in results[:production_k]), default=0.0)
        per_case.append({
            "gate_score": round(gate_score, 4),
            "id": case["id"],
            "type": case.get("type", "chat"),
            "first_relevant_rank": first_rank,
            "wrong_crop_top3": wrong_crop_top3,
            "top1_source": str(_field(top, "source") or "") if top is not None else "",
            "top1_score": round(float(_field(top, "score") or 0.0), 4) if top is not None else None,
        })
    elapsed = time.perf_counter() - started

    n = len(per_case) or 1

    def hit(k: int) -> float:
        return sum(1 for c in per_case if c["first_relevant_rank"] and c["first_relevant_rank"] <= k) / n

    mrr = sum(1.0 / c["first_relevant_rank"] for c in per_case if c["first_relevant_rank"]) / n
    summary = {
        "cases": len(per_case),
        "hit@1": round(hit(1), 3),
        "hit@3": round(hit(3), 3),
        "hit@5": round(hit(5), 3),
        "hit@10": round(hit(10), 3),
        "mrr@10": round(mrr, 3),
        "wrong_crop_rate@3": round(sum(c["wrong_crop_top3"] for c in per_case) / (3 * n), 3),
        # Porsi kasus yang lolos gerbang MIN_SCORE MQTT (skor cosine terbaik di top-k produksi).
        "gate_pass_rate": round(sum(
            1 for c in per_case
            if c["gate_score"] >= (settings.min_score if c["type"] == "telemetry" else settings.chat_min_score)
        ) / n, 3),
        "avg_ms_per_case": round(elapsed * 1000 / n, 1),
    }
    return {"summary": summary, "cases": per_case}


def answerability(retriever: TfidfRetriever, cases: list[dict[str, Any]]) -> dict[str, int]:
    """How many chunks in the whole corpus satisfy each case; 0 means the case is unanswerable."""
    return {
        case["id"]: sum(1 for chunk in retriever.chunks if is_relevant(case, chunk.text, chunk.metadata))
        for case in cases
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=Path, default=settings.index_file)
    parser.add_argument("--eval-file", type=Path, default=EVAL_FILE, help="File test set (default retrieval_eval.json).")
    parser.add_argument("--crop", default="", help="Hanya evaluasi kasus komoditas ini, mis. padi.")
    parser.add_argument("--mode", choices=["hybrid", "tfidf"], default=settings.retrieval_mode,
                        help="Override RETRIEVAL_MODE untuk perbandingan.")
    parser.add_argument("--save", type=Path, help="Simpan hasil ke file JSON.")
    parser.add_argument("--compare", type=Path, help="Bandingkan dengan hasil JSON sebelumnya.")
    parser.add_argument("--check-answerable", action="store_true", help="Hitung chunk relevan per kasus di seluruh korpus.")
    args = parser.parse_args()

    cases = json.loads(args.eval_file.read_text(encoding="utf-8"))["cases"]
    if args.crop:
        cases = [case for case in cases if case.get("crop") == args.crop]
    object.__setattr__(settings, "retrieval_mode", args.mode)  # Settings frozen; override khusus evaluasi.
    load_started = time.perf_counter()
    retriever = TfidfRetriever.load(args.index)
    print(f"Index dimuat mode={args.mode} dalam {time.perf_counter() - load_started:.1f} s")

    if args.check_answerable:
        counts = answerability(retriever, cases)
        for case_id, count in counts.items():
            print(f"{count:6d}  {case_id}{'   <-- TIDAK ADA JAWABAN DI KORPUS' if count == 0 else ''}")
        return 1 if any(count == 0 for count in counts.values()) else 0

    result = evaluate(retriever, cases)
    previous = json.loads(args.compare.read_text(encoding="utf-8")) if args.compare else None
    prev_cases = {c["id"]: c for c in (previous or {}).get("cases", [])}

    print(f"{'kasus':32s} {'rank':>5s} {'prev':>5s}  top-1 sumber")
    for case in result["cases"]:
        rank = case["first_relevant_rank"]
        prev = prev_cases.get(case["id"], {}).get("first_relevant_rank") if previous else None
        prev_text = ("-" if prev is None else str(prev)) if previous else ""
        print(f"{case['id']:32s} {('-' if rank is None else str(rank)):>5s} {prev_text:>5s}  {Path(case['top1_source']).name[:60]}")

    print("\nRingkasan:")
    for key, value in result["summary"].items():
        line = f"  {key:20s} {value}"
        if previous and key in previous.get("summary", {}):
            line += f"   (sebelumnya {previous['summary'][key]})"
        print(line)

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        result["index"] = str(args.index)
        args.save.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nHasil disimpan ke {args.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
