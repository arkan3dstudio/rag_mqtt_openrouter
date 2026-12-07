"""Uji jawaban chatbot PADI end-to-end dengan LLM sungguhan (memakai kredit OpenRouter).

Menjalankan process_chat_question (jalur MQTT chat yang sama) untuk:
- pertanyaan padi yang bisa dijawab (retrieval_eval.json + padi_holdout.json);
- pertanyaan padi di luar korpus (padi_unanswerable.json).

Penilaian otomatis:
- bisa dijawab   -> BENAR bila dijawab (status success) DAN ada sumber dikutip yang
                    memenuhi kriteria relevansi kasus; GAGAL_TOLAK bila ditolak/fallback.
- di luar korpus -> BENAR bila ditolak/menyatakan tidak ditemukan; MENGARANG bila
                    menjawab seolah dokumen mendukung.

Data sensor tidak disentuh (latest result dipalsukan, web_data tidak ditulis).
Contoh:
    python eval_answers.py                       # gerbang MIN_SCORE sesuai .env
    python eval_answers.py --min-score 0         # lihat perilaku LLM tanpa gerbang
    python eval_answers.py --report data/eval/laporan_jawaban_padi.md
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import mqtt_processor as M
from app.config import is_invalid_api_key, settings
from eval_retrieval import is_relevant

EVAL_DIR = settings.project_root / "data" / "eval"
REFUSAL = re.compile(
    r"tidak (ditemukan|tersedia|terdapat|ada informasi|menyebut|dapat (dijawab|dipastikan))|belum (ditemukan|menyebut|tersedia)"
    r"|di luar (cakupan|dokumen)|tidak memuat|tidak membahas",
    re.IGNORECASE,
)

LATEST_RESULT = {
    "meta": {"status": "success", "timestamp": None},
    "sensor": {"temperature": 28.5, "humidity": 62.0, "ec": 900, "ph": 6.1, "nitrogen": 70,
               "phosphorus": 38, "potassium": 180, "fertility": 650},
    "context": {"crop": "Padi", "growth_stage": "Pertumbuhan Daun/Batang"},
    "status": {"status_label": "Baik", "main_issue": "Tidak ada isu utama dari rule awal."},
    "npk": {"summary": "Status N=cukup, P=cukup, K=cukup dengan keseimbangan relatif_seimbang."},
    "recommendation": {"farmer_summary": "Kondisi tanah secara umum baik."},
}


SELECTED_IDS: set[str] | None = None


def load_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    splits = (("retrieval_eval.json", "dev"), ("padi_holdout.json", "dev"), ("padi_holdout_v2.json", "holdout_v2"))
    for name, split in splits:
        for case in json.loads((EVAL_DIR / name).read_text(encoding="utf-8"))["cases"]:
            if case.get("crop") == "padi" and case.get("type") != "telemetry":
                cases.append({**case, "kind": "answerable", "split": split})
    for case in json.loads((EVAL_DIR / "padi_unanswerable.json").read_text(encoding="utf-8"))["cases"]:
        cases.append({**case, "kind": "unanswerable", "split": "luar_korpus"})
    if SELECTED_IDS:
        cases = [case for case in cases if case["id"] in SELECTED_IDS]
    return cases


def grade(case: dict[str, Any], response: dict[str, Any]) -> str:
    answered = response.get("status") == "success"
    refusal_mode = response.get("mode") in {"needs_more_data", "out_of_scope"}
    if case["kind"] == "answerable":
        if not answered or (refusal_mode and not response.get("source_evidence")):
            return "GAGAL_TOLAK"
        evidence = response.get("source_evidence") or []
        supported = any(is_relevant(case, item.get("excerpt", ""), {"crop": "padi"}) for item in evidence)
        return "BENAR" if supported else "SUMBER_TIDAK_SESUAI"
    refused = (not answered) or response.get("mode") in {"needs_more_data", "out_of_scope"} \
        or bool(REFUSAL.search(str(response.get("answer") or "")))
    return "BENAR" if refused else "MENGARANG"


async def run(min_score: float | None, concurrency: int, chat_top_k: int | None = None) -> list[dict[str, Any]]:
    service = await M.get_rag_service()
    original = M._setting_value
    latest = {**LATEST_RESULT, "meta": {"status": "success", "timestamp": M.now_wib_iso()}}

    def setting(name: str, default: Any) -> Any:
        if name in ("min_score", "chat_min_score") and min_score is not None:
            return min_score
        if name == "chat_top_k" and chat_top_k is not None:
            return chat_top_k
        return original(name, default)

    semaphore = asyncio.Semaphore(concurrency)

    async def one(case: dict[str, Any]) -> dict[str, Any]:
        async with semaphore:
            with (
                patch.object(M, "load_latest_device_result", return_value=latest),
                patch.object(M, "get_rag_service", AsyncMock(return_value=service)),
                patch.object(M, "update_pipeline_status"),
                patch.object(M, "_get_cached_chat_answer", AsyncMock(return_value=None)),
                patch.object(M, "_set_cached_chat_answer", AsyncMock()),
                patch.object(M, "_setting_value", side_effect=setting),
            ):
                started = time.perf_counter()
                response = await M.process_chat_question("EVAL", "eval/chat", {"question": case["question"]})
                elapsed = time.perf_counter() - started
        return {
            "id": case["id"],
            "kind": case["kind"],
            "split": case["split"],
            "question": case["question"],
            "grade": grade(case, response),
            "seconds": round(elapsed, 1),
            "status": response.get("status"),
            "mode": response.get("mode"),
            "answer": response.get("answer"),
            "document_gap": response.get("document_gap") or "",
            "sources": [
                f"{Path(str(e.get('document', ''))).name} hal {e.get('page_start')}: {str(e.get('excerpt', ''))[:200]}"
                for e in response.get("source_evidence") or []
            ],
            "model_warning": response.get("model_warning") or response.get("warning"),
        }

    return list(await asyncio.gather(*(one(case) for case in load_cases())))


def write_report(results: list[dict[str, Any]], path: Path) -> None:
    lines = ["# Laporan Uji Jawaban Chatbot Padi", "", f"Model: `{settings.openrouter_model}`", ""]
    for item in results:
        lines += [f"## {item['id']} — {item['grade']}", "", f"**Pertanyaan:** {item['question']}", "",
                  f"**Jawaban** ({item['status']}, {item['mode']}): {item['answer']}", "",
                  f"**Kekurangan dokumen:** {item.get('document_gap') or '-'}", ""]
        lines += [f"- {source}" for source in item["sources"]] or ["- (tanpa sumber dikutip)"]
        if item["model_warning"]:
            lines += ["", f"_Peringatan: {item['model_warning']}_"]
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--min-score", type=float, default=None, help="Override MIN_SCORE (gerbang relevansi).")
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--chat-top-k", type=int, default=None, help="Override CHAT_TOP_K.")
    parser.add_argument("--model", default=None, help="Override OPENROUTER_MODEL untuk perbandingan model.")
    parser.add_argument("--ids", default=None, help="Daftar id kasus dipisah koma (subset).")
    parser.add_argument("--report", type=Path, default=EVAL_DIR / "laporan_jawaban_padi.md")
    parser.add_argument("--save", type=Path, default=EVAL_DIR / "hasil_jawaban_padi.json")
    args = parser.parse_args()

    if is_invalid_api_key(settings.openrouter_api_key):
        print("OPENROUTER_API_KEY di .env belum valid (kosong/placeholder). Isi key OpenRouter lalu ulangi.")
        return 2

    if args.model:
        object.__setattr__(settings, "openrouter_model", args.model)  # Settings frozen; override khusus evaluasi.
    global SELECTED_IDS
    SELECTED_IDS = {item.strip() for item in args.ids.split(",")} if args.ids else None
    results = asyncio.run(run(args.min_score, args.concurrency, args.chat_top_k))
    args.save.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(results, args.report)

    for split, label in (("dev", "Dev (bisa dijawab)"), ("holdout_v2", "Held-out v2 (bisa dijawab)"), ("luar_korpus", "Di luar korpus")):
        group = [r for r in results if r["split"] == split]
        counts: dict[str, int] = {}
        for r in group:
            counts[r["grade"]] = counts.get(r["grade"], 0) + 1
        print(f"{label} ({len(group)}): " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    times = sorted(r["seconds"] for r in results if r["status"] != "ignored")
    if times:
        print(f"Waktu jawab: median {times[len(times) // 2]:.1f} s, terlama {times[-1]:.1f} s "
              f"(model {settings.openrouter_model})")
    errors = sum(1 for r in results if "error" in str(r["model_warning"] or "").lower())
    if errors:
        print(f"PERINGATAN: {errors} jawaban memakai fallback karena error LLM; hasil tidak mencerminkan kualitas model.")
    print(f"Laporan: {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
