from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import math
import re
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.chunker import Chunk
from app.config import settings


INDEX_SCHEMA_VERSION = "1.3.0-content-first"


@dataclass
class RetrievedChunk:
    score: float
    source: str
    chunk_id: int
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    page_start: int | None = None
    page_end: int | None = None
    section: str | None = None
    rerank_score: float | None = None


AGRONOMY_SYNONYMS: dict[str, list[str]] = {
    "nitrogen": ["nitrogen", "unsur n", "hara n", "urea", "pupuk n", "defisiensi n", "kekurangan nitrogen", "ammonium", "nitrat", "pertumbuhan vegetatif"],
    "fosfor": ["fosfor", "phosphorus", "unsur p", "hara p", "sp-36", "sp36", "tsp", "pupuk p", "fosfat", "phosphate", "perakaran", "pupuk dasar"],
    "kalium": ["kalium", "potassium", "unsur k", "hara k", "kcl", "pupuk k", "pembungaan", "pembuahan", "ketahanan tanaman"],
    "ph": ["ph", "pH", "kemasaman", "tanah asam", "tanah basa", "dolomit", "pengapuran", "kapur pertanian", "ketersediaan hara"],
    "ec": ["ec", "electrical conductivity", "konduktivitas", "salinitas", "garam terlarut", "daya hantar listrik", "drainase", "kualitas air"],
    "kelembapan_tanah": ["humidity", "soil moisture", "kelembapan tanah", "kadar air tanah", "air tanah", "irigasi", "pengairan", "zona akar", "drainase", "genangan"],
    "padi": ["padi", "oryza sativa", "rice", "sawah"],
    "jagung": ["jagung", "zea mays", "maize", "corn"],
    "cabai": ["cabai", "cabe", "capsicum", "chili", "chilli"],
    "bawang": ["bawang", "bawang merah", "shallot", "allium"],
    "tomat": ["tomat", "tomato", "lycopersicum"],
    "vegetatif": ["vegetatif", "pertumbuhan daun", "pertumbuhan batang", "anakan"],
    "pembungaan": ["pembungaan", "bunga", "flowering"],
    "pembuahan": ["pembuahan", "buah", "bulir", "umbi", "polong"],
    "uji_tanah": ["uji tanah", "analisis tanah", "soil test", "laboratorium tanah", "validasi lapang"],
    "pemupukan_berimbang": ["pemupukan berimbang", "rekomendasi pupuk", "dosis pupuk", "pupuk majemuk", "pupuk organik", "bahan organik"],
    "faktor_pembatas": ["faktor pembatas", "limiting factor", "cek gejala", "serapan hara", "akar", "stres tanaman"],
    # Satuan & singkatan yang ditulis berbeda di dokumen vs pertanyaan petani.
    "ton_per_ha": ["t/ha", "ton/ha", "ton per hektar", "ton per hektare", "ton/hektar"],
    "vub": ["varietas unggul baru", "vub"],
}

DOC_TYPE_WEIGHT = {
    "sop_manual": 0.18,
    "petunjuk_teknis": 0.17,
    "manual_book": 0.16,
    "modul_pelatihan": 0.13,
    "ebook_manual_resmi": 0.13,
    "paper_riset_asli": 0.06,
    "paper": 0.06,
    "jurnal": 0.05,
    "unknown": 0.0,
}


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        return " ".join(f"{key} {_stringify(val)}" for key, val in value.items())
    if isinstance(value, (list, tuple, set)):
        return " ".join(_stringify(item) for item in value)
    return str(value)


def normalize_agronomy_text(text: str) -> str:
    """Normalize common agronomy terms without removing the original text.

    Prinsipnya additive: term asli tetap ada, lalu sinonim utama ditambahkan agar
    TF-IDF lebih mampu menangkap istilah N/P/K, pupuk, pH, EC, dan soil moisture.
    """
    if not text:
        return ""

    lowered = text.lower()
    additions: list[str] = []

    for canonical, synonyms in AGRONOMY_SYNONYMS.items():
        for synonym in synonyms:
            pattern = re.escape(synonym.lower())
            if re.search(rf"(?<!\w){pattern}(?!\w)", lowered):
                additions.append(canonical)
                # Tambah beberapa sinonim penting, tetapi batasi agar dokumen tidak terlalu panjang.
                additions.extend(synonyms[:4])
                break

    normalized = text
    if additions:
        normalized += "\nAGRONOMY_TERMS: " + " ".join(dict.fromkeys(additions))
    return normalized


# Ungkapan petani -> istilah teknis dokumen (hanya untuk QUERY, bukan dokumen).
# Disusun dari kegagalan di data/eval/retrieval_eval.json; padi_holdout.json
# sengaja tidak dipakai agar skor held-out tetap jujur.
FARMER_PHRASE_EXPANSIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"hemat air|dikeringkan|digenang\w*|bergantian|macak"),
     "pengairan berselang intermittent irigasi basah kering"),
    (re.compile(r"siap (di)?panen|boleh dipanen|waktu panen|saat panen|tanda\W*tanda\W+\w+\W+(sudah\W+)?(siap|boleh)\W+dipanen"),
     "umur panen optimal gabah menguning panen"),
    # Wajib ada konteks pupuk: "berapa kilo benih" tidak boleh ditarik ke pemupukan.
    (re.compile(r"(?=.*\b(pupuk|urea|sp-?36|kcl|npk|phonska|za)\b).*(takaran|berapa (kilo|kg)|dosis|banyaknya)"),
     "dosis takaran rekomendasi pemupukan kg/ha"),
    (re.compile(r"baris(an)? kosong|lorong"), "jajar legowo"),
    (re.compile(r"warna daun"), "bagan warna daun BWD"),
    (re.compile(r"\b(ngatasi\w*|mengatasi|basmi\w*|usir\w*|mengusir|membasmi)\b"), "pengendalian"),
    (re.compile(r"\b(nambah|tambah(an)?)\b"), "pemberian susulan"),
]


def farmer_phrase_terms(question: str) -> str:
    lowered = str(question or "").lower()
    terms = [expansion for pattern, expansion in FARMER_PHRASE_EXPANSIONS if pattern.search(lowered)]
    return " ".join(terms)


def expand_query(question: str) -> str:
    if not settings.enable_query_expansion:
        return question
    terms = farmer_phrase_terms(question)
    return normalize_agronomy_text(f"{question} {terms}".strip())


def _searchable_chunk_text(chunk: Chunk) -> str:
    """Return semantic page content without repeated source prefixes.

    Every chunk keeps its source header for LLM traceability, but indexing that
    header made cover pages rank highly just because the title contained the
    crop name. Metadata is handled by filters/reranking and must not dominate
    cosine similarity.
    """
    text = str(chunk.text or "")
    text = re.sub(r"(?im)^(Dokumen|Sumber|Halaman):[^\n]*\n?", "", text)
    text = re.sub(r"(?im)^Bagian:[^\n]*\n?", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if chunk.section and str(chunk.section).strip() not in text[:160]:
        text = f"{chunk.section}\n{text}".strip()
    return text


_LETTER_SPACED = re.compile(r"(?:\b\w\b ){6,}")
_BIBLIOGRAPHY_HEADING = re.compile(r"\b(daftar pustaka|daftar referensi|bibliography|references)\b", re.IGNORECASE)
_REFERENCE_MARKERS = re.compile(r"et al\.|\(\d{4}\)|\b(?:19|20)\d{2}\.\s|\bjurnal\b|\bjournal\b|\bvol\.|\bpp\.|\bdoi\b|https?://", re.IGNORECASE)


def _noise_factor(text: str) -> float:
    """Down-rank extraction noise that outranked real content in the eval set.

    - Judul bab yang terekstrak dengan spasi antar huruf ("B A B 4 P E R K ...").
    - Potongan daftar pustaka (banyak penanda sitasi dalam satu chunk).
    """
    factor = 1.0
    if _LETTER_SPACED.search(text):
        factor *= 0.4
    # Halaman pustaka hasil OCR jarang punya penanda sitasi yang rapi, jadi
    # judulnya sendiri juga dipakai sebagai sinyal.
    if len(_REFERENCE_MARKERS.findall(text)) >= 4 or _BIBLIOGRAPHY_HEADING.search(text):
        factor *= 0.5
    return factor


def _content_quality_factor(chunk: Chunk) -> float:
    """Down-rank covers, separators, table-of-content and reference fragments."""
    text = _searchable_chunk_text(chunk)
    token_count = len(re.findall(r"(?u)\b\w[\w\-.]+\b", text))
    lowered = text.lower()
    if "daftar isi" in lowered or len(re.findall(r"\.{5,}", text)) >= 3:
        return 0.35
    if token_count < 8:
        return 0.15
    noise = _noise_factor(text)
    if token_count < 20:
        return 0.55 * noise
    if token_count < 35:
        return 0.80 * noise
    return noise


NEAR_DUPLICATE_JACCARD = 0.6


def _shingles(text: str, size: int = 5) -> set[int]:
    words = re.findall(r"\w+", re.sub(r"(?im)^(Dokumen|Sumber|Halaman|Bagian):[^\n]*\n?", "", text or "").lower())
    if len(words) < size:
        return {hash(" ".join(words))} if words else set()
    return {hash(" ".join(words[i:i + size])) for i in range(len(words) - size + 1)}


def suppress_near_duplicates(results: list[Any], top_k: int, threshold: float = NEAR_DUPLICATE_JACCARD) -> list[Any]:
    """Keep the best-ranked copy of near-identical passages.

    Korpus memuat edisi buku yang tumpang tindih (mis. dua edisi "Rekomendasi
    Budidaya Padi ... Berbagai Ekosistem", 69% teks sama). Tanpa ini, satu
    paragraf bisa memakan dua slot top-k dan menggeser bukti lain.
    """
    kept: list[Any] = []
    kept_shingles: list[set[int]] = []
    for item in results:
        text = item.get("text") if isinstance(item, dict) else getattr(item, "text", "")
        current = _shingles(str(text or ""))
        duplicate = False
        for previous in kept_shingles:
            union = len(current | previous)
            if union and len(current & previous) / union >= threshold:
                duplicate = True
                break
        if duplicate:
            continue
        kept.append(item)
        kept_shingles.append(current)
        if len(kept) >= top_k:
            break
    return kept


def _chunk_from_payload(payload: dict[str, Any]) -> Chunk:
    # Backward compatible untuk index lama yang hanya punya source/chunk_id/text.
    return Chunk(
        source=payload.get("source", ""),
        chunk_id=int(payload.get("chunk_id", payload.get("id", 0)) or 0),
        text=payload.get("text", ""),
        metadata=dict(payload.get("metadata") or {}),
        page_start=payload.get("page_start"),
        page_end=payload.get("page_end"),
        section=payload.get("section"),
    )


def _normalize_filter_value(value: Any) -> str:
    return str(value or "").strip().lower().replace(" ", "_").replace("-", "_")


def _metadata_matches(chunk: Chunk, filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True

    metadata = chunk.metadata or {}
    crop_filter = _normalize_filter_value(filters.get("crop") or filters.get("komoditas"))
    stage_filter = _normalize_filter_value(filters.get("growth_stage") or filters.get("fase"))

    crop_meta = _normalize_filter_value(metadata.get("crop") or metadata.get("komoditas"))
    crop_general = crop_meta in {"all", "general", "umum", "semua", "multi", "unknown"}
    if crop_filter and crop_meta and not crop_general and crop_filter not in crop_meta and crop_meta not in crop_filter:
        return False

    stage_meta = _normalize_filter_value(metadata.get("growth_stage") or metadata.get("fase"))
    stage_general = stage_meta in {"all", "general", "umum", "semua", "multi", "unknown"}
    if stage_filter and stage_meta and not stage_general and stage_filter not in stage_meta and stage_meta not in stage_filter:
        return False

    return True


def _topic_hits(chunk: Chunk, filters: dict[str, Any] | None) -> int:
    if not filters:
        return 0
    topics = [str(t).lower() for t in filters.get("topics", []) if str(t).strip()]
    if not topics:
        return 0
    haystack = _stringify([chunk.text, chunk.metadata]).lower().replace("_", " ")
    return sum(1 for topic in topics if topic.replace("_", " ") in haystack or topic in haystack)


def _rerank_bonus(chunk: Chunk, filters: dict[str, Any] | None) -> float:
    metadata = chunk.metadata or {}
    bonus = 0.0

    if filters:
        crop_filter = _normalize_filter_value(filters.get("crop") or filters.get("komoditas"))
        stage_filter = _normalize_filter_value(filters.get("growth_stage") or filters.get("fase"))
        crop_meta = _normalize_filter_value(metadata.get("crop") or metadata.get("komoditas"))
        stage_meta = _normalize_filter_value(metadata.get("growth_stage") or metadata.get("fase"))

        if crop_filter:
            if crop_meta and (crop_filter in crop_meta or crop_meta in crop_filter):
                # Explicit document metadata is stronger than a crop name that
                # merely appears inside a broad multi-crop textbook.
                bonus += 0.22
            elif not crop_meta and crop_filter.replace("_", " ") in chunk.text.lower():
                bonus += 0.04

        if stage_filter:
            if stage_meta and (stage_filter in stage_meta or stage_meta in stage_filter):
                bonus += 0.03
            elif not stage_meta and stage_filter.replace("_", " ") in chunk.text.lower():
                bonus += 0.01

        bonus += min(_topic_hits(chunk, filters) * 0.008, 0.04)

        preferred_doc_types = {str(x).lower() for x in filters.get("preferred_doc_types", [])}
        issue_parameters = [str(x).lower() for x in filters.get("issue_parameters", [])]
        if preferred_doc_types:
            doc_type_preview = str(metadata.get("doc_type") or metadata.get("jenis_dokumen") or "").lower()
            if doc_type_preview in preferred_doc_types:
                bonus += 0.02
        if issue_parameters:
            haystack = _stringify([chunk.text, metadata]).lower().replace("_", " ")
            bonus += min(sum(1 for item in issue_parameters if item and item in haystack) * 0.02, 0.04)

    authority = str(metadata.get("authority") or "").upper()
    if authority == "A":
        bonus += 0.02
    elif authority == "B":
        bonus += 0.01

    doc_type = str(metadata.get("doc_type") or "unknown").lower()
    source_type = str(metadata.get("source_type") or "unknown").lower()
    bonus += DOC_TYPE_WEIGHT.get(doc_type, 0.0) * 0.12

    if source_type in {"ebook_manual_resmi", "manual", "sop", "petunjuk_teknis"}:
        bonus += 0.015
    elif source_type in {"paper", "paper_riset_asli", "jurnal", "journal"}:
        bonus += 0.008

    return bonus


class TfidfRetriever:
    """Domain-aware TF-IDF retriever.

    Tetap deploy-friendly dan kompatibel dengan API lama, tetapi sekarang:
    - memakai n-gram untuk frasa agronomi;
    - melakukan query expansion N/P/K/pH/EC/soil moisture;
    - menyimpan metadata chunk;
    - menerima filters/metadata_filters/filter dari caller MQTT processor;
    - melakukan rerank ringan berdasarkan crop, fase, topic, doc_type, authority.
    """

    def __init__(self, max_features: int | None = None, ngram_max: int | None = None):
        self.max_features = int(max_features or settings.tfidf_max_features)
        self.ngram_max = int(ngram_max or settings.tfidf_ngram_max)
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            max_features=self.max_features,
            ngram_range=(1, max(1, self.ngram_max)),
            sublinear_tf=True,
            max_df=1.0,
            token_pattern=r"(?u)\b\w[\w\-\.]+\b",
        )
        self.matrix = None
        self.chunks: list[Chunk] = []
        # Komponen hybrid (opsional; index lama tanpa komponen ini tetap jalan
        # dengan TF-IDF kata saja).
        self.char_vectorizer: TfidfVectorizer | None = None
        self.char_matrix = None
        self.bm25_vectorizer: CountVectorizer | None = None
        self.bm25_matrix = None
        self.bm25_idf = None

    @property
    def has_hybrid(self) -> bool:
        return self.char_matrix is not None and self.bm25_matrix is not None

    def fit(self, chunks: list[Chunk], hybrid: bool | None = None) -> None:
        if not chunks:
            raise ValueError("chunks kosong. Tidak bisa membuat retriever.")

        self.chunks = chunks
        searchable = [_searchable_chunk_text(chunk) for chunk in chunks]
        chunk_texts = [normalize_agronomy_text(text) for text in searchable]
        self.matrix = self.vectorizer.fit_transform(chunk_texts)

        if hybrid is None:
            hybrid = settings.retrieval_mode == "hybrid"
        if hybrid:
            self._fit_hybrid(searchable, chunk_texts)

    def build_hybrid(self) -> None:
        searchable = [_searchable_chunk_text(chunk) for chunk in self.chunks]
        self._fit_hybrid(searchable, [normalize_agronomy_text(text) for text in searchable])

    def _fit_hybrid(self, searchable: list[str], normalized: list[str]) -> None:
        # N-gram karakter menangkap kata berimbuhan (pupuk/pemupukan,
        # kurang/kekurangan) yang luput dari TF-IDF per kata.
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            # min_df=2 membuang n-gram unik pada korpus besar, tetapi pada korpus
            # sangat kecil bisa membuang semua term (ValueError).
            min_df=2 if len(searchable) >= 50 else 1,
            max_features=settings.char_ngram_max_features,
            lowercase=True,
            dtype=np.float32,
        )
        self.char_matrix = self.char_vectorizer.fit_transform(searchable)

        # BM25 (k1=1.2, b=0.75): normalisasi panjang chunk yang lebih baik dari cosine.
        self.bm25_vectorizer = CountVectorizer(lowercase=True, token_pattern=r"(?u)\b\w[\w\-\.]+\b")
        tf = self.bm25_vectorizer.fit_transform(normalized).tocsr().astype(np.float32)
        doc_len = np.asarray(tf.sum(axis=1)).ravel()
        avg_len = float(doc_len.mean()) or 1.0
        doc_freq = np.bincount(tf.indices, minlength=tf.shape[1])
        n_docs = tf.shape[0]
        self.bm25_idf = np.log(1 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5)).astype(np.float32)
        k1, b = 1.2, 0.75
        rows = np.repeat(np.arange(n_docs), np.diff(tf.indptr))
        tf.data = tf.data * (k1 + 1) / (tf.data + k1 * (1 - b + b * doc_len[rows] / avg_len))
        self.bm25_matrix = tf.tocsc()

    def _bm25_scores(self, expanded_question: str) -> np.ndarray:
        query_terms = self.bm25_vectorizer.transform([expanded_question]).indices
        if len(query_terms) == 0:
            return np.zeros(self.bm25_matrix.shape[0], dtype=np.float32)
        scores = np.asarray(
            self.bm25_matrix[:, query_terms].multiply(self.bm25_idf[query_terms]).sum(axis=1)
        ).ravel()
        peak = float(scores.max())
        return scores / peak if peak > 0 else scores

    def _ranking_scores(self, question: str, expanded: str, word_scores: np.ndarray) -> np.ndarray:
        """Hybrid score for ORDERING only.

        Field ``score`` pada hasil tetap cosine TF-IDF kata agar ambang MIN_SCORE
        dan confidence MQTT tidak bergeser; skala skor hybrid berbeda.
        """
        if not (self.has_hybrid and settings.retrieval_mode == "hybrid"):
            return word_scores
        char_query = f"{question} {farmer_phrase_terms(question)}".strip() if settings.enable_query_expansion else question
        char_scores = cosine_similarity(self.char_vectorizer.transform([char_query]), self.char_matrix).ravel()
        # BM25 dinormalisasi ke [0,1] lalu diskalakan ke puncak cosine kata
        # supaya ketiga sinyal berkontribusi seimbang.
        bm25_scores = self._bm25_scores(expanded) * float(word_scores.max())
        return (word_scores + char_scores + bm25_scores) / 3.0

    def search(
        self,
        question: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        metadata_filters: dict[str, Any] | None = None,
        filter: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        if self.matrix is None or not self.chunks:
            raise RuntimeError("Retriever belum dibuat. Jalankan build_index terlebih dahulu.")

        question = str(question or "").strip()
        if not question:
            return []

        active_filters = filters or metadata_filters or filter or {}
        expanded = expand_query(question)
        question_vector = self.vectorizer.transform([expanded])
        scores = cosine_similarity(question_vector, self.matrix).flatten()
        ranking = self._ranking_scores(question, expanded, scores)

        # Ambil kandidat lebih banyak dulu, lalu soft-filter + rerank.
        candidate_count = min(len(self.chunks), max(top_k * 12, 80))
        # argpartition O(n) lalu sort kecil, bukan sort penuh semua chunk per query.
        if candidate_count < len(ranking):
            partition = np.argpartition(ranking, -candidate_count)[-candidate_count:]
        else:
            partition = np.arange(len(ranking))
        top_indices = partition[np.argsort(ranking[partition])[::-1]]

        filtered_indices = [idx for idx in top_indices if _metadata_matches(self.chunks[int(idx)], active_filters)]
        if not filtered_indices:
            filtered_indices = list(top_indices)

        results: list[RetrievedChunk] = []
        for raw_index in filtered_indices:
            index = int(raw_index)
            chunk = self.chunks[index]
            raw_score = float(scores[index]) if math.isfinite(float(scores[index])) else 0.0
            raw_rank = float(ranking[index]) if math.isfinite(float(ranking[index])) else 0.0
            quality = _content_quality_factor(chunk)
            base_score = raw_score * quality
            # Authority/doc-type bonuses are tie breakers, not substitutes for
            # semantic relevance. A zero-score cover page must remain at zero.
            relevance_gate = min(max(base_score, 0.0) / 0.15, 1.0)
            rerank_bonus = min(_rerank_bonus(chunk, active_filters), 0.30) * relevance_gate
            rerank_score = raw_rank * quality + rerank_bonus
            results.append(
                RetrievedChunk(
                    score=base_score,
                    source=chunk.source,
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    metadata=dict(chunk.metadata or {}),
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    section=chunk.section,
                    rerank_score=round(rerank_score, 6),
                )
            )

        results.sort(key=lambda item: item.rerank_score if item.rerank_score is not None else item.score, reverse=True)
        return suppress_near_duplicates(results, top_k)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": INDEX_SCHEMA_VERSION,
            "max_features": self.max_features,
            "ngram_max": self.ngram_max,
            "vectorizer": self.vectorizer,
            "matrix": self.matrix,
            "chunks": [asdict(chunk) for chunk in self.chunks],
        }
        # Tulis ke file sementara lalu ganti atomik: worker yang sedang memuat
        # index tidak pernah membaca file setengah jadi.
        tmp_path = path.with_name(path.name + ".tmp")
        joblib.dump(payload, tmp_path)
        tmp_path.replace(path)

    @classmethod
    def load(cls, path: Path) -> "TfidfRetriever":
        if not path.exists():
            raise FileNotFoundError(f"Index tidak ditemukan: {path}")

        payload = joblib.load(path)
        retriever = cls(
            max_features=payload.get("max_features", settings.tfidf_max_features),
            ngram_max=payload.get("ngram_max", settings.tfidf_ngram_max),
        )
        retriever.vectorizer = payload["vectorizer"]
        retriever.matrix = payload["matrix"]
        retriever.chunks = [_chunk_from_payload(chunk) for chunk in payload.get("chunks", [])]
        if settings.retrieval_mode == "hybrid" and retriever.chunks:
            # Komponen hybrid dibangun di memori, tidak disimpan ke disk: file
            # index tetap ~26 MB (versi tersimpan ~100 MB) dan index lama tidak
            # perlu dibangun ulang. Biaya: beberapa detik saat startup.
            retriever.build_hybrid()
        return retriever
