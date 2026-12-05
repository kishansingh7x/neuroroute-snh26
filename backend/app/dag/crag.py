"""Embedded Qdrant hybrid dense+sparse retrieval and Corrective RAG (CRAG) relevance grader."""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models
from semantic_router.encoders import FastEmbedEncoder

from backend.app.config import AppConfig, get_config
from backend.app.schemas import CragGrade

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "by",
        "is", "are", "was", "were", "be", "been", "what", "which", "who", "how",
        "when", "where", "why", "does", "do", "did", "can", "from", "into", "at",
        "that", "this", "these", "those", "it", "its", "as", "if", "than", "both",
    }
)
_SPARSE_DIM = 65536


def _tokenize(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    out: list[str] = []
    for tok in tokens:
        out.append(tok)
        if "-" in tok or "_" in tok or "." in tok:
            for part in re.split(r"[-_.]", tok):
                if part and part not in _STOPWORDS:
                    out.append(part)
    return [t for t in out if t not in _STOPWORDS and len(t) >= 2]


def _sparse_index(token: str) -> int:
    return int(hashlib.blake2b(token.encode("utf-8"), digest_size=4).hexdigest(), 16) % _SPARSE_DIM


@dataclass(slots=True)
class RetrievedChunk:
    doc_id: str
    title: str
    domain: str
    text: str
    rrf_score: float
    dense_similarity: float
    lexical_overlap: float
    agreement_score: float


@dataclass(slots=True)
class CragResult:
    grade: CragGrade
    top_score: float
    chunks: list[RetrievedChunk]
    latency_ms: float
    reformulated_query: str | None = None

    def format_context(self) -> str:
        """Format retrieved chunks as grounded context for downstream LLM tiers."""
        lines: list[str] = []
        for chunk in self.chunks:
            lines.append(f"[{chunk.doc_id} | {chunk.title} | score={chunk.agreement_score:.2f}] {chunk.text}")
        return "\n".join(lines)


class HybridCragRetriever:
    """Embedded persistent Qdrant dense+sparse retriever with CRAG relevance grading."""

    def __init__(
        self,
        config: AppConfig | None = None,
        qdrant_path: str | Path | None = None,
        corpus_path: str | Path | None = None,
        encoder: FastEmbedEncoder | None = None,
    ) -> None:
        self.config = config or get_config()
        resolved_qdrant = Path(qdrant_path) if qdrant_path else self.config.resolve_path(self.config.rag.qdrant_path)
        resolved_qdrant.mkdir(parents=True, exist_ok=True)
        self.qdrant_path = resolved_qdrant
        self.corpus_path = Path(corpus_path) if corpus_path else self.config.resolve_path(self.config.dataset.corpus_path)
        self.collection_name = self.config.rag.collection_name
        self.encoder = encoder or FastEmbedEncoder(name=self.config.router.embedding_model)
        self.client = QdrantClient(path=str(self.qdrant_path))
        # Embedded Qdrant is single-process and not safe for concurrent access from worker threads.
        self._lock = threading.Lock()
        self._idf: dict[str, float] = {}
        self._corpus_docs: list[dict[str, str]] = []
        self._dense_cache: dict[str, np.ndarray] = {}
        self._load_corpus()
        self.ensure_indexed()

    def close(self) -> None:
        self.client.close()

    def _load_corpus(self) -> None:
        docs: list[dict[str, str]] = []
        df: Counter[str] = Counter()
        with self.corpus_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                doc = json.loads(line)
                docs.append(doc)
                uniq = set(_tokenize(f"{doc.get('title', '')} {doc.get('text', '')}"))
                df.update(uniq)
        self._corpus_docs = docs
        total_docs = max(1, len(docs))
        self._idf = {tok: math.log(1.0 + (total_docs - freq + 0.5) / (freq + 0.5)) for tok, freq in df.items()}

    def _encode_sparse(self, text: str) -> models.SparseVector:
        counts = Counter(_tokenize(text))
        if not counts:
            return models.SparseVector(indices=[], values=[])
        bucket: dict[int, float] = {}
        for tok, tf in counts.items():
            idx = _sparse_index(tok)
            weight = (1.0 + math.log(tf)) * self._idf.get(tok, 1.0)
            bucket[idx] = bucket.get(idx, 0.0) + weight
        items = sorted(bucket.items())
        return models.SparseVector(
            indices=[idx for idx, _ in items],
            values=[round(val, 6) for _, val in items],
        )

    def _encode_dense(self, texts: list[str]) -> list[list[float]]:
        vecs = self.encoder(texts)
        return [list(map(float, v)) for v in vecs]

    def ensure_indexed(self, force: bool = False) -> int:
        """Create and populate the embedded Qdrant collection from corpus.jsonl if needed."""
        if not self._corpus_docs:
            return 0
        # Reuse the persisted index only if it was built from this exact corpus content; a same-size edit
        # of corpus.jsonl must not keep serving the old text.
        fingerprint = hashlib.sha256(
            "\n".join(f"{d.get('doc_id')}|{d.get('title', '')}|{d.get('text', '')}" for d in self._corpus_docs).encode(
                "utf-8"
            )
        ).hexdigest()
        exists = self.client.collection_exists(self.collection_name)
        if exists and not force:
            info = self.client.get_collection(self.collection_name)
            if (info.points_count or 0) == len(self._corpus_docs):
                first = self.client.retrieve(self.collection_name, ids=[1], with_payload=True)
                if first and (first[0].payload or {}).get("corpus_sha256") == fingerprint:
                    self._warm_dense_cache()
                    return len(self._corpus_docs)

        doc_texts = [f"{d.get('title', '')}. {d.get('text', '')}" for d in self._corpus_docs]
        dense_vecs = self._encode_dense(doc_texts)
        dim = len(dense_vecs[0])

        if exists:
            self.client.delete_collection(self.collection_name)
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={"dense": models.VectorParams(size=dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={"sparse": models.SparseVectorParams()},
        )

        points: list[models.PointStruct] = []
        for idx, (doc, d_vec, full_text) in enumerate(zip(self._corpus_docs, dense_vecs, doc_texts), start=1):
            s_vec = self._encode_sparse(full_text)
            arr = np.asarray(d_vec, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            self._dense_cache[doc["doc_id"]] = (arr / norm) if norm > 0 else arr
            points.append(
                models.PointStruct(
                    id=idx,
                    vector={"dense": d_vec, "sparse": s_vec},
                    payload={
                        "doc_id": doc["doc_id"],
                        "title": doc.get("title", ""),
                        "domain": doc.get("domain", ""),
                        "text": doc.get("text", ""),
                        "corpus_sha256": fingerprint,
                    },
                )
            )
        self.client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def _warm_dense_cache(self) -> None:
        if len(self._dense_cache) == len(self._corpus_docs):
            return
        doc_texts = [f"{d.get('title', '')}. {d.get('text', '')}" for d in self._corpus_docs]
        dense_vecs = self._encode_dense(doc_texts)
        for doc, d_vec in zip(self._corpus_docs, dense_vecs):
            arr = np.asarray(d_vec, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            self._dense_cache[doc["doc_id"]] = (arr / norm) if norm > 0 else arr

    def _score_chunk(
        self,
        query_dense: np.ndarray,
        query_tokens: set[str],
        payload: dict[str, str],
        rrf_score: float,
    ) -> RetrievedChunk:
        doc_id = payload["doc_id"]
        doc_vec = self._dense_cache.get(doc_id)
        if doc_vec is None:
            doc_vec = np.asarray(self._encode_dense([f"{payload['title']}. {payload['text']}"])[0], dtype=np.float32)
            norm = float(np.linalg.norm(doc_vec))
            doc_vec = (doc_vec / norm) if norm > 0 else doc_vec
            self._dense_cache[doc_id] = doc_vec

        dense_sim = max(0.0, min(1.0, float(np.dot(query_dense, doc_vec))))
        doc_tokens = set(_tokenize(f"{payload.get('title', '')} {payload.get('text', '')}"))
        lexical = (len(query_tokens & doc_tokens) / max(1, len(query_tokens))) if query_tokens else 0.0
        # Weighted cosine-lexical agreement aligned with doc_04 calibration thresholds (0.72 / 0.45)
        agreement = round(max(0.0, min(1.0, 0.65 * dense_sim + 0.35 * lexical)), 4)
        return RetrievedChunk(
            doc_id=doc_id,
            title=payload.get("title", ""),
            domain=payload.get("domain", ""),
            text=payload.get("text", ""),
            rrf_score=round(rrf_score, 4),
            dense_similarity=round(dense_sim, 4),
            lexical_overlap=round(lexical, 4),
            agreement_score=agreement,
        )

    def retrieve_and_grade(self, query: str, top_k: int | None = None) -> CragResult:
        """Execute hybrid dense+sparse RRF search and grade relevance as Correct, Ambiguous, or Incorrect."""
        t0 = time.perf_counter()
        k = top_k or self.config.rag.top_k
        q_dense_raw = np.asarray(self._encode_dense([query])[0], dtype=np.float32)
        q_norm = float(np.linalg.norm(q_dense_raw))
        q_dense = (q_dense_raw / q_norm) if q_norm > 0 else q_dense_raw
        q_sparse = self._encode_sparse(query)
        q_tokens = set(_tokenize(query))

        with self._lock:
            res = self._query(q_dense_raw, q_sparse, k)
        return self._grade(query, res, q_dense, q_tokens, t0)

    def _query(self, q_dense_raw: np.ndarray, q_sparse: models.SparseVector, k: int):  # noqa: ANN202
        return self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(query=q_dense_raw.tolist(), using="dense", limit=max(k * 2, 8)),
                models.Prefetch(query=q_sparse, using="sparse", limit=max(k * 2, 8)),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=k,
            with_payload=True,
        )

    def _grade(self, query: str, res, q_dense: np.ndarray, q_tokens: set[str], t0: float) -> CragResult:  # noqa: ANN001

        chunks = [
            self._score_chunk(q_dense, q_tokens, dict(pt.payload or {}), float(pt.score or 0.0))
            for pt in res.points
            if pt.payload
        ]
        chunks.sort(key=lambda c: c.agreement_score, reverse=True)
        top_score = chunks[0].agreement_score if chunks else 0.0

        grade: CragGrade
        reformulated: str | None = None
        if top_score >= self.config.rag.correct_threshold:
            grade = "Correct"
        elif top_score >= self.config.rag.ambiguous_threshold:
            grade = "Ambiguous"
            reformulated = " ".join(sorted(q_tokens))
        else:
            grade = "Incorrect"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return CragResult(
            grade=grade,
            top_score=top_score,
            chunks=chunks,
            latency_ms=latency_ms,
            reformulated_query=reformulated,
        )
