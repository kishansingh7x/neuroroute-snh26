"""SQLite prompt-hash and category-aware semantic cache persisted in backend/data/traces.db."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.app.config import AppConfig, get_config


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _hashed_bow_vector(text: str, dims: int = 128) -> list[float]:
    """Build a deterministic L2-normalized feature vector from unigrams and character trigrams."""
    vec = [0.0] * dims
    tokens = _TOKEN_RE.findall(text.lower())
    for tok in tokens:
        idx = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).hexdigest(), 16) % dims
        vec[idx] += 1.0
        if len(tok) >= 3:
            for i in range(len(tok) - 2):
                tri = tok[i : i + 3]
                t_idx = int(hashlib.blake2b(tri.encode("utf-8"), digest_size=4).hexdigest(), 16) % dims
                vec[t_idx] += 0.5
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        vec = [v / norm for v in vec]
    return vec


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


# Tokens that change the answer even when the rest of the sentence is identical: numbers, identifiers
# carrying digits ("solara-9", "gpt-oss-120b", "x**2"), and negations.
_SALIENT_RE = re.compile(r"[a-z0-9_.\-*/^]*\d[a-z0-9_.\-*/^]*|\b(?:not|no|never|without|except)\b")


def salient_tokens(text: str) -> frozenset[str]:
    return frozenset(_SALIENT_RE.findall(text.lower()))


@dataclass(slots=True)
class CacheLookupResult:
    hit_type: str  # "exact_hash" | "semantic"
    similarity: float
    payload: dict[str, Any]


class SemanticCache:
    """Prompt-hash + category-aware semantic cache stored in SQLite."""

    def __init__(self, config: AppConfig | None = None, db_path: str | Path | None = None) -> None:
        self.config = config or get_config()
        resolved = Path(db_path) if db_path else self.config.resolve_path(self.config.cache.sqlite_path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = resolved
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache_entries (
                    prompt_hash TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    preset TEXT NOT NULL,
                    query_text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    hit_count INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cache_cat_preset ON cache_entries(category, preset, created_at);"
            )

    @staticmethod
    def compute_prompt_hash(
        query: str,
        category: str,
        preset: str,
        media_digest: str | None = None,
    ) -> str:
        normalized = " ".join(query.strip().lower().split())
        raw = f"{preset}::{category}::{normalized}::{media_digest or ''}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def lookup(
        self,
        query: str,
        category: str,
        preset: str,
        media_digest: str | None = None,
        embedding: list[float] | None = None,
    ) -> CacheLookupResult | None:
        now = time.time()
        min_created = now - self.config.cache.ttl_seconds
        prompt_hash = self.compute_prompt_hash(query, category, preset, media_digest)

        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT prompt_hash, response_json, created_at
                FROM cache_entries
                WHERE prompt_hash = ? AND created_at >= ?
                """,
                (prompt_hash, min_created),
            ).fetchone()
            if row is not None:
                conn.execute(
                    "UPDATE cache_entries SET hit_count = hit_count + 1 WHERE prompt_hash = ?",
                    (prompt_hash,),
                )
                return CacheLookupResult(
                    hit_type="exact_hash",
                    similarity=1.0,
                    payload=json.loads(row["response_json"]),
                )

            # Category-aware semantic lookup (disabled when binary media is attached)
            if media_digest is not None:
                return None

            query_vec = embedding if embedding is not None else _hashed_bow_vector(query)
            candidates = conn.execute(
                """
                SELECT prompt_hash, query_text, embedding_json, response_json
                FROM cache_entries
                WHERE category = ? AND preset = ? AND created_at >= ?
                ORDER BY created_at DESC
                LIMIT 200
                """,
                (category, preset, min_created),
            ).fetchall()

            query_salient = salient_tokens(query)
            best_sim = -1.0
            best_row: sqlite3.Row | None = None
            for cand in candidates:
                # A paraphrase may reuse an answer; a different entity, number or negation may not
                # ("Solara-9" vs "Solara-7" scores 0.97 on surface similarity).
                if salient_tokens(cand["query_text"]) != query_salient:
                    continue
                cand_vec = json.loads(cand["embedding_json"])
                if len(cand_vec) != len(query_vec):
                    continue
                sim = _cosine_similarity(query_vec, cand_vec)
                if sim > best_sim:
                    best_sim = sim
                    best_row = cand

            if best_row is not None and best_sim >= self.config.cache.semantic_similarity_threshold:
                conn.execute(
                    "UPDATE cache_entries SET hit_count = hit_count + 1 WHERE prompt_hash = ?",
                    (best_row["prompt_hash"],),
                )
                return CacheLookupResult(
                    hit_type="semantic",
                    similarity=round(best_sim, 4),
                    payload=json.loads(best_row["response_json"]),
                )

        return None

    def store(
        self,
        query: str,
        category: str,
        preset: str,
        response_payload: dict[str, Any],
        media_digest: str | None = None,
        embedding: list[float] | None = None,
    ) -> str:
        prompt_hash = self.compute_prompt_hash(query, category, preset, media_digest)
        vec = embedding if embedding is not None else _hashed_bow_vector(query)
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO cache_entries (
                    prompt_hash, category, preset, query_text, embedding_json, response_json, created_at, hit_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(prompt_hash) DO UPDATE SET
                    embedding_json = excluded.embedding_json,
                    response_json = excluded.response_json,
                    created_at = excluded.created_at
                """,
                (
                    prompt_hash,
                    category,
                    preset,
                    query.strip(),
                    json.dumps(vec),
                    json.dumps(response_payload),
                    now,
                ),
            )
        return prompt_hash
