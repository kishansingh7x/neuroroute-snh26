"""Online LinUCB contextual bandit persisted in SQLite traces.db."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from backend.app.config import AppConfig, get_config
from backend.app.schemas import PresetType

_FEATURE_DIM = 6


@dataclass(slots=True)
class BanditSelection:
    arm: str
    ucb_score: float
    features: list[float]


class LinUCBBandit:
    """Disjoint LinUCB contextual bandit optimizing Score = lambda * quality_reward - normalized_cost."""

    def __init__(self, config: AppConfig | None = None, db_path: str | Path | None = None) -> None:
        self.config = config or get_config()
        resolved = Path(db_path) if db_path else self.config.resolve_path(self.config.cache.sqlite_path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = resolved
        self.alpha = self.config.bandit.alpha
        self.arms = list(self.config.bandit.arms)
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
                CREATE TABLE IF NOT EXISTS bandit_arms (
                    arm TEXT PRIMARY KEY,
                    a_matrix_json TEXT NOT NULL,
                    b_vector_json TEXT NOT NULL,
                    pulls INTEGER NOT NULL DEFAULT 0,
                    total_reward REAL NOT NULL DEFAULT 0.0,
                    total_cost_usd REAL NOT NULL DEFAULT 0.0,
                    updated_at REAL NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS bandit_updates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    arm TEXT NOT NULL,
                    preset TEXT NOT NULL,
                    quality_reward REAL NOT NULL,
                    cost_usd REAL NOT NULL,
                    normalized_cost REAL NOT NULL,
                    score REAL NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )
            now = time.time()
            eye = np.eye(_FEATURE_DIM, dtype=float).tolist()
            zeros = [0.0] * _FEATURE_DIM
            for arm in self.arms:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO bandit_arms (
                        arm, a_matrix_json, b_vector_json, pulls, total_reward, total_cost_usd, updated_at
                    ) VALUES (?, ?, ?, 0, 0.0, 0.0, ?)
                    """,
                    (arm, json.dumps(eye), json.dumps(zeros), now),
                )

    @staticmethod
    def build_features(
        *,
        complexity_score: float,
        router_confidence: float,
        router_margin: float,
        preset_lambda: float,
        requires_rag_or_high_risk: bool,
    ) -> list[float]:
        return [
            1.0,
            float(min(1.0, max(0.0, complexity_score))),
            float(min(1.0, max(0.0, router_confidence))),
            float(min(1.0, max(0.0, router_margin))),
            float(min(1.0, max(0.0, preset_lambda))),
            1.0 if requires_rag_or_high_risk else 0.0,
        ]

    def select_arm(
        self,
        *,
        complexity_score: float,
        router_confidence: float,
        router_margin: float,
        preset: PresetType,
        requires_rag_or_high_risk: bool,
    ) -> BanditSelection:
        preset_cfg = self.config.presets[preset]
        features = self.build_features(
            complexity_score=complexity_score,
            router_confidence=router_confidence,
            router_margin=router_margin,
            preset_lambda=preset_cfg.lambda_weight,
            requires_rag_or_high_risk=requires_rag_or_high_risk,
        )
        x = np.asarray(features, dtype=float)

        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT arm, a_matrix_json, b_vector_json, pulls FROM bandit_arms").fetchall()

        best_arm = preset_cfg.initial_tier
        best_score = float("-inf")

        for row in rows:
            arm = row["arm"]
            if arm not in self.arms:
                continue
            A = np.asarray(json.loads(row["a_matrix_json"]), dtype=float)
            b = np.asarray(json.loads(row["b_vector_json"]), dtype=float)
            A_inv = np.linalg.inv(A)
            theta = A_inv @ b
            ucb = float(theta @ x + self.alpha * np.sqrt(max(0.0, float(x @ A_inv @ x))))

            # Light preset alignment prior during initial cold-start (< 3 pulls)
            if int(row["pulls"]) < 3 and arm == preset_cfg.initial_tier:
                ucb += 0.15

            if ucb > best_score:
                best_score = ucb
                best_arm = arm

        return BanditSelection(arm=best_arm, ucb_score=round(best_score, 6), features=features)

    def update(
        self,
        *,
        arm: str,
        features: list[float],
        quality_reward: float,
        cost_usd: float,
        preset: PresetType,
    ) -> float:
        """Update LinUCB parameters with Score = lambda * quality_reward - normalized_cost."""
        if arm not in self.arms:
            return 0.0
        preset_lambda = self.config.presets[preset].lambda_weight
        normalized_cost = min(2.0, max(0.0, cost_usd / self.config.bandit.cost_ceiling_usd))
        score = round(preset_lambda * quality_reward - normalized_cost, 6)
        x = np.asarray(features, dtype=float)
        now = time.time()

        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT a_matrix_json, b_vector_json, pulls, total_reward, total_cost_usd FROM bandit_arms WHERE arm = ?",
                (arm,),
            ).fetchone()
            if row is None:
                return score
            A = np.asarray(json.loads(row["a_matrix_json"]), dtype=float) + np.outer(x, x)
            b = np.asarray(json.loads(row["b_vector_json"]), dtype=float) + score * x
            conn.execute(
                """
                UPDATE bandit_arms
                SET a_matrix_json = ?, b_vector_json = ?, pulls = ?, total_reward = ?, total_cost_usd = ?, updated_at = ?
                WHERE arm = ?
                """,
                (
                    json.dumps(A.tolist()),
                    json.dumps(b.tolist()),
                    int(row["pulls"]) + 1,
                    float(row["total_reward"]) + score,
                    float(row["total_cost_usd"]) + cost_usd,
                    now,
                    arm,
                ),
            )
            conn.execute(
                """
                INSERT INTO bandit_updates (arm, preset, quality_reward, cost_usd, normalized_cost, score, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (arm, preset, quality_reward, cost_usd, normalized_cost, score, now),
            )
        return score

    def get_stats(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT arm, a_matrix_json, b_vector_json, pulls, total_reward, total_cost_usd, updated_at FROM bandit_arms ORDER BY arm ASC"
            ).fetchall()
        stats: list[dict[str, Any]] = []
        for r in rows:
            pulls = int(r["pulls"])
            A = np.asarray(json.loads(r["a_matrix_json"]), dtype=float)
            b = np.asarray(json.loads(r["b_vector_json"]), dtype=float)
            theta = np.linalg.inv(A) @ b
            stats.append(
                {
                    "arm": r["arm"],
                    "pulls": pulls,
                    "total_reward": round(float(r["total_reward"]), 6),
                    "avg_score": round(float(r["total_reward"]) / pulls, 6) if pulls > 0 else 0.0,
                    "total_cost_usd": round(float(r["total_cost_usd"]), 8),
                    "weights": [round(float(w), 4) for w in theta.tolist()],
                }
            )
        return stats
