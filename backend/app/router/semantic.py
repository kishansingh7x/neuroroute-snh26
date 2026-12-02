"""Stage B semantic pre-router using semantic-router[fastembed] (BAAI/bge-small-en-v1.5 + BM25)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from semantic_router import IndexedRouter, Route
from semantic_router.encoders import BM25Encoder, FastEmbedEncoder

from backend.app.config import AppConfig, get_config


def _default_domain_routes() -> list[Route]:
    """Prototype utterances per domain (never sourced from calibration.jsonl or test.jsonl)."""
    return [
        Route(
            name="factual_qa",
            utterances=[
                "Define a standard scientific constant or chemical element.",
                "What is the name of a capital city, historical figure, or basic networking port?",
                "State a brief textbook definition of a computer science term or protocol.",
                "Give a single-fact answer about biology, physics, geography, or syntax.",
            ],
        ),
        Route(
            name="rag_multihop",
            utterances=[
                "Synthesize technical thresholds and operational constraints across two internal system documents.",
                "Compare hardware specifications, telemetry intervals, and failover limits from the knowledge corpus.",
                "According to the internal architecture and protocol specifications, what two parameters govern recovery?",
                "Retrieve multi-step operational rules, compliance windows, and numeric tolerances from indexed docs.",
            ],
        ),
        Route(
            name="math_symbolic",
            utterances=[
                "Solve an algebraic equation or system of equations symbolically for unknown variables.",
                "Compute the derivative, definite integral, Taylor expansion, or limit of a mathematical function.",
                "Calculate matrix determinant, eigenvalues, inverse, dot product, or modular arithmetic.",
                "Factor a polynomial expression, simplify radicals, or compute binomial coefficients.",
            ],
        ),
        Route(
            name="multimodal_high_risk",
            utterances=[
                "Transcribe an audio clip and extract safety-critical instructions or diagnostic measurements.",
                "Inspect an attached medical, industrial, or security image for defects, hazards, or policy violations.",
                "Audit a high-risk clinical, legal, or financial artifact requiring verification and escalation.",
                "Analyze visual telemetry or spoken audio commands from wearable smart glasses.",
            ],
        ),
    ]


@dataclass(slots=True)
class SemanticRouteResult:
    domain: str
    confidence: float
    margin: float
    latency_ms: float
    calibrated: bool
    scores: dict[str, float]


class SemanticDomainRouter:
    """FastEmbed + BM25 hybrid semantic router with calibration strictly isolated to calibration.jsonl."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or get_config()
        self.encoder = FastEmbedEncoder(name=self.config.router.embedding_model)
        self.sparse_encoder = BM25Encoder()
        self.routes = _default_domain_routes()
        self.router = IndexedRouter(
            encoder=self.encoder,
            sparse_encoder=self.sparse_encoder,
            routes=self.routes,
            alpha=0.7,
            top_k=4,
            confidence_threshold=self.config.router.semantic_threshold,
        )
        self.calibrated = False

    def fit_calibration(self, calibration_path: str | Path | None = None) -> dict[str, object]:
        """Calibrate router thresholds strictly from eval/calibration.jsonl (never test.jsonl)."""
        target = (
            Path(calibration_path)
            if calibration_path
            else self.config.resolve_path(self.config.dataset.calibration_path)
        )
        if target.name == "test.jsonl":
            raise ValueError("Calibration on eval/test.jsonl is strictly prohibited by Rules.md")

        queries: list[str] = []
        labels: list[str | None] = []
        with target.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                queries.append(row["query"])
                labels.append(row["domain"])

        report = self.router.fit(X=queries, y=labels, method="platt")
        self.calibrated = True
        return {
            "samples": len(queries),
            "calibrated": True,
            "report": str(report),
        }

    def warmup(self) -> None:
        """Warm up local FastEmbed ONNX model & index once at startup."""
        _ = self.router("warmup query", limit=len(self.routes))

    def classify(self, query: str) -> SemanticRouteResult:
        """Classify query domain and compute top-1 vs top-2 margin."""
        t0 = time.perf_counter()
        choices = self.router(query, limit=len(self.routes), threshold=0.0)
        if not isinstance(choices, list):
            choices = [choices]

        scores: dict[str, float] = {}
        for choice in choices:
            if choice.name:
                scores[choice.name] = float(choice.confidence or 0.0)

        if not scores:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return SemanticRouteResult(
                domain="factual_qa",
                confidence=0.0,
                margin=0.0,
                latency_ms=latency_ms,
                calibrated=self.calibrated,
                scores={},
            )

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        top_domain, top_conf = ranked[0]
        second_conf = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = max(0.0, round(top_conf - second_conf, 4))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return SemanticRouteResult(
            domain=top_domain,
            confidence=round(top_conf, 4),
            margin=margin,
            latency_ms=latency_ms,
            calibrated=self.calibrated,
            scores=scores,
        )
