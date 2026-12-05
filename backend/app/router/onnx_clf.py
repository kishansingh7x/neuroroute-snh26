"""ONNX Runtime complexity classifier with automatic fallback to semantic-router when absent."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from backend.app.config import AppConfig, get_config
from backend.app.router.guards import GuardDecision, evaluate_guards
from backend.app.router.semantic import SemanticDomainRouter
from backend.app.schemas import MediaAttachment, RouterSource


_CANONICAL_DOMAIN = {
    "factual_qa": "factual_qa",
    "fast_chat": "factual_qa",
    "math_symbolic": "math_symbolic",
    "symbolic_math": "math_symbolic",
    "rag_multihop": "rag_multihop",
    "rag_doc": "rag_multihop",
    "multimodal_high_risk": "multimodal_high_risk",
    "multimodal_reasoning": "multimodal_high_risk",
}

_DOMAIN_TO_COMPLEXITY = {
    "factual_qa": 0.18,
    "fast_chat": 0.18,
    "math_symbolic": 0.45,
    "symbolic_math": 0.45,
    "rag_multihop": 0.65,
    "rag_doc": 0.65,
    "multimodal_high_risk": 0.90,
    "multimodal_reasoning": 0.90,
}

_DOMAIN_TO_RECOMMENDED_NODE = {
    "factual_qa": "tier_1_small",
    "fast_chat": "tier_1_small",
    "math_symbolic": "math_tool",
    "symbolic_math": "math_tool",
    "rag_multihop": "crag_rag",
    "rag_doc": "crag_rag",
    "multimodal_high_risk": "tier_3_frontier",
    "multimodal_reasoning": "tier_3_frontier",
}


@dataclass(slots=True)
class PreRouterDecision:
    domain: str
    recommended_node: str
    router_source: RouterSource
    complexity_score: float
    confidence: float
    margin: float
    pre_router_ms: float
    guard_ms: float
    fallback_used: bool
    reason: str
    unsafe_input: bool = False


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


class OnnxComplexityClassifier:
    """CPU ONNX Runtime classifier (<15 ms) that degrades cleanly if router_model.onnx is absent."""

    def __init__(self, config: AppConfig | None = None, model_path: str | Path | None = None) -> None:
        self.config = config or get_config()
        resolved = Path(model_path) if model_path else self.config.resolve_path(self.config.router.onnx_model_path)
        self.model_path = resolved
        self.session: ort.InferenceSession | None = None
        self.tokenizer: Tokenizer | None = None
        self._input_names: list[str] = []
        self.expects_text = False
        self.available = False
        self.labels = list(self.config.dataset.domains)
        self._load_if_present()

    def _load_labels(self) -> list[str]:
        label_map_path = self.model_path.parent / "label_map.json"
        if not label_map_path.exists():
            return list(self.config.dataset.domains)
        data = json.loads(label_map_path.read_text(encoding="utf-8"))
        id2label = data.get("id2label")
        if isinstance(id2label, dict) and id2label:
            return [label for _, label in sorted(((int(k), str(v)) for k, v in id2label.items()), key=lambda item: item[0])]
        label2id = data.get("label2id")
        if isinstance(label2id, dict) and label2id:
            return [label for label, _ in sorted(((str(k), int(v)) for k, v in label2id.items()), key=lambda item: item[1])]
        return list(self.config.dataset.domains)

    def _load_if_present(self) -> None:
        if not self.model_path.exists():
            self.session = None
            self.tokenizer = None
            self._input_names = []
            self.expects_text = False
            self.available = False
            return
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 0
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = [inp.name for inp in self.session.get_inputs()]
        self.expects_text = "input_ids" in self._input_names and "attention_mask" in self._input_names
        if self.expects_text:
            tokenizer_path = self.model_path.parent / "tokenizer.json"
            if not tokenizer_path.exists():
                self.session = None
                self.tokenizer = None
                self.expects_text = False
                self.available = False
                return
            tok = Tokenizer.from_file(str(tokenizer_path))
            tok.enable_truncation(max_length=128)
            self.tokenizer = tok
            self.labels = self._load_labels()
        self.available = True

    def predict(self, inputs: str | list[float]) -> tuple[str, float, float, float]:
        """Run ONNX CPU inference on raw text or an embedding vector. Returns (domain, conf, margin, ms)."""
        if not self.available or self.session is None:
            raise RuntimeError(f"ONNX model not available at {self.model_path}")
        t0 = time.perf_counter()
        if self.expects_text:
            if not isinstance(inputs, str):
                raise TypeError("Transformer ONNX model requires a raw query string")
            if self.tokenizer is None:
                raise RuntimeError(f"Tokenizer not loaded for {self.model_path}")
            encoded = self.tokenizer.encode(inputs)
            feed: dict[str, np.ndarray] = {
                "input_ids": np.asarray([encoded.ids], dtype=np.int64),
                "attention_mask": np.asarray([encoded.attention_mask], dtype=np.int64),
            }
            if "token_type_ids" in self._input_names:
                feed["token_type_ids"] = np.zeros_like(feed["input_ids"], dtype=np.int64)
            outputs = self.session.run(None, feed)
        else:
            if isinstance(inputs, str):
                raise TypeError("Embedding ONNX model requires a float embedding vector")
            arr = np.asarray([inputs], dtype=np.float32)
            outputs = self.session.run(None, {self._input_names[0]: arr})

        probs = _softmax(np.asarray(outputs[0][0], dtype=np.float32))
        order = np.argsort(probs)[::-1]
        top_idx = int(order[0])
        second_idx = int(order[1]) if len(order) > 1 else top_idx
        top_conf = float(probs[top_idx])
        second_conf = float(probs[second_idx]) if len(order) > 1 else 0.0
        margin = max(0.0, round(top_conf - second_conf, 4))
        raw_domain = self.labels[top_idx] if top_idx < len(self.labels) else self.labels[0]
        domain = _CANONICAL_DOMAIN.get(raw_domain, raw_domain)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return domain, round(top_conf, 4), margin, latency_ms


class ZeroLLMPreRouter:
    """Unified <15 ms Stage A (Guards) + Stage B (ONNX or semantic-router fallback) pre-router."""

    def __init__(
        self,
        config: AppConfig | None = None,
        semantic_router: SemanticDomainRouter | None = None,
        onnx_classifier: OnnxComplexityClassifier | None = None,
    ) -> None:
        self.config = config or get_config()
        self.semantic = semantic_router or SemanticDomainRouter(self.config)
        self.onnx = onnx_classifier or OnnxComplexityClassifier(self.config)

    def warmup(self) -> None:
        self.semantic.warmup()
        if self.onnx.available and self.onnx.expects_text:
            self.onnx.predict("warmup")

    def route(self, query: str, media: MediaAttachment | None = None) -> PreRouterDecision:
        t0 = time.perf_counter()
        guard: GuardDecision = evaluate_guards(query, media)
        if guard.matched and guard.domain is not None:
            total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return PreRouterDecision(
                domain=guard.domain,
                recommended_node=guard.route_hint or _DOMAIN_TO_RECOMMENDED_NODE[guard.domain],
                router_source="guard",
                complexity_score=_DOMAIN_TO_COMPLEXITY.get(guard.domain, 0.5),
                confidence=guard.confidence,
                margin=guard.margin,
                pre_router_ms=total_ms,
                guard_ms=guard.latency_ms,
                fallback_used=False,
                reason=guard.reason,
                unsafe_input=guard.unsafe_input,
            )

        if self.onnx.available:
            if self.onnx.expects_text:
                domain, conf, margin, onnx_ms = self.onnx.predict(query)
            else:
                emb = self.semantic.encoder([query])[0]
                domain, conf, margin, onnx_ms = self.onnx.predict(emb)
            if conf >= self.config.router.onnx_confidence_threshold:
                total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                return PreRouterDecision(
                    domain=domain,
                    recommended_node=_DOMAIN_TO_RECOMMENDED_NODE.get(domain, "tier_2_mid"),
                    router_source="onnx",
                    complexity_score=round(_DOMAIN_TO_COMPLEXITY.get(domain, 0.5) * (0.85 + 0.15 * conf), 4),
                    confidence=conf,
                    margin=margin,
                    pre_router_ms=total_ms,
                    guard_ms=guard.latency_ms,
                    fallback_used=False,
                    reason=f"onnx_cpu_inference({onnx_ms}ms)",
                )

        # Automatic fallback to semantic-router when router_model.onnx is absent or low-confidence
        sem = self.semantic.classify(query)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        base_comp = _DOMAIN_TO_COMPLEXITY.get(sem.domain, 0.5)
        # Adjust complexity gently within [0, 1] using query length & confidence margin
        len_adj = min(0.08, math.log1p(len(query.split())) * 0.02)
        complexity = round(min(1.0, max(0.0, base_comp + len_adj)), 4)

        return PreRouterDecision(
            domain=sem.domain,
            recommended_node=_DOMAIN_TO_RECOMMENDED_NODE.get(sem.domain, "tier_2_mid"),
            router_source="semantic",
            complexity_score=complexity,
            confidence=sem.confidence,
            margin=sem.margin,
            pre_router_ms=total_ms,
            guard_ms=guard.latency_ms,
            fallback_used=not self.onnx.available,
            reason="semantic_fallback_no_onnx" if not self.onnx.available else "semantic_low_onnx_conf",
        )
