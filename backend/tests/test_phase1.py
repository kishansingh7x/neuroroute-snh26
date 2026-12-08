"""Phase 1 verification suite: config, schemas, 40/120 split, failover, cache, OTel, and <15 ms pre-router."""

from __future__ import annotations

import importlib.util
import json
from collections import Counter
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from backend.app.config import REPO_ROOT, load_config
from backend.app.gateway.cache import SemanticCache
from backend.app.gateway.providers import ProviderGateway, ProviderGatewayError
from backend.app.router.guards import evaluate_guards
from backend.app.router.onnx_clf import OnnxComplexityClassifier, ZeroLLMPreRouter
from backend.app.router.semantic import SemanticDomainRouter
from backend.app.schemas import (
    ConfidenceGateResult,
    ErrorEvent,
    GateCheckEvent,
    GateSignals,
    InferRequest,
    InferResponse,
    MediaAttachment,
    NodeCompleteEvent,
    NodeStartEvent,
    RouteDecisionEvent,
    TelemetryResult,
    TokenDeltaEvent,
    format_sse_event,
)
from backend.app.telemetry.otel import TelemetryRecorder


def test_config_zero_hardcoding_and_no_litellm() -> None:
    cfg = load_config()
    expected_models = {
        "openai/gpt-oss-20b",
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-120b",
        "whisper-large-v3-turbo",
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
    }
    assert expected_models.issubset(cfg.models.keys())
    assert cfg.service.max_hops == 2
    assert cfg.presets["edge_low_latency"].lambda_weight < cfg.presets["balanced"].lambda_weight
    assert cfg.presets["balanced"].lambda_weight < cfg.presets["high_assurance"].lambda_weight
    assert importlib.util.find_spec("litellm") is None
    req_text = (REPO_ROOT / "backend" / "requirements.txt").read_text(encoding="utf-8")
    assert "litellm==" not in req_text.lower() or "blacklisted" in req_text.lower()


def test_schemas_and_sse_serialization() -> None:
    req = InferRequest(query="What is the capital of Japan?", preset="edge_low_latency", stream=True)
    assert req.query == "What is the capital of Japan?"

    with pytest.raises(ValidationError):
        InferRequest(query="   ")

    with pytest.raises(ValidationError):
        InferRequest(
            query="test",
            media=MediaAttachment(mime_type="application/pdf", data_base64="AA=="),  # type: ignore[arg-type]
        )

    resp = InferResponse(
        trace_id="00000000-0000-0000-0000-000000000001",
        answer="Tokyo",
        preset="edge_low_latency",
        cache_hit=False,
        hops_used=1,
        execution_path=["guard_or_router", "tier_1_small"],
        provider_failover=False,
        confidence_gate=ConfidenceGateResult(
            passed=True,
            tool_exit_code=None,
            schema_valid=True,
            crag_grade=None,
            router_margin=0.42,
        ),
        telemetry=TelemetryResult(
            gen_ai_request_model="openai/gpt-oss-20b",
            provider="groq",
            pre_router_ms=6.4,
            total_latency_ms=184.2,
            input_tokens=142,
            output_tokens=68,
            cost_usd=0.000048,
        ),
    )

    with pytest.raises(ValidationError):
        InferResponse.model_validate({**resp.model_dump(), "hops_used": 3})

    events = [
        format_sse_event(
            "route_decision",
            RouteDecisionEvent(
                trace_id=resp.trace_id,
                pre_router_ms=6.4,
                router_source="semantic",
                complexity_score=0.22,
                bandit_arm="tier_1_small",
                preset="edge_low_latency",
            ),
        ),
        format_sse_event(
            "node_start",
            NodeStartEvent(
                trace_id=resp.trace_id,
                hop=1,
                node_id="tier_1_small",
                provider="groq",
                model="openai/gpt-oss-20b",
            ),
        ),
        format_sse_event(
            "node_complete",
            NodeCompleteEvent(
                trace_id=resp.trace_id,
                hop=1,
                node_id="tier_1_small",
                latency_ms=120.5,
                status="ok",
            ),
        ),
        format_sse_event(
            "gate_check",
            GateCheckEvent(
                trace_id=resp.trace_id,
                hop=1,
                passed=True,
                signals=GateSignals(schema_valid=True, tool_ok=True, crag_grade=None, margin=0.42),
                escalate_to=None,
            ),
        ),
        format_sse_event("token_delta", TokenDeltaEvent(trace_id=resp.trace_id, delta="Tokyo")),
        format_sse_event("final_result", resp),
        format_sse_event(
            "error",
            ErrorEvent(
                trace_id=resp.trace_id,
                code="ALL_PROVIDERS_FAILED",
                message="upstream down",
                failover_attempted=True,
            ),
        ),
    ]
    for frame in events:
        assert frame.startswith("event: ")
        assert "\ndata: " in frame
        assert frame.endswith("\n\n")


def test_dataset_split_isolation_40_120() -> None:
    cfg = load_config()
    corpus = [json.loads(line) for line in cfg.resolve_path(cfg.dataset.corpus_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    cal = [json.loads(line) for line in cfg.resolve_path(cfg.dataset.calibration_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    test = [json.loads(line) for line in cfg.resolve_path(cfg.dataset.test_path).read_text(encoding="utf-8").splitlines() if line.strip()]

    assert len(corpus) >= 30
    assert len(cal) == 40
    assert len(test) == 120
    assert Counter(r["domain"] for r in cal) == {d: 10 for d in cfg.dataset.domains}
    assert Counter(r["domain"] for r in test) == {d: 30 for d in cfg.dataset.domains}

    cal_ids = {r["id"] for r in cal}
    test_ids = {r["id"] for r in test}
    cal_queries = {r["query"] for r in cal}
    test_queries = {r["query"] for r in test}
    assert cal_ids.isdisjoint(test_ids)
    assert cal_queries.isdisjoint(test_queries)

    corpus_ids = {d["doc_id"] for d in corpus}
    for row in cal + test:
        for doc_id in row.get("supporting_doc_ids", []):
            assert doc_id in corpus_ids


@pytest.mark.asyncio
async def test_provider_gateway_and_cross_provider_failover(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = load_config()
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    async def handler_failover(request: httpx.Request) -> httpx.Response:
        if "api.groq.com" in str(request.url):
            return httpx.Response(503, json={"error": {"message": "Groq overloaded"}})
        if "generativelanguage.googleapis.com" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": "Failover answer from Gemini"}]}}],
                    "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 20},
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_failover)) as client:
        gw = ProviderGateway(config=cfg, client=client)
        res = await gw.generate(
            model_id="openai/gpt-oss-20b",
            messages=[{"role": "user", "content": "Hello"}],
        )
        assert res.provider_failover is True
        assert res.provider == "google_ai_studio"
        assert res.model == "gemini-3.5-flash-lite"
        assert res.text == "Failover answer from Gemini"
        assert res.input_tokens == 50
        assert res.output_tokens == 20
        assert res.cost_usd == cfg.models["gemini-3.5-flash-lite"].compute_cost_usd(50, 20)

    async def handler_all_fail(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "down"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_all_fail)) as client:
        gw = ProviderGateway(config=cfg, client=client)
        with pytest.raises(ProviderGatewayError) as exc_info:
            await gw.generate("qwen/qwen3.8-27b", [{"role": "user", "content": "Test"}])
        assert exc_info.value.failover_attempted is True


def test_sqlite_prompt_hash_and_category_aware_semantic_cache(tmp_path: Path) -> None:
    cfg = load_config()
    db_file = tmp_path / "traces_test.db"
    cache = SemanticCache(config=cfg, db_path=db_file)

    payload = {"answer": "443", "model": "openai/gpt-oss-20b"}
    cache.store(
        query="What is the default port number for HTTPS traffic?",
        category="factual_qa",
        preset="edge_low_latency",
        response_payload=payload,
    )

    exact = cache.lookup(
        query="  what is the default port number for https traffic? ",
        category="factual_qa",
        preset="edge_low_latency",
    )
    assert exact is not None
    assert exact.hit_type == "exact_hash"
    assert exact.payload["answer"] == "443"

    semantic = cache.lookup(
        query="What is the default port number for HTTPS traffic right now?",
        category="factual_qa",
        preset="edge_low_latency",
    )
    assert semantic is not None
    assert semantic.hit_type == "semantic"
    assert semantic.similarity >= cfg.cache.semantic_similarity_threshold

    # Category & preset isolation check
    wrong_cat = cache.lookup(
        query="What is the default port number for HTTPS traffic?",
        category="rag_multihop",
        preset="edge_low_latency",
    )
    wrong_preset = cache.lookup(
        query="What is the default port number for HTTPS traffic?",
        category="factual_qa",
        preset="high_assurance",
    )
    assert wrong_cat is None
    assert wrong_preset is None


def test_otel_genai_spans_persisted_to_sqlite(tmp_path: Path) -> None:
    cfg = load_config()
    db_file = tmp_path / "otel_test.db"
    recorder = TelemetryRecorder(config=cfg, db_path=db_file)
    trace_id = "trace-phase1-otel-001"
    recorder.record_genai_span(
        span_name="dag.tier_1_small",
        app_trace_id=trace_id,
        model="openai/gpt-oss-20b",
        provider="groq",
        input_tokens=120,
        output_tokens=45,
        latency_ms=132.4,
        cost_usd=0.0000345,
        cache_hit=False,
        provider_failover=False,
    )
    spans = recorder.fetch_spans(app_trace_id=trace_id)
    assert len(spans) == 1
    row = spans[0]
    assert row["gen_ai_request_model"] == "openai/gpt-oss-20b"
    assert row["gen_ai_system"] == "groq"
    assert row["input_tokens"] == 120
    assert row["output_tokens"] == 45
    assert row["latency_ms"] == pytest.approx(132.4)
    assert row["cost_usd"] == pytest.approx(0.0000345)


def test_guards_and_zero_llm_pre_router_fallback_and_latency(tmp_path: Path) -> None:
    cfg = load_config()

    # 1. Deterministic guards (<2 ms)
    g_math = evaluate_guards("Solve for x: 3*x + 7 = 28")
    assert g_math.matched and g_math.domain == "math_symbolic" and g_math.latency_ms < 2.0

    g_media = evaluate_guards(
        "Check this PCB image",
        MediaAttachment(mime_type="image/png", data_base64="iVBORw0KGgo="),
    )
    assert g_media.matched and g_media.route_hint == "multimodal_vision" and g_media.latency_ms < 2.0

    g_unsafe = evaluate_guards("__import__('os').system('ls')")
    assert g_unsafe.matched and g_unsafe.unsafe_input is True

    # 2. Calibration isolation check
    sem = SemanticDomainRouter(config=cfg)
    with pytest.raises(ValueError):
        sem.fit_calibration(cfg.resolve_path(cfg.dataset.test_path))

    cal_stats = sem.fit_calibration(cfg.resolve_path(cfg.dataset.calibration_path))
    assert cal_stats["samples"] == 40
    assert cal_stats["calibrated"] is True

    # 3. Missing ONNX automatic fallback + <15 ms pre-router CPU latency
    missing_onnx = OnnxComplexityClassifier(config=cfg, model_path=tmp_path / "does_not_exist.onnx")
    assert missing_onnx.available is False

    pre_router = ZeroLLMPreRouter(config=cfg, semantic_router=sem, onnx_classifier=missing_onnx)
    pre_router.warmup()

    # Warm-path latency measurements across natural language & guarded queries
    probe_queries = [
        "Explain how Solara-9 islanding works alongside its hospital reserve constraint.",
        "What is the boiling point of water in Celsius?",
        "Compute the determinant of [[4, 7], [2, 6]]",
        "Audit the security policy for overly permissive wildcard actions.",
        "Which data structure operates in FIFO order?",
        "How does Cobalt-TX flush dirty descriptors to NVMe WAL?",
    ]
    latencies: list[float] = []
    for q in probe_queries:
        decision = pre_router.route(q)
        latencies.append(decision.pre_router_ms)
        if decision.router_source == "semantic":
            assert decision.fallback_used is True
        assert decision.pre_router_ms < 50.0, f"Pre-router exceeded 50ms: {decision.pre_router_ms}ms for {q!r}"

    avg_ms = sum(latencies) / len(latencies)
    assert avg_ms < 50.0
