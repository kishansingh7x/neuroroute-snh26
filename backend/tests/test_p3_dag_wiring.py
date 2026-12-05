"""P3 verification: preset reasoning_effort propagation, failover provenance, OTel attributes, and /v1/metrics."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from backend.app.config import load_config
from backend.app.dag.crag import HybridCragRetriever
from backend.app.dag.executor import DagExecutor, DagServices
from backend.app.dag.gate import MultiSignalConfidenceGate
from backend.app.dag.multimodal import MultimodalHandler
from backend.app.dag.verifier import CrossModelVerifier
from backend.app.gateway.cache import SemanticCache
from backend.app.gateway.providers import ProviderGateway
from backend.app.main import create_app
from backend.app.router.bandit import LinUCBBandit
from backend.app.router.onnx_clf import OnnxComplexityClassifier, ZeroLLMPreRouter
from backend.app.schemas import InferRequest
from backend.app.telemetry.otel import TelemetryRecorder


def _build_services(tmp_path: Path, client: httpx.AsyncClient) -> DagServices:
    cfg = load_config()
    db_path = tmp_path / "p3_traces.db"
    gateway = ProviderGateway(config=cfg, client=client)
    cache = SemanticCache(config=cfg, db_path=db_path)
    telemetry = TelemetryRecorder(config=cfg, db_path=db_path)
    onnx_clf = OnnxComplexityClassifier(config=cfg, model_path=tmp_path / "absent.onnx")
    pre_router = ZeroLLMPreRouter(config=cfg, onnx_classifier=onnx_clf)
    pre_router.semantic.fit_calibration(cfg.resolve_path(cfg.dataset.calibration_path))
    pre_router.warmup()
    crag = HybridCragRetriever(config=cfg, qdrant_path=tmp_path / "qdrant", encoder=pre_router.semantic.encoder)
    bandit = LinUCBBandit(config=cfg, db_path=db_path)
    gate = MultiSignalConfidenceGate(config=cfg)
    multimodal = MultimodalHandler(gateway=gateway, config=cfg)
    verifier = CrossModelVerifier(gateway=gateway, config=cfg)
    return DagServices(
        config=cfg,
        gateway=gateway,
        cache=cache,
        telemetry=telemetry,
        pre_router=pre_router,
        crag=crag,
        bandit=bandit,
        gate=gate,
        multimodal=multimodal,
        verifier=verifier,
    )


@pytest.mark.asyncio
async def test_dag_propagates_preset_reasoning_effort_and_failover_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-nvidia")

    seen_groq_bodies: list[dict[str, object]] = []
    seen_nim_bodies: list[dict[str, object]] = []
    seen_gemini_bodies: list[dict[str, object]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        body = json.loads(request.content.decode("utf-8"))
        if "api.groq.com" in url:
            seen_groq_bodies.append(body)
            user_prompt = str(body["messages"][-1]["content"])
            if "TRIGGER_GROQ_429" in user_prompt:
                return httpx.Response(429, json={"error": {"message": "rate limited"}})
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Direct Groq answer"}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 30,
                        "completion_tokens": 25,
                        "completion_tokens_details": {"reasoning_tokens": 12},
                    },
                },
            )
        if "integrate.api.nvidia.com" in url:
            seen_nim_bodies.append(body)
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Recovered NIM answer"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 35, "completion_tokens": 18},
                },
            )
        if "generativelanguage.googleapis.com" in url:
            seen_gemini_bodies.append(body)
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {"parts": [{"text": '{"verdict": "PASS", "issues": [], "revised_answer": ""}'}]},
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 10},
                },
            )
        return httpx.Response(500)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        services = _build_services(tmp_path, client)
        try:
            executor = DagExecutor(services)

            # 1. Preset reasoning_effort propagation (high_assurance -> high on gpt-oss-120b/qwen)
            resp_ha = await executor.run_sync(
                InferRequest(query="What is the boiling point of ethanol?", preset="high_assurance", stream=False)
            )
            assert seen_groq_bodies[0]["reasoning_effort"] == "high"
            assert resp_ha.telemetry.reasoning_effort == "high"
            assert resp_ha.telemetry.reasoning_tokens == 12
            assert resp_ha.telemetry.finish_reason == "stop"
            assert resp_ha.served_by is not None and resp_ha.served_by.startswith("groq/")
            assert resp_ha.telemetry.served_by == resp_ha.served_by
            assert resp_ha.telemetry.attempt_count == 2  # generator + verifier
            assert resp_ha.telemetry.service_ms > 0.0

            # 2. Cross-provider failover provenance: a Groq 429 is served by the primary model's
            #    configured failover target, and the Groq-only reasoning_effort never leaks to it.
            resp_fo = await executor.run_sync(
                InferRequest(query="What is the atomic number of gold? TRIGGER_GROQ_429", preset="edge_low_latency", stream=False)
            )
            cfg = services.config
            primary_model = cfg.tier_routing[resp_fo.execution_path[-1]]
            primary_cfg = cfg.models[primary_model]
            expected_model = primary_cfg.rate_limit_failover_model or primary_cfg.failover_model
            expected_cfg = cfg.models[expected_model]
            expected_served_by = f"{expected_cfg.provider}/{expected_model}"
            assert expected_cfg.tier != "nim_text_failover" or primary_cfg.tier == "tier_1_small"
            for body in seen_nim_bodies + seen_gemini_bodies:
                assert "reasoning_effort" not in body
            assert resp_fo.provider_failover is True
            assert resp_fo.telemetry.provider_failover is True
            assert resp_fo.served_by == expected_served_by
            assert resp_fo.telemetry.served_by == expected_served_by
            assert resp_fo.failover_reason is not None and "rate_limit" in resp_fo.failover_reason
            assert resp_fo.telemetry.failover_reason == resp_fo.failover_reason
            assert resp_fo.telemetry.cost_is_estimated is (expected_cfg.pricing_basis == "imputed_free_tier")
            assert resp_fo.telemetry.attempt_count >= 2

            # 3. Verify OTel span persisted provenance attributes & /v1/metrics aggregates them
            spans = services.telemetry.fetch_spans(app_trace_id=resp_fo.trace_id)
            assert len(spans) == 1
            attrs = json.loads(spans[0]["attributes_json"])
            assert attrs["neuroroute.served_by"] == expected_served_by
            assert attrs["neuroroute.attempt_count"] >= 2
            assert "rate_limit" in attrs["neuroroute.failover_reason"]

            app = create_app(services=services)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as api:
                m_resp = await api.get("/v1/metrics")
                assert m_resp.status_code == 200
                m = m_resp.json()
                assert m["failovers"] >= 1
                assert m["total_attempts"] >= 4
                assert expected_cfg.provider in m["provider_breakdown"]
                assert "provider_error_counts" in m
        finally:
            services.crag.close()
