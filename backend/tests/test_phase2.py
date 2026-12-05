"""Phase 2 verification suite: 3-provider failover, TPM pacer, CRAG, SymPy sandbox, bandit, and FastAPI SSE/JSON."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from backend.app.config import REPO_ROOT, load_config
from backend.app.dag.crag import HybridCragRetriever
from backend.app.dag.executor import DagServices
from backend.app.dag.gate import MultiSignalConfidenceGate
from backend.app.dag.math_tool import evaluate_math_query
from backend.app.dag.multimodal import MultimodalHandler
from backend.app.dag.verifier import CrossModelVerifier
from backend.app.gateway.cache import SemanticCache
from backend.app.gateway.providers import ProviderGateway, TokenBucketLimiter
from backend.app.main import create_app
from backend.app.router.bandit import LinUCBBandit
from backend.app.router.onnx_clf import OnnxComplexityClassifier, ZeroLLMPreRouter
from backend.app.router.semantic import SemanticDomainRouter
from backend.app.schemas import InferResponse, MediaAttachment
from backend.app.telemetry.otel import TelemetryRecorder


def _parse_sse_frames(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = ""
        ev_data = "{}"
        for line in block.splitlines():
            if line.startswith("event: "):
                ev_name = line[7:].strip()
            elif line.startswith("data: "):
                ev_data = line[6:].strip()
        if ev_name:
            events.append((ev_name, json.loads(ev_data)))
    return events


def _build_test_services(
    tmp_path: Path,
    mock_client: httpx.AsyncClient,
) -> DagServices:
    cfg = load_config()
    db_path = tmp_path / "traces.db"
    qdrant_path = tmp_path / "qdrant_db"

    gateway = ProviderGateway(config=cfg, client=mock_client)
    cache = SemanticCache(config=cfg, db_path=db_path)
    telemetry = TelemetryRecorder(config=cfg, db_path=db_path)

    sem = SemanticDomainRouter(config=cfg)
    sem.fit_calibration(cfg.resolve_path(cfg.dataset.calibration_path))
    onnx_clf = OnnxComplexityClassifier(config=cfg, model_path=tmp_path / "absent.onnx")
    pre_router = ZeroLLMPreRouter(config=cfg, semantic_router=sem, onnx_classifier=onnx_clf)
    pre_router.warmup()

    crag = HybridCragRetriever(
        config=cfg,
        qdrant_path=qdrant_path,
        encoder=sem.encoder,
    )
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


def test_three_provider_config_and_zero_cerebras() -> None:
    cfg = load_config()
    assert set(cfg.providers.keys()) == {"groq", "google_ai_studio", "nvidia_nim"}
    assert "cerebras" not in cfg.providers
    # Groq enforces 8000 TPM per model (x-ratelimit-limit-tokens), so the limit lives on each Groq chat model.
    assert cfg.providers["groq"].tpm_enabled is False
    for mid in ("openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"):
        assert cfg.models[mid].tpm_limit == 8000
    assert cfg.providers["nvidia_nim"].base_url == "https://integrate.api.nvidia.com/v1"
    assert cfg.providers["nvidia_nim"].api_key_env == "NVIDIA_API_KEY"
    assert "nvidia/nemotron-3.5-bolt-e4b" in cfg.models
    assert "nvidia/nemotron-3.5-super-vl-120b-a12b" in cfg.models
    for path in (
        REPO_ROOT / ".env.example",
        REPO_ROOT / "backend" / "config.json",
        REPO_ROOT / "backend" / "app" / "config.py",
        REPO_ROOT / "backend" / "app" / "gateway" / "providers.py",
    ):
        assert "cerebras" not in path.read_text(encoding="utf-8").lower()


@pytest.mark.asyncio
async def test_groq_and_gemini_nvidia_nim_failover_and_tpm_pacer(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = load_config()
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-nvidia")

    # 1. Groq 429 -> NVIDIA NIM nvidia/nemotron-3.5-bolt-e4b
    async def handler_groq_429(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.groq.com" in url:
            return httpx.Response(429, json={"error": {"message": "TPM limit reached"}})
        if "integrate.api.nvidia.com" in url:
            body = json.loads(request.content.decode("utf-8"))
            assert body["model"] == "nvidia/nemotron-3.5-bolt-e4b"
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Recovered via NVIDIA NIM DeepSeek"}}],
                    "usage": {"prompt_tokens": 42, "completion_tokens": 12},
                },
            )
        return httpx.Response(500)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_groq_429)) as client:
        gw = ProviderGateway(config=cfg, client=client)
        res = await gw.generate("openai/gpt-oss-20b", [{"role": "user", "content": "Hi"}])
        assert res.provider_failover is True
        assert res.provider == "nvidia_nim"
        assert res.model == "nvidia/nemotron-3.5-bolt-e4b"
        assert res.text == "Recovered via NVIDIA NIM DeepSeek"

    # 2. Groq timeout on the Tier-3 model -> comparable Gemini model (never the small NIM text model)
    async def handler_groq_timeout(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.groq.com" in url:
            raise httpx.ReadTimeout("Groq timed out", request=request)
        if "generativelanguage.googleapis.com" in url:
            return httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": "Timeout failover via Gemini"}]}}],
                    "usageMetadata": {"promptTokenCount": 30, "candidatesTokenCount": 10},
                },
            )
        return httpx.Response(500)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_groq_timeout)) as client:
        gw = ProviderGateway(config=cfg, client=client)
        res = await gw.generate("qwen/qwen3.8-27b", [{"role": "user", "content": "Explain"}])
        assert res.provider_failover is True
        assert res.provider == "google_ai_studio"
        assert res.model == "gemini-3.8-flash"

    # 3. Gemini Vision 429 -> NVIDIA NIM nvidia/nemotron-3.5-super-vl-120b-a12b
    async def handler_gemini_429(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "generativelanguage.googleapis.com" in url:
            return httpx.Response(429, json={"error": {"message": "Quota exceeded"}})
        if "integrate.api.nvidia.com" in url:
            body = json.loads(request.content.decode("utf-8"))
            assert body["model"] == "nvidia/nemotron-3.5-super-vl-120b-a12b"
            assert any(isinstance(m["content"], list) for m in body["messages"])
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Vision failover via Nemotron VL"}}],
                    "usage": {"prompt_tokens": 110, "completion_tokens": 18},
                },
            )
        return httpx.Response(500)

    img = MediaAttachment(mime_type="image/png", data_base64=base64.b64encode(b"fake-png").decode("ascii"))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_gemini_429)) as client:
        gw = ProviderGateway(config=cfg, client=client)
        res = await gw.generate("gemini-3.8-flash", [{"role": "user", "content": "Inspect PCB"}], media=img)
        assert res.provider_failover is True
        assert res.provider == "nvidia_nim"
        assert res.model == "nvidia/nemotron-3.5-super-vl-120b-a12b"
        assert res.text == "Vision failover via Nemotron VL"

    # 4. Token-bucket 8K TPM pacer deterministic math check
    slept: list[float] = []
    fake_now = [0.0]

    async def fake_sleep(sec: float) -> None:
        slept.append(sec)
        fake_now[0] += sec

    limiter = TokenBucketLimiter(
        tpm_limit=cfg.providers["groq"].tpm_limit or 8000,
        burst_tokens=cfg.providers["groq"].tpm_burst,
        clock=lambda: fake_now[0],
        sleep_fn=fake_sleep,
    )
    w1 = await limiter.acquire(6000)
    w2 = await limiter.acquire(4000)
    assert w1 == 0.0
    assert w2 > 0.0
    assert slept and slept[0] == pytest.approx(15.0)  # 2000 debt / (8000/60) = 15.0s


def test_sympy_sandbox_safety_and_correctness() -> None:
    src = (REPO_ROOT / "backend" / "app" / "dag" / "math_tool.py").read_text(encoding="utf-8")
    # Ensure zero raw eval() or exec() calls in code (outside docstrings/comments)
    code_lines = [ln for ln in src.splitlines() if not ln.strip().startswith("#") and "eval()" not in ln and "exec()" not in ln]
    joined = "\n".join(code_lines)
    assert "exec(" not in joined
    assert "sympify(" not in joined
    assert "\neval(" not in joined and " eval(" not in joined

    r1 = evaluate_math_query("Solve for x: 3*x + 7 = 28")
    assert r1.ok and r1.exit_code == 0 and r1.result == "7"

    r2 = evaluate_math_query("Evaluate integrate(exp(-2*x), (x, 0, oo))")
    assert r2.ok and r2.exit_code == 0 and r2.result == "1/2"

    r3 = evaluate_math_query("Compute the determinant of [[4, 7], [2, 6]]")
    assert r3.ok and r3.exit_code == 0 and r3.result == "10"

    for unsafe_q in (
        "__import__('os').system('whoami')",
        "(1).__class__.__mro__",
        "eval('2+2')",
        "2**99999",
    ):
        u = evaluate_math_query(unsafe_q)
        assert u.ok is False
        assert u.exit_code == 2
        assert u.unsafe is True


def test_crag_embedded_qdrant_grading(tmp_path: Path) -> None:
    cfg = load_config()
    crag = HybridCragRetriever(config=cfg, qdrant_path=tmp_path / "qdrant_test")
    try:
        res_correct = crag.retrieve_and_grade(
            "How do Lumora-7 waveguide FOV and BLE packet limits constrain wearable audio streaming?"
        )
        assert res_correct.grade == "Correct"
        assert res_correct.chunks[0].doc_id in {"doc_01", "doc_02"}

        res_ambig = crag.retrieve_and_grade(
            "Which classical curve pairs with ML-KEM-768 in Atlas-TLS, and how long are anti-replay nonces cached in Redis?"
        )
        assert res_ambig.grade in {"Ambiguous", "Correct"}
        assert {c.doc_id for c in res_ambig.chunks[:2]} == {"doc_15", "doc_16"}

        res_incorrect = crag.retrieve_and_grade("What is the best recipe for chocolate chip cookies?")
        assert res_incorrect.grade == "Incorrect"
    finally:
        crag.close()


def test_bandit_linucb_persistence_and_updates(tmp_path: Path) -> None:
    cfg = load_config()
    db_file = tmp_path / "bandit.db"
    bandit = LinUCBBandit(config=cfg, db_path=db_file)
    sel = bandit.select_arm(
        complexity_score=0.2,
        router_confidence=0.9,
        router_margin=0.6,
        preset="edge_low_latency",
        requires_rag_or_high_risk=False,
    )
    assert sel.arm in cfg.bandit.arms
    score = bandit.update(
        arm=sel.arm,
        features=sel.features,
        quality_reward=1.0,
        cost_usd=0.0001,
        preset="edge_low_latency",
    )
    expected = round(cfg.presets["edge_low_latency"].lambda_weight * 1.0 - (0.0001 / cfg.bandit.cost_ceiling_usd), 6)
    assert score == pytest.approx(expected)

    # Re-open from SQLite to confirm persistence
    bandit_reloaded = LinUCBBandit(config=cfg, db_path=db_file)
    stats = {s["arm"]: s for s in bandit_reloaded.get_stats()}
    assert stats[sel.arm]["pulls"] == 1
    assert stats[sel.arm]["avg_score"] == pytest.approx(expected)


@pytest.mark.asyncio
async def test_end_to_end_fastapi_sse_and_json_across_all_4_domains(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-nvidia")

    call_log: list[str] = []

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "audio/transcriptions" in url:
            call_log.append("whisper")
            return httpx.Response(200, json={"text": "Lumora-7 battery temperature warning 41.5 C."})
        if "api.groq.com" in url:
            body = json.loads(request.content.decode("utf-8"))
            model = body["model"]
            call_log.append(f"groq:{model}")
            # Simulate empty first draft for escalation test when query asks to force escalate
            user_text = body["messages"][-1]["content"]
            if "FORCE_GATE_ESCALATE" in user_text and "Previous draft:" not in user_text:
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"content": ""}}], "usage": {"prompt_tokens": 20, "completion_tokens": 0}},
                )
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": f"Verified answer from {model}"}}],
                    "usage": {"prompt_tokens": 45, "completion_tokens": 15},
                },
            )
        if "generativelanguage.googleapis.com" in url:
            call_log.append("gemini")
            text = (
                '{"verdict": "PASS", "issues": [], "revised_answer": ""}'
                if "verifier" in request.content.decode("utf-8").lower()
                else "Thermal hotspot detected at 68C on phase-B lug."
            )
            return httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": text}]}}],
                    "usageMetadata": {"promptTokenCount": 60, "candidatesTokenCount": 14},
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_handler)) as mock_client:
        services = _build_test_services(tmp_path, mock_client)
        app = create_app(services=services)
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as api:
                # 1. Health endpoint
                h_resp = await api.get("/v1/health")
                assert h_resp.status_code == 200
                assert h_resp.json()["max_hops"] == 2
                assert set(h_resp.json()["providers"]) == {"groq", "google_ai_studio", "nvidia_nim"}

                # 2. Domain 1: Factual QA (SSE stream, edge_low_latency)
                r1 = await api.post(
                    "/v1/infer",
                    json={"query": "What is the capital city of Japan?", "preset": "edge_low_latency", "stream": True},
                )
                assert r1.status_code == 200
                ev1 = _parse_sse_frames(r1.text)
                names1 = [n for n, _ in ev1]
                assert names1[0] == "route_decision"
                assert "node_start" in names1 and "node_complete" in names1 and "gate_check" in names1
                assert "token_delta" in names1 and names1[-1] == "final_result"
                final1 = InferResponse.model_validate(ev1[-1][1])
                assert final1.hops_used <= 2
                assert final1.cache_hit is False

                # Replay same query -> cache_hit == True
                r1_cached = await api.post(
                    "/v1/infer",
                    json={"query": "What is the capital city of Japan?", "preset": "edge_low_latency", "stream": False},
                )
                assert r1_cached.status_code == 200
                assert r1_cached.json()["cache_hit"] is True

                # 3. Domain 2: Multi-Hop RAG (SSE stream, balanced)
                r2 = await api.post(
                    "/v1/infer",
                    json={
                        "query": "How do Lumora-7 waveguide FOV and BLE packet limits constrain wearable audio streaming?",
                        "preset": "balanced",
                        "stream": True,
                    },
                )
                ev2 = _parse_sse_frames(r2.text)
                final2 = InferResponse.model_validate(ev2[-1][1])
                assert "crag_rag" in final2.execution_path
                assert final2.confidence_gate.crag_grade in {"Correct", "Ambiguous"}
                assert 1 <= final2.hops_used <= 2

                # 4. Domain 3: Math / Symbolic Tool (SSE stream, zero LLM tokens, plus unsafe AST rejection)
                r3 = await api.post(
                    "/v1/infer",
                    json={"query": "Solve for x: 3*x + 7 = 28", "preset": "balanced", "stream": True},
                )
                ev3 = _parse_sse_frames(r3.text)
                final3 = InferResponse.model_validate(ev3[-1][1])
                assert final3.answer == "7"
                assert final3.execution_path == ["router:guard", "math_tool"]
                assert final3.confidence_gate.tool_exit_code == 0
                assert final3.telemetry.cost_usd == 0.0

                r3_unsafe = await api.post(
                    "/v1/infer",
                    json={"query": "__import__('os').system('ls')", "preset": "balanced", "stream": False},
                )
                assert r3_unsafe.status_code == 200
                assert r3_unsafe.json()["confidence_gate"]["tool_exit_code"] == 2
                assert r3_unsafe.json()["confidence_gate"]["passed"] is False

                # 5. Domain 4: Multimodal Vision + Audio + High-Assurance Verifier
                png_b64 = base64.b64encode(b"png-bytes").decode("ascii")
                r4_vis = await api.post(
                    "/v1/infer",
                    json={
                        "query": "Analyze thermal camera image for hotspots.",
                        "preset": "high_assurance",
                        "media": {"mime_type": "image/png", "data_base64": png_b64},
                        "stream": True,
                    },
                )
                ev4_vis = _parse_sse_frames(r4_vis.text)
                final4_vis = InferResponse.model_validate(ev4_vis[-1][1])
                assert "multimodal_vision" in final4_vis.execution_path
                assert "verifier" in final4_vis.execution_path
                assert final4_vis.hops_used == 2

                wav_b64 = base64.b64encode(b"RIFF....WAVEfmt ").decode("ascii")
                r4_aud = await api.post(
                    "/v1/infer",
                    json={
                        "query": "Transcribe wearable alert audio.",
                        "preset": "edge_low_latency",
                        "media": {"mime_type": "audio/wav", "data_base64": wav_b64},
                        "stream": False,
                    },
                )
                assert r4_aud.status_code == 200
                aud_json = r4_aud.json()
                assert "multimodal_audio" in aud_json["execution_path"]
                assert aud_json["hops_used"] <= 2

                # 6. Bounded escalation check (Hop 1 gate fails -> Hop 2 escalates, never > 2)
                r_esc = await api.post(
                    "/v1/infer",
                    json={
                        "query": "What is the boiling point of nitrogen? FORCE_GATE_ESCALATE",
                        "preset": "edge_low_latency",
                        "stream": True,
                    },
                )
                ev_esc = _parse_sse_frames(r_esc.text)
                gate_events = [d for n, d in ev_esc if n == "gate_check"]
                assert gate_events[0]["passed"] is False
                escalated_target = gate_events[0]["escalate_to"]
                assert escalated_target in {"tier_2_mid", "tier_3_frontier"}
                final_esc = InferResponse.model_validate(ev_esc[-1][1])
                assert final_esc.hops_used == 2
                assert escalated_target in final_esc.execution_path

                # 7. Metrics endpoint reflects spans & bandit pulls
                m_resp = await api.get("/v1/metrics")
                assert m_resp.status_code == 200
                m_json = m_resp.json()
                assert m_json["total_requests"] >= 6
                assert m_json["cache_hits"] >= 1
                assert m_json["avg_pre_router_ms"] >= 0.0
                assert m_json["frontier_baseline_cost_usd"] >= m_json["total_cost_usd"]
                assert set(m_json["providers"]) == {"groq", "google_ai_studio", "nvidia_nim"}
                assert len(m_json["domain_distribution"]) >= 1
                assert sum(arm["pulls"] for arm in m_json["bandit_arms"]) >= 4
                assert all(len(arm["weights"]) == 6 for arm in m_json["bandit_arms"])
                assert ev1[0][1]["domain"] == "factual_qa"
                assert ev1[0][1]["confidence"] is not None
                assert ev1[0][1]["margin"] is not None
        finally:
            services.crag.close()
