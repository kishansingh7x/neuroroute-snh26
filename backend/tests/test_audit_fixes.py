"""Regression tests for the Dec-5 audit fixes (gateway failover policy, timeouts, guards, executor errors).

Every input here is new (none are benchmark rows) and each test failed before its fix.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import httpx
import pytest

from backend.app.config import load_config
from backend.app.dag.gate import MultiSignalConfidenceGate
from backend.app.gateway.providers import ProviderGateway, ProviderGatewayError
from backend.app.router.guards import evaluate_guards
from backend.app.schemas import MediaAttachment


def _keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-nvidia")


def _ok_chat(text: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        },
    )


def _ok_gemini(text: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 401, 404])
async def test_config_and_auth_errors_never_fail_over(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    """A bad parameter (400), bad key (401) or retired model (404) must raise, not be answered by a backup."""
    _keys(monkeypatch)
    cfg = load_config()
    calls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if request.url.host == "api.groq.com":
            return httpx.Response(status, json={"error": "nope"})
        return _ok_chat("backup answer")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gw = ProviderGateway(config=cfg, client=client)
        with pytest.raises(ProviderGatewayError) as exc_info:
            await gw.generate("openai/gpt-oss-120b", [{"role": "user", "content": "Name three rivers in Peru."}])
    assert exc_info.value.failover_attempted is False
    assert exc_info.value.kind in ("config", "auth")
    assert calls == ["api.groq.com"]  # no retries, no failover call


@pytest.mark.asyncio
async def test_rate_limited_tier2_fails_over_to_comparable_model(monkeypatch: pytest.MonkeyPatch) -> None:
    _keys(monkeypatch)
    cfg = load_config()

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.groq.com":
            return httpx.Response(429, headers={"retry-after": "30"})
        if "googleapis" in request.url.host:
            return _ok_gemini("comparable answer")
        return _ok_chat("small model answer")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gw = ProviderGateway(config=cfg, client=client)
        res = await gw.generate("openai/gpt-oss-120b", [{"role": "user", "content": "Summarise RAID 5."}])
    assert res.provider_failover is True
    assert res.model == "gemini-3.8-flash"
    assert "nemotron-3.5-bolt" not in res.model


@pytest.mark.asyncio
async def test_per_model_timeout_is_authoritative(monkeypatch: pytest.MonkeyPatch) -> None:
    _keys(monkeypatch)
    cfg = load_config()
    seen: list[float | None] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.extensions.get("timeout", {}).get("read"))
        return _ok_chat("ok")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gw = ProviderGateway(config=cfg, client=client)
        await gw.generate("qwen/qwen3.8-27b", [{"role": "user", "content": "Why is the sky blue?"}])
    model_timeout = cfg.models["qwen/qwen3.8-27b"].timeout_seconds
    assert model_timeout > cfg.providers["groq"].timeout_seconds
    assert seen == [model_timeout]


@pytest.mark.asyncio
async def test_temperature_comes_from_model_config(monkeypatch: pytest.MonkeyPatch) -> None:
    _keys(monkeypatch)
    cfg = load_config()
    cfg.models["openai/gpt-oss-20b"].temperature = 0.65
    bodies: list[dict[str, object]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content.decode("utf-8")))
        return _ok_chat("ok")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gw = ProviderGateway(config=cfg, client=client)
        await gw.generate("openai/gpt-oss-20b", [{"role": "user", "content": "hello"}])
        await gw.generate("openai/gpt-oss-20b", [{"role": "user", "content": "hello"}], temperature=0.0)
    assert bodies[0]["temperature"] == 0.65
    assert bodies[1]["temperature"] == 0.0


@pytest.mark.asyncio
async def test_image_request_never_fails_over_to_text_only_model(monkeypatch: pytest.MonkeyPatch) -> None:
    _keys(monkeypatch)
    cfg = load_config()
    models_called: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if "googleapis" in request.url.host:
            models_called.append("gemini")
            return httpx.Response(503)
        body = json.loads(request.content.decode("utf-8"))
        models_called.append(str(body["model"]))
        return httpx.Response(503)

    img = MediaAttachment(mime_type="image/png", data_base64=base64.b64encode(b"img").decode("ascii"))
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gw = ProviderGateway(config=cfg, client=client, sleep_fn=lambda _s: _noop())
        with pytest.raises(ProviderGatewayError):
            await gw.generate("gemini-3.5-flash-lite", [{"role": "user", "content": "What is shown?"}], media=img)
    text_only = {m for m, c in cfg.models.items() if "vision" not in c.role}
    assert not (set(models_called) & text_only)


async def _noop() -> None:
    return None


@pytest.mark.parametrize(
    "query",
    [
        "How do I compile a C program with gcc?",
        "What time does the city library open on Sundays?",
        "What does the eval command do in bash?",
        "What is the speed limit on Indian expressways in 2024?",
        "Can you factor in 3 extra days for shipping?",
        "What is the rate limit of the Cobalt-TX gateway in 2025?",
    ],
)
def test_plain_english_is_not_rejected_or_forced_to_math(query: str) -> None:
    g = evaluate_guards(query)
    assert g.unsafe_input is False
    assert g.route_hint is None


@pytest.mark.parametrize("query", ["__import__('os').system('ls')", "eval(2+2)", "open('/etc/passwd')"])
def test_code_injection_is_still_rejected(query: str) -> None:
    assert evaluate_guards(query).unsafe_input is True


@pytest.mark.parametrize("query", ["Solve 3*y - 4 = 11 for y", "Expand (a + 2)**3", "12*7 - 5"])
def test_real_math_still_routes_to_tool(query: str) -> None:
    assert evaluate_guards(query).route_hint == "math_tool"


def test_truncated_answer_fails_gate_and_escalates() -> None:
    gate = MultiSignalConfidenceGate(config=load_config())
    ev = gate.evaluate(
        hop=1, answer="partial answ", current_tier="tier_1_small", preset="balanced",
        router_margin=0.9, router_confidence=0.9, truncated=True,
    )
    assert ev.passed is False
    assert ev.escalate_to == "tier_2_mid"


@pytest.mark.asyncio
async def test_unexpected_exception_yields_redacted_error_event(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Any non-gateway exception must end the SSE stream with an `error` event, never a crash or raw text."""
    from backend.app.dag.executor import DagExecutor
    from backend.app.schemas import InferRequest

    class _BoomRouter:
        def route(self, query, media):  # noqa: ANN001, ANN201
            raise RuntimeError("secret detail AIzaSHOULDNOTLEAK0000000000000000")

    class _Svc:
        config = load_config()
        pre_router = _BoomRouter()

    frames = [f async for f in DagExecutor(_Svc()).run_stream(InferRequest(query="hi there friend"))]  # type: ignore[arg-type]
    assert len(frames) == 1 and frames[0].startswith("event: error\n")
    payload = json.loads(frames[0].split("data: ", 1)[1])
    assert payload["code"] == "INTERNAL_ERROR"
    assert "AIza" not in payload["message"] and "secret detail" not in payload["message"]


# --- Dec-6 fixes: cache precision, grounding gate, CRAG abstain, bandit credit -------------------------


def test_semantic_cache_never_serves_a_different_entity_number_or_negation(tmp_path: Path) -> None:
    from backend.app.gateway.cache import SemanticCache

    cache = SemanticCache(config=load_config(), db_path=tmp_path / "c.db")
    payload = {"answer": "cached"}
    cache.store("If Orion-9 array outputs 900 kW, which reserve applies?", "rag_multihop", "balanced", payload)
    cache.store("Is the burst limit 120 requests?", "factual_qa", "balanced", payload)
    cache.store("What is the capital of Japan?", "factual_qa", "balanced", payload)

    assert cache.lookup("If Orion-7 array outputs 900 kW, which reserve applies?", "rag_multihop", "balanced") is None
    assert cache.lookup("If Orion-9 array outputs 950 kW, which reserve applies?", "rag_multihop", "balanced") is None
    assert cache.lookup("Is the burst limit not 120 requests?", "factual_qa", "balanced") is None
    hit = cache.lookup("what is the capital city of Japan", "factual_qa", "balanced")
    assert hit is not None and hit.hit_type == "semantic"


def test_gate_fails_and_escalates_an_answer_with_numbers_not_in_the_evidence() -> None:
    gate = MultiSignalConfidenceGate(config=load_config())
    ctx = "[doc_x] Vega-3 sessions expire after 45 minutes; keys rotate every 12 hours."
    common = dict(current_tier="tier_2_mid", preset="balanced", router_margin=0.9, router_confidence=0.9,
                  crag_grade="Correct", context=ctx, query="When do Vega-3 sessions expire?")
    bad = gate.evaluate(hop=1, answer="Sessions expire after 30 minutes.", **common)
    assert bad.passed is False and bad.escalate_to == "tier_3_frontier"
    assert bad.confidence_gate.grounded is False
    good = gate.evaluate(hop=1, answer="After 45 minutes (keys rotate every 12 hours).", **common)
    assert good.passed is True and good.confidence_gate.grounded is True
    final = gate.evaluate(hop=2, answer="Sessions expire after 30 minutes.", **common)
    assert final.passed is False and final.escalate_to is None


def test_incorrect_retrieval_fails_gate_without_paying_for_escalation() -> None:
    gate = MultiSignalConfidenceGate(config=load_config())
    ev = gate.evaluate(
        hop=1, answer="Some answer", current_tier="tier_2_mid", preset="balanced",
        router_margin=0.9, router_confidence=0.9, crag_grade="Incorrect",
    )
    assert ev.passed is False
    assert ev.escalate_to is None  # a bigger model cannot supply missing evidence


@pytest.mark.asyncio
async def test_bandit_is_credited_only_for_the_tier_that_answered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from test_p3_dag_wiring import _build_services

    from backend.app.dag.executor import DagExecutor
    from backend.app.schemas import InferRequest

    _keys(monkeypatch)

    async def handler(request: httpx.Request) -> httpx.Response:
        if "generativelanguage" in str(request.url):
            return _ok_gemini('{"verdict": "PASS", "issues": [], "revised_answer": ""}')
        return _ok_chat("Tokyo is the capital of Japan.")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        services = _build_services(tmp_path, client)
        updates: list[dict] = []
        monkeypatch.setattr(services.bandit, "update", lambda **kw: updates.append(kw))
        executor = DagExecutor(services, enable_cache=False, enable_bandit=True)
        try:
            # SymPy answers: no LLM tier ran, so the bandit's arm choice gets no credit either way.
            math_resp = await executor.run_sync(InferRequest(query="Solve 3*y - 4 = 11 for y", stream=False))
            assert "math_tool" in math_resp.execution_path
            assert updates == []

            frames = [
                f async for f in executor.run_stream(InferRequest(query="What is the capital city of Japan?"))
            ]
            route = json.loads(next(f for f in frames if f.startswith("event: route_decision")).split("data: ", 1)[1])
            final = json.loads(next(f for f in frames if f.startswith("event: final_result")).split("data: ", 1)[1])
            hop1_tier = next(p for p in final["execution_path"] if p.startswith("tier_"))
            if hop1_tier == route["bandit_arm"]:
                assert [u["arm"] for u in updates] == [route["bandit_arm"]]
            else:  # an override (RAG / edge preset) answered instead of the chosen arm
                assert updates == []
        finally:
            services.crag.close()


def test_rate_limiter_reserves_the_full_completion_budget_per_model() -> None:
    """Groq admits a request against TPM using its full max_completion_tokens; underestimating caused 429s."""
    from backend.app.gateway.providers import _estimate_request_tokens

    msgs = [{"role": "user", "content": "x" * 400}]
    assert _estimate_request_tokens(msgs, None, 4096, has_reasoning=True) == 100 + 4096
    gw = ProviderGateway(config=load_config())
    assert set(gw.model_limiters) >= {"openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"}
    # No shared account-wide token bucket throttling all Groq models together (the RPM cap may remain).
    assert "groq" not in gw.limiters or gw.limiters["groq"].tpm_limit >= 1_000_000
