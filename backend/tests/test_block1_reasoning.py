"""Block 1 verification: reasoning_effort startup validation, Groq-only plumbing, and finish_reason logging."""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import ValidationError

from backend.app.config import ModelConfig, load_config
from backend.app.gateway.providers import ProviderGateway


def test_reasoning_effort_startup_validation() -> None:
    cfg = load_config()
    assert cfg.models["openai/gpt-oss-20b"].reasoning_effort == "low"
    assert cfg.models["openai/gpt-oss-120b"].reasoning_effort == "medium"
    assert cfg.models["qwen/qwen3.8-27b"].reasoning_effort == "medium"
    assert cfg.models["gemini-3.5-flash-lite"].reasoning_effort is None

    # Invalid effort for gpt-oss-20b ("none" is only allowed on Qwen 3.8)
    with pytest.raises(ValidationError):
        ModelConfig(
            provider="groq",
            tier="tier_1_small",
            role="fast_chat",
            input_per_1m_usd=0.17,
            output_per_1m_usd=0.36,
            timeout_seconds=10.0,
            max_completion_tokens=2048,
            allowed_reasoning_efforts=["low", "medium", "high"],
            reasoning_effort="none",
        )

    # Setting reasoning_effort on a model with empty allowed_reasoning_efforts fails loudly
    with pytest.raises(ValidationError):
        ModelConfig(
            provider="google_ai_studio",
            tier="vision",
            role="vision",
            input_per_1m_usd=0.15,
            output_per_1m_usd=0.60,
            timeout_seconds=15.0,
            allowed_reasoning_efforts=[],
            reasoning_effort="low",
        )


@pytest.mark.asyncio
async def test_groq_payload_and_zero_failover_leakage(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = load_config()
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-nvidia")

    seen_payloads: list[dict[str, object]] = []

    async def handler_groq_ok(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "42"}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 25,
                    "completion_tokens": 40,
                    "completion_tokens_details": {"reasoning_tokens": 28},
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_groq_ok)) as client:
        gw = ProviderGateway(config=cfg, client=client)
        res = await gw.generate("openai/gpt-oss-120b", [{"role": "user", "content": "Solve"}])
        assert res.finish_reason == "stop"
        assert res.reasoning_tokens == 28
        assert res.reasoning_effort == "medium"
        assert seen_payloads[0]["reasoning_effort"] == "medium"
        assert seen_payloads[0]["max_completion_tokens"] == 4096

    # Failover from Groq 429 to NVIDIA NIM must NOT leak reasoning_effort
    nim_payloads: list[dict[str, object]] = []

    async def handler_failover_no_leak(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.groq.com" in url:
            return httpx.Response(429, json={"error": "rate_limit"})
        if "integrate.api.nvidia.com" in url:
            body = json.loads(request.content.decode("utf-8"))
            nim_payloads.append(body)
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "NIM fallback"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                },
            )
        return httpx.Response(500)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_failover_no_leak)) as client:
        gw = ProviderGateway(config=cfg, client=client)
        res = await gw.generate("openai/gpt-oss-20b", [{"role": "user", "content": "Hi"}])
        assert res.provider_failover is True
        assert res.provider == "nvidia_nim"
        assert "reasoning_effort" not in nim_payloads[0]
        assert res.reasoning_effort is None


@pytest.mark.asyncio
async def test_finish_reason_length_is_flagged_not_failed_over(monkeypatch: pytest.MonkeyPatch) -> None:
    """Truncation policy (fix plan C4): retry once on the same model at 2x budget, then return flagged."""
    cfg = load_config()
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-nvidia")

    groq_budgets: list[int] = []

    async def handler_truncated(request: httpx.Request) -> httpx.Response:
        if "api.groq.com" in str(request.url):
            groq_budgets.append(json.loads(request.content.decode("utf-8"))["max_completion_tokens"])
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": ""}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 2048},
                },
            )
        return httpx.Response(500, json={"error": "failover_down"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_truncated)) as client:
        gw = ProviderGateway(config=cfg, client=client)
        res = await gw.generate("openai/gpt-oss-20b", [{"role": "user", "content": "Hard math"}])
        assert res.truncated is True
        assert res.provider_failover is False
        assert res.provider == "groq"
        assert groq_budgets == [2048, 4096]  # same model, doubled budget (capped by config)
        assert len(res.attempts) == 2
        assert res.output_tokens == 4096  # both attempts are billed


def test_onnx_legacy_labels_normalize_to_canonical_domains() -> None:
    from backend.app.router.onnx_clf import _CANONICAL_DOMAIN, OnnxComplexityClassifier

    assert _CANONICAL_DOMAIN["symbolic_math"] == "math_symbolic"
    assert _CANONICAL_DOMAIN["multimodal_reasoning"] == "multimodal_high_risk"
    assert _CANONICAL_DOMAIN["fast_chat"] == "factual_qa"
    assert _CANONICAL_DOMAIN["rag_doc"] == "rag_multihop"

    cfg = load_config()
    clf = OnnxComplexityClassifier(config=cfg)
    if clf.available:
        domain, _, _, _ = clf.predict("Evaluate sum(k**2, (k, 1, 10))")
        assert domain in set(cfg.dataset.domains)
