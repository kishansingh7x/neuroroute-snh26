"""Production-hardening regressions: verifier verdict, audio failover, circuit breaker, size caps, calibration guard.

Every input here is synthetic (none are benchmark rows) and each test failed before its fix.
"""

from __future__ import annotations

import base64
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from backend.app.config import load_config
from backend.app.dag.gate import MultiSignalConfidenceGate
from backend.app.dag.multimodal import TRANSCRIBE_INSTRUCTION, MultimodalHandler
from backend.app.dag.verifier import CrossModelVerifier
from backend.app.gateway.providers import ProviderGateway
from backend.app.main import create_app
from backend.app.router.semantic import SemanticDomainRouter
from backend.app.schemas import MediaAttachment


def _keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-nvidia")


def _ok_any(request: httpx.Request, text: str) -> httpx.Response:
    """A 200 in whichever wire format the requested provider speaks."""
    if "googleapis" in request.url.host:
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
            },
        )
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            "text": text,
        },
    )


class _FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += max(0.0, seconds)


# ---------------------------------------------------------------- verifier verdict


async def _verify_with(monkeypatch: pytest.MonkeyPatch, reply: str):
    _keys(monkeypatch)
    cfg = load_config()

    async def handler(request: httpx.Request) -> httpx.Response:
        return _ok_any(request, reply)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        verifier = CrossModelVerifier(gateway=ProviderGateway(config=cfg, client=client), config=cfg)
        return await verifier.verify(query="Name the capital.", draft_answer="Draft text", generator_provider="groq")


@pytest.mark.asyncio
async def test_verifier_unparseable_output_is_not_a_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    res = await _verify_with(monkeypatch, "Looks fine to me.")
    assert res.verdict == "UNPARSED"
    assert res.passed is False
    assert res.final_answer == "Draft text"
    assert res.issues


@pytest.mark.asyncio
async def test_verifier_revise_keeps_the_draft_and_records_the_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    reply = json.dumps({"verdict": "revise", "issues": ["wrong year"], "revised_answer": "Unchecked rewrite"})
    res = await _verify_with(monkeypatch, reply)
    assert res.verdict == "REVISE"
    assert res.passed is False
    # An unverified rewrite is never served in place of the draft.
    assert res.final_answer == "Draft text"
    assert res.revised_answer == "Unchecked rewrite"
    assert res.issues == ["wrong year"]


@pytest.mark.asyncio
async def test_verifier_pass_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    res = await _verify_with(monkeypatch, 'Result: {"verdict": "PASS", "issues": []}')
    assert res.verdict == "PASS"
    assert res.passed is True


def test_gate_fails_a_revise_verdict_and_ignores_unparsed() -> None:
    cfg = load_config()
    gate = MultiSignalConfidenceGate(config=cfg)
    common = dict(
        hop=2,
        answer="The answer is a complete sentence with enough characters.",
        current_tier="tier_2_mid",
        preset="balanced",
        router_margin=0.9,
        router_confidence=0.95,
    )
    passed = gate.evaluate(**common)
    revised = gate.evaluate(**common, verifier_verdict="REVISE")
    unparsed = gate.evaluate(**common, verifier_verdict="UNPARSED")
    assert passed.passed is True
    assert revised.passed is False
    assert revised.confidence_gate.verifier_verdict == "REVISE"
    # No usable verdict is not evidence against the answer.
    assert unparsed.passed is True


# ---------------------------------------------------------------- audio failover


@pytest.mark.asyncio
async def test_audio_failover_asks_the_backup_to_transcribe(monkeypatch: pytest.MonkeyPatch) -> None:
    _keys(monkeypatch)
    cfg = load_config()
    clock = _FakeClock()
    gemini_bodies: list[dict] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.groq.com":
            return httpx.Response(503, json={"error": "overloaded"})
        if "googleapis" in request.url.host:
            gemini_bodies.append(json.loads(request.content))
        return _ok_any(request, "hello world transcript")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gateway = ProviderGateway(config=cfg, client=client, clock=clock, sleep_fn=clock.sleep)
        handler_mm = MultimodalHandler(gateway=gateway, config=cfg)
        media = MediaAttachment(mime_type="audio/wav", data_base64=base64.b64encode(b"RIFF0000WAVE").decode())
        result = await handler_mm.process("What is the speaker asking for?", media)

    assert result.provider_failover is True
    assert result.text == "hello world transcript"
    sent = json.dumps(gemini_bodies)
    assert TRANSCRIBE_INSTRUCTION in sent
    # The user's question must not reach the transcriber, or it answers instead of transcribing.
    assert "What is the speaker asking for?" not in sent


# ---------------------------------------------------------------- circuit breaker


@pytest.mark.asyncio
async def test_circuit_breaker_opens_skips_and_recovers(monkeypatch: pytest.MonkeyPatch) -> None:
    _keys(monkeypatch)
    cfg = load_config()
    model_id = cfg.tier_routing["tier_3_frontier"]
    primary_cfg = cfg.models[model_id]
    prov = cfg.providers[primary_cfg.provider]
    primary_host = httpx.URL(prov.base_url).host
    clock = _FakeClock()
    state = {"primary_up": False}
    primary_calls: list[int] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == primary_host and model_id in request.content.decode():
            primary_calls.append(1)
            if not state["primary_up"]:
                return httpx.Response(503, json={"error": "overloaded"})
        return _ok_any(request, "backup answer")

    messages = [{"role": "user", "content": "Explain idempotency in one line."}]
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gateway = ProviderGateway(config=cfg, client=client, clock=clock, sleep_fn=clock.sleep)

        for _ in range(prov.breaker_failure_threshold):
            resp = await gateway.generate(model_id=model_id, messages=messages)
            assert resp.provider_failover is True
        assert gateway.breaker_snapshot()[model_id]["open"] is True

        # While open, the failing primary is not called at all.
        before = len(primary_calls)
        resp = await gateway.generate(model_id=model_id, messages=messages)
        assert resp.provider_failover is True
        assert len(primary_calls) == before

        # After the cooldown a probe goes through; success closes the circuit.
        clock.now += prov.breaker_cooldown_seconds + 1
        state["primary_up"] = True
        resp = await gateway.generate(model_id=model_id, messages=messages)
        assert resp.provider_failover is False
        assert model_id not in gateway.breaker_snapshot()


@pytest.mark.asyncio
async def test_circuit_breaker_ignores_non_transient_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    _keys(monkeypatch)
    cfg = load_config()
    model_id = cfg.tier_routing["tier_3_frontier"]
    prov = cfg.providers[cfg.models[model_id].provider]
    primary_host = httpx.URL(prov.base_url).host

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == primary_host:
            return httpx.Response(401, json={"error": "bad key"})
        return _ok_any(request, "backup answer")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gateway = ProviderGateway(config=cfg, client=client)
        for _ in range(prov.breaker_failure_threshold + 1):
            with pytest.raises(Exception):
                await gateway.generate(model_id=model_id, messages=[{"role": "user", "content": "hi"}])
        assert gateway.breaker_snapshot() == {}


# ---------------------------------------------------------------- size caps


@pytest.mark.asyncio
async def test_infer_rejects_oversized_query_and_media() -> None:
    cfg = load_config()
    app = create_app(services=SimpleNamespace(config=cfg), config=cfg)  # limits run before any DAG work
    limits = cfg.service
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as api:
        too_long = await api.post("/v1/infer", json={"query": "x" * (limits.max_query_chars + 1), "stream": False})
        assert too_long.status_code == 413
        assert too_long.json()["detail"]["code"] == "QUERY_TOO_LONG"

        big = base64.b64encode(b"\0" * (limits.max_media_bytes + 3)).decode()
        too_big = await api.post(
            "/v1/infer",
            json={"query": "describe", "stream": False, "media": {"mime_type": "image/png", "data_base64": big}},
        )
        assert too_big.status_code == 413
        assert too_big.json()["detail"]["code"] == "MEDIA_TOO_LARGE"


# ---------------------------------------------------------------- calibration guard


def test_calibration_refuses_the_test_split_under_any_name(tmp_path: Path) -> None:
    base = load_config()
    test_path = base.resolve_path(base.dataset.test_path)

    # A held-out split whose file name does not start with "test": the guard follows the config, not the name.
    heldout = tmp_path / "heldout_v2.jsonl"
    shutil.copy(test_path, heldout)
    cfg = base.model_copy(update={"dataset": base.dataset.model_copy(update={"test_path": str(heldout)})})
    router = SemanticDomainRouter(config=cfg)
    with pytest.raises(ValueError, match="prohibited"):
        router.fit_calibration(tmp_path / "sub" / ".." / "heldout_v2.jsonl")

    # Any test*.jsonl copy is refused as well.
    copy = tmp_path / "test_copy.jsonl"
    shutil.copy(test_path, copy)
    with pytest.raises(ValueError, match="prohibited"):
        router.fit_calibration(copy)
